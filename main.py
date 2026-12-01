"""
OneMil Day Trading Scanner - Entry Point.

Usage:
    python main.py --batch              Run nightly universe builder
    python main.py --scan               Run real-time scanner
    python main.py --scan --verbose     Run scanner with verbose output

Requires .env with ALPACA_API_KEY and ALPACA_API_SECRET.
"""

import argparse
import os
import signal
import sys
import logging
import threading
from typing import Any, Dict, Optional

from config import get_config
from monitoring.logger import setup_logging
from persistence.database import get_database
from data_sources.alpaca_client import AlpacaClient
from data_sources.float_provider import FloatProvider
from data_sources.news_provider import NewsProvider, NewsAnalyzer, LLMNewsAnalyzer
from batch.universe_builder import UniverseBuilder
from scanner.criteria import ScannerCriteria
from scanner.realtime_scanner import RealtimeScanner
from trading.pattern_detector import BullFlagDetector
from trading.trade_planner import TradePlanner
from trading.order_executor import OrderExecutor
from trading.position_manager import PositionManager
from trading.trading_engine import TradingEngine
from notifications.telegram_notifier import TelegramNotifier
from monitoring.telegram_error_handler import TelegramErrorHandler

logger = logging.getLogger(__name__)


def _strategy_uses_separate_account(strategy_key: str, main_key: str) -> bool:
    """Return True iff strategy's API key points to a different Alpaca account.

    Used to decide whether to create a dedicated AlpacaClient + OrderStreamWatcher
    for a strategy, or to share the main account's instances.

    Semantics:
      - Empty strategy key   -> False (fall back to main; same account)
      - Equal to main key    -> False (same account; share resources)
      - Different from main  -> True  (truly separate account; dedicate resources)

    Strips whitespace defensively — .env files commonly carry trailing newlines
    or spaces that would otherwise cause false-negatives ("treat as separate
    account") and recreate the original duplicate-OrderStreamWatcher bug.

    Args:
        strategy_key: API key configured for the strategy (BF, ORB, etc.).
        main_key:     API key for the main / default Alpaca account.

    Returns:
        True if strategy key resolves to a different account.
    """
    if not strategy_key:
        return False
    return strategy_key.strip() != main_key.strip()


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="OneMil Day Trading Scanner - Momentum stock scanner"
    )
    parser.add_argument(
        '--batch', '--rebuild-universe', action='store_true', dest='batch',
        help='Rebuild universe (fetch assets, filter by price/float/volume, cache profiles)'
    )
    parser.add_argument(
        '--float-max-age-days', type=int, default=None, dest='float_max_age_days',
        help='--batch only: refresh every float older than N days instead of config.yaml'
             ' float_cache.refresh_days (7). The Saturday 06:00 UTC build passes 3 so the whole'
             ' universe (~7,200 yfinance calls, ~90 min) is refreshed off-hours; otherwise the'
             ' cohort ages out together on a weekday (11/23 and 12/01: build ended 12:25 UTC,'
             ' past the 12:20 watchdog, 5 min before the 12:30 boot).'
    )
    parser.add_argument(
        '--scan', action='store_true',
        help='Run real-time scanner (pre-market gaps + intraday volume/move)'
    )
    parser.add_argument(
        '--verbose', '-v', action='store_true',
        help='Enable verbose output (debug logging + detailed scan output)'
    )
    parser.add_argument(
        '--trade', action='store_true',
        help='Enable automated paper trading (requires --scan or --test-cycle)'
    )
    parser.add_argument(
        '--test-cycle', action='store_true',
        help='Run one premarket + one intraday cycle with real data, then exit'
    )
    parser.add_argument(
        '--flag', action='store_true',
        help='Enable bull flag strategy (default: both strategies enabled)'
    )
    parser.add_argument(
        '--macd', action='store_true',
        help='Enable MACD wave strategy (default: both strategies enabled)'
    )
    parser.add_argument(
        '--orb', action='store_true',
        help='Enable ORB (Opening Range Breakout) strategy. Reads orb.yaml.'
             ' OFF by default — requires ALPACA_ORB_API_KEY/SECRET in .env and'
             ' strategy.enabled=true in orb.yaml to actually trade.'
    )
    parser.add_argument(
        '--hod', action='store_true',
        help='Enable the HOD-break strategy (research/bf_zero, 2026-09-13).'
             ' OFF by default — config.yaml hod_break.enabled must be true'
             ' (and dry_run false) to actually trade.'
    )
    parser.add_argument(
        '--r2g', action='store_true',
        help='Enable the red-to-green book (research/fuckup_audit/H/F6, 2026-09-17), the'
             ' same engine as --hod with book=red_to_green. OFF by default — config.yaml'
             ' red_to_green.enabled must be true (and dry_run false) to actually trade.'
    )
    args = parser.parse_args()
    # If neither --flag nor --macd specified, enable both (legacy default).
    # --orb stays opt-in even when unspecified.
    if not args.flag and not args.macd:
        args.flag = True
        args.macd = True
    return args


def _create_news_analyzer(config) -> NewsAnalyzer:
    """
    Create the appropriate NewsAnalyzer based on available API keys.

    Returns LLMNewsAnalyzer if ANTHROPIC_API_KEY is set, else V1 stub.
    """
    if config.anthropic_api_key:
        import anthropic
        client = anthropic.Anthropic(api_key=config.anthropic_api_key)
        model = config.news_analyzer_model
        logger.info(f"News analysis: LLM (model={model})")
        return LLMNewsAnalyzer(client, model=model)
    else:
        logger.warning(
            "ANTHROPIC_API_KEY not set — using V1 stub (all news = True)"
        )
        return NewsAnalyzer()


LOST_SYMBOL_ALERT_FRACTION = 0.02   # 9/24 completeness-gate rule: LOST > 2 % of the universe = ERROR


def lost_symbols_verdict(lost: list, requested: int) -> str:
    """` lost=N [names]` suffix for the batch-complete line; logs ERROR when LOST exceeds 2 % of the request."""
    names = ", ".join(sorted(set(lost))[:20])
    if requested and len(lost) > LOST_SYMBOL_ALERT_FRACTION * requested:
        logger.error("Batch completeness gate: LOST %d of %d symbols (> %.0f %%) [%s]",
                     len(lost), requested, 100 * LOST_SYMBOL_ALERT_FRACTION, names)
    return f" lost={len(lost)} [{names}]"


def run_batch(config, float_max_age_days: Optional[int] = None) -> None:
    """Run the nightly universe builder; ANY uncaught failure = ERROR with traceback (Telegram) + exit 1.

    ``float_max_age_days`` (the ``--float-max-age-days`` flag) overrides ``config.float_cache_refresh_days``
    for this run only — the Saturday build uses it to carry the bulk float refresh.
    """
    try:
        _run_batch(config, float_max_age_days=float_max_age_days)
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001 - 11/10: a silent traceback left the boot on a stale universe
        logger.error("Batch universe build CRASHED (%s): %s", type(e).__name__, e, exc_info=True)
        from monitoring.cron_guard import _wait_for_telegram_sends
        _wait_for_telegram_sends(10.0)
        sys.exit(1)


def float_refresh_age_days(config, override: Optional[int]) -> int:
    """Effective float staleness (days) for this build: the CLI override when given, else config.yaml.

    2026-12-01: every float in the universe was refreshed in one block (11/23), so the whole cohort went
    stale together and a weekday build spent 90 min on yfinance (10:30 -> 12:00 UTC), tripping the 12:20
    watchdog and finishing 5 min before the 12:30 boot. The Saturday cron passes ``--float-max-age-days 3``
    so that block always lands on Saturday and the weekday builds only fetch new listings.
    """
    if override is None:
        return int(config.float_cache_refresh_days)
    if override < 0:
        raise ValueError(f"--float-max-age-days must be >= 0, got {override}")
    logger.warning("Float refresh age overridden: %d days (config %d) — every float older than that is "
                   "re-fetched this run (bulk refresh, ~90 min for the full universe)",
                   override, int(config.float_cache_refresh_days))
    return int(override)


def _run_batch(config, float_max_age_days: Optional[int] = None) -> None:
    """Body of the nightly universe builder (see run_batch)."""
    logger.info("Starting batch universe builder...")
    refresh_days = float_refresh_age_days(config, float_max_age_days)

    alpaca = AlpacaClient(config.alpaca_api_key, config.alpaca_api_secret, paper=config.alpaca_paper)
    if not alpaca.test_connection():
        logger.error("Alpaca API connection failed. Aborting batch.")
        sys.exit(1)

    float_provider = FloatProvider()
    db = get_database(db_path=config.db_path, cache_path=config.cache_db_path, trades_path=config.trades_db_path)

    builder = UniverseBuilder(
        alpaca_client=alpaca,
        float_provider=float_provider,
        db=db,
        price_min=config.price_min,
        price_max=config.price_max,
        float_max=config.float_max,
        volume_profile_days=config.volume_profile_days,
        float_cache_refresh_days=refresh_days,
    )

    summary = builder.build()
    lost = list(getattr(alpaca, 'lost_daily_bar_symbols', []) or [])
    requested = int(getattr(alpaca, 'daily_bars_requested', 0) or 0)
    logger.info(f"Batch complete: {summary}{lost_symbols_verdict(lost, requested)}")


def _create_notifier(config) -> Optional[TelegramNotifier]:
    """Create Telegram notifier if configured."""
    if not config.telegram_enabled:
        logger.info("Telegram notifications disabled")
        return None

    if not config.telegram_bot_token or not config.telegram_chat_id:
        logger.warning("Telegram enabled but token/chat_id missing in .env")
        return None

    notifier = TelegramNotifier(
        bot_token=config.telegram_bot_token,
        chat_id=config.telegram_chat_id,
        enabled=True,
    )
    logger.info("Telegram notifier created")
    return notifier


def _setup_telegram_error_handler(config) -> None:
    """Add Telegram error handler to root logger if configured."""
    if not config.telegram_enabled or not config.telegram_bot_token:
        return

    handler = TelegramErrorHandler(
        bot_token=config.telegram_bot_token,
        chat_id=config.telegram_chat_id,
    )
    logging.getLogger().addHandler(handler)
    logger.info("Telegram error handler attached to root logger")


def _create_stop_monitor(config, alpaca, notifier=None, alpaca_clients_by_strategy=None):
    """Create and start the shared StopMonitor (one per process).

    Args:
        alpaca_clients_by_strategy: optional dict mapping strategy tag → AlpacaClient.
            When set, exit orders for watches with matching `strategy` are submitted
            via the mapped client (enables multi-account operation). Legacy callers
            leave this None → all exits use the default `alpaca` client.
    """
    if not config.self_managed_stops_enabled:
        return None
    from trading.stop_monitor import StopMonitor
    # Paper accounts use REST polling (no WebSocket) to avoid conflict
    # with live account's WebSocket on shared Alpaca account
    # Paper CAN use WebSocket SIP — only force polling if live+paper share the same WS slot
    # For single-node paper trading, WebSocket gives real-time stops + instant bar detection
    use_polling = False
    stop_monitor = StopMonitor(
        api_key=config.alpaca_api_key,
        api_secret=config.alpaca_api_secret,
        alpaca_client=alpaca,
        marketable_limit_offset=config.marketable_limit_offset,
        marketable_limit_offset_pct=config.marketable_limit_offset_pct,
        notifier=notifier,
        polling_mode=use_polling,
        polling_interval=2.0,
        alpaca_clients_by_strategy=alpaca_clients_by_strategy,
        exit_min_offset=config.exit_min_offset,
        exit_spread_offset_factor=config.exit_spread_offset_factor,
        prefer_sl_leg_exit=config.prefer_sl_leg_exit,
        exit_ladder=config.exit_ladder_cfg,
        exit_coverage_enabled=config.exit_coverage_enabled,
    )
    stop_monitor.start()
    mode = "REST polling (paper)" if use_polling else "WebSocket (live)"
    logger.info(
        f"StopMonitor STARTED ({mode}) — safety_net={config.safety_net_sl_pct:.0%}, "
        f"offset=${config.marketable_limit_offset}, "
        f"offset_pct={config.marketable_limit_offset_pct:.1%}, "
        f"exit_min_offset=${config.exit_min_offset}, "
        f"exit_spread_factor={config.exit_spread_offset_factor:.2f}"
    )
    return stop_monitor


def _apply_bf_enable_gate(trading_engine, config, acct_label: str) -> bool:
    """Set the bull-flag engine's live-order gate from config.trading.enabled.

    The scanner/pattern detector always runs regardless of this flag — this
    only gates order submission (TradingEngine.enabled), which the engine
    checks before every order (trading/trading_engine.py ~1344/1454/3305/4699).
    Config is the single source of truth here: a caller must never force
    `.enabled = True` unconditionally, or a config pause (e.g. the 9/25 BF
    pause) is silently overridden on every boot that passes --flag.

    Returns the enabled value that was applied, for tests.
    """
    enabled = bool(config.trading_enabled)
    trading_engine.enabled = enabled
    if enabled:
        logger.info(f"Bull Flag strategy LOADED — orders ENABLED → {acct_label}")
    else:
        logger.warning(
            "Bull Flag strategy LOADED — orders DISABLED (config trading.enabled=false; "
            "scanner/pattern detection still runs)"
        )
    return enabled


def _create_trading_engine(config, alpaca, db, notifier=None, stop_monitor=None, order_stream=None) -> TradingEngine:
    """Create the trading engine with all components wired up."""
    from trading.market_regime import MarketRegimeFilter

    _regime_cfg = config._load_yaml_only().get("trading", {}).get("market_regime", {})
    market_regime = MarketRegimeFilter(
        enabled=config.market_regime_enabled,
        vol_threshold=config.market_regime_vol_threshold,
        sma_period=config.market_regime_sma_period,
        max_trades_per_day=config.max_trades_per_day,
        min_spy_volume_ratio=config.market_regime_min_spy_volume_ratio,
        thin_liquidity_breakout_vol_ratio=config.market_regime_thin_liquidity_breakout_vol_ratio,
        sma_slope_filter=bool(_regime_cfg.get("sma_slope_filter", False)),
        sma_slope_threshold=float(_regime_cfg.get("sma_slope_threshold", -0.5)),
        euphoria_filter=bool(_regime_cfg.get("euphoria_filter", False)),
        euphoria_ud_threshold=float(_regime_cfg.get("euphoria_ud_threshold", 1.2)),
        euphoria_rsi_threshold=float(_regime_cfg.get("euphoria_rsi_threshold", 60.0)),
    )

    detector = BullFlagDetector(
        min_pole_candles=config.min_pole_candles,
        min_pole_gain_pct=config.min_pole_gain_pct,
        max_retracement_pct=config.max_retracement_pct,
        max_pullback_candles=config.max_pullback_candles,
        min_breakout_volume_ratio=config.min_breakout_volume_ratio,
        require_macd_positive=config.require_macd_positive,
        max_green_in_flag=config.max_green_in_flag,
        max_pole_bars=config.max_pole_bars,
    )
    planner = TradePlanner(
        position_size_dollars=config.position_size_dollars,
        max_shares=config.max_shares,
        max_risk_per_share=config.max_risk_per_share,
        min_risk_per_share=config.min_risk_per_share,
        min_risk_reward=config.min_risk_reward,
        sizing_mode=config.sizing_mode,
        risk_per_trade=config.risk_per_trade,
        min_risk_pct=config.min_risk_pct,
        max_risk_pct=config.max_risk_pct,
    )
    position_manager = PositionManager(
        alpaca_client=alpaca,
        db=db,
        max_positions=config.max_positions,
        daily_loss_limit=config.daily_loss_limit,
        stop_trading_before_close_min=config.stop_trading_before_close_min,
        max_consecutive_losses=config.max_consecutive_losses,
        # max_positions counts only bull-flag trades — ORB and MACD wave may
        # share this Alpaca account but must not consume bull flag's slots.
        strategy='bull_flag',
    )
    executor = OrderExecutor(alpaca_client=alpaca, db=db, order_stream=order_stream)

    # Load time controls from config (backtest loads these too — must match)
    _trading_cfg = config._load_yaml_only().get("trading", {})
    _last_entry = _trading_cfg.get("last_entry_time", "15:00")
    _force_close = _trading_cfg.get("force_close_time", "15:45")

    engine = TradingEngine(
        alpaca_client=alpaca,
        db=db,
        detector=detector,
        planner=planner,
        executor=executor,
        position_manager=position_manager,
        pattern_poll_interval=config.pattern_poll_interval,
        enabled=config.trading_enabled,
        notifier=notifier,
        last_entry_time_et=_last_entry,
        force_close_time_et=_force_close,
        setup_expiry_seconds=config.setup_expiry_bars * 60,  # bars are 1-min, not poll intervals
        market_regime=market_regime,
        stop_monitor=stop_monitor,
        safety_net_sl_pct=config.safety_net_sl_pct,
        order_stream=order_stream,
    )
    # Attach orphan reconciler config so the engine's sync paths can read
    # the kill switch + rate limits from config.yaml. Same pattern as
    # config.two_tier_filter_cfg / regime_sizing_cfg.
    try:
        engine.orphan_reconciler_cfg = config.orphan_reconciler_cfg
    except Exception as e:
        logger.warning(f"orphan_reconciler_cfg load failed: {e} — using defaults")

    # Load SPY data immediately so regime is ready if service starts mid-day
    engine._refresh_spy_data()

    # Startup staleness guard — added 2026-05-02 after EAF post-mortem.
    # Logs ERROR (does NOT abort) if SPY's freshest bar is too old to be
    # trustworthy. Conviction's spy_regime input still degrades gracefully
    # via the None-aware path (rule 4 applies max penalty), but operators
    # should know about the data outage at startup time, not discover it
    # via post-trade analysis.
    if market_regime is not None:
        from datetime import date
        from trading.spy_regime import is_spy_data_stale
        latest_bar = market_regime.get_latest_bar_date()
        if is_spy_data_stale(latest_bar, date.today()):
            logger.error(
                "STARTUP CHECK: SPY daily_bars are stale or missing "
                "(latest=%s). Conviction's spy_regime input will fall "
                "back to max-penalty until refresh succeeds. Investigate "
                "Alpaca data feed and the universe-rebuild cron.",
                latest_bar,
            )

    logger.info(
        f"Trading engine created — enabled: {config.trading_enabled}, "
        f"position_size: ${config.position_size_dollars}, "
        f"max_positions: {config.max_positions}, "
        f"regime_filter: {config.market_regime_enabled}"
    )
    return engine


def run_scan(config, verbose: bool = False, trade: bool = False,
             enable_flag: bool = True, enable_macd: bool = True,
             enable_orb: bool = False, enable_hod: bool = False, enable_r2g: bool = False) -> None:
    """Run the real-time scanner with one or more strategies."""
    logger.info("Starting real-time scanner...")

    alpaca = AlpacaClient(config.alpaca_api_key, config.alpaca_api_secret, paper=config.alpaca_paper)
    if not alpaca.test_connection():
        logger.error("Alpaca API connection failed. Aborting scan.")
        sys.exit(1)

    # Fix 10: Pre-start validation
    if trade:
        try:
            account = alpaca.get_account_info()
            # Verify paper/live mode matches config
            if not alpaca.is_paper:
                if config.alpaca_paper:
                    logger.error("REFUSING TO START: Alpaca account is LIVE but ALPACA_PAPER=true! Fix .env")
                    sys.exit(1)
                logger.warning("LIVE TRADING MODE — real money at risk")
            # Warn on low buying power
            buying_power = float(account.get('buying_power', 0))
            if buying_power < config.position_size_dollars:
                logger.warning(
                    f"Low buying power: ${buying_power:,.0f} < "
                    f"position size ${config.position_size_dollars:,.0f}"
                )
            mode_str = "paper" if alpaca.is_paper else "LIVE"
            logger.info(
                f"Account validated — {mode_str} mode, "
                f"buying power: ${buying_power:,.0f}"
            )
        except Exception as e:
            logger.error(f"Pre-start account validation failed: {e}")
            # 2026-07-06 incident: the async TelegramErrorHandler dies at
            # interpreter shutdown ("cannot schedule new futures"), so a
            # crash-looping pre-start failure was SILENT for 4h. Send the
            # alert SYNCHRONOUSLY (blocking HTTP) before exiting.
            try:
                import urllib.parse, urllib.request
                _tok = os.getenv('TELEGRAM_BOT_TOKEN')
                _chat = os.getenv('TELEGRAM_CHAT_ID')
                if _tok and _chat:
                    _msg = urllib.parse.quote(
                        f"🔴 onemil-trader CANNOT START — pre-start account "
                        f"validation failed: {e}. Service will crash-loop "
                        f"until fixed.")
                    urllib.request.urlopen(
                        f"https://api.telegram.org/bot{_tok}/sendMessage"
                        f"?chat_id={_chat}&text={_msg}", timeout=10)
            except Exception:
                pass
            sys.exit(1)

    analyzer = _create_news_analyzer(config)
    db = get_database(db_path=config.db_path, cache_path=config.cache_db_path, trades_path=config.trades_db_path)
    news_provider = NewsProvider(alpaca, analyzer, db=db)
    notifier = _create_notifier(config)

    criteria = ScannerCriteria(
        price_min=config.price_min,
        price_max=config.price_max,
        float_max=config.float_max,
        gap_pct_min=config.gap_pct_min,
        intraday_change_pct_min=config.intraday_change_pct_min,
        relative_volume_min=config.relative_volume_min,
        require_news=config.require_news,
        min_dollar_volume=config.min_dollar_volume,
    )

    # --- ORB paper AlpacaClient (Phase 1) — created BEFORE StopMonitor so we can
    # route ORB exit-order execution to this separate paper account via the
    # StopMonitor's alpaca_clients_by_strategy dict. When we eventually migrate
    # ORB to the main account, this block goes away (dict becomes empty, legacy
    # path takes over). ---
    orb_alpaca = None
    if trade and enable_orb:
        if not config.alpaca_orb_api_key or not config.alpaca_orb_api_secret:
            logger.warning(
                "--orb requested but ALPACA_ORB_API_KEY/SECRET are empty. "
                "ORB will be DISABLED for this session. Set creds in .env first."
            )
            enable_orb = False
        elif not _strategy_uses_separate_account(
            config.alpaca_orb_api_key, config.alpaca_api_key
        ):
            # ORB keys point at the main account — share the main `alpaca`
            # instead of creating a duplicate REST client. Avoids extra
            # startup connection-test + account-info call against the same
            # account and keeps a single object identity in callers that
            # check `orb_alpaca is alpaca`.
            orb_alpaca = alpaca
            logger.info(
                "ORB Alpaca client: keys match main account — reusing main "
                "AlpacaClient instance"
            )
        else:
            try:
                orb_alpaca = AlpacaClient(
                    config.alpaca_orb_api_key,
                    config.alpaca_orb_api_secret,
                    paper=config.alpaca_orb_paper,
                )
                if not orb_alpaca.test_connection():
                    raise RuntimeError("ORB Alpaca connection test failed")
                orb_account = orb_alpaca.get_account_info()
                orb_mode = "paper" if orb_alpaca.is_paper else "LIVE"
                logger.info(
                    f"ORB Alpaca client connected — {orb_mode} mode, "
                    f"buying power: ${float(orb_account.get('buying_power', 0)):,.0f}"
                )
            except Exception as e:
                logger.error(f"ORB Alpaca client init failed: {e} — disabling ORB")
                orb_alpaca = None
                enable_orb = False

    # --- Bull Flag paper AlpacaClient (created 2026-05-11) — same isolation
    # pattern as ORB so BF order submission goes to its own paper account.
    # MACD wave stays on the main account. Keys empty → soft fallback to main
    # for backwards compat. Keys present but connection fails → DISABLE BF for
    # the session (don't silently submit to wrong account). ---
    bf_alpaca = None
    if trade and enable_flag and config.alpaca_bf_api_key and config.alpaca_bf_api_secret:
        if not _strategy_uses_separate_account(
            config.alpaca_bf_api_key, config.alpaca_api_key
        ):
            # BF keys point at the main account — share the main `alpaca`.
            # Avoids duplicate REST client + redundant startup connection
            # tests on the same account.
            bf_alpaca = alpaca
            logger.info(
                "BF Alpaca client: keys match main account — reusing main "
                "AlpacaClient instance"
            )
        else:
            try:
                bf_alpaca = AlpacaClient(
                    config.alpaca_bf_api_key,
                    config.alpaca_bf_api_secret,
                    paper=config.alpaca_bf_paper,
                )
                if not bf_alpaca.test_connection():
                    raise RuntimeError("BF Alpaca connection test failed")
                bf_account = bf_alpaca.get_account_info()
                bf_mode = "paper" if bf_alpaca.is_paper else "LIVE"
                logger.info(
                    f"BF Alpaca client connected — {bf_mode} mode, "
                    f"buying power: ${float(bf_account.get('buying_power', 0)):,.0f}"
                )
            except Exception as e:
                logger.error(f"BF Alpaca client init failed: {e} — disabling Bull Flag")
                bf_alpaca = None
                enable_flag = False

    # --- HOD-break paper AlpacaClient (2026-09-28, owner: run HOD on its OWN
    # paper account) — same isolation pattern as ORB/BF. Keys empty -> soft
    # fallback to main (backwards compat). Keys present but connection fails
    # -> DISABLE HOD for the session (never silently submit to the wrong
    # account). red_to_green (same engine class, different `book`) stays on
    # the main client — it is not part of this isolation. ---
    hod_alpaca = None
    if trade and enable_hod and config.alpaca_hod_api_key and config.alpaca_hod_api_secret:
        if not _strategy_uses_separate_account(
            config.alpaca_hod_api_key, config.alpaca_api_key
        ):
            # HOD keys match main account — reuse the main AlpacaClient.
            hod_alpaca = alpaca
            logger.info(
                "HOD Alpaca client: keys match main account — reusing main "
                "AlpacaClient instance"
            )
        else:
            try:
                hod_alpaca = AlpacaClient(
                    config.alpaca_hod_api_key,
                    config.alpaca_hod_api_secret,
                    paper=config.alpaca_hod_paper,
                )
                if not hod_alpaca.test_connection():
                    raise RuntimeError("HOD Alpaca connection test failed")
                hod_account = hod_alpaca.get_account_info()
                hod_mode = "paper" if hod_alpaca.is_paper else "LIVE"
                logger.info(
                    f"HOD account: {hod_mode} equity=${float(hod_account.get('equity', 0)):,.0f}"
                )
            except Exception as e:
                logger.error(f"HOD Alpaca client init failed: {e} — disabling HOD-break")
                hod_alpaca = None
                enable_hod = False

    # Create ONE shared StopMonitor for all strategies. ORB, BF and HOD each
    # have their own AlpacaClient (separate paper accounts) — pass a routing
    # dict so exit orders for those strategies go to the right account (the
    # HOD engine registers its exit watches with strategy='hod_break', so a
    # missing entry here would submit HOD stop/target exits on the MAIN
    # account while entries fill on the HOD paper account). MACD wave and
    # red_to_green continue to use the main `alpaca` client by default.
    stop_monitor = None
    if trade:
        strategy_clients: dict = {}
        if orb_alpaca is not None:
            strategy_clients['orb'] = orb_alpaca
        if bf_alpaca is not None:
            strategy_clients['bull_flag'] = bf_alpaca
        if hod_alpaca is not None:
            strategy_clients['hod_break'] = hod_alpaca
        stop_monitor = _create_stop_monitor(
            config, alpaca, notifier,
            alpaca_clients_by_strategy=(strategy_clients or None),
        )

    # T3.1 / S1: shared OrderStreamWatcher — one TradingStream for both strategies.
    # MUST be created BEFORE trading_engine so the bull flag engine can consume
    # push-delivered order status via _get_order_hybrid (replaces REST polling
    # at 8 hot-path fill-detection sites).
    order_stream = None
    if trade and stop_monitor is not None:
        try:
            from trading.order_stream import OrderStreamWatcher
            order_stream = OrderStreamWatcher(
                api_key=config.alpaca_api_key,
                api_secret=config.alpaca_api_secret,
                paper=alpaca.is_paper,
                alpaca_client=alpaca,
            )
            order_stream.start()
            logger.info("OrderStreamWatcher STARTED — fill detection via TradingStream")
        except Exception as e:
            logger.warning(f"OrderStreamWatcher failed to start (fallback to REST polling): {e}")
            order_stream = None

    # Bull flag engine (optional). If BF has its own paper account (bf_alpaca
    # not None) route order submission AND fill detection to that account.
    # Otherwise fall back to the main `alpaca` + shared `order_stream` for
    # backwards compat (empty BF keys).
    # Same-account detection (2026-05-18): when ALPACA_BF_API_KEY == ALPACA_API_KEY
    # the BF "account" is the main account — reuse the shared OrderStreamWatcher
    # instead of opening a second TradingStream connection on the same key.
    # strategy -> broker client, filled as engines are built. The orphan reconciler resolves ACCOUNT NUMBERS from
    # it lazily (at scan time) to learn which strategies share a broker account (docs/telegram_error_noise_fix_20261023.md).
    account_peer_clients: Dict[str, Any] = {}
    trading_engine = None
    if trade and enable_flag:
        bf_client = bf_alpaca if bf_alpaca is not None else alpaca
        bf_order_stream = order_stream  # fallback to shared main-account stream
        bf_uses_separate_account = (
            bf_alpaca is not None
            and _strategy_uses_separate_account(
                config.alpaca_bf_api_key, config.alpaca_api_key
            )
        )
        if bf_uses_separate_account:
            # Dedicated OrderStreamWatcher on BF paper account. Same rationale
            # as ORB: order events are account-specific (unlike market data).
            try:
                from trading.order_stream import OrderStreamWatcher
                bf_order_stream = OrderStreamWatcher(
                    api_key=config.alpaca_bf_api_key,
                    api_secret=config.alpaca_bf_api_secret,
                    paper=bf_alpaca.is_paper,
                    alpaca_client=bf_alpaca,
                )
                bf_order_stream.start()
                logger.info("BF OrderStreamWatcher STARTED — separate account")
            except Exception as e:
                logger.warning(
                    f"BF OrderStreamWatcher failed to start: {e} — "
                    f"falling back to REST polling on bull flag fills"
                )
                bf_order_stream = None
        elif bf_alpaca is not None:
            logger.info(
                "BF: keys match main account — reusing shared OrderStreamWatcher"
            )
        trading_engine = _create_trading_engine(config, bf_client, db, notifier=notifier,
                                                 stop_monitor=stop_monitor,
                                                 order_stream=bf_order_stream)
        trading_engine.news_provider = news_provider  # For news re-check at trade time
        account_peer_clients['bull_flag'] = bf_client
        trading_engine.peer_clients_by_strategy = account_peer_clients
        # Register real-time bar handler (multi-consumer since Step 1) for instant pattern detection
        if stop_monitor and not stop_monitor.polling_mode:
            stop_monitor.register_bar_handler('bull_flag', trading_engine._on_bar_close)
            logger.info("Real-time bar stream → instant pattern detection ENABLED")
        _bf_acct_label = "BF paper account" if bf_alpaca is not None else "main account"
        _apply_bf_enable_gate(trading_engine, config, _bf_acct_label)

    # MACD wave engine (optional)
    macd_engine = None
    if trade and enable_macd:
        import yaml
        from trading.macd_wave_engine import MACDWaveEngine
        macd_cfg = yaml.safe_load(open('macd_wave.yaml'))
        macd_engine = MACDWaveEngine(
            alpaca_client=alpaca, db=db, notifier=notifier,
            config=macd_cfg, stop_monitor=stop_monitor,
            order_stream=order_stream,
            # 2026-04-28: news_provider drives halt-aware entry filter
            # (sub-ms SQLite read against news_cache.halt). news_worker
            # is wired in AFTER scanner construction below (it owns the
            # NewsWorker instance) — see `macd_engine.news_worker = ...`
            # post-scanner-init.
            news_provider=news_provider,
            # news_worker attached post-scanner construction (see below)
        )
        account_peer_clients['macd_wave'] = alpaca
        macd_engine.peer_clients_by_strategy = account_peer_clients
        try:
            macd_engine.orphan_reconciler_cfg = config.orphan_reconciler_cfg
        except Exception as e:
            logger.warning(f"MACD orphan_reconciler_cfg load failed: {e}")
        # T1.1: register bar handler on the shared StopMonitor so bar closes
        # for crossed_stocks flow into MACD's event queue (drained by scanner's
        # 1s sleep chunks for targeted check_entries).
        if stop_monitor is not None and not stop_monitor.polling_mode:
            macd_engine.register_on_stop_monitor()
            logger.info("MACD Wave: bar handler registered on shared StopMonitor")
        # Restart-safe: reconcile positions (DB ↔ Alpaca) then rebuild intraday
        # state. `_sync_intraday_state` is a no-op before 9:30 or after 15:45 ET
        # but on mid-day restart it repopulates `universe_opens`, rebuilds
        # `crossed_stocks` from historical 1-min bars, and replays closed
        # trades from DB into `daily_pnl` / `trades_today`. Without this a
        # restart after 9:40 ET permanently loses the day's cross events.
        try:
            macd_engine.sync_positions()
        except Exception as e:
            logger.error(f"MACD Wave: sync_positions failed at startup: {e}")
        try:
            macd_engine._sync_intraday_state()
        except Exception as e:
            logger.error(f"MACD Wave: _sync_intraday_state failed at startup: {e}")
        logger.info(f"MACD Wave strategy ENABLED")

    # ORB (Opening Range Breakout) engine — runs on separate paper Alpaca
    # account in Phase 1, OR on the main account when ORB keys equal main keys.
    # Fires at 9:35 ET. See orb.yaml for tuning.
    orb_engine = None
    if trade and enable_orb and orb_alpaca is not None:
        import yaml
        from trading.orb_engine import ORBEngine
        orb_cfg = yaml.safe_load(open('orb.yaml'))
        # Same-account detection (2026-05-18): when ALPACA_ORB_API_KEY ==
        # ALPACA_API_KEY the "ORB account" IS the main account — reuse the
        # shared OrderStreamWatcher instead of opening a second TradingStream
        # on the same key (Alpaca delivers order events once per account).
        orb_uses_separate_account = _strategy_uses_separate_account(
            config.alpaca_orb_api_key, config.alpaca_api_key
        )
        if orb_uses_separate_account:
            from trading.order_stream import OrderStreamWatcher
            orb_order_stream = None
            try:
                orb_order_stream = OrderStreamWatcher(
                    api_key=config.alpaca_orb_api_key,
                    api_secret=config.alpaca_orb_api_secret,
                    paper=orb_alpaca.is_paper,
                    alpaca_client=orb_alpaca,
                )
                orb_order_stream.start()
                logger.info("ORB OrderStreamWatcher STARTED — separate account")
            except Exception as e:
                logger.warning(f"ORB OrderStreamWatcher failed to start: {e}")
                orb_order_stream = None
        else:
            orb_order_stream = order_stream  # share main-account watcher
            logger.info(
                "ORB: keys match main account — reusing shared OrderStreamWatcher"
            )
        orb_engine = ORBEngine(
            alpaca_client=orb_alpaca, db=db, notifier=notifier,
            config=orb_cfg, stop_monitor=stop_monitor,
            order_stream=orb_order_stream,
        )
        account_peer_clients['orb'] = orb_alpaca
        orb_engine.peer_clients_by_strategy = account_peer_clients
        try:
            orb_engine.orphan_reconciler_cfg = config.orphan_reconciler_cfg
        except Exception as e:
            logger.warning(f"ORB orphan_reconciler_cfg load failed: {e}")
        if stop_monitor is not None and not stop_monitor.polling_mode:
            orb_engine.register_on_stop_monitor()
            logger.info("ORB: bar handler registered on shared StopMonitor")
        # Restart-safe: rehydrate any open ORB positions on the paper account.
        orb_engine.sync_positions()
        # PDT guard (B+ 2026-08-15): read the ORB account type once at boot so
        # the account type is logged in the init lines and the day-trade counter
        # is armed before the first 9:35 entry check (never raises).
        try:
            orb_engine.init_account_guards()
        except Exception as e:
            logger.warning(f"ORB init_account_guards failed at boot: {e}")
        # 09:35 entry evaluation runs on its own thread (2026-09-18): the
        # scanner cycle owned the thread for 40s on 9/18 and the first order
        # submit landed 48.9s after 09:35:00 ET.
        if orb_engine.enabled:
            orb_engine.start_entry_drain_thread()
        logger.info(
            f"ORB strategy ENABLED — "
            f"master_flag={orb_engine.enabled}, dry_run={orb_engine.dry_run}"
        )

    # HOD-break engine (2026-09-13, research/bf_zero): main account, broker
    # bracket exits, gates internal (enabled/dry_run in config.yaml).
    hod_engine = None
    if trade and enable_hod:
        try:
            from trading.hod_break_engine import HodBreakEngine
            hod_client = hod_alpaca if hod_alpaca is not None else alpaca
            hod_order_stream = order_stream  # fallback to shared main-account stream
            hod_uses_separate_account = (
                hod_alpaca is not None
                and _strategy_uses_separate_account(
                    config.alpaca_hod_api_key, config.alpaca_api_key
                )
            )
            if hod_uses_separate_account:
                # Dedicated OrderStreamWatcher on HOD paper account — order
                # events (fills) are account-specific, same rationale as ORB/BF.
                try:
                    from trading.order_stream import OrderStreamWatcher
                    hod_order_stream = OrderStreamWatcher(
                        api_key=config.alpaca_hod_api_key,
                        api_secret=config.alpaca_hod_api_secret,
                        paper=hod_alpaca.is_paper,
                        alpaca_client=hod_alpaca,
                    )
                    hod_order_stream.start()
                    logger.info("HOD OrderStreamWatcher STARTED — separate account")
                except Exception as e:
                    logger.warning(
                        f"HOD OrderStreamWatcher failed to start: {e} — "
                        f"falling back to REST polling on HOD fills"
                    )
                    hod_order_stream = None
            elif hod_alpaca is not None:
                logger.info(
                    "HOD: keys match main account — reusing shared OrderStreamWatcher"
                )
            # Late-binding closure (not a direct `trading_engine._qualified_symbols` reference): trading_engine may
            # still be None here depending on which branches ran above, and Python looks up a free variable in an
            # enclosing scope at CALL time, not at lambda-creation time, so this reads whatever `trading_engine`
            # is bound to when the HOD engine actually evaluates it (item 1, hod_break.log_counterfactuals).
            # Failure-short overlay signal (trading/hod_failure_signal.py, docs/hod_failure_short_spec_20260930.md):
            # built only when the overlay will actually evaluate anything (enabled — telemetry_only still
            # evaluates+logs, it just places no orders); model load is skipped entirely when the overlay is off.
            _fs_cfg = config.hod_break_cfg.get('failure_short') or {}
            hod_fs_signal_fn = None
            if _fs_cfg.get('enabled'):
                try:
                    from trading.hod_failure_signal import build_signal_fn
                    hod_fs_signal_fn = build_signal_fn(_fs_cfg)
                except Exception as e:
                    logger.error(f"FAILURE-SHORT SIGNAL: build_signal_fn failed ({e}) — overlay runs with no signal")
                    hod_fs_signal_fn = None
            hod_engine = HodBreakEngine(
                alpaca_client=hod_client, db=db, stop_monitor=stop_monitor,
                notifier=notifier, cfg=config.hod_break_cfg,
                order_stream=hod_order_stream,
                is_qualified=lambda s: trading_engine is not None and s in trading_engine._qualified_symbols,
                fs_signal_fn=hod_fs_signal_fn)
            account_peer_clients['hod_break'] = hod_client
            if stop_monitor is not None and not stop_monitor.polling_mode:
                hod_engine.register_on_stop_monitor()
            hod_engine.sync_positions()
            if hod_engine.enabled:
                hod_engine.start_drain_thread()      # bars are evaluated the moment they close, not on the scan cycle
            _hod_acct_label = "HOD paper account" if hod_uses_separate_account else "main account"
            logger.info(f"HOD-break strategy loaded — master_flag={hod_engine.enabled}, "
                        f"dry_run={hod_engine.dry_run}, routes to {_hod_acct_label}")
        except Exception as e:
            logger.error(f"HodBreakEngine init failed ({e}) — HOD-break off")
            hod_engine = None

    # Red-to-green engine (2026-09-17, research/fuckup_audit/H/F6): the SAME engine class with book=red_to_green —
    # its own DB strategy tag, bar-handler id, [R2G] log tag and config block; gates internal (enabled/dry_run).
    r2g_engine = None
    if trade and enable_r2g:
        try:
            from trading.hod_break_engine import HodBreakEngine
            r2g_engine = HodBreakEngine(
                alpaca_client=alpaca, db=db, stop_monitor=stop_monitor,
                notifier=notifier, cfg=config.red_to_green_cfg,
                order_stream=order_stream)
            if stop_monitor is not None and not stop_monitor.polling_mode:
                r2g_engine.register_on_stop_monitor()
            r2g_engine.sync_positions()
            if r2g_engine.enabled:
                r2g_engine.start_drain_thread()
            logger.info(f"Red-to-green strategy loaded — master_flag={r2g_engine.enabled}, "
                        f"dry_run={r2g_engine.dry_run}")
        except Exception as e:
            logger.error(f"Red-to-green engine init failed ({e}) — red-to-green off")
            r2g_engine = None

    # Ignition S3 live engine (2026-08-14 plan): thin consumer of shadow
    # triggers — construction is unconditional (gates are internal:
    # enabled/dry_run/IGNITION_LIVE), so flipping config needs no code.
    ignition_engine = None
    ignition_prestage = None
    try:
        from trading.ignition_engine import IgnitionEngine
        _ign_cfg = config.ignition_live_cfg
        # Prestage subsystem (2026-08-22): default-off + shadow. Init
        # failure degrades to the plain chase path — never blocks S3.
        try:
            from trading.ignition_prestage import PrestageManager
            ignition_prestage = PrestageManager(
                alpaca_client=alpaca, db=db, stop_monitor=stop_monitor,
                order_stream=order_stream, notifier=notifier,
                cfg=_ign_cfg.get('prestage'))
        except Exception as e:
            logger.error(f"PrestageManager init failed ({e}) — "
                         f"prestage off, chase path unaffected")
        ignition_engine = IgnitionEngine(
            alpaca_client=alpaca, db=db, stop_monitor=stop_monitor,
            notifier=notifier, cfg=_ign_cfg,
            prestage=ignition_prestage)
        account_peer_clients['ignition'] = alpaca
        ignition_engine.sync_positions()
    except Exception as e:
        logger.error(f"IgnitionEngine init failed ({e}) — engine off; "
                     f"shadow unaffected")

    mode_label = "paper" if alpaca.is_paper else "LIVE"
    strategies = []
    if enable_flag:
        strategies.append("Bull Flag")
    if enable_macd:
        strategies.append("MACD Wave")
    if enable_orb and orb_engine is not None:
        strategies.append("ORB (paper)")
    if ignition_engine is not None and ignition_engine.enabled:
        strategies.append(
            "Ignition (DRY)" if ignition_engine.dry_run else "Ignition")
    if hod_engine is not None and hod_engine.enabled:
        _hod_boot_acct = "HOD paper" if (hod_alpaca is not None and hod_alpaca is not alpaca) else "main acct"
        strategies.append(
            f"HOD-break ({_hod_boot_acct}, DRY)" if hod_engine.dry_run else f"HOD-break ({_hod_boot_acct})")
    logger.info(f"Trading mode ACTIVE — {mode_label}, strategies: {', '.join(strategies)}")

    # Fix 4: Graceful shutdown via SIGTERM/SIGINT
    shutdown_event = threading.Event()

    def handle_shutdown(signum, frame):
        """Handle shutdown signals for graceful position close."""
        sig_name = signal.Signals(signum).name
        logger.warning(f"Received {sig_name}, initiating graceful shutdown...")
        shutdown_event.set()
        if macd_engine:
            macd_engine.shutdown_requested = True
        if orb_engine:
            orb_engine.shutdown_requested = True
        if hod_engine:
            hod_engine.shutdown_requested = True

    signal.signal(signal.SIGTERM, handle_shutdown)
    signal.signal(signal.SIGINT, handle_shutdown)

    if trading_engine:
        trading_engine.shutdown_event = shutdown_event

    scanner = RealtimeScanner(
        alpaca_client=alpaca,
        news_provider=news_provider,
        db=db,
        criteria=criteria,
        poll_interval=config.premarket_poll_interval,
        verbose=verbose,
        trading_engine=trading_engine,
        notifier=notifier,
        shutdown_event=shutdown_event,
        macd_engine=macd_engine,
        orb_engine=orb_engine,
        ignition_engine=ignition_engine,
        hod_engine=hod_engine,
        r2g_engine=r2g_engine,
    )

    # Wire the shadow -> engine trigger callback (journal-first inside
    # the shadow; engine errors can never block measurement)
    if ignition_engine is not None and scanner.ignition_shadow is not None:
        scanner.ignition_shadow.on_trigger = ignition_engine.enqueue_trigger
        logger.info("Ignition: shadow->engine trigger callback wired")
        # prestage intake hooks (guarded inside the shadow — hook errors
        # never block measurement; no-ops when prestage disabled)
        if ignition_prestage is not None:
            scanner.ignition_shadow.on_price = ignition_prestage.on_price
            scanner.ignition_shadow.live_symbols_fn = ignition_prestage.live_symbols
            scanner.ignition_shadow.on_candidate = \
                ignition_prestage.on_candidate
            # approach-band intake (2026-08-26): only meaningful with a
            # prestage consumer — wire the threshold AFTER the hooks so
            # feed_min_pct activates atomically with them
            scanner.ignition_shadow.approach_min_pct = \
                config.ignition_live_cfg['prestage']['approach_min_pct']
            logger.info("Ignition: shadow->prestage intake hooks wired "
                        f"(enabled={ignition_prestage.enabled}, "
                        f"shadow={ignition_prestage.shadow}, "
                        f"approach_min="
                        f"{scanner.ignition_shadow.approach_min_pct}%)")

    # Enable async news classification (non-blocking LLM calls)
    scanner.enable_async_news()

    # 2026-04-28: wire scanner's NewsWorker into MACD wave engine for halt
    # pre-warming. Only after enable_async_news() has constructed it.
    if macd_engine is not None and hasattr(scanner, '_news_worker'):
        macd_engine.news_worker = scanner._news_worker
        logger.info("MACD Wave: NewsWorker attached for halt pre-warming")

    # Notify startup. Universe count: query DB directly because
    # scanner._universe is still [] at this point — _load_universe()
    # runs INSIDE scanner.run() which is called below. Without the DB
    # query the Telegram message reported 0 stocks every day.
    if notifier:
        try:
            _ucount = db._cache_conn.execute(
                "SELECT COUNT(*) FROM universe WHERE active = 1"
            ).fetchone()[0]
        except Exception:
            _ucount = 0
        notifier.notify_scanner_started(
            universe_size=_ucount,
            trading_enabled=trade,
            mode=mode_label,
        )

    scanner.run()

    # End-of-day reports
    if trading_engine:
        trading_engine.send_daily_report(
            premarket_gaps=scanner._premarket_gap_data,
            qualified_stocks=scanner._qualified_stock_data,
            universe_size=len(scanner._universe),
        )
        trading_engine.save_daily_summary()
    if macd_engine:
        macd_engine.send_daily_report()

    # Close shared WebSockets
    if order_stream:
        try:
            order_stream.stop()
        except Exception as e:
            logger.warning(f"order_stream.stop() error: {e}")
    if stop_monitor:
        stop_monitor.stop()


def run_test_cycle(config, trade: bool = False) -> None:
    """Run a single test cycle (premarket + intraday) against real API."""
    logger.info("Starting test cycle...")

    alpaca = AlpacaClient(config.alpaca_api_key, config.alpaca_api_secret, paper=config.alpaca_paper)
    if not alpaca.test_connection():
        logger.error("Alpaca API connection failed. Aborting test.")
        sys.exit(1)

    analyzer = _create_news_analyzer(config)
    db = get_database(db_path=config.db_path, cache_path=config.cache_db_path, trades_path=config.trades_db_path)
    news_provider = NewsProvider(alpaca, analyzer, db=db)
    notifier = _create_notifier(config)

    criteria = ScannerCriteria(
        price_min=config.price_min,
        price_max=config.price_max,
        float_max=config.float_max,
        gap_pct_min=config.gap_pct_min,
        intraday_change_pct_min=config.intraday_change_pct_min,
        relative_volume_min=config.relative_volume_min,
        require_news=config.require_news,
        min_dollar_volume=config.min_dollar_volume,
    )

    trading_engine = None
    if trade:
        trading_engine = _create_trading_engine(config, alpaca, db, notifier=notifier)
        trading_engine.enabled = True
        logger.info("Trading mode ACTIVE for test cycle — paper trading enabled")

    scanner = RealtimeScanner(
        alpaca_client=alpaca,
        news_provider=news_provider,
        db=db,
        criteria=criteria,
        poll_interval=60,
        verbose=True,
        trading_engine=trading_engine,
        notifier=notifier,
    )

    summary = scanner.run_test_cycle()
    logger.info(f"Test cycle complete: {summary}")

    if trading_engine:
        trading_engine.run_pattern_check()
        stats = trading_engine.get_daily_stats()
        logger.info(f"Trading stats: {stats}")
        trading_engine.send_daily_report(
            premarket_gaps=scanner._premarket_gap_data,
            qualified_stocks=scanner._qualified_stock_data,
            universe_size=len(scanner._universe),
        )
        trading_engine.save_daily_summary()


def main() -> None:
    """Main entry point."""
    args = parse_args()

    if not args.batch and not args.scan and not args.test_cycle:
        print("Error: specify --rebuild-universe (or --batch), --scan, or --test-cycle")
        print("Run 'python main.py --help' for usage")
        sys.exit(1)

    config = get_config()
    setup_logging(
        log_level=config.log_level,
        verbose=args.verbose,
    )
    _setup_telegram_error_handler(config)

    logger.info("OneMil Scanner starting...")

    if args.batch:
        run_batch(config, float_max_age_days=args.float_max_age_days)

    if args.scan:
        run_scan(config, verbose=args.verbose, trade=args.trade,
                 enable_flag=args.flag, enable_macd=args.macd,
                 enable_orb=args.orb, enable_hod=args.hod, enable_r2g=args.r2g)

    if args.test_cycle:
        run_test_cycle(config, trade=args.trade)


if __name__ == "__main__":
    main()
