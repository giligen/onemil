"""
Self-managed stop monitor via WebSocket price streaming.

Replaces bracket stop-market orders with real-time price monitoring
and marketable limit sell exits. Caps exit slippage at a known offset
instead of relying on stop-market fills that can slip 0-2%+ on
low-float stocks.

Architecture:
    - Daemon thread runs its own asyncio event loop with StockDataStream
    - Main thread calls add_watch/remove_watch/drain_exit_events
    - Thread-safe queue.Queue bridges exit events to main thread
    - Safety-net SL (5%) remains on Alpaca for crash/disconnect protection

Usage:
    monitor = StopMonitor(api_key, api_secret, alpaca_client)
    monitor.start()
    monitor.add_watch("PLYX", stop=4.29, shares=500,
                       tp_leg_id="tp-123", sl_leg_id="sl-456")
    # Main loop:
    for event in monitor.drain_exit_events():
        # process exit ...
    monitor.stop()
"""

import asyncio
import logging
import queue
import threading
import time as time_mod
import uuid as uuid_mod

from trading import exit_coverage as _exit_coverage
from trading import exit_qty_guard as _exit_qty_guard

# Strategy -> client_order_id prefix, kept in sync with each engine's own `self.coid_prefix`
# (trading/hod_break_engine.py, trading/orb_engine.py, ...). StopMonitor is shared across
# strategies and must never submit an exit order under a broker-assigned bare uuid -- every
# StopMonitor-originated exit carries a prefix traceable back to the owning book.
_COID_PREFIX_BY_STRATEGY = {
    'hod_break': 'hod', 'orb': 'orb', 'bull_flag': 'bf', 'red_to_green': 'r2g',
    'macd_wave': 'macd',
}


def _coid_prefix_for_strategy(strategy: str) -> str:
    """Client-order-id prefix for a StopMonitor watch's owning strategy. Unknown strategies get a
    sanitized version of their own name rather than silently falling back to a shared/ambiguous
    prefix -- an exit order must always be traceable to its book."""
    if strategy in _COID_PREFIX_BY_STRATEGY:
        return _COID_PREFIX_BY_STRATEGY[strategy]
    sanitized = ''.join(c if (c.isalnum() or c == '-') else '-' for c in str(strategy or 'unk'))[:12]
    return sanitized or 'unk'
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from data_sources.alpaca_client import AlpacaClient
from trading.exit_reasons import ExitBranch, ExitReason
from trading.orb_target_limit import CANCEL_ACK_WAIT_S, CancelOutcome, cancel_resting_target

logger = logging.getLogger(__name__)

_SCALE_ATTEMPT_MIN_INTERVAL_S = 30.0   # D1: min seconds between scale submissions per symbol
_BOOKED_EXIT_TTL_S = 600.0             # a booked-exit record this young excuses a late target poll (2026-11-20)
_SCALE_MAX_FAILS = 3                   # consecutive scale failures before the scale is disarmed

RECONNECT_DELAY_SECONDS = 60.0  # 60s between retries — stop triggering Alpaca's rate limiter
MAX_RECONNECT_ATTEMPTS = 60     # 60 × 60s = 1 hour of retrying before giving up

# 2026-12-08 FTNT: a 1-share off-exchange print 8.8 % below the NBBO triggered a stop. A print more than
# PRINT_SANITY_BPS through a quote no older than PRINT_SANITY_QUOTE_MAX_AGE_S is ignored by the stop check
# and the ratchet. Spec: docs/stop_monitor_print_sanity_20261208.md.
PRINT_SANITY_BPS = 100
PRINT_SANITY_QUOTE_MAX_AGE_S = 2.0


def implausible_print(price: float, bid: float, ask: float, quote_ts: float, now: float,
                      bps: float = PRINT_SANITY_BPS,
                      max_age_s: float = PRINT_SANITY_QUOTE_MAX_AGE_S) -> Optional[float]:
    """Return the print's deviation in bps (negative below the bid, positive above the ask) when it lies
    more than `bps` through a fresh quote, else None. A missing (bid <= 0, ts <= 0) or stale quote returns
    None: fail-open, a stalled quote feed must never disarm the stop."""
    if bid <= 0 or ask <= 0 or quote_ts <= 0 or (now - quote_ts) > max_age_s:
        return None
    edge = bps / 10000.0
    if price < bid * (1 - edge):
        return (price / bid - 1) * 10000.0
    if price > ask * (1 + edge):
        return (price / ask - 1) * 10000.0
    return None


@dataclass
class WatchEntry:
    """Configuration for a symbol being monitored for stop exit."""

    symbol: str
    stop_price: float
    shares: int
    tp_leg_id: str
    sl_leg_id: str
    trade_db_id: Optional[int] = None
    # Trailing stop fields (all default to 0/False = disabled)
    entry_price: float = 0.0
    risk_per_share: float = 0.0
    trail_r: float = 0.0
    activate_at_r: float = 0.0
    highest_since_entry: float = 0.0
    trailing_active: bool = False
    # Percentage-based trail (for MACD wave): trail = highest * (1 - trail_pct)
    # When > 0, overrides R-based trail computation
    trail_pct: float = 0.0
    # Percentage-based trail arming threshold. Trail does NOT activate
    # (and stop_price does NOT ratchet) until observed_high >=
    # entry * (1 + trail_arm_pct). Prevents the CORD 5/8 flash exit:
    # entry $5.19, trail_pct 0.003 → stop seeded at $5.17 (high=entry),
    # first post-fill bid $5.12 instantly tripped trail at a loss.
    # Default 0.0 = legacy "arm immediately" (back-compat).
    # Recommended: set arm_pct == trail_pct so trail can never fire at a loss.
    trail_arm_pct: float = 0.0
    # Exhaustion exit: set True after partial sell into strength
    exhaustion_partial_taken: bool = False
    # 2026-09-06 profit partial (trading/bf_profit_partial.py, shared with the
    # BT simulator): level = r_baseline + r_multiple × R, armed at add_watch;
    # fires when a CLOSED bar's high (highest_since_entry) reaches it.
    pp_level: float = 0.0
    pp_fraction: float = 0.0
    pp_taken: bool = False
    pp_breakeven: bool = True
    # Quote cache (updated by WebSocket quote stream)
    latest_bid: float = 0.0
    latest_ask: float = 0.0
    latest_bid_size: int = 0
    latest_ask_size: int = 0
    latest_quote_ts: float = 0.0
    # Count of implausible trade prints ignored for this watch (print-sanity guard, 2026-12-08)
    implausible_prints: int = 0
    # OFI (Order Flow Imbalance) — rolling sum over last 20 quote ticks
    # Negative = selling pressure, positive = buying pressure
    ofi_cumulative: float = 0.0
    _prev_bid: float = 0.0
    _prev_ask: float = 0.0
    _prev_bid_size: int = 0
    _prev_ask_size: int = 0
    # Strategy tag (routes exit events back to the originating engine under the
    # unified trader service). Defaults preserve legacy callers.
    strategy: str = 'bull_flag'
    # Experiment D — volume-confirmed trail exit (2026-04-17).
    # When `vol_confirmed_trail_enabled` is True AND trailing_active is True
    # AND the current price crosses the trail stop, we first check whether the
    # LAST CLOSED 1-min bar's volume >= flag_avg_volume × min_ratio. If not,
    # skip the exit (treat as low-vol drift). Falls back to naive exit when any
    # required field is missing. See trading/trail_vol_guard.py.
    avg_flag_volume: float = 0.0
    vol_confirmed_trail_enabled: bool = False
    vol_confirmed_trail_min_ratio: float = 1.0
    # Last fully-closed bar's volume (updated on bar-close events). Used only
    # by the vol-confirmed guard above. `None` until the first bar event
    # arrives for this watched symbol — distinct from `0` (a bar with no
    # trades). GLXG 2026-06-11 incident: the default `0` was indistinguishable
    # from a real "no-volume drift" signal, so the guard held off the trail
    # for ~20s on a fresh watch.
    last_bar_volume: Optional[int] = None
    # Static-lock exit (ORB strategy, 2026-04-19). When lock_arm_at_r > 0, the
    # stop ratchets UP to entry + lock_stop_r × lock_r_unit the first time
    # price prints at or above entry + lock_arm_at_r × lock_r_unit. Unlike
    # trailing stops, the lock NEVER moves after arming — letting runners go
    # freely while protecting the locked-in minimum profit. Backtest: +34%
    # Calmar vs fixed targets on ORB (see study_orb_lock_variants.py).
    #
    # lock_r_unit defines what "1R" means for the lock. Defaults to
    # risk_per_share when 0.0. ORB passes range_size (range_high - range_low)
    # explicitly to match BT's R convention (BT: `range_size * LOCK_TRIGGER_R`).
    lock_arm_at_r: float = 0.0     # if > 0: trigger level (R-multiple above entry)
    lock_stop_r: float = 0.0       # stop-level after arming (R-multiple above entry)
    lock_armed: bool = False       # runtime state (internal; do not set at add_watch)
    lock_r_unit: float = 0.0       # explicit 1R for lock math; 0 = use risk_per_share
    # Plan-R variant (TTGT/IREZ 2026-05-08 fix). Decouples R-trail math from
    # entry slippage. When BOTH fields > 0, R-baseline and risk_unit for trail
    # math (activation, ratchet) use the SETUP values rather than the (possibly
    # slippage-inflated) fill. Hard stop and broker SL are unchanged. BT proves
    # +$62-72K HOLDOUT lift at LIVE-realistic slippage (1.5-2.0%). Without this,
    # fast breakouts whose buy-stop fills 1-2% above the planned breakout level
    # get an inflated R, pushing the activation gate further from current price
    # — many trades never reach +1.5R activation despite real profit.
    planned_entry_price: float = 0.0     # planned breakout level
    planned_risk_per_share: float = 0.0  # planned_entry - planned_stop
    # 2026-09-05 BF trail unification: which R the trail measures in —
    # 'plan' (default; planned fields above) or 'fill'. ONE config knob
    # (`trading.trailing_stop.r_basis`) feeds this AND the BT simulator via
    # trading/bf_trail.py, so both sides cannot drift again.
    r_basis: str = 'plan'
    # Entry-bar skip (ORB BT parity, 2026-04-19): in BT simulate_orb_trade,
    # `for row in sim_bars.iloc[1:]` skips the entry bar entirely for exit
    # checks. PROD matches by skipping all stop/lock checks for ticks before
    # this timestamp. Defaults to 0.0 (no skip) so bull flag / MACD wave are
    # unaffected. ORB sets to end-of-entry-bar (fill_time ceiled to next minute).
    skip_exits_until_ts: float = 0.0   # Unix timestamp; no checks before this
    # One-shot exit-price override (used by StopMonitor.force_exit). When set,
    # _execute_stop_exit uses this as the limit price instead of computing
    # from the latest quote. Consumed (set to None) at exit-submit time.
    # Used by ORB touchgo filter to exit at the helper-computed price.
    force_exit_limit_price: Optional[float] = None
    # ORB target-resting-limit (2026-09-29, docs/orb_target_limit_spec_20260929.md,
    # trading/orb_target_limit.py). False for every non-ORB watch and for ORB
    # with orb.yaml exit.target_resting_limit OFF — the cancel-before-stop
    # race check in _execute_stop_exit is unreachable then, which is what
    # makes the flag-OFF behaviour byte-identical. Set via mark_target_resting
    # (ORBEngine calls it right after a successful broker-side reprice).
    target_resting: bool = False
    target_price: float = 0.0
    target_rested_at: float = 0.0  # time.time() epoch
    # ORB winner-stack scale-out (2026-08-22, flag exit.scale_out — see
    # docs/orb_winner_stack_design_aug2026.md §2 + trading/orb_winner_stack).
    # Armed by the ENGINE (arm_scale_out) only after the touchgo bars 0/1
    # are resolved (review P1-1). Inert while scale_at_px <= 0 or
    # scale_qty < 1. Trigger: tick/poll price >= scale_at_px, evaluated
    # AFTER the stop checks (live is conservative vs BT's same-bar
    # scale-fills-first convention — P0-1 documented deviation). On
    # trigger: safety legs resized to runner qty, an independent LIMIT
    # sell for scale_qty rests at scale_at_px, fill polled ASYNC (the
    # _exit_in_progress latch is NOT held across the wait — P0-5.1).
    scale_at_px: float = 0.0       # entry + level_r × range_size
    scale_qty: int = 0             # floor(frac × shares) at arm time
    scale_done: bool = False       # latched once the scale leg is booked
    scale_fail_count: int = 0      # consecutive scale failures (resize OR submit); 3 => scale disarmed (2026-10-27, D1 2026-11-13)
    scale_last_attempt_ts: float = 0.0  # wall-clock of the last scale submission attempt (D1: >= 30 s apart)
    scale_order_id: str = ''       # resting limit-sell id while working
    scale_in_flight: bool = False  # submission critical-section (short)
    scale_last_poll_ts: float = 0.0  # poll-mode fill-check throttle
    # Exit-coverage invariant (2026-10-29): wall-clock creation time. The 60 s
    # coverage loop skips a watch younger than 20 s (leg placement in flight).
    added_at: float = field(default_factory=time_mod.time)


@dataclass
class StopExitEvent:
    """Event emitted when a stop exit is triggered and executed."""

    symbol: str
    stop_price: float
    exit_price: float
    shares: int
    order_id: str
    exit_reason: str  # 'stop_loss' or 'stop_loss_fallback'
    # D3 FIX 6 — the EXECUTION BRANCH, split out of exit_reason. One of
    # trading.exit_reasons.ExitBranch ('limit', 'market_fallback',
    # 'sl_leg', 'sl_leg_race', 'last_resort'); '' for non-StopMonitor
    # writers and for events built by legacy callers. `exit_reason` keeps
    # saying WHAT fired, so a trailing-stop exit on a winner is no longer
    # booked as 'stop_loss_market_fallback' (FJET 2026-06-12).
    exit_branch: str = ''
    trade_db_id: Optional[int] = None
    submitted_at: float = 0.0  # time.time() when exit order was submitted
    pricing_method: str = 'fixed_offset'  # quote_tight, quote_medium, quote_wide, fixed_offset
    filled_qty: int = 0  # actual shares filled (may differ from shares on partial fill)
    # Exit microstructure (for execution analysis)
    exit_trigger_price: float = 0.0  # trade price that breached stop
    exit_quote_bid: float = 0.0
    exit_quote_ask: float = 0.0
    exit_quote_bid_size: int = 0
    exit_quote_ask_size: int = 0
    exit_limit_price: float = 0.0  # limit price we submitted
    exit_ofi: float = 0.0  # OFI at exit time (negative = selling pressure)
    strategy: str = 'bull_flag'  # copied from the originating WatchEntry
    # Exit-confirmation flag (added 2026-06-05 after the SMU/QBTZ orphan
    # incident — 8-10 days of unmanaged broker exposure because the BRANCH_
    # LAST_RESORT path wrote a "confirmed" exit_price + pnl + exited_at into
    # the DB when the actual broker fill was never acknowledged).
    # True  → fill was confirmed (either by _poll_order_fill or by recovering
    #         from the SL leg). Consumer writes the full exit payload.
    # False → fill NOT confirmed (BRANCH_LAST_RESORT exhausted all retries).
    #         Consumer writes order_status='exit_pending_verification',
    #         leaves exit_price/exited_at/pnl NULL, sets exit_attempted_at.
    #         The orphan reconciler picks it up on the next sync cycle.
    confirmed: bool = True


@dataclass
class QuoteWatch:
    """Passive quote monitoring for pending buy-stop orders.

    Tracks NBBO + OFI from WebSocket while order is pending.
    Used for entry microstructure analysis — no trading actions taken.
    """

    symbol: str
    submitted_at: float = 0.0  # time.time() when order placed
    # Snapshot at submission (filled by caller from REST quote)
    submit_bid: float = 0.0
    submit_ask: float = 0.0
    submit_bid_size: int = 0
    submit_ask_size: int = 0
    # Live cache (updated by _on_quote callback)
    latest_bid: float = 0.0
    latest_ask: float = 0.0
    latest_bid_size: int = 0
    latest_ask_size: int = 0
    latest_quote_ts: float = 0.0
    ofi_cumulative: float = 0.0
    _prev_bid: float = 0.0
    _prev_ask: float = 0.0
    _prev_bid_size: int = 0
    _prev_ask_size: int = 0


def build_exit_update(event: 'StopExitEvent') -> Dict[str, Any]:
    """Build the DB update payload for a StopExitEvent.

    Centralizes the "confirmed vs unconfirmed" branching so every engine
    (bull_flag, macd_wave, orb) writes the SAME shape — preventing the
    divergence that produced the SMU/QBTZ orphans, where the unconfirmed
    path used to write a fake confirmed exit (exit_price + pnl + exited_at
    all populated despite the broker never acknowledging the fill).

    Confirmed path (the common case): full exit payload including
    exit_price, exited_at, pnl, pnl_pct, status='closed', and exit
    microstructure (bid/ask/limit/slippage).

    Unconfirmed path (`event.confirmed == False`): a SAFE-DEFAULT payload
    that leaves exit_price / exited_at / pnl NULL and sets order_status
    to 'exit_pending_verification' so the orphan reconciler picks it up
    on the next sync. exit_reason is still recorded ('stop_loss_unconfirmed')
    for forensics, along with the trigger price + quote context that the
    StopMonitor saw at the time.

    Pnl / pnl_pct are caller-provided because the engine knows
    pos.entry_price and pos.shares; in the unconfirmed branch the caller
    can pass any values — they will be discarded.
    """
    # Defensive coercion for test doubles + legacy callers:
    # - getattr fallbacks so callers without the new `confirmed` field
    #   still work (default = confirmed = True).
    # - _numf/_numi/_strs reject MagicMock + zero-ish values so loose
    #   mocks in test_orb_telemetry / test_orb_integration produce
    #   None instead of MagicMock leaking through to the DB write.
    def _numf(v):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        f = float(v)
        return f if f > 0 else None

    def _numi(v):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        i = int(v)
        return i if i > 0 else None

    def _strs(v):
        return v if isinstance(v, str) and v else None

    base: Dict[str, Any] = {
        'exit_reason': _strs(getattr(event, 'exit_reason', None)),
        # D3 FIX 6: the execution branch travels alongside the reason for
        # EVERY engine, because every engine drains through this one
        # helper. None (not '') when the writer didn't set one — a NULL
        # exit_branch means "pre-split row / non-StopMonitor writer",
        # which is a legitimate state, not drift.
        'exit_branch': _strs(getattr(event, 'exit_branch', None)),
        'exit_trigger_price': _numf(getattr(event, 'exit_trigger_price', None)),
        'exit_quote_bid': _numf(getattr(event, 'exit_quote_bid', None)),
        'exit_quote_ask': _numf(getattr(event, 'exit_quote_ask', None)),
        'exit_quote_bid_size': _numi(getattr(event, 'exit_quote_bid_size', None)),
        'exit_quote_ask_size': _numi(getattr(event, 'exit_quote_ask_size', None)),
        'exit_limit_price': _numf(getattr(event, 'exit_limit_price', None)),
        'exit_pricing_method': _strs(getattr(event, 'pricing_method', None)),
    }
    if not getattr(event, 'confirmed', True):
        # Pending verification — the orphan reconciler is the next layer.
        base['order_status'] = 'exit_pending_verification'
        return base
    base['exit_price'] = float(event.exit_price)
    base['exited_at'] = datetime.now(timezone.utc)
    base['order_status'] = 'closed'
    return base


class StopMonitor:
    """
    Monitors real-time trade prices via WebSocket and triggers marketable
    limit sell exits when price breaches stop levels.

    Thread-safe: add_watch/remove_watch/drain_exit_events are called from
    the main thread. WebSocket callbacks run in a daemon thread.
    """

    @staticmethod
    def _is_race_condition_error(e: Exception) -> bool:
        """Detect errors from bracket SL winning the race to exit.

        When the broker-side bracket SL fills first, our subsequent sell
        attempt lands on an already-flat position. Alpaca returns:
          - 42210000 / "cannot be sold short" — position already flat
          - 40410000 / "position not found" — close_position on empty
        These are expected noise after a successful bracket exit,
        NOT actionable failures — don't page on them.
        """
        msg = str(e).lower()
        return (
            '42210000' in msg or 'cannot be sold short' in msg or
            '40410000' in msg or 'position not found' in msg or
            'no position' in msg
        )

    @staticmethod
    def _is_held_qty_race(e: Exception) -> bool:
        """Detect transient "held_for_orders" race after a bracket cancel.

        CORD 5/8: after we cancel a bracket leg, Alpaca's release of
        `held_for_orders` is async. A new sell submitted within ~1-2s
        comes back with code 40310000 / "insufficient qty available".
        This is RETRYABLE (with backoff), unlike the "position flat"
        races above. Caller should sleep+retry rather than escalating.
        """
        msg = str(e).lower()
        return '40310000' in msg or 'insufficient qty available' in msg

    # CORD 5/8: backoff schedule for held_for_orders releases. 2026-10-23 (SNDQ 10/22): the old 2.2 s window
    # (0.2, 0.5, 1.5) was shorter than the paper OMS cancel propagation (5-7 s) -> ERROR + CRITICAL Telegram lines
    # for a race that cleared one second later. Cumulative 10.5 s now; a TRUE exhaustion still raises -> ERROR/CRITICAL.
    _HELD_QTY_RETRY_BACKOFFS_S = (0.5, 1.0, 2.0, 3.0, 4.0)

    # 2026-11-16 CLS: the bracket SL leg was EXECUTING at the paper OMS (slow fill) while we fought it with
    # cancel + close_position + a naked emergency stop. Budget to wait for such a leg's fill instead.
    _LEG_EXECUTING_POLL_S = 30
    _LEG_EXECUTING_POLL_INTERVAL_S = 1.0
    # Delay before re-checking that an emergency stop was not placed on a position that went flat meanwhile.
    _EMERGENCY_RECHECK_DELAY_S = 2.0

    # HOD-break tape-accurate resting entry (docs/hod_resting_entry_spec_20260925.md): cap on
    # concurrently print-watched symbols. ARMED HOD candidates are a small, fast-turnover pool
    # (unlike the whole-universe bar stream) — 200 is generous headroom over a busy day's count.
    MAX_PRINT_WATCH_SYMBOLS = 200

    async def _submit_with_held_qty_retry(self, loop, fn, label: str):
        """Run a sync Alpaca submit (in executor) with backoff retry on the
        40310000 / 'insufficient qty available' transient race.

        Re-raises any non-held-qty exception immediately so the caller's
        existing race-condition / bracket-SL recovery branches still trigger
        on the right errors. Logs each retry at WARNING.
        """
        last_err: Optional[Exception] = None
        attempts = 1 + len(self._HELD_QTY_RETRY_BACKOFFS_S)
        for attempt in range(attempts):
            if attempt > 0:
                delay = self._HELD_QTY_RETRY_BACKOFFS_S[attempt - 1]
                await asyncio.sleep(delay)
            try:
                return await loop.run_in_executor(None, fn)
            except Exception as e:
                last_err = e
                if not self._is_held_qty_race(e):
                    raise
                logger.warning(
                    f"StopMonitor: {label} held_for_orders race "
                    f"(attempt {attempt + 1}/{attempts}) — "
                    f"{'retrying' if attempt + 1 < attempts else 'giving up'}"
                )
        # Exhausted retries — re-raise so caller can place emergency SL
        assert last_err is not None
        raise last_err

    async def _broker_position_state(self, client, symbol: str) -> Optional[bool]:
        """True if the broker holds an open position in ``symbol``, False if flat,
        None if it cannot be determined (query error / unexpected shape; logged WARNING)."""
        loop = asyncio.get_event_loop()
        try:
            positions = await loop.run_in_executor(None, client.get_open_positions)
        except Exception as e:
            logger.warning(
                f"StopMonitor: {symbol} position query failed ({e}) — treating position state as unknown"
            )
            return None
        if not isinstance(positions, (list, tuple)):
            logger.warning(
                f"StopMonitor: {symbol} position query returned {type(positions).__name__}, not a list — "
                f"treating position state as unknown"
            )
            return None
        for pos in positions:
            if str((pos or {}).get('symbol', '')).upper() == symbol.upper():
                try:
                    return abs(float(pos.get('qty', 1) or 0)) > 0
                except (TypeError, ValueError):
                    return True
        return False

    async def _wait_for_leg_fill(
        self, client, symbol: str, leg_id: str, trigger_price: float,
    ) -> Optional[float]:
        """Poll ``leg_id`` once a second for up to ``_LEG_EXECUTING_POLL_S``; return its
        fill price, or None if it did not fill (or reached a terminal non-fill state)."""
        loop = asyncio.get_event_loop()
        attempts = max(1, int(self._LEG_EXECUTING_POLL_S / self._LEG_EXECUTING_POLL_INTERVAL_S))
        for i in range(attempts):
            try:
                info = await loop.run_in_executor(None, client.get_order, leg_id)
                status = str(info.get('status', '')).lower()
                if status == 'filled':
                    price = float(info.get('filled_avg_price') or trigger_price)
                    logger.info(
                        f"StopMonitor: {symbol} executing leg {leg_id[:8]} filled at ${price:.4f} "
                        f"(poll {i + 1}) — using as exit"
                    )
                    return price
                if status in ('canceled', 'cancelled', 'expired', 'rejected'):
                    return None
            except Exception as e:
                logger.warning(f"StopMonitor: {symbol} leg {leg_id[:8]} status poll failed: {e}")
            await asyncio.sleep(self._LEG_EXECUTING_POLL_INTERVAL_S)
        return None

    async def _place_emergency_stop_fallback(
        self,
        loop,
        client,
        symbol: str,
        trigger_price: float,
        watch: Optional['WatchEntry'] = None,
        reason: str = '',
    ) -> Optional[str]:
        """Last-resort broker-side safety net: place a stop-market sell at
        ``min(trigger_price, watch.stop_price) * 0.99`` so the broker has
        SOMETHING to fire on when our primary exit paths have failed.

        Returns the emergency order id on success, None on failure. Sends
        CRITICAL log + Telegram error in both cases. Idempotent under
        held_for_orders (uses _submit_with_held_qty_retry); gracefully
        handles "position already flat" (logger.info, no Telegram noise
        because the bracket-SL-won-race is expected after a successful
        bracket exit).

        FABC 2026-06-09 fix: previously inline in _execute_stop_exit's
        outer except branch only. The escalate path now also calls this
        helper, ensuring NO BRANCH_LAST_RESORT exits leave a naked
        position.
        """
        qty = int(getattr(watch, 'shares', 0) or 0) if watch else 0
        notifier = getattr(self, 'notifier', None)
        if qty <= 0:
            logger.error(
                f"StopMonitor: {symbol} cannot place emergency stop — "
                f"unknown qty (watch={watch}). reason={reason}"
            )
            if notifier:
                try:
                    notifier.notify_error(
                        f"{symbol} POSITION NAKED — emergency stop skipped "
                        f"(unknown qty). reason={reason}",
                        component="StopMonitor",
                    )
                except Exception:
                    pass
            return None

        watch_stop = float(getattr(watch, 'stop_price', trigger_price) or trigger_price)
        emergency_stop_price = round(min(trigger_price, watch_stop) * 0.99, 2)

        # 2026-11-16 CLS: never place a stop on a flat position (it would open a naked short on trigger).
        if await self._broker_position_state(client, symbol) is False:
            logger.info(
                f"StopMonitor: {symbol} position flat — no emergency stop needed. reason={reason}"
            )
            return None

        try:
            em_result = await self._submit_with_held_qty_retry(
                loop,
                lambda: client.submit_stop_sell_order(
                    symbol=symbol, qty=qty,
                    stop_price=emergency_stop_price,
                ),
                label=f"{symbol} emergency_stop",
            )
            em_id = (em_result or {}).get('id', '') if em_result else ''
            await asyncio.sleep(self._EMERGENCY_RECHECK_DELAY_S)
            if em_id and await self._broker_position_state(client, symbol) is False:
                try:
                    await loop.run_in_executor(None, client.cancel_order, em_id)
                    logger.warning(
                        f"StopMonitor: {symbol} cancelled dangling emergency stop {em_id} "
                        f"(position flat)"
                    )
                except Exception as cancel_err:
                    logger.error(
                        f"StopMonitor: {symbol} emergency stop {em_id} is DANGLING on a flat position and "
                        f"cancel failed: {cancel_err} — CANCEL MANUALLY"
                    )
                return None
            logger.critical(
                f"StopMonitor: {symbol} placed EMERGENCY stop-market @ "
                f"${emergency_stop_price:.2f} (order={em_id}). "
                f"reason={reason}. VERIFY POSITION."
            )
            if notifier:
                try:
                    notifier.notify_error(
                        f"🛡️ {symbol} EMERGENCY STOP placed @ "
                        f"${emergency_stop_price:.2f} after exit failure "
                        f"({reason}). Manual review recommended.",
                        component="StopMonitor",
                    )
                except Exception:
                    pass
            return em_id
        except Exception as em_err:
            # Distinguish "position already flat" (expected, no alert) from
            # everything else (true naked position, page operator).
            if self._is_race_condition_error(em_err):
                logger.info(
                    f"StopMonitor: {symbol} emergency stop unnecessary — "
                    f"position already flat (likely bracket SL won race)"
                )
                return None
            logger.critical(
                f"StopMonitor: {symbol} POSITION NAKED — emergency stop "
                f"ALSO failed. reason={reason}; emergency_err={em_err}. "
                f"USER ACTION REQUIRED."
            )
            if notifier:
                try:
                    notifier.notify_error(
                        f"🚨 {symbol} POSITION NAKED — all exit paths "
                        f"failed. URGENT manual close on Alpaca.",
                        component="StopMonitor",
                    )
                except Exception:
                    pass
            return None

    @staticmethod
    def _r_baseline_and_unit(watch: 'WatchEntry') -> 'tuple[float, float]':
        """Return (r_baseline, r_unit) for R-trail math.

        TTGT/IREZ 2026-05-08 fix: when planned values are set on the watch
        (via add_watch / upgrade_quote_to_stop_watch), use the SETUP's
        breakout level + planned risk for activation/ratchet math. This
        decouples the R-trail from entry slippage. Falls back to fill-based
        when planned fields are zero (legacy behavior).
        """
        # 2026-09-05: delegated to the SHARED helper (trading/bf_trail.py)
        # — the BT simulator calls the same function with the same knob.
        from trading.bf_trail import r_baseline_and_unit
        planned_stop = watch.planned_entry_price - watch.planned_risk_per_share
        return r_baseline_and_unit(
            planned_entry=watch.planned_entry_price,
            planned_stop=planned_stop,
            fill_price=watch.entry_price,
            fill_stop=watch.entry_price - watch.risk_per_share,
            r_basis=watch.r_basis,
        )

    @staticmethod
    def _maybe_arm_pct_trail(watch: 'WatchEntry', observed_high: float) -> bool:
        """Activate a pct trail when observed_high crosses the arm threshold.

        Only relevant when trail_pct > 0 AND trail_arm_pct > 0. Returns True
        iff trail JUST activated (caller should log). Legacy "arm immediately"
        is handled at add_watch time by initialising trailing_active=True.
        """
        if (
            watch.trail_pct <= 0 or
            watch.trailing_active or
            watch.trail_arm_pct <= 0 or
            watch.entry_price <= 0
        ):
            return False
        arm_level = watch.entry_price * (1 + watch.trail_arm_pct)
        if observed_high >= arm_level:
            watch.trailing_active = True
            return True
        return False

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        alpaca_client: AlpacaClient,
        marketable_limit_offset: float = 0.03,
        marketable_limit_offset_pct: float = 0.005,
        notifier=None,
        polling_mode: bool = False,
        polling_interval: float = 2.0,
        alpaca_clients_by_strategy: Optional[Dict[str, AlpacaClient]] = None,
        exit_min_offset: float = 0.01,
        exit_spread_offset_factor: float = 0.30,
        prefer_sl_leg_exit: bool = True,
        exit_ladder: Optional[Dict[str, Any]] = None,
        exit_coverage_enabled: bool = True,
    ):
        """
        Initialize StopMonitor.

        Args:
            api_key: Alpaca API key (for StockDataStream market-data feed)
            api_secret: Alpaca API secret
            alpaca_client: Default AlpacaClient for order submission (fallback
                when a watch's strategy has no entry in alpaca_clients_by_strategy).
            marketable_limit_offset: Minimum dollar offset below price for
                marketable limit sell (default $0.03)
            marketable_limit_offset_pct: Percentage offset below price
                (default 0.5%). Whichever is larger is used.
            notifier: Optional TelegramNotifier for alerts
            polling_mode: Use REST API polling instead of WebSocket.
                For paper nodes that share Alpaca account with live (1 WS slot).
            polling_interval: Seconds between REST polls (default 2.0)
            alpaca_clients_by_strategy: Optional dict of {strategy: AlpacaClient}.
                When set, exit orders for a watch with matching `strategy` tag
                are submitted via the mapped client. Strategies not in the dict
                fall through to `alpaca_client` (the default). This enables
                multi-account operation (e.g., ORB paper + bull flag live)
                without requiring a separate StopMonitor per account. The
                market-data WebSocket is account-agnostic so one feed is fine.
        """
        self._api_key = api_key
        self._api_secret = api_secret
        self._alpaca = alpaca_client
        # Exit-coverage invariant (config: stop_monitor.exit_coverage_enabled,
        # default True) — docs/exit_coverage_invariant_spec_20261029.md.
        self._exit_coverage_enabled = bool(exit_coverage_enabled)
        self._coverage_thread: Optional[threading.Thread] = None
        self._coverage_last_repair: Dict[str, float] = {}
        self._implausible_print_warned: Dict[str, float] = {}   # symbol -> last WARNING ts (60 s rate limit)
        self._coverage_warned: set = set()
        # 2026-11-11 AXSM: a force close in flight must not race the coverage repair.
        self._closing_marks: Dict[str, tuple] = {}          # symbol -> (strategy, marked_at epoch s)
        self._coverage_placed_ids: Dict[str, set] = {}      # symbol -> order ids exit-coverage placed
        self._extra_stop_ids: Dict[str, set] = {}           # symbol -> plain add stops the engine placed (not bracket legs)
        self._coverage_excess_warned: set = set()
        self._coverage_unledgered_warned: set = set()   # (symbol, day) ORB unledgered-fill ERRORs
        self._coverage_cycle_no = 0
        self._coverage_rotation_logged = False
        # Per-strategy order-execution routing. Empty dict = legacy single-client behavior.
        self._clients_by_strategy: Dict[str, AlpacaClient] = dict(alpaca_clients_by_strategy or {})
        self._marketable_limit_offset = marketable_limit_offset
        self._marketable_limit_offset_pct = marketable_limit_offset_pct
        # FABC 2026-06-09 fix: spread-aware exit pricing parameters. Used by
        # compute_limit_price when an `ask` argument is supplied. The legacy
        # max($fixed, %×price) formula stays the fallback when ask is None
        # (force-exit override path, REST-failure last-resort).
        self._exit_min_offset = float(exit_min_offset)
        self._exit_spread_offset_factor = float(exit_spread_offset_factor)
        # D3 FIX 1: when the watch has a LIVE bracket SL leg, REPLACE its stop
        # price down to the marketable level and let the broker leg be the
        # exit, rather than cancelling it to make room for our own limit.
        # config: trading.self_managed_stops.prefer_sl_leg_exit (default True).
        self._prefer_sl_leg_exit = bool(prefer_sl_leg_exit)
        # D3 FIX 2: the sliced, re-priced exit ladder. DEFAULT OFF —
        # `enabled: false` is the pre-2026-09-17 single-order path byte for
        # byte. config: trading.self_managed_stops.exit_ladder (see
        # Config.exit_ladder_cfg for the key semantics + the evidence).
        self._exit_ladder: Dict[str, Any] = dict(self._EXIT_LADDER_DEFAULTS)
        self._exit_ladder.update(exit_ladder or {})
        # Optional poll-budget overrides promoted out of the class constants
        # (REPORT §FIX 2). 0 / absent keeps the shipped 10 s / 60 s.
        if self._exit_ladder.get('fill_timeout_s', 0):
            self._STOP_EXIT_FILL_TIMEOUT_S = float(
                self._exit_ladder['fill_timeout_s'])
        if self._exit_ladder.get('market_close_timeout_s', 0):
            self._MARKET_CLOSE_FILL_TIMEOUT_S = float(
                self._exit_ladder['market_close_timeout_s'])
        self._notifier = notifier

        self._watches: Dict[str, WatchEntry] = {}
        self._quote_watches: Dict[str, QuoteWatch] = {}  # passive entry monitoring
        self._watch_lock = threading.Lock()  # protects both _watches and _quote_watches

        self._exit_events: queue.Queue = queue.Queue()
        # symbol -> (exit_reason, qty, fill_price, booked_at); guarded by _watch_lock (2026-11-20)
        self._booked_exits: Dict[str, tuple] = {}
        self._exit_in_progress: Dict[str, bool] = {}
        # GLXG 2026-06-11 fix: race guard between sync_closed_positions and
        # _execute_stop_exit. trading_engine._sync_closed_positions polls open
        # positions; if it sees a position has gone flat while StopMonitor's
        # exit flow is still pending its fill confirmation, it would write the
        # UNKNOWN_EXIT fallback (exit_price = fill_price, pnl = 0) before
        # StopMonitor's real exit event lands. We stamp the start time of every
        # in-progress exit and expose `is_exit_in_progress()` so sync can defer.
        # Staleness cutoff (60s) lets sync take over if StopMonitor really got
        # stuck — preserves the unknown_exit safety net for true leaks.
        self._exit_started_at: Dict[str, float] = {}
        self._exit_lock = threading.Lock()

        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stream = None
        self._running = False
        self._stop_event = threading.Event()
        self._last_data_ts: float = 0.0  # time.time() of last data received
        self._ws_connected: bool = False  # True only when WebSocket is actively connected
        self.last_error: Optional[str] = None  # last websocket error / disconnect reason (2026-10-17: the scanner's circuit breaker logs it)
        self.last_error_ts: float = 0.0
        self._polling_mode = polling_mode
        self._polling_interval = polling_interval

        # Bar streaming for pattern detection: handlers fire on each 1-min bar close.
        # Multi-consumer: multiple strategies may register; each gets (symbol, bars_df).
        # Keyed by handler_id so consumers can update/unregister cleanly.
        self._bar_handlers: Dict[str, Callable] = {}
        self._bar_handler_window: Dict[str, bool] = {}  # handler_id -> wants the rolling-window DataFrame (True) or one bar dict (False)
        self._bar_handler_lock = threading.Lock()
        self._bar_symbols: set = set()  # symbols subscribed to bar stream
        self._ws_generation = 0  # +1 per successful WebSocket connect — consumers re-backfill bars missed across an outage
        self._bar_windows: Dict[str, list] = {}  # rolling bar window per symbol
        self._bulk_bar_symbols: set = set()  # subscribed via subscribe_bars_many: NO rolling window, light handlers only
        # Session-open bars for EVERY streamed symbol (bulk or windowed), bounded: the first OPEN_BARS_KEEP bars at/after
        # 09:30 ET of the current session date. subscribe_bars() seeds a new window from these, so an ORB candidate admitted
        # after the open bar still gets a window that starts at 09:30 (docs/orb_ws_range_path_fix_spec_20261110.md).
        self._open_bars: Dict[str, List[dict]] = {}
        self._open_bars_date: Optional[str] = None       # ET session date the dict above belongs to (daily reset key)
        self._open_bars_lock = threading.Lock()          # window append (loop thread) vs window seeding (caller thread)

        # Trade-print + quote streaming for tape-accurate resting-order fills (HOD-break
        # entry_mode='resting_stop_limit', docs/hod_resting_entry_spec_20260925.md). A separate
        # pool from _watches/_quote_watches: ARMED candidates, torn down per-fill/per-disarm, capped
        # at MAX_PRINT_WATCH_SYMBOLS (a WARNING fires and the excess symbol is skipped, not queued).
        self._print_watch_symbols: set = set()           # symbols subscribed via subscribe_trades_quotes()
        self._print_quotes: Dict[str, tuple] = {}         # symbol -> (bid, ask, ts) latest quote
        self._print_quote_sizes: Dict[str, tuple] = {}    # symbol -> (bid_size, ask_size) of that same quote (2026-11-13: the HOD
                                                          # cross snapshot read sizes from a QuoteWatch that print-watched symbols never
                                                          # have -> entry_quote_bid_size/ask_size NULL on every HOD row since 9/25)
        self._print_handlers: Dict[str, Callable] = {}    # handler_id -> callback(symbol, price, size, ts)
        self._print_watch_lock = threading.Lock()

    @property
    def polling_mode(self) -> bool:
        """True if this monitor is in REST polling mode (no data WebSocket)."""
        return self._polling_mode

    def _client_for(self, strategy: str) -> AlpacaClient:
        """Return the AlpacaClient that should execute orders for this strategy.

        If `alpaca_clients_by_strategy` was provided at init AND contains an
        entry for the given strategy, that client is returned. Otherwise the
        default (self._alpaca) is used — preserves legacy single-client
        behavior for strategies not in the routing dict.
        """
        return self._clients_by_strategy.get(strategy, self._alpaca)

    def start(self) -> None:
        """Launch the stop monitoring daemon thread (WebSocket or REST polling)."""
        if self._thread is not None and self._thread.is_alive():
            logger.warning("StopMonitor already running")
            return

        self._stop_event.clear()
        self._running = True

        if self._polling_mode:
            self._thread = threading.Thread(
                target=self._run_polling_loop,
                name="StopMonitor-REST",
                daemon=True,
            )
        else:
            self._thread = threading.Thread(
                target=self._run_stream_loop,
                name="StopMonitor-WS",
                daemon=True,
            )
        self._thread.start()
        mode = "REST polling" if self._polling_mode else "WebSocket"
        logger.info(f"StopMonitor started ({mode}, daemon thread)")
        self._start_exit_coverage_thread()

    # =========================================================================
    # Exit-coverage invariant (docs/exit_coverage_invariant_spec_20261029.md)
    # =========================================================================

    _EXIT_COVERAGE_PERIOD_S = 60.0
    _EXIT_COVERAGE_FIRST_RUN_DELAY_S = 90.0
    _EXIT_COVERAGE_MIN_WATCH_AGE_S = 20.0
    _EXIT_COVERAGE_REPAIR_COOLDOWN_S = 120.0
    _EXIT_COVERAGE_MAX_WATCHES = 60
    _EXIT_COVERAGE_STUCK_EXIT_S = 300.0

    def _start_exit_coverage_thread(self) -> None:
        """Run `_exit_coverage_loop` on its own daemon thread (both WS and
        REST-polling modes; independent of stream reconnects)."""
        if not self._exit_coverage_enabled:
            logger.info("StopMonitor: exit-coverage loop disabled "
                        "(stop_monitor.exit_coverage_enabled=false)")
            return
        if self._coverage_thread is not None and self._coverage_thread.is_alive():
            return
        self._coverage_thread = threading.Thread(
            target=lambda: asyncio.run(self._exit_coverage_loop()),
            name="StopMonitor-ExitCoverage",
            daemon=True,
        )
        self._coverage_thread.start()

    async def _exit_coverage_loop(self) -> None:
        """Every 60 s verify each watch has broker shares AND resting sells.

        First run after `_EXIT_COVERAGE_FIRST_RUN_DELAY_S` (boot adoption).
        Exits at once when disabled. Never dies: a failing cycle is logged.
        """
        if not self._exit_coverage_enabled:
            return
        loop = asyncio.get_running_loop()
        delay = self._EXIT_COVERAGE_FIRST_RUN_DELAY_S
        while self._running:
            waited = 0.0
            while self._running and waited < delay:
                step = min(1.0, delay - waited)
                await asyncio.sleep(step)
                waited += step
            if not self._running:
                return
            try:
                await loop.run_in_executor(None, self._exit_coverage_cycle)
            except Exception as e:
                logger.warning(f"StopMonitor: exit-coverage cycle failed: {e}")
            delay = self._EXIT_COVERAGE_PERIOD_S

    _CLOSING_MARK_TTL_S = 900.0   # a close mark expires on its own after 15 min

    def mark_closing(self, strategy: str, symbol: str) -> None:
        """The engine is force-closing `symbol`: exit coverage must not place a stop-sell
        that would hold the shares the close order needs (2026-11-11 AXSM). Call BEFORE
        cancelling any leg. Cleared by `clear_closing` / `remove_watch`, or expires after
        `_CLOSING_MARK_TTL_S` (WARNING when it expires with the watch still open)."""
        with self._exit_lock:
            self._closing_marks[symbol] = (str(strategy or "").lower(), time_mod.time())

    def clear_closing(self, symbol: str) -> None:
        """Drop the close-in-flight mark for `symbol` (idempotent)."""
        with self._exit_lock:
            self._closing_marks.pop(symbol, None)

    def register_extra_stop(self, symbol: str, order_id: str) -> None:
        """Register a plain stop-sell order (an ORB add stop) that is ours but not a bracket leg, so a
        scale-out can shrink it to free shares (2026-12-04 CBRZ)."""
        if order_id:
            self._extra_reg().setdefault(symbol, set()).add(order_id)

    def unregister_extra_stop(self, symbol: str, order_id: str) -> None:
        """Forget a registered extra stop (cancelled / replaced away); unknown ids are ignored."""
        reg = self._extra_reg()
        ids = reg.get(symbol)
        if ids is not None:
            ids.discard(order_id)
            if not ids:
                reg.pop(symbol, None)

    def extra_sell_order_ids(self, symbol: str) -> set:
        """Coverage-placed stop ids UNION registered extra stop ids of a symbol (a copy)."""
        return self.coverage_order_ids(symbol) | set(self._extra_reg().get(symbol, ()))

    def _extra_reg(self) -> Dict[str, set]:
        """The symbol -> extra-stop-id registry; created on first use so a partially constructed monitor
        (rehydrate / test doubles built without __init__) never raises AttributeError."""
        reg = getattr(self, '_extra_stop_ids', None)
        if reg is None:
            reg = {}
            self._extra_stop_ids = reg
        return reg

    def coverage_order_ids(self, symbol: str) -> set:
        """Order ids exit coverage placed for `symbol` (a force-close retry cancels them)."""
        return set(self._coverage_placed_ids.get(symbol, ()))

    def _closing_in_flight(self, symbol: str, watch: "WatchEntry", now: float) -> bool:
        """True while a live close mark covers this watch; an expired mark is dropped with a WARNING."""
        with self._exit_lock:
            mark = self._closing_marks.get(symbol)
            if mark is None or mark[0] != str(getattr(watch, "strategy", "") or "").lower():
                return False
            if now - mark[1] < self._CLOSING_MARK_TTL_S:
                logger.debug(f"EXIT COVERAGE: {symbol} close in flight — skipped")
                return True
            self._closing_marks.pop(symbol, None)
        logger.warning(f"EXIT COVERAGE: {symbol} close mark expired after {self._CLOSING_MARK_TTL_S:.0f}s "
                       f"with the position still open — coverage acts again")
        return False

    def _coverage_skip(self, symbol: str, watch: "WatchEntry", now: float) -> bool:
        """True when this watch must not be checked now (too young, or an
        exit / scale-out / force-close sequence is in flight)."""
        if self._closing_in_flight(symbol, watch, now):
            return True
        if now - float(getattr(watch, "added_at", 0.0) or 0.0) < self._EXIT_COVERAGE_MIN_WATCH_AGE_S:
            return True
        with self._exit_lock:
            in_flight = self._exit_in_progress.get(symbol, False)
            started = self._exit_started_at.get(symbol)
        if in_flight and (started is None
                          or now - started < self._EXIT_COVERAGE_STUCK_EXIT_S):
            return True
        return bool(getattr(watch, "exit_in_progress", False)) or bool(
            getattr(watch, "scale_in_flight", False))

    def _book_external_flat(self, client, symbol: str, watch: "WatchEntry") -> bool:
        """D5: the broker is FLAT on a watched symbol (owner / manual / external close).

        Re-reads the position fresh, finds the last filled SELL at the broker and emits a normal
        exit event (reason `external`) so the owning engine books the row; the watch is retired by
        the emit. Returns True when booked; False (ERROR, watch kept) when the broker still shows
        shares or no fill can be found -- never books a guessed price."""
        fresh = _exit_coverage.check(client, symbol, watch.shares)
        if fresh.position_qty > 0:
            return False
        fill = client.get_last_filled_sell(symbol)
        px = float((fill or {}).get("price") or 0.0)
        if px <= 0:
            logger.error(f"EXIT COVERAGE: {symbol} broker is flat but no filled sell was found "
                         f"— row NOT booked, watch kept; book it by hand")
            return False
        # Review 2026-11-14: the broker's LAST filled sell must belong to THIS position — a sell filled
        # before the watch was armed (yesterday's exit of a re-entered name, a flat reached by other means)
        # must never be booked as today's exit price.
        filled_at = (fill or {}).get("filled_at")
        fill_ts = getattr(filled_at, "timestamp", lambda: None)()
        if fill_ts is None or fill_ts < float(getattr(watch, "added_at", 0.0) or 0.0) - 60.0:
            logger.error(f"EXIT COVERAGE: {symbol} broker is flat but the last filled sell "
                         f"({filled_at}) predates this watch — row NOT booked, watch kept; book it by hand")
            return False
        tp_id = str(getattr(watch, "tp_leg_id", "") or "")
        if getattr(watch, "target_resting", False) and tp_id and str(fill.get("id") or "") == tp_id:
            logger.info(f"[ORB TP] {symbol} target FILLED (exit coverage) — {watch.shares}sh "
                        f"@ ${px:.4f} (limit ${float(watch.target_price or 0.0):.2f}, order {tp_id[:8]})")
            return self._queue_target_rested_event(
                symbol, watch, watch.shares, px, float(watch.target_price or 0.0), tp_id)
        logger.info(f"EXIT COVERAGE: {symbol} closed externally — booking {watch.shares} sh "
                    f"@ {px:.4f} (order {str(fill.get('id', ''))[:8]}), watch removed")
        self._emit_stop_exit_event(
            symbol, watch, px, qty=watch.shares, order_id=str(fill.get("id", "")),
            exit_reason=ExitReason.EXTERNAL.value, exit_branch="", trigger_price=0.0,
            pricing_method="external", limit_price=0.0, bid=0.0, ask=0.0,
            bid_size=0, ask_size=0)
        return True

    def _exit_coverage_cycle(self) -> Dict[str, int]:
        """One pass of the invariant over all watches.

        Reads each account once (positions + open orders), re-reads fresh
        for a symbol that looks naked before acting, repairs with ONE plain
        stop-sell per symbol (120 s cooldown). Per-watch exceptions are
        WARNING and the cycle continues.

        Returns: counts {'checked', 'naked', 'repaired'} (for tests / logs).
        """
        now = time_mod.time()
        with self._watch_lock:
            watches = sorted(self._watches.items(),
                             key=lambda kv: getattr(kv[1], "added_at", 0.0))
        cap = self._EXIT_COVERAGE_MAX_WATCHES
        if len(watches) > cap:
            if not self._coverage_rotation_logged:
                logger.warning(
                    f"EXIT COVERAGE: {len(watches)} watches > {cap}; checking "
                    f"{cap} per cycle, rotating")
                self._coverage_rotation_logged = True
            start = (self._coverage_cycle_no * cap) % len(watches)
            watches = (watches + watches)[start:start + cap]
        self._coverage_cycle_no += 1

        snaps: Dict[int, Any] = {}
        checked = naked_n = repaired = 0
        for symbol, watch in watches:
            try:
                if self._coverage_skip(symbol, watch, now):
                    continue
                client = self._client_for(watch.strategy)
                snap = snaps.get(id(client))
                if snap is None:
                    snap = snaps[id(client)] = _exit_coverage.snapshot(client)
                res = _exit_coverage.check(client, symbol, watch.shares, snap)
                checked += 1
                if res.broker_short_of_watch:
                    if res.position_qty <= 0 and self._book_external_flat(client, symbol, watch):
                        continue
                    if symbol not in self._coverage_warned:
                        self._coverage_warned.add(symbol)
                        logger.warning(
                            f"EXIT COVERAGE: {symbol} broker qty "
                            f"{res.position_qty:g} < watch qty {watch.shares}")
                    continue
                if _exit_coverage.report_unledgered_excess(
                        symbol, res, watch.strategy, self._coverage_unledgered_warned,
                        datetime.now().date().isoformat()):
                    pass  # ERROR logged: ORB-traded symbol, shares above the ledger
                elif res.excess_qty > 0 and symbol not in self._coverage_excess_warned:
                    self._coverage_excess_warned.add(symbol)
                    logger.warning(
                        f"EXIT COVERAGE: {symbol} broker holds "
                        f"{res.position_qty:g} sh, watch claims {watch.shares} "
                        f"— excess {res.excess_qty:g} sh not ours, not touched")
                if res.naked_qty <= 0:
                    continue
                # Confirm on a fresh read before acting (stale-snapshot guard).
                res = _exit_coverage.check(client, symbol, watch.shares)
                if res.naked_qty <= 0:
                    continue
                naked_n += 1
                last = self._coverage_last_repair.get(symbol, 0.0)
                if now - last < self._EXIT_COVERAGE_REPAIR_COOLDOWN_S:
                    logger.debug(f"EXIT COVERAGE: {symbol} still naked "
                                 f"{res.naked_qty:g} sh inside repair cooldown")
                    continue
                self._coverage_last_repair[symbol] = now
                order_id = _exit_coverage.repair(
                    client, watch, res,
                    lambda sym, qty, px, _c=client: _c.submit_stop_sell_order(
                        symbol=sym, qty=qty, stop_price=px))
                if order_id:
                    repaired += 1
                    self._coverage_placed_ids.setdefault(symbol, set()).add(order_id)
            except Exception as e:
                logger.warning(f"EXIT COVERAGE: {symbol} check failed: {e}")
        counts = {"checked": checked, "naked": naked_n, "repaired": repaired}
        if naked_n:
            logger.info(f"EXIT COVERAGE: {checked} watches checked, "
                        f"{naked_n} naked, {repaired} repaired")
        else:
            logger.debug(f"EXIT COVERAGE: {checked} watches checked, 0 naked")
        return counts

    def stop(self) -> None:
        """Gracefully shut down the WebSocket thread."""
        self._running = False
        self._ws_connected = False
        self._stop_event.set()

        # Close WebSocket and WAIT for completion — prevents zombie connections
        if self._loop and self._stream:
            try:
                future = asyncio.run_coroutine_threadsafe(
                    self._close_stream(), self._loop
                )
                future.result(timeout=5)  # block until close completes or 5s timeout
                logger.info("StopMonitor: WebSocket stream closed")
            except Exception as e:
                logger.warning(f"StopMonitor: error during stream close: {e}")
                # Force-close the underlying websocket if graceful close failed
                try:
                    if self._stream and hasattr(self._stream, '_ws') and self._stream._ws:
                        asyncio.run_coroutine_threadsafe(
                            self._stream._ws.close(), self._loop
                        ).result(timeout=3)
                except Exception:
                    pass

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=10)

        self._stream = None
        logger.info("StopMonitor stopped")

    def register_bar_handler(self, handler_id: str, callback: Callable, window: bool = True) -> None:
        """
        Register a bar-close handler: callback(symbol, bars_df) when `window=True` (the rolling window of bars
        since subscription as a DataFrame — bull flag / ORB / MACD), or callback(symbol, bar_dict) when
        `window=False` (ONE closed bar, no DataFrame — the HOD-break engine, which keeps its own bar store for
        thousands of bulk-subscribed symbols; building a DataFrame per bar for those would burn the WS thread).

        Multiple strategies may register under different handler_id keys.
        Registering with an existing id OVERWRITES the previous handler for that id
        (supports clean re-registration after config reloads).

        Args:
            handler_id: stable identifier, e.g. 'bull_flag', 'macd_wave'
            callback: invoked for every bar event on every subscribed symbol (window handlers: windowed symbols only)
            window: True = DataFrame window, False = single bar dict
        """
        if self._polling_mode:
            # Handler is still stored so that a mode-switch later would wire it
            # up — but in polling mode the WS isn't active, no bar events fire.
            # Surface this loudly so misconfigured deployments get noticed.
            logger.warning(
                f"StopMonitor: register_bar_handler('{handler_id}') called but "
                f"monitor is in REST polling mode — bar events will NOT be delivered."
            )
        with self._bar_handler_lock:
            existed = handler_id in self._bar_handlers
            self._bar_handlers[handler_id] = callback
            self._bar_handler_window[handler_id] = bool(window)
        logger.info(
            f"StopMonitor: bar handler {'updated' if existed else 'registered'} "
            f"(id={handler_id}, total={len(self._bar_handlers)})"
        )

    def unregister_bar_handler(self, handler_id: str) -> None:
        """Remove a bar-close handler by id. No-op if not registered."""
        with self._bar_handler_lock:
            existed = self._bar_handlers.pop(handler_id, None) is not None
            self._bar_handler_window.pop(handler_id, None)
        if existed:
            logger.info(f"StopMonitor: bar handler unregistered (id={handler_id})")

    def set_bar_callback(self, callback: Callable) -> None:
        """
        Deprecated — use register_bar_handler(id, callback) instead.

        Kept as a back-compat shim that registers under id='default'. Schedule
        for removal once all call sites have been migrated (see project audit
        notes). Any future caller hitting this path will see a DeprecationWarning
        via the stdlib warnings module and a logged warning, making the
        remaining uses visible in production logs.
        """
        import warnings
        warnings.warn(
            "StopMonitor.set_bar_callback is deprecated; "
            "use register_bar_handler(handler_id, callback) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        logger.warning(
            "StopMonitor.set_bar_callback is deprecated — "
            "registering under handler_id='default'. "
            "Migrate callers to register_bar_handler(id, cb)."
        )
        self.register_bar_handler('default', callback)

    @property
    def ws_generation(self) -> int:
        """Number of successful WebSocket connects so far; a change means bars may have been missed."""
        return self._ws_generation

    def subscribe_bars(self, symbol: str) -> None:
        """Subscribe to 1-min bar stream for a symbol (for pattern detection).

        Thread-safe: can be called from main thread.
        """
        if symbol in self._bar_symbols:
            with self._open_bars_lock:
                self._bulk_bar_symbols.discard(symbol)      # a bulk-streamed symbol now also gets a window (no re-subscribe needed)
                self._seed_window_locked(symbol)
            return
        self._bar_symbols.add(symbol)
        with self._open_bars_lock:
            self._seed_window_locked(symbol)

        if self._loop and self._stream and self._ws_connected:
            asyncio.run_coroutine_threadsafe(
                self._subscribe_bars_async(symbol), self._loop
            )

    OPEN_BARS_KEEP = 8   # session-open bars kept per symbol (09:30..09:37 ET): covers the 5-bar ORB range with margin

    @classmethod
    def _bar_et(cls, ts):
        """A bar timestamp (aware/naive-UTC datetime or ISO string) as an ET datetime; None when unparseable
        (`_bar_start_epoch` already logged the WARNING)."""
        from zoneinfo import ZoneInfo
        epoch = cls._bar_start_epoch(ts)
        if epoch <= 0.0:
            return None
        return datetime.fromtimestamp(epoch, ZoneInfo('America/New_York'))

    def _record_open_bar_locked(self, symbol: str, bar_dict: dict) -> None:
        """Keep the first OPEN_BARS_KEEP bars at/after 09:30 ET of today's session for `symbol`.

        Caller holds `_open_bars_lock`. The first bar of a NEW ET session date clears the previous day's bars
        (the only daily reset of this state; one INFO per day). Pre-market bars and bars of an older date are ignored.
        """
        et = self._bar_et(bar_dict['timestamp'])
        if et is None:
            return
        day = et.date().isoformat()
        if day != self._open_bars_date:
            if self._open_bars_date is not None and day < self._open_bars_date:
                return                                          # stale backfill of an older session
            if self._open_bars_date is not None:
                logger.info(f"StopMonitor: new session {day} - cleared session-open bars of "
                            f"{self._open_bars_date} ({len(self._open_bars)} symbols)")
            self._open_bars = {}
            self._open_bars_date = day
        if (et.hour, et.minute) < (9, 30):
            return                                              # pre-market: not part of the opening range
        kept = self._open_bars.setdefault(symbol, [])
        if len(kept) < self.OPEN_BARS_KEEP and not any(b['timestamp'] == bar_dict['timestamp'] for b in kept):
            kept.append(bar_dict)

    def _seed_window_locked(self, symbol: str) -> None:
        """Create/extend `symbol`'s rolling window with its session-open bars (chronological, de-duplicated by timestamp).

        Caller holds `_open_bars_lock`. Window bars already present win over the stored copy of the same timestamp.
        """
        window = self._bar_windows.setdefault(symbol, [])
        have = {b['timestamp'] for b in window}
        missing = [b for b in self._open_bars.get(symbol, []) if b['timestamp'] not in have]
        if missing:
            window.extend(missing)
            window.sort(key=lambda b: self._bar_start_epoch(b['timestamp']))
            logger.debug(f"StopMonitor: {symbol} seeded {len(missing)} session-open bars")

    def subscribe_bars_many(self, symbols) -> int:
        """Subscribe MANY symbols to the 1-min bar stream with ONE subscribe message (HOD-break streams
        the whole tradable universe from the open — per-symbol subscribe would resend the full list each
        time). Thread-safe. Returns the number of new symbols."""
        new = [s for s in symbols if s not in self._bar_symbols]
        for s in new:
            self._bar_symbols.add(s); self._bulk_bar_symbols.add(s)   # NO rolling window: bulk symbols feed light handlers only (memory)
        if new and self._loop and self._stream:
            asyncio.run_coroutine_threadsafe(self._subscribe_bars_many_async(new), self._loop)   # the coroutine guards on _ws; a connect that comes later sends everything
        return len(new)

    async def _subscribe_bars_many_async(self, symbols) -> None:
        if self._stream:
            try:
                for s in symbols:
                    self._stream._handlers["bars"][s] = self._on_bar
                    self._stream._handlers.setdefault("updatedBars", {})[s] = self._on_updated_bar   # late prints: the cache's FINAL bar
                if self._stream._ws:
                    await self._stream._send_subscribe_msg()
                    logger.info(f"StopMonitor: subscribed to {len(symbols)} symbols' bars in one message")
            except Exception as e:
                logger.error(f"StopMonitor: bulk bar subscribe failed for {len(symbols)} symbols: {e}")

    async def _subscribe_bars_async(self, symbol: str) -> None:
        """Subscribe to bar stream on the WebSocket (async, runs in WS thread)."""
        if self._stream:
            try:
                self._stream._handlers["bars"][symbol] = self._on_bar
                if self._stream._ws:
                    await self._stream._send_subscribe_msg()
                    logger.info(f"StopMonitor: subscribed to {symbol} bars")
            except Exception as e:
                logger.error(f"StopMonitor: failed to subscribe {symbol} bars: {e}")

    # ------------------------------------------------------------------
    # Trade-print + quote streaming (HOD-break tape-accurate resting entry)
    # ------------------------------------------------------------------

    def register_trade_print_handler(self, handler_id: str, callback: Callable) -> None:
        """Register callback(symbol, price, size, ts) fired on every trade print for a symbol
        currently in the print-watch pool (subscribe_trades_quotes). Mirrors register_bar_handler."""
        with self._print_watch_lock:
            existed = handler_id in self._print_handlers
            self._print_handlers[handler_id] = callback
        logger.info(f"StopMonitor: {'re-' if existed else ''}registered trade-print handler '{handler_id}'")

    def unregister_trade_print_handler(self, handler_id: str) -> None:
        with self._print_watch_lock:
            self._print_handlers.pop(handler_id, None)

    def subscribe_trades_quotes(self, symbols) -> int:
        """Subscribe symbols to trade prints + quotes for tape-accurate resting-order fills. Thread-safe.
        Caps concurrently print-watched symbols at MAX_PRINT_WATCH_SYMBOLS: symbols beyond the cap are
        WARNING-logged and skipped (never silently queued — the caller must retry after a fill/disarm frees
        room). Returns the number newly subscribed."""
        new = []
        with self._print_watch_lock:
            for s in symbols:
                if s in self._print_watch_symbols:
                    continue
                if len(self._print_watch_symbols) + len(new) >= self.MAX_PRINT_WATCH_SYMBOLS:
                    logger.warning(f"StopMonitor: print-watch cap ({self.MAX_PRINT_WATCH_SYMBOLS}) hit — "
                                    f"NOT subscribing {s} (tape-accurate fills unavailable for it this arm)")
                    continue
                new.append(s)
            self._print_watch_symbols.update(new)
        if new and self._loop and self._stream and self._running:
            for s in new:
                with self._watch_lock:
                    already_streamed = s in self._watches or s in self._quote_watches
                if not already_streamed:
                    asyncio.run_coroutine_threadsafe(self._subscribe_symbol(s), self._loop)
            logger.info(f"StopMonitor: print-watch subscribed {len(new)} symbols ({len(self._print_watch_symbols)} total)")
        return len(new)

    def unsubscribe(self, symbols) -> None:
        """Remove symbols from the print-watch pool. Only tears down the WebSocket subscription when no
        other watch (_watches/_quote_watches) still needs the symbol streamed."""
        dropped = []
        with self._print_watch_lock:
            for s in symbols:
                if s in self._print_watch_symbols:
                    self._print_watch_symbols.discard(s)
                    self._print_quotes.pop(s, None)
                    self._print_quote_sizes.pop(s, None)
                    dropped.append(s)
        if dropped and self._loop and self._stream and self._running:
            for s in dropped:
                with self._watch_lock:
                    still_needed = s in self._watches or s in self._quote_watches
                if not still_needed:
                    asyncio.run_coroutine_threadsafe(self._unsubscribe_symbol(s), self._loop)
            logger.debug(f"StopMonitor: print-watch unsubscribed {len(dropped)} symbols")

    def get_print_quote(self, symbol: str) -> Optional[tuple]:
        """Latest (bid, ask, ts) cached for a print-watched symbol, or None if none has arrived yet."""
        with self._print_watch_lock:
            return self._print_quotes.get(symbol)

    def get_print_quote_sizes(self, symbol: str) -> Optional[tuple]:
        """(bid_size, ask_size) of the quote `get_print_quote` returns for a print-watched symbol, or None if none has
        arrived yet. Kept beside the (bid, ask, ts) tuple so its existing readers keep their 3-tuple shape."""
        with self._print_watch_lock:
            return self._print_quote_sizes.get(symbol)

    async def _on_updated_bar(self, bar) -> None:
        """An UPDATED minute bar (Alpaca re-emits a bar when late-reported prints change it — the historical/cached bar is
        the updated one). Delivered to LIGHT handlers only (they merge by minute); rolling windows never see it (a duplicate
        minute would corrupt the pattern engines' DataFrames)."""
        try:
            symbol = bar.symbol
            if symbol not in self._bar_symbols:
                return
            bar_dict = {'timestamp': bar.timestamp, 'open': float(bar.open), 'high': float(bar.high), 'low': float(bar.low), 'close': float(bar.close), 'volume': int(bar.volume), 'updated': True}
            with self._bar_handler_lock:
                handlers = [(hid, cb) for hid, cb in self._bar_handlers.items() if not self._bar_handler_window.get(hid, True)]
            for handler_id, cb in handlers:
                try: cb(symbol, dict(bar_dict))
                except Exception as e: logger.error(f"StopMonitor: updated-bar handler '{handler_id}' raised for {symbol}: {e}")
        except Exception as e:
            logger.error(f"StopMonitor: _on_updated_bar error: {e}")

    async def _on_bar(self, bar) -> None:
        """Handle 1-min bar close from WebSocket. Fans out to all registered handlers."""
        try:
            symbol = bar.symbol
            if symbol not in self._bar_symbols:
                return

            # Append to rolling window
            bar_dict = {
                'timestamp': bar.timestamp,
                'open': float(bar.open),
                'high': float(bar.high),
                'low': float(bar.low),
                'close': float(bar.close),
                'volume': int(bar.volume),
            }
            windowed = symbol not in self._bulk_bar_symbols   # individually subscribed (pattern engines) vs bulk-streamed (HOD-break)
            with self._open_bars_lock:
                self._record_open_bar_locked(symbol, bar_dict)
                if windowed:
                    self._bar_windows.setdefault(symbol, []).append(bar_dict)
            self._last_data_ts = time_mod.time()

            # Experiment D: stash last-closed-bar volume on the active watch so
            # the tick-path vol-confirmed trail check can read it. Poll path
            # uses the bar dict directly; this covers the tick-path.
            #
            # OPTX-class fix (2026-05-01): also drive `highest_since_entry`
            # off bar.high. Tick-path alone is fragile — Alpaca SIP delivery
            # has sub-second gaps on micro-caps during fast moves, off-NBBO
            # prints don't make it to the trade stream, and async back-pressure
            # can serialize ticks. Result: OPTX 4/13 BT trail_stop +$3,302
            # vs LIVE stop_loss -$1,798 — bar high reached $12.20 (+1.97R)
            # but `trailing_active` never flipped. Bar.high IS the consensus
            # print over the closed minute; using it for trail-state updates
            # is honest and monotone (only ratchets UP).
            bar_high = bar_dict['high']
            bar_start_ts = self._bar_start_epoch(bar_dict['timestamp'])
            with self._watch_lock:
                watch = self._watches.get(symbol)
                if watch is not None:
                    watch.last_bar_volume = bar_dict['volume']
                    self._maybe_ratchet_from_bar_high(
                        symbol, watch, bar_high, bar_start_ts=bar_start_ts,
                    )

            # Snapshot handlers under lock, then fire outside lock so a slow handler
            # doesn't block registration/unregistration on another thread.
            with self._bar_handler_lock:
                handlers = [(hid, cb, self._bar_handler_window.get(hid, True)) for hid, cb in self._bar_handlers.items()]
            if not handlers:
                return
            bars_df = None
            for handler_id, cb, wants_window in handlers:
                try:
                    if not wants_window:
                        cb(symbol, dict(bar_dict))          # light handler: one bar, its own copy
                        continue
                    if not windowed:
                        continue                            # window handlers never see bulk-only symbols
                    if bars_df is None:
                        import pandas as pd
                        bars_df = pd.DataFrame(self._bar_windows[symbol])
                    # Defensive: each handler gets its own copy so in-place mutation
                    # by one consumer cannot corrupt state for the others.
                    cb(symbol, bars_df.copy())
                except Exception as e:
                    logger.error(
                        f"StopMonitor: bar handler '{handler_id}' raised for {symbol}: {e}"
                    )

        except Exception as e:
            logger.error(f"StopMonitor: _on_bar error: {e}")

    @staticmethod
    def _bar_start_epoch(ts) -> float:
        """Unix epoch of a bar's START from whatever the stream hands us
        (aware datetime, naive-UTC datetime, ISO string). 0.0 when it
        cannot be parsed — logged, because 0.0 disables the entry-bar
        exclusion for that bar (fail-open toward BT's pre-fix behaviour)."""
        try:
            if hasattr(ts, 'timestamp'):
                if getattr(ts, 'tzinfo', None) is None:
                    from datetime import timezone as _tz
                    ts = ts.replace(tzinfo=_tz.utc)
                return float(ts.timestamp())
            if isinstance(ts, str):
                from datetime import datetime as _dt, timezone as _tz
                s = ts.replace('Z', '+00:00')
                d = _dt.fromisoformat(s)
                if d.tzinfo is None:
                    d = d.replace(tzinfo=_tz.utc)
                return float(d.timestamp())
        except Exception as e:
            logger.warning(f"StopMonitor: unparseable bar timestamp {ts!r}: {e} — "
                           f"entry-bar exclusion disabled for this bar")
        else:
            logger.warning(f"StopMonitor: bar timestamp of unknown type {type(ts).__name__} — "
                           f"entry-bar exclusion disabled for this bar")
        return 0.0

    def _maybe_ratchet_from_bar_high(
        self, symbol: str, watch: "WatchEntry", bar_high: float,
        bar_start_ts: float = 0.0,
    ) -> None:
        """Advance trail state off a CLOSED bar's high.

        Called from `_on_bar` under `_watch_lock`. This is the ONLY place
        an R-trail (bull flag) arms or ratchets — 2026-09-05 unification:
        the math is `trading.bf_trail.arm_and_ratchet`, the same function
        the BT simulator runs per bar, so a bar tape produces the identical
        stop path on both sides. Idempotent and monotone.

        Entry-bar exclusion (BT parity — the simulate loop starts at
        entry+1): when `watch.skip_exits_until_ts` > 0 and this bar
        STARTED before it, the bar is the fill minute and is ignored.

        Does NOT trigger an exit by itself. The exit fires on the next tick
        that crosses the (now-ratcheted) stop_price in `_on_trade`, which
        is exactly BT's "next bar's low <= stop" check.

        History: OPTX 2026-04-13 (bar-high added alongside ticks), BOBS
        5/8 (pct trails bar-only), CWVX 2026-08-03 (R-trail bar-only +
        shared R basis).
        """
        if bar_high <= 0:
            return
        has_r_trail = watch.trail_r > 0 and watch.risk_per_share > 0
        has_pct_trail = watch.trail_pct > 0

        if has_r_trail and not has_pct_trail:
            from trading.bf_trail import arm_and_ratchet, entry_bar_excluded
            if entry_bar_excluded(bar_start_ts, watch.skip_exits_until_ts):
                logger.debug(
                    f"StopMonitor (bar): {symbol} entry-bar excluded from trail "
                    f"state (bar_start={bar_start_ts:.0f} < "
                    f"skip_until={watch.skip_exits_until_ts:.0f})"
                )
                return
            r_baseline, r_unit = self._r_baseline_and_unit(watch)
            step = arm_and_ratchet(
                bar_high=bar_high,
                highest_since_entry=watch.highest_since_entry,
                current_stop=watch.stop_price,
                trailing_active=watch.trailing_active,
                r_baseline=r_baseline,
                r_unit=r_unit,
                activate_at_r=watch.activate_at_r,
                trail_r=watch.trail_r,
            )
            watch.highest_since_entry = step.highest
            if step.armed_now:
                watch.trailing_active = True
                logger.info(
                    f"StopMonitor (bar): {symbol} trail ACTIVATED via bar.high — "
                    f"high=${step.highest:.2f}, +{step.r_gain:.1f}R from "
                    f"r_baseline=${r_baseline:.2f} (r_basis={watch.r_basis})"
                )
            if step.ratcheted:
                old_stop = watch.stop_price
                watch.stop_price = step.stop
                logger.info(
                    f"StopMonitor (bar): {symbol} trail ratchet "
                    f"${old_stop:.2f} → ${step.stop:.2f} "
                    f"(bar.high=${bar_high:.2f}, R=${r_unit:.3f}×{watch.trail_r})"
                )
            return

        # Pct-trail path (MACD wave) — unchanged semantics below.
        # Update highest if bar high is a new peak. Don't early-return when
        # equal — even if a tick already pushed `highest_since_entry` to
        # this level, the bar handler is the ONLY ratchet source for pct
        # trails post-BOBS-5/8, so we must let the ratchet block run.
        if bar_high > watch.highest_since_entry:
            watch.highest_since_entry = bar_high
        if not (has_r_trail or has_pct_trail):
            return
        r_baseline, r_unit = self._r_baseline_and_unit(watch)
        # CORD 5/8 fix: pct-trail arming gate. When trail_arm_pct > 0, only
        # activate after high crosses entry × (1 + arm_pct).
        if has_pct_trail and self._maybe_arm_pct_trail(watch, bar_high):
            arm_level = watch.entry_price * (1 + watch.trail_arm_pct)
            logger.info(
                f"StopMonitor (bar): {symbol} pct trail ARMED — "
                f"high=${bar_high:.2f} >= arm=${arm_level:.2f} "
                f"(entry=${watch.entry_price:.2f}, arm_pct={watch.trail_arm_pct:.4f})"
            )

        # Ratchet (R-trail uses planned R unit when plan-R fields set).
        if watch.trailing_active:
            if has_pct_trail:
                new_stop = bar_high * (1 - watch.trail_pct)
            else:
                new_stop = bar_high - r_unit * watch.trail_r
            if new_stop > watch.stop_price:
                old_stop = watch.stop_price
                watch.stop_price = new_stop
                logger.info(
                    f"StopMonitor (bar): {symbol} trail ratchet "
                    f"${old_stop:.2f} → ${new_stop:.2f} "
                    f"(bar.high=${bar_high:.2f})"
                )

    @property
    def last_msg_ts(self) -> float:
        """time.time() of the last websocket data/heartbeat received (0.0 = never)."""
        return self._last_data_ts

    def is_healthy(self, max_stale_seconds: float = 30.0) -> bool:
        """
        Check if StopMonitor WebSocket is operational.

        Returns True only if:
        1. _running is True
        2. Daemon thread is alive
        3. Stream object exists
        4. Data received within max_stale_seconds (only when watches exist)

        Called from service main loops each cycle as circuit breaker.
        """
        if not self._running:
            return False
        if self._thread is None or not self._thread.is_alive():
            return False
        if not self._polling_mode and self._stream is None:
            return False
        # Only check WebSocket connection + data freshness when watches exist
        # No watches = WebSocket waiting for first symbol = normal startup
        with self._watch_lock:
            has_watches = len(self._watches) > 0
        if has_watches:
            if not self._ws_connected:
                return False
            if self._last_data_ts > 0:
                age = time_mod.time() - self._last_data_ts
                if age > max_stale_seconds:
                    return False
        return True

    def add_watch(
        self,
        symbol: str,
        stop_price: float,
        shares: int,
        tp_leg_id: str,
        sl_leg_id: str,
        trade_db_id: Optional[int] = None,
        entry_price: float = 0.0,
        risk_per_share: float = 0.0,
        trail_r: float = 0.0,
        activate_at_r: float = 0.0,
        trail_pct: float = 0.0,
        trail_arm_pct: float = 0.0,
        strategy: str = 'bull_flag',
        avg_flag_volume: float = 0.0,
        vol_confirmed_trail_enabled: bool = False,
        vol_confirmed_trail_min_ratio: float = 1.0,
        lock_arm_at_r: float = 0.0,
        lock_stop_r: float = 0.0,
        lock_r_unit: float = 0.0,
        skip_exits_until_ts: float = 0.0,
        planned_entry_price: float = 0.0,
        planned_risk_per_share: float = 0.0,
        r_basis: str = 'plan',
        scale_at_px: float = 0.0,
        scale_qty: int = 0,
        scale_done: bool = False,
        pp_r_multiple: float = 0.0,
        pp_fraction: float = 0.0,
        pp_breakeven: bool = True,
    ) -> bool:
        """
        Register a symbol for stop-price monitoring.

        Called from main thread when a buy-stop order fills.

        Returns True if the watch was installed. Returns False on a
        CROSS-STRATEGY COLLISION (P1-2, 2026-08-22 prestage review): a
        watch for the same symbol already exists under a DIFFERENT
        strategy. Watches are keyed by symbol only, so overwriting would
        silently orphan the earlier strategy's position (its exit events
        would never drain — drain_exit_events filters by the surviving
        entry's strategy). The add is REJECTED loudly instead; the caller
        must handle its own position (alert + manual/reconciler path).
        Same-strategy re-adds (restart resume, partial re-register) keep
        the legacy overwrite behavior.

        Args:
            symbol: Stock symbol
            stop_price: Real stop level (flag_low region)
            shares: Position size
            tp_leg_id: Alpaca order ID of the take-profit leg
            sl_leg_id: Alpaca order ID of the safety-net stop-loss leg
            trade_db_id: Database trade record ID
            entry_price: Fill price (needed for trailing stop R calculation)
            risk_per_share: entry_price - original_stop (= 1R, for trail distance)
            trail_r: Trail distance in R units below highest high (0 = disabled)
            activate_at_r: Activate trail after price reaches +NR from entry
            avg_flag_volume: Avg 1-min bar volume during the setup's flag
                consolidation — baseline for vol-confirmed trail exit (0 disables).
            vol_confirmed_trail_enabled: When True, trail exits require the
                latest closed bar's volume >= avg_flag_volume × min_ratio.
            vol_confirmed_trail_min_ratio: Ratio threshold (default 1.0).
        """
        entry = WatchEntry(
            symbol=symbol,
            stop_price=stop_price,
            shares=shares,
            tp_leg_id=tp_leg_id,
            sl_leg_id=sl_leg_id,
            trade_db_id=trade_db_id,
            entry_price=entry_price,
            risk_per_share=risk_per_share,
            trail_r=trail_r,
            activate_at_r=activate_at_r,
            highest_since_entry=entry_price,
            trail_pct=trail_pct,
            trail_arm_pct=trail_arm_pct,
            # CORD 5/8 fix: when trail_arm_pct > 0, trail starts INACTIVE and
            # arms only when observed_high >= entry × (1 + trail_arm_pct).
            # Legacy callers (trail_arm_pct=0.0) keep immediate-arm behaviour.
            trailing_active=(trail_pct > 0 and trail_arm_pct <= 0),
            strategy=strategy,
            avg_flag_volume=avg_flag_volume,
            vol_confirmed_trail_enabled=vol_confirmed_trail_enabled,
            vol_confirmed_trail_min_ratio=vol_confirmed_trail_min_ratio,
            lock_arm_at_r=lock_arm_at_r,
            lock_stop_r=lock_stop_r,
            lock_r_unit=lock_r_unit,
            skip_exits_until_ts=skip_exits_until_ts,
            planned_entry_price=planned_entry_price,
            planned_risk_per_share=planned_risk_per_share,
            r_basis=r_basis,
            # ORB winner-stack rehydration path (P0-4): a restart with a
            # filled scale re-adds the watch with runner shares + scale_done
            # so the leg can never double-sell. Fresh arming goes through
            # arm_scale_out instead (engine gates it on the touchgo window).
            scale_at_px=scale_at_px,
            scale_qty=scale_qty,
            scale_done=scale_done,
        )
        with self._watch_lock:
            existing = self._watches.get(symbol)
            if existing is not None and existing.strategy != strategy:
                # P1-2 cross-strategy collision: REJECT, never overwrite.
                logger.error(
                    f"StopMonitor: add_watch({symbol}, strategy={strategy}) "
                    f"REJECTED — symbol already watched by strategy="
                    f"{existing.strategy} (trade_db_id="
                    f"{existing.trade_db_id}). Overwriting would orphan "
                    f"the existing position's exit management. Caller must "
                    f"resolve the collision (see prestage review P1-2)."
                )
                return False
            self._watches[symbol] = entry
            already_subscribed = symbol in self._quote_watches
        # Clear any stale exit-in-progress flag from previous trade of same symbol
        with self._exit_lock:
            self._exit_in_progress[symbol] = False

        # Subscribe to trades for this symbol on the WebSocket
        # Skip if quote_watch already has this symbol subscribed
        if not already_subscribed and self._loop and self._stream and self._running:
            asyncio.run_coroutine_threadsafe(
                self._subscribe_symbol(symbol), self._loop
            )

        trail_msg = ""
        if trail_r > 0:
            trail_msg = f", trail={trail_r:.1f}R (activates +{activate_at_r:.1f}R)"
        logger.info(
            f"StopMonitor: watching {symbol} — "
            f"stop=${stop_price:.2f}, shares={shares}{trail_msg}"
        )
        return True

    def upgrade_quote_to_stop_watch(
        self,
        symbol: str,
        stop_price: float,
        shares: int,
        tp_leg_id: str,
        sl_leg_id: str,
        trade_db_id: Optional[int] = None,
        entry_price: float = 0.0,
        risk_per_share: float = 0.0,
        trail_r: float = 0.0,
        activate_at_r: float = 0.0,
        trail_pct: float = 0.0,
        trail_arm_pct: float = 0.0,
        strategy: str = 'bull_flag',
        avg_flag_volume: float = 0.0,
        vol_confirmed_trail_enabled: bool = False,
        vol_confirmed_trail_min_ratio: float = 1.0,
        lock_arm_at_r: float = 0.0,
        lock_stop_r: float = 0.0,
        lock_r_unit: float = 0.0,
        skip_exits_until_ts: float = 0.0,
        planned_entry_price: float = 0.0,
        planned_risk_per_share: float = 0.0,
        r_basis: str = 'plan',
        pp_r_multiple: float = 0.0,
        pp_fraction: float = 0.0,
        pp_breakeven: bool = True,
    ) -> None:
        """Atomic quote-watch → stop-watch promotion.

        Replaces the unsafe `remove_quote_watch() + add_watch()` pair which
        races on the SDK's `_handlers` dict — `_unsubscribe_symbol` pops
        the trade handler while `_subscribe_symbol` is concurrently
        re-adding it, and the order on the asyncio event loop is not
        guaranteed. When the unsubscribe lands AFTER the subscribe, the
        SDK ends up with NO handler for the symbol — server-side delivery
        continues but client-side dispatch is silent. Result: bull flag
        R-trail had ZERO activations across all symbols in the 14 days
        prior to 2026-05-08 despite price action repeatedly crossing
        +1.5R activation thresholds.

        This method does the swap atomically under one lock with no WS
        operations: the symbol is already subscribed (via the prior
        quote-watch), and the handler (`self._on_trade` / `self._on_quote`)
        does not change — only the watch dict it routes to.

        Edge case: if no quote-watch exists (e.g., post-restart
        sync_positions), this falls back to add_watch semantics with a
        fresh subscribe.
        """
        entry = WatchEntry(
            symbol=symbol,
            stop_price=stop_price,
            shares=shares,
            tp_leg_id=tp_leg_id,
            sl_leg_id=sl_leg_id,
            trade_db_id=trade_db_id,
            entry_price=entry_price,
            risk_per_share=risk_per_share,
            trail_r=trail_r,
            activate_at_r=activate_at_r,
            highest_since_entry=entry_price,
            trail_pct=trail_pct,
            trail_arm_pct=trail_arm_pct,
            trailing_active=(trail_pct > 0 and trail_arm_pct <= 0),
            strategy=strategy,
            avg_flag_volume=avg_flag_volume,
            vol_confirmed_trail_enabled=vol_confirmed_trail_enabled,
            vol_confirmed_trail_min_ratio=vol_confirmed_trail_min_ratio,
            lock_arm_at_r=lock_arm_at_r,
            lock_stop_r=lock_stop_r,
            lock_r_unit=lock_r_unit,
            skip_exits_until_ts=skip_exits_until_ts,
            planned_entry_price=planned_entry_price,
            planned_risk_per_share=planned_risk_per_share,
            r_basis=r_basis,
            pp_fraction=pp_fraction,
            pp_breakeven=pp_breakeven,
        )

        # Atomic swap under one lock: pop quote-watch, install stop-watch.
        # `had_quote_watch` tells us whether the symbol was already
        # subscribed at the SDK handler level (set by add_quote_watch's
        # _subscribe_symbol). If yes, NO WS work needed — the handlers
        # already route _on_trade/_on_quote to this StopMonitor, and
        # they look up symbols in self._watches (post-swap) automatically.
        with self._watch_lock:
            existing = self._watches.get(symbol)
            if existing is not None and existing.strategy != strategy:
                # P1-2 cross-strategy collision (same rule as add_watch):
                # REJECT the promotion rather than orphaning the earlier
                # strategy's position. The quote-watch stays untouched.
                logger.error(
                    f"StopMonitor: upgrade_quote_to_stop_watch({symbol}, "
                    f"strategy={strategy}) REJECTED — symbol already "
                    f"watched by strategy={existing.strategy} "
                    f"(trade_db_id={existing.trade_db_id}). Caller must "
                    f"resolve the collision (prestage review P1-2)."
                )
                return
            had_quote_watch = self._quote_watches.pop(symbol, None) is not None
            self._watches[symbol] = entry
        with self._exit_lock:
            self._exit_in_progress[symbol] = False

        # Fallback: if no prior quote-watch, schedule a subscribe so the
        # SDK's `_handlers` dict gets our callbacks for this symbol.
        if not had_quote_watch and self._loop and self._stream and self._running:
            asyncio.run_coroutine_threadsafe(
                self._subscribe_symbol(symbol), self._loop
            )

        trail_msg = ""
        if trail_r > 0:
            trail_msg = f", trail={trail_r:.1f}R (activates +{activate_at_r:.1f}R)"
        logger.info(
            f"StopMonitor: upgraded quote-watch → stop-watch for {symbol} — "
            f"stop=${stop_price:.2f}, shares={shares}{trail_msg} "
            f"(had_quote_watch={had_quote_watch})"
        )

    # GLXG 2026-06-11 race guard. trading_engine._sync_closed_positions polls
    # broker positions; if it sees a position has gone flat WHILE this monitor
    # is mid-exit (e.g. waiting on a market-close fill confirmation), it would
    # write the UNKNOWN_EXIT fallback before our real exit event lands. Sync
    # calls this method to defer the fallback write.
    #
    # Returns True only when an exit is BOTH flagged in-progress AND started
    # less than `stale_after_s` seconds ago. A flag older than that is treated
    # as stuck — sync is allowed to take over so a true leak still surfaces.
    def is_exit_in_progress(self, symbol: str, stale_after_s: float = 90.0) -> bool:
        """Whether an exit flow is currently active for `symbol`.

        Args:
            symbol: Stock symbol.
            stale_after_s: Max age of the in-progress flag. Older = treated as
                stuck (caller can take over). Default 90s — the worst-case
                legitimate escalation is limit poll (10s) + cancel + held-qty
                backoffs (~2.2s) + market-close poll (60s) ≈ 73s, so 60s (the
                old default) could go stale MID-escalation and let sync's
                fallback race the real exit event (2026-07-04 review fix).
                90s covers it with margin while still letting a truly stuck
                flow surface within intraday reconciliation time.

        Returns: True iff caller should DEFER any reconcile-style fallback
            write for this symbol. False otherwise (no exit in flight, or
            the flag is stale).
        """
        with self._exit_lock:
            if not self._exit_in_progress.get(symbol, False):
                return False
            started = self._exit_started_at.get(symbol)
        if started is None:
            # Flag set without timestamp (legacy code path or test fixture) —
            # treat as unknown age; conservatively let caller proceed.
            return False
        return (time_mod.time() - started) < stale_after_s

    def remove_watch(self, symbol: str) -> None:
        """
        Stop monitoring a symbol.

        Called from main thread on exit/force-close.
        Sets _exit_in_progress=True BEFORE removing watch so any in-flight
        _on_trade callback is blocked from double-selling.

        Args:
            symbol: Stock symbol to stop watching
        """
        # Block any in-flight _on_trade from starting a new exit
        with self._exit_lock:
            self._exit_in_progress[symbol] = True
            self._exit_started_at[symbol] = time_mod.time()
            self._closing_marks.pop(symbol, None)

        with self._watch_lock:
            removed = self._watches.pop(symbol, None)
            has_quote_watch = symbol in self._quote_watches

        if removed:
            # Only unsubscribe if no quote_watch also needs this symbol
            if not has_quote_watch and self._loop and self._stream and self._running:
                asyncio.run_coroutine_threadsafe(
                    self._unsubscribe_symbol(symbol), self._loop
                )
            logger.info(f"StopMonitor: removed watch for {symbol}")

    # ------------------------------------------------------------------
    # External force-exit (used by ORB touchgo filter, etc.)
    # ------------------------------------------------------------------

    # Whitelist of exit reasons accepted by force_exit. Extend here when
    # new external-trigger exits are added (e.g., touchgo, news flush).
    # See trading/exit_reasons.py — these strings are the single source of
    # truth. Add new force_exit triggers there first, then list the .value
    # here.
    _FORCE_EXIT_REASON_WHITELIST = frozenset({
        ExitReason.TAG_BB.value,   # ORB Rule M (breakout-bar close in bottom half)
        ExitReason.TAG_B1.value,   # ORB Rule D (bar-1 deep revert)
        # Ignition prestage staged-disposition exits (P1-3, 2026-08-22):
        # without these, every P0-1 at-fill structure reject would be
        # SILENTLY ignored (logged, no exit) — a naked position.
        ExitReason.STAGE_REJECT_STRUCTURE.value,
        ExitReason.STAGE_FORCE_FLAT.value,
    })

    def mark_target_resting(
        self, symbol: str, tp_leg_id: str, target_price: float,
        rested_at: Optional[datetime] = None,
    ) -> bool:
        """Sync a WatchEntry's TP-leg bookkeeping after ORBEngine reprices
        the bracket TP leg to a real touchgo target (rule 1/4,
        trading/orb_target_limit.py `reprice_target`).

        The reprice itself happens through ORBEngine's own Alpaca client
        call (trading/orb_engine.py `_rest_touchgo_target`) — StopMonitor
        only learns the NEW leg id here. Without this, `_execute_stop_exit`'s
        cancel-before-stop step (rule 2) would target the OLD (now dead,
        replaced) order id on a stop trigger, and `book_target_rested_fill`
        (rule 3) would poll a dead id too.

        Returns False (with WARNING) if no watch is active for the symbol —
        e.g. the position exited in the race between the broker ack and this
        call. The caller (ORBEngine) logs an ERROR of its own in that case
        since the broker-side reprice already happened and can't be undone
        from here.
        """
        with self._watch_lock:
            watch = self._watches.get(symbol)
            if watch is None:
                logger.warning(
                    f"StopMonitor: mark_target_resting({symbol}) — no "
                    f"active watch; the position may have exited already"
                )
                return False
            watch.tp_leg_id = tp_leg_id
            watch.target_resting = True
            watch.target_price = target_price
            watch.target_rested_at = (
                rested_at.timestamp() if rested_at is not None else time_mod.time()
            )
        return True

    def book_target_rested_fill(
        self, symbol: str, filled_qty: int, fill_price: float,
        limit_price: float, rested_at: Optional[datetime],
    ) -> bool:
        """Book a full close via the resting touchgo target filling on its
        own (rule 3, non-race path — ORBEngine's order-stream poll detected
        the fill; no stop ever triggered so `_execute_stop_exit` never ran).

        Queues the SAME StopExitEvent shape every other ORB exit uses, so
        `ORBEngine._handle_exit_event` — via `drain_exit_events` — is the
        ONE place that writes the DB row and fires Telegram for every ORB
        exit reason, touchgo target included. Retires the watch (a symbol
        that's already flat must never also fire a stop order).

        Returns False (with WARNING) if no watch is active — the caller logs
        an ERROR and leaves reconciliation to the next sync_positions pass.
        """
        with self._watch_lock:
            watch = self._watches.get(symbol)
            if watch is None:
                rec = self._booked_exits.get(symbol)
                if (rec and rec[0] == ExitReason.TARGET_RESTED.value
                        and time_mod.time() - rec[3] < _BOOKED_EXIT_TTL_S):
                    logger.info(
                        f"[ORB TP] {symbol} target fill already booked by exit coverage "
                        f"({rec[1]}sh @ ${rec[2]:.4f}) — nothing to do")
                    return True
                logger.warning(
                    f"StopMonitor: book_target_rested_fill({symbol}) — no "
                    f"active watch and no recent target booking (already retired by a race?); "
                    f"DB write skipped"
                )
                return False
        logger.info(
            f"[ORB TP] {symbol} target FILLED (order stream) — {filled_qty}sh "
            f"@ ${fill_price:.2f} (limit ${limit_price:.2f})"
        )
        return self._queue_target_rested_event(symbol, watch, filled_qty, fill_price, limit_price, '')

    def _queue_target_rested_event(
        self, symbol: str, watch: "WatchEntry", filled_qty: int, fill_price: float,
        limit_price: float, order_id: str,
    ) -> bool:
        """Claim the watch, then queue the TARGET_RESTED exit event and record the booking.

        Shared by the order-stream path (`book_target_rested_fill`) and the exit-coverage path
        (`_book_external_flat`) so both emit the identical event. The watch is popped FIRST, under
        `_watch_lock`, together with the `_booked_exits` write: the two paths run on different
        threads and both may hold a reference to the same watch, so whichever pops it books the
        exit and the other sees None and queues nothing (one fill, one event, one DB write).
        Returns False (WARNING) when the watch was already retired by the other path."""
        with self._watch_lock:
            if self._watches.pop(symbol, None) is None:
                logger.warning(
                    f"[ORB TP] {symbol} watch already retired while booking the target fill "
                    f"({filled_qty}sh @ ${fill_price:.4f}) — event NOT queued, the other path booked it")
                return False
            self._booked_exits[symbol] = (
                ExitReason.TARGET_RESTED.value, filled_qty, fill_price, time_mod.time())
        self._exit_events.put(StopExitEvent(
            symbol=symbol,
            stop_price=watch.stop_price,
            exit_price=fill_price,
            shares=filled_qty,
            order_id=order_id,
            exit_reason=ExitReason.TARGET_RESTED.value,
            exit_branch=ExitBranch.LIMIT.value,
            trade_db_id=watch.trade_db_id,
            submitted_at=time_mod.time(),
            pricing_method='target_rested_limit',
            filled_qty=filled_qty,
            exit_limit_price=limit_price,
            strategy=watch.strategy,
            confirmed=True,
        ))
        with self._exit_lock:
            self._exit_in_progress[symbol] = False
        return True

    def book_target_partial_fill(
        self, symbol: str, filled_qty: int, fill_price: float, limit_price: float,
    ) -> bool:
        """Book a PARTIAL fill of the resting touchgo target (rule 6,
        2026-09-29 follow-up fix): some shares sold at the target, the
        remainder is STILL LIVE and still needs its stop — this must never
        close the row.

        Mirrors `_book_scale_fill`'s mechanism exactly (reduce watch.shares,
        queue a StopExitEvent the engine routes to a scale-style DB branch
        that leaves the row open) but emits `TARGET_RESTED_PARTIAL`, not
        `SCALE_OUT` — a target partial must never be confused with the
        deliberate 3R scale-out mechanism in the exec-quality report, even
        though both are represented via the SAME trades-table
        scale_qty/scale_price/scale_pnl/scaled_at columns (the one existing
        partial-exit representation in this schema).

        Does NOT retire the watch and does NOT touch `_exit_in_progress` —
        the caller (the cancel-before-stop hook in `_execute_stop_exit`) is
        still mid-exit for the remainder and owns that lifecycle.
        """
        with self._watch_lock:
            watch = self._watches.get(symbol)
            if watch is None:
                logger.warning(
                    f"StopMonitor: book_target_partial_fill({symbol}) — no "
                    f"active watch; partial fill NOT booked — "
                    f"sync_positions must reconcile the broker qty"
                )
                return False
            sold = min(filled_qty, watch.shares)
            if sold < filled_qty:
                logger.error(
                    f"StopMonitor: {symbol} target partial fill {filled_qty}sh "
                    f"exceeds watch shares {watch.shares} — clamping (state drift)"
                )
            watch.shares -= sold
            trade_db_id = watch.trade_db_id
            strategy = watch.strategy
            remaining = watch.shares
        logger.warning(
            f"[ORB TP] {symbol} target PARTIAL fill — {sold}sh @ "
            f"${fill_price:.2f} (limit ${limit_price:.2f}); {remaining}sh "
            f"remain under the stop"
        )
        self._exit_events.put(StopExitEvent(
            symbol=symbol,
            stop_price=0.0,             # not a stop exit
            exit_price=fill_price,
            shares=sold,
            order_id='',
            exit_reason=ExitReason.TARGET_RESTED_PARTIAL.value,
            trade_db_id=trade_db_id,
            submitted_at=time_mod.time(),
            pricing_method='target_rested_limit',
            filled_qty=sold,
            exit_limit_price=limit_price,
            strategy=strategy,
            confirmed=True,
        ))
        return True

    def force_exit(
        self,
        symbol: str,
        reason: str,
        limit_price: Optional[float] = None,
    ) -> bool:
        """Trigger an exit on an open position from an external engine.

        Routes through the same machinery as autonomous stop/lock exits:
            1. Cancel bracket TP+SL legs.
            2. Submit marketable limit sell (or use cached quote pricing).
            3. Poll for fill; escalate to market-close fallback if needed.
            4. Update DB with exit_reason; emit StopExitEvent for engine to drain.

        Idempotent: if an exit is already in progress for the symbol, this
        is a no-op (returns False).

        Args:
            symbol: Stock symbol with an active watch.
            reason: Exit reason tag (must be in _FORCE_EXIT_REASON_WHITELIST).
            limit_price: Optional target limit price. If None, StopMonitor's
                quote-based pricing fires (same as autonomous stop exits).

        Returns:
            True if exit was scheduled; False if symbol not watched or exit
            already in progress.

        Thread-safe: callable from main thread (sync). Schedules
        _execute_stop_exit on the event loop via run_coroutine_threadsafe.
        """
        if reason not in self._FORCE_EXIT_REASON_WHITELIST:
            logger.error(
                f"StopMonitor: force_exit({symbol}, reason={reason!r}) — "
                f"reason not in whitelist {self._FORCE_EXIT_REASON_WHITELIST}; ignored"
            )
            return False
        with self._watch_lock:
            watch = self._watches.get(symbol)
        if watch is None:
            logger.warning(
                f"StopMonitor: force_exit({symbol}, {reason}) — "
                f"no active watch; ignored"
            )
            return False
        with self._exit_lock:
            if self._exit_in_progress.get(symbol, False):
                logger.debug(
                    f"StopMonitor: force_exit({symbol}, {reason}) — "
                    f"exit already in progress; no-op"
                )
                return False

        # Optional pricing override: if limit_price provided, stash it on the
        # watch so _execute_stop_exit picks it up instead of recomputing.
        # NOTE: current _execute_stop_exit always computes its own limit from
        # the latest quote. To honor `limit_price`, we set a one-shot override
        # field on the watch; _execute_stop_exit must check it. The flag is
        # consumed (set back to None) once the exit submits.
        if limit_price is not None:
            watch.force_exit_limit_price = float(limit_price)

        trigger_price = limit_price if limit_price is not None else watch.stop_price
        logger.info(
            f"StopMonitor: force_exit({symbol}, {reason}, "
            f"limit_price={limit_price}) scheduled"
        )

        # Schedule the async exit on the event loop. _execute_stop_exit is
        # the SAME function used by autonomous stops — single code path.
        if self._loop is not None and self._running:
            asyncio.run_coroutine_threadsafe(
                self._execute_stop_exit(symbol, float(trigger_price), watch, reason),
                self._loop,
            )
            return True
        else:
            logger.error(
                f"StopMonitor: force_exit({symbol}) — event loop not running; "
                f"position will NOT exit. Fall back to manual close."
            )
            return False

    # ------------------------------------------------------------------
    # ORB winner-stack scale-out (2026-08-22)
    # docs/orb_winner_stack_design_aug2026.md §2 + review P0-2..P0-5.
    # ------------------------------------------------------------------

    # Scale fill-poll cadence. The +3R limit is marketable at trigger time,
    # so most fills confirm on the first poll; a resting (touch-no-fill)
    # order keeps being polled at this cadence until it fills or a final
    # exit adopts/cancels it.
    _SCALE_FILL_POLL_INTERVAL_S = 2.0

    def arm_scale_out(self, symbol: str, scale_px: float,
                      scale_qty: int) -> bool:
        """Arm the scale-out trigger on an existing watch (engine-called).

        The ENGINE decides when to arm (winner-stack flag on + touchgo bars
        0/1 resolved — review P1-1); this just installs the trigger fields.
        Returns False (with WARNING) when the symbol is not watched or the
        qty is < 1 (frozen tiny-qty rule = all-runner).
        """
        if scale_qty < 1 or scale_px <= 0:
            logger.warning(
                f"StopMonitor: arm_scale_out({symbol}) rejected — "
                f"qty={scale_qty} px={scale_px} (tiny-qty/invalid => all-runner)"
            )
            return False
        with self._watch_lock:
            watch = self._watches.get(symbol)
            if watch is None:
                logger.warning(
                    f"StopMonitor: arm_scale_out({symbol}) — no active watch")
                return False
            if watch.scale_done:
                logger.warning(
                    f"StopMonitor: arm_scale_out({symbol}) — scale already "
                    f"done; ignored")
                return False
            watch.scale_at_px = float(scale_px)
            watch.scale_qty = int(scale_qty)
        logger.info(
            f"StopMonitor: {symbol} SCALE OUT armed — {scale_qty}sh limit at "
            f"${scale_px:.2f} on touch (runner keeps stop)"
        )
        return True

    def resize_watch_qty(self, symbol: str, new_shares: int) -> bool:
        """Update an existing watch's tracked share count IN PLACE (owner
        2026-10-01, ORB "one more entry after R" add-on).

        Unlike add_watch, this does NOT replace the WatchEntry — every
        other in-flight field (trailing_active, highest_since_entry,
        scale_done, pp_taken, ofi_cumulative, ...) survives untouched.
        Re-calling add_watch to "resize" would silently reset all of that,
        which is exactly what this method exists to avoid.

        Callers must resize the broker-side SL/TP legs to match BEFORE
        calling this (trading/exit_qty_guard-capped, see ORBEngine.
        _resize_exit_legs_for_add) so the watch's qty and what the broker
        legs actually cover never diverge.
        """
        with self._watch_lock:
            watch = self._watches.get(symbol)
            if watch is None:
                logger.warning(f"StopMonitor: resize_watch_qty({symbol}) — no active watch")
                return False
            old = watch.shares
            watch.shares = int(new_shares)
        logger.info(f"StopMonitor: {symbol} watch qty resized {old} -> {new_shares}sh")
        return True

    def _scale_leg_needs_resize(self, client, leg_id: str, runner_qty: int) -> bool:
        """D2: True unless the leg already covers no more than the runner qty.

        A coverage-placed stop covers only the naked half of the position; a replace UP to the
        runner qty would fail (the shares are held by the sibling legs) and shrinking is the only
        resize a scale-out needs. Unknown leg qty -> True (the old behaviour)."""
        try:
            raw = (client.get_order(leg_id) or {}).get('qty')
            return not (isinstance(raw, (int, float, str)) and raw != ''
                        and float(raw) <= runner_qty)
        except Exception:
            return True

    _TERMINAL_ORDER_STATUSES = ('filled', 'canceled', 'cancelled', 'expired', 'rejected', 'replaced', 'done_for_day')

    def _scale_free_extras(self, symbol: str, watch: WatchEntry, client, broker_qty: int,
                           shrunk: list) -> bool:
        """2026-12-04 CBRZ: free shares held by plain extra stops (coverage / add stops) for the scale sell.

        held = bracket pair qty (counted ONCE) + sum of live extra stop qtys. When broker_qty - held
        < scale_qty, shrink extras largest-first (replace to a smaller qty, or cancel when fully taken);
        the new id replaces the old in its registry set. Bracket legs are never replaced (42210000).
        Each change is appended to `shrunk` as (kind, current_id, original_qty, cancelled) for
        _restore_scale_legs. Returns False (WARNING, failure counted) when an order is unreadable."""
        # a coverage id adopted as the watch's own leg (D2) is counted as the pair, not twice
        extra_ids = self.extra_sell_order_ids(symbol) - {watch.sl_leg_id, watch.tp_leg_id}
        if not extra_ids:
            return True

        def _read(oid):
            o = client.get_order(oid) or {}
            st = str(o.get('status') or '').lower().rsplit('.', 1)[-1]
            raw = o.get('qty')
            return st, int(float(raw)) if raw not in (None, '') else 0

        try:
            pair_id = watch.sl_leg_id or watch.tp_leg_id
            held = 0
            if pair_id:
                pst, pq = _read(pair_id)
                held = 0 if pst in self._TERMINAL_ORDER_STATUSES else pq   # a dead leg holds nothing
            extras = []
            for oid in extra_ids:
                st, q = _read(oid)
                if st in self._TERMINAL_ORDER_STATUSES or q <= 0:
                    continue
                extras.append((q, oid))
        except Exception as e:
            watch.scale_fail_count += 1
            logger.warning(f"StopMonitor: {symbol} scale-out abort — extra stop / leg order unreadable ({e}); "
                           f"no submit (attempt {watch.scale_fail_count}/{_SCALE_MAX_FAILS})")
            if watch.scale_fail_count >= _SCALE_MAX_FAILS:
                logger.error(f"StopMonitor: {symbol} scale-out DISARMED after {watch.scale_fail_count} "
                             f"consecutive failures (last: {e}) — in-engine stop still protects the position")
                watch.scale_qty = 0
            return False
        held += sum(q for q, _ in extras)
        free = max(0, broker_qty - held)
        if free >= watch.scale_qty or not extras:
            return True
        deficit = watch.scale_qty - free
        logger.info(f"StopMonitor: {symbol} scale-out: held {held}/{broker_qty} ({len(extras)} extra stops) "
                    f"— freeing {deficit} sh from extras")
        for q, oid in sorted(extras, reverse=True):
            if deficit <= 0:
                break
            take = min(q, deficit)
            kind = 'cov' if oid in self._coverage_placed_ids.get(symbol, ()) else 'extra'
            reg = self._coverage_placed_ids if kind == 'cov' else self._extra_reg()
            try:
                if take == q:
                    client.cancel_order(oid)
                    reg.get(symbol, set()).discard(oid)
                    shrunk.append((kind, oid, q, True))
                    logger.warning(f"StopMonitor: scale-out: {symbol} extra stop {oid[:8]} cancelled — {q} sh "
                                   f"protected by the in-engine stop only until the runner is re-covered")
                else:
                    res = client.replace_order_qty(oid, q - take)
                    new_id = (res or {}).get('id') or oid
                    reg.setdefault(symbol, set()).discard(oid)
                    reg[symbol].add(new_id)
                    shrunk.append((kind, new_id, q, False))
                    logger.info(f"StopMonitor: {symbol} scale-out shrank extra stop {oid[:8]} -> "
                                f"{new_id[:8]} qty={q - take}")
            except Exception as e:
                watch.scale_fail_count += 1
                logger.warning(f"StopMonitor: {symbol} scale-out extra stop {oid[:8]} shrink failed: {e} — "
                               f"skipping scale this cycle (attempt {watch.scale_fail_count}/{_SCALE_MAX_FAILS})")
                self._restore_scale_legs(symbol, watch, client, [], shrunk)
                if watch.scale_fail_count >= _SCALE_MAX_FAILS:
                    logger.error(f"StopMonitor: {symbol} scale-out DISARMED after {watch.scale_fail_count} "
                                 f"consecutive failures (last: {e}) — in-engine stop still protects the position")
                    watch.scale_qty = 0
                return False
            deficit -= take
        return True

    def _scale_submit_core(self, symbol: str, watch: WatchEntry) -> bool:
        """Synchronous scale submission: resize safety legs to runner qty,
        then submit an INDEPENDENT limit sell for the scale qty (P0-5.5 —
        never convert the OCO TP leg). Called with _exit_in_progress held
        by the caller for the (short) duration of these REST calls only.

        Compensation (P0-5.2): if a leg resize succeeded but the scale
        submit fails, the legs are restored to full qty — WARNING both ways.
        replace_order_qty returns a NEW order id (Alpaca replace =
        cancel+create); it is captured back onto the watch (P0-5.3).

        Returns True when the scale order is resting (watch.scale_order_id
        set); False = nothing submitted, state unchanged, retry next trigger.
        """
        # D1 (DAMD 2026-11-13): the broker cannot change faster than this, but the
        # trigger re-fires on every price tick; ONE attempt per symbol per window
        # (the 3 h / 120 REST-calls-per-minute retry loop).
        _now = time_mod.time()
        if _now - float(watch.scale_last_attempt_ts or 0.0) < _SCALE_ATTEMPT_MIN_INTERVAL_S:
            logger.debug(f"StopMonitor: {symbol} scale attempt rate-limited "
                         f"(< {_SCALE_ATTEMPT_MIN_INTERVAL_S:.0f}s since the last)")
            return False
        watch.scale_last_attempt_ts = _now
        client = self._client_for(watch.strategy)
        # Broker-truth qty guard (owner 2026-10-01 ask, trading/
        # exit_qty_guard.py -- the SAME module the 9/25 CDNA full-exit fix
        # uses). NOT resolve_broker_capped_sell_qty() verbatim: that helper
        # always returns the broker's FULL long qty, correct for a sell-
        # to-flat exit but WRONG here -- it would silently turn an
        # intended PARTIAL scale leg into a full-position close. A scale
        # leg must instead be capped DOWN (never up) to what the broker
        # actually shows long, so it can never create or extend a short.
        _broker_qty = _exit_qty_guard.get_signed_broker_qty(client, symbol)
        if _broker_qty is None:       # lookup failed (None = UNKNOWN, review B1): abort the scale leg, retry next trigger
            logger.warning(
                f"StopMonitor: {symbol} scale-out abort — broker position lookup failed "
                f"(qty unknown); will not submit a scale sell, retry next trigger"
            )
            return False
        if _broker_qty <= 0:
            logger.warning(
                f"StopMonitor: {symbol} scale-out abort — broker shows "
                f"{'a SHORT of ' + str(-_broker_qty) + ' sh' if _broker_qty < 0 else 'no position'}; "
                f"will not submit a scale sell (never create/extend a short)"
            )
            return False
        if _broker_qty < watch.scale_qty:
            logger.warning(
                f"StopMonitor: {symbol} scale-out qty capped "
                f"{watch.scale_qty} -> {_broker_qty}sh (broker shows fewer "
                f"shares long than the scale leg wanted)"
            )
            watch.scale_qty = _broker_qty
        runner_qty = watch.shares - watch.scale_qty
        if runner_qty < 0:
            logger.error(
                f"StopMonitor: {symbol} scale qty {watch.scale_qty} exceeds "
                f"shares {watch.shares} — scale disarmed (state drift?)"
            )
            watch.scale_qty = 0
            return False
        resized: list = []   # [(attr_name, original_id)] successfully resized
        shrunk: list = []    # extra stops shrunk / cancelled: (kind, id, original_qty, cancelled)
        if not self._scale_free_extras(symbol, watch, client, _broker_qty, shrunk):
            return False
        for attr in ('sl_leg_id', 'tp_leg_id'):
            leg_id = getattr(watch, attr, '')
            if not leg_id:
                continue
            try:
                if runner_qty > 0 and not self._scale_leg_needs_resize(client, leg_id, runner_qty):
                    logger.info(f"StopMonitor: {symbol} scale-out {attr} {leg_id[:8]} already "
                                f"<= runner {runner_qty}sh — resize skipped")
                elif runner_qty > 0:
                    res = client.replace_order_qty(leg_id, runner_qty)
                    new_id = (res or {}).get('id') or ''
                    if new_id:
                        setattr(watch, attr, new_id)   # P0-5.3: NEW id
                    resized.append((attr, leg_id))
                    logger.info(
                        f"StopMonitor: {symbol} scale-out resized {attr} "
                        f"{leg_id[:8]} -> {new_id[:8] or '?'} qty={runner_qty}"
                    )
            except Exception as e:
                _msg = str(e).lower()
                if '42210000' in _msg or 'order is not open' in _msg:
                    # 2026-10-27 (LABX): the leg is dead at the broker (cancelled
                    # with its parent). Resizing can never succeed; drop the id
                    # so no later cycle touches it and place the scale-out
                    # without a resize (the runner is protected by the
                    # in-engine stop + cancel-and-place).
                    logger.warning(
                        f"StopMonitor: {symbol} {attr} leg {leg_id[:8]} is not open "
                        f"— dropping the dead leg id, placing the scale-out "
                        f"without a resize"
                    )
                    setattr(watch, attr, '')
                    continue
                watch.scale_fail_count += 1
                logger.warning(
                    f"StopMonitor: {symbol} scale-out leg resize failed "
                    f"({attr}={leg_id[:8]}): {e} — skipping scale this "
                    f"cycle (attempt {watch.scale_fail_count}/3; never strand shares)"
                )
                # Roll back any leg already resized before this failure.
                self._restore_scale_legs(symbol, watch, client, resized, shrunk)
                if watch.scale_fail_count >= _SCALE_MAX_FAILS:
                    logger.error(
                        f"StopMonitor: {symbol} scale-out DISARMED after "
                        f"{watch.scale_fail_count} consecutive leg-resize failures "
                        f"(last: {e}) — runner keeps full size, in-engine stop "
                        f"still protects the position"
                    )
                    watch.scale_qty = 0
                return False
        try:
            result = client.submit_limit_sell_order(
                symbol=symbol,
                qty=watch.scale_qty,
                limit_price=round(watch.scale_at_px, 2),
            )
            order_id = (result or {}).get('id', '') or ''
            if not order_id:
                raise RuntimeError("empty order id from submit")
        except Exception as e:
            logger.warning(
                f"StopMonitor: {symbol} scale-out limit submit FAILED: {e} — "
                f"compensating: restoring safety-leg qty to {watch.shares} "
                f"(P0-5.2)"
            )
            self._restore_scale_legs(symbol, watch, client, resized, shrunk)
            watch.scale_fail_count += 1   # D1: submit failures count like resize failures
            if watch.scale_fail_count >= _SCALE_MAX_FAILS:
                logger.error(
                    f"StopMonitor: {symbol} scale-out DISARMED after {watch.scale_fail_count} "
                    f"consecutive failures (last submit: {e}) — runner keeps full size, "
                    f"in-engine stop still protects the position")
                watch.scale_qty = 0
            return False
        watch.scale_order_id = order_id
        watch.scale_fail_count = 0
        logger.info(
            f"StopMonitor: {symbol} SCALE OUT submitted — {watch.scale_qty}sh "
            f"limit ${watch.scale_at_px:.2f} order={order_id[:8]} "
            f"(runner {runner_qty}sh keeps stop ${watch.stop_price:.2f}); "
            f"fill polled async"
        )
        return True

    def _restore_scale_legs(self, symbol: str, watch: WatchEntry, client,
                            resized: list, shrunk: Optional[list] = None) -> None:
        """P0-5.2 compensation: put successfully-resized legs back to full
        position qty after a downstream failure. Every failure path logs —
        a leg left at runner qty under-covers the position (the client-side
        stop still covers the WHOLE position, so this only degrades the
        crash safety net, loudly).

        `shrunk` (2026-12-04): extra stops shrunk/cancelled by _scale_free_extras are put back --
        re-replaced to the recorded qty, or re-placed as a stop at watch.stop_price when cancelled."""
        for kind, cur_id, orig_qty, cancelled in (shrunk or []):
            reg = self._coverage_placed_ids if kind == 'cov' else self._extra_reg()
            try:
                if cancelled:
                    res = client.submit_stop_sell_order(symbol, orig_qty, watch.stop_price)
                else:
                    res = client.replace_order_qty(cur_id, orig_qty)
                new_id = (res or {}).get('id') or ''
                if new_id:
                    reg.get(symbol, set()).discard(cur_id)
                    reg.setdefault(symbol, set()).add(new_id)
                logger.warning(f"StopMonitor: {symbol} scale-out compensation — extra stop restored to "
                               f"qty={orig_qty} (id {new_id[:8] or '?'})")
            except Exception as e:
                logger.error(f"StopMonitor: {symbol} scale-out compensation FAILED for extra stop "
                             f"{cur_id[:8]}: {e} — {orig_qty}sh uncovered until exit coverage repairs")
        for attr, _orig_id in resized:
            cur_id = getattr(watch, attr, '')
            if not cur_id:
                continue
            try:
                res = client.replace_order_qty(cur_id, watch.shares)
                new_id = (res or {}).get('id') or ''
                if new_id:
                    setattr(watch, attr, new_id)
                logger.warning(
                    f"StopMonitor: {symbol} scale-out compensation — {attr} "
                    f"restored to qty={watch.shares} (id {new_id[:8] or '?'})"
                )
            except Exception as e:
                logger.error(
                    f"StopMonitor: {symbol} scale-out compensation FAILED "
                    f"for {attr} ({cur_id[:8]}): {e} — safety leg covers "
                    f"only the runner qty until the next exit; client-side "
                    f"stop still covers the full position"
                )

    def _execute_scale_out_sync(self, symbol: str, watch: WatchEntry) -> bool:
        """Trigger-side wrapper: hold _exit_in_progress ONLY across the
        submission REST calls (never across a fill wait — P0-5.1), then
        release. Used directly by the poll loop; the WS path wraps it in
        run_in_executor via _execute_scale_out."""
        with self._exit_lock:
            if self._exit_in_progress.get(symbol, False):
                logger.debug(
                    f"StopMonitor: {symbol} scale-out skipped — exit in "
                    f"progress")
                return False
            self._exit_in_progress[symbol] = True
            self._exit_started_at[symbol] = time_mod.time()
        watch.scale_in_flight = True
        try:
            return self._scale_submit_core(symbol, watch)
        except Exception as e:
            logger.error(f"StopMonitor: {symbol} scale-out submission error: {e}")
            return False
        finally:
            watch.scale_in_flight = False
            with self._exit_lock:
                self._exit_in_progress[symbol] = False

    async def _execute_scale_out(self, symbol: str, watch: WatchEntry) -> None:
        """WS-path scale execution: submission in an executor (never blocks
        the event loop), then an async fill-watcher task. After the latch
        clears, an immediate stop re-check runs (P0-5.1) so a collapse
        during the submission window exits promptly."""
        loop = asyncio.get_event_loop()
        ok = await loop.run_in_executor(
            None, self._execute_scale_out_sync, symbol, watch)
        if ok:
            asyncio.ensure_future(self._scale_fill_watcher(symbol))
        # P0-5.1 immediate stop re-check: if price collapsed through the stop
        # while we were submitting, fire the exit now instead of waiting for
        # the next tick.
        with self._watch_lock:
            w = self._watches.get(symbol)
        if w is not None and 0 < w.latest_bid <= w.stop_price:
            reason = (ExitReason.LOCK_STOP.value if w.lock_armed
                      else ExitReason.STOP_LOSS.value)
            logger.info(
                f"StopMonitor: {symbol} post-scale stop re-check — bid "
                f"${w.latest_bid:.2f} <= stop ${w.stop_price:.2f}, firing "
                f"{reason}"
            )
            await self._execute_stop_exit(symbol, w.latest_bid, w, reason)

    async def _scale_fill_watcher(self, symbol: str) -> None:
        """Async fill poll for a resting scale order (WS mode). Bounded by
        construction: ends when the order reaches a terminal state, the
        watch disappears (final exit adopted it), or the monitor stops."""
        while self._running:
            with self._watch_lock:
                watch = self._watches.get(symbol)
            if watch is None or watch.scale_done or not watch.scale_order_id:
                return
            loop = asyncio.get_event_loop()
            try:
                status = await loop.run_in_executor(
                    None, self._check_scale_fill_once, symbol)
            except Exception as e:
                logger.warning(
                    f"StopMonitor: {symbol} scale fill watcher error: {e}")
                status = 'error'
            if status not in ('resting', 'error'):
                return
            await asyncio.sleep(self._SCALE_FILL_POLL_INTERVAL_S)

    def _check_scale_fill_once(self, symbol: str) -> str:
        """One synchronous fill check on the resting scale order.

        Returns 'resting' | 'filled' | 'partial_adopted' | 'aborted' |
        'gone' | 'error'. Terminal fills book via _book_scale_fill (the
        single idempotent booking latch). A cancelled/rejected order with
        zero fill clears scale_order_id so a later touch can retry."""
        with self._watch_lock:
            watch = self._watches.get(symbol)
        if watch is None or not watch.scale_order_id or watch.scale_done:
            return 'gone'
        client = self._client_for(watch.strategy)
        try:
            o = client.get_order(watch.scale_order_id)
        except Exception as e:
            logger.warning(
                f"StopMonitor: {symbol} scale order poll failed: {e}")
            return 'error'
        status = str((o or {}).get('status', '')).lower()
        try:
            filled_qty = int(float((o or {}).get('filled_qty') or 0))
        except (TypeError, ValueError):
            filled_qty = 0
        try:
            avg = float((o or {}).get('filled_avg_price') or 0.0)
        except (TypeError, ValueError):
            avg = 0.0
        watch.scale_last_poll_ts = time_mod.time()
        if status == 'filled' and filled_qty > 0:
            self._book_scale_fill(symbol, filled_qty,
                                  avg if avg > 0 else watch.scale_at_px)
            return 'filled'
        if status in ('canceled', 'cancelled', 'rejected', 'expired',
                      'done_for_day'):
            if filled_qty > 0:
                # Partial fill then terminal cancel — book what filled
                # (P0-5.4 class: those shares must not be booked nowhere).
                logger.warning(
                    f"StopMonitor: {symbol} scale order {status} with "
                    f"partial fill {filled_qty}sh — booking the partial leg"
                )
                self._book_scale_fill(symbol, filled_qty,
                                      avg if avg > 0 else watch.scale_at_px)
                return 'partial_adopted'
            logger.warning(
                f"StopMonitor: {symbol} scale order {status} unfilled — "
                f"clearing; a later touch of ${watch.scale_at_px:.2f} may "
                f"retry"
            )
            watch.scale_order_id = ''
            return 'aborted'
        return 'resting'

    def _book_scale_fill(self, symbol: str, filled_qty: int,
                         avg_price: float) -> bool:
        """Book a (partial or full) scale fill: reduce watch shares to the
        runner, latch scale_done, emit the scale event for the engine's DB
        branch (P0-2: the engine must NOT close the row on this event).

        Idempotent: the scale_done latch under _watch_lock guarantees a
        racing fill-watcher + exit-path adoption book the leg exactly once.
        """
        with self._watch_lock:
            watch = self._watches.get(symbol)
            if watch is None:
                logger.warning(
                    f"StopMonitor: {symbol} scale fill to book but watch "
                    f"gone — leg may be unbooked; reconciler will see the "
                    f"broker qty")
                return False
            if watch.scale_done:
                return False   # already booked by the other racer
            watch.scale_done = True
            watch.scale_order_id = ''
            sold = min(filled_qty, watch.shares)
            if sold < filled_qty:
                logger.error(
                    f"StopMonitor: {symbol} scale fill {filled_qty}sh exceeds "
                    f"watch shares {watch.shares} — clamping (state drift)")
            watch.shares -= sold
            trade_db_id = watch.trade_db_id
            strategy = watch.strategy
            scale_at_px = watch.scale_at_px
            runner = watch.shares
        logger.info(
            f"StopMonitor: {symbol} SCALE OUT FILLED — {sold}sh @ "
            f"${avg_price:.4f} (level ${scale_at_px:.2f}); runner {runner}sh "
            f"keeps stop"
        )
        self._exit_events.put(StopExitEvent(
            symbol=symbol,
            stop_price=0.0,             # not a stop exit
            exit_price=avg_price,
            shares=sold,
            order_id='',
            exit_reason=ExitReason.SCALE_OUT.value,
            trade_db_id=trade_db_id,
            submitted_at=time_mod.time(),
            pricing_method='scale_limit',
            filled_qty=sold,
            exit_limit_price=scale_at_px,
            strategy=strategy,
            confirmed=True,
        ))
        return True

    def adopt_resting_scale(self, symbol: str) -> None:
        """Cancel-confirm-or-adopt a resting scale order before a full exit
        (P0-5.4). Public sync entry — used by the engine's force-close and
        by _execute_stop_exit after its bulk-cancel. Cancels the order
        (no-op if the bulk-cancel already did), then books any filled qty
        so the final row's runner math is right."""
        with self._watch_lock:
            watch = self._watches.get(symbol)
        if watch is None or not watch.scale_order_id or watch.scale_done:
            return
        client = self._client_for(watch.strategy)
        order_id = watch.scale_order_id
        try:
            client.cancel_order(order_id)
        except Exception as e:
            logger.debug(
                f"StopMonitor: {symbol} scale cancel ({order_id[:8]}) — "
                f"{e} (may already be terminal)")
        try:
            o = client.get_order(order_id)
            status = str((o or {}).get('status', '')).lower()
            filled_qty = int(float((o or {}).get('filled_qty') or 0))
            avg = float((o or {}).get('filled_avg_price') or 0.0)
        except Exception as e:
            logger.warning(
                f"StopMonitor: {symbol} scale adopt query failed: {e} — "
                f"broker-qty reconciliation in the exit path covers the "
                f"share count; scale columns may lag until reconcile")
            watch.scale_order_id = ''
            return
        if filled_qty > 0:
            logger.info(
                f"StopMonitor: {symbol} adopt_resting_scale — order "
                f"{order_id[:8]} {status} with {filled_qty}sh filled; "
                f"booking before final exit")
            self._book_scale_fill(symbol, filled_qty,
                                  avg if avg > 0 else watch.scale_at_px)
        else:
            watch.scale_order_id = ''

    # ------------------------------------------------------------------
    # Passive quote monitoring for pending buy-stop orders
    # ------------------------------------------------------------------

    def add_quote_watch(
        self,
        symbol: str,
        submit_bid: float = 0.0,
        submit_ask: float = 0.0,
        submit_bid_size: int = 0,
        submit_ask_size: int = 0,
    ) -> None:
        """
        Start passively monitoring quotes for a pending buy-stop order.

        Called from main thread when a buy-stop is submitted. Subscribes to
        quotes via the SIP WebSocket to track NBBO + OFI while the order is
        pending. No trading actions taken — data collection only.

        Args:
            symbol: Stock symbol
            submit_bid: NBBO bid at submission time
            submit_ask: NBBO ask at submission time
            submit_bid_size: Bid depth at submission time
            submit_ask_size: Ask depth at submission time
        """
        entry = QuoteWatch(
            symbol=symbol,
            submitted_at=time_mod.time(),
            submit_bid=submit_bid,
            submit_ask=submit_ask,
            submit_bid_size=submit_bid_size,
            submit_ask_size=submit_ask_size,
            latest_bid=submit_bid,
            latest_ask=submit_ask,
            latest_bid_size=submit_bid_size,
            latest_ask_size=submit_ask_size,
        )
        with self._watch_lock:
            self._quote_watches[symbol] = entry
            already_subscribed = symbol in self._watches

        # Subscribe only if StopMonitor isn't already watching this symbol
        if not already_subscribed and self._loop and self._stream and self._running:
            asyncio.run_coroutine_threadsafe(
                self._subscribe_symbol(symbol), self._loop
            )

        logger.info(
            f"StopMonitor: quote-watch {symbol} — "
            f"bid=${submit_bid:.2f} ask=${submit_ask:.2f} "
            f"depth={submit_bid_size}×{submit_ask_size}"
        )

    def remove_quote_watch(self, symbol: str) -> None:
        """
        Stop passively monitoring quotes for a symbol.

        Called from main thread when buy-stop fills, is cancelled, or expires.
        Only unsubscribes from WebSocket if StopMonitor isn't also watching.
        """
        with self._watch_lock:
            removed = self._quote_watches.pop(symbol, None)
            has_stop_watch = symbol in self._watches

        if removed and not has_stop_watch:
            if self._loop and self._stream and self._running:
                asyncio.run_coroutine_threadsafe(
                    self._unsubscribe_symbol(symbol), self._loop
                )
        if removed:
            logger.debug(f"StopMonitor: removed quote-watch for {symbol}")

    def get_quote_watch_snapshot(self, symbol: str) -> Optional[Dict]:
        """
        Return a thread-safe snapshot of a QuoteWatch's fields.

        Called from main thread at fill time to capture entry microstructure.

        Args:
            symbol: Stock symbol

        Returns:
            Dict with quote watch fields, or None if not watched
        """
        with self._watch_lock:
            qw = self._quote_watches.get(symbol)
            if not qw:
                return None
            return {
                'submit_bid': qw.submit_bid,
                'submit_ask': qw.submit_ask,
                'submit_bid_size': qw.submit_bid_size,
                'submit_ask_size': qw.submit_ask_size,
                'latest_bid': qw.latest_bid,
                'latest_ask': qw.latest_ask,
                'latest_bid_size': qw.latest_bid_size,
                'latest_ask_size': qw.latest_ask_size,
                'ofi_cumulative': qw.ofi_cumulative,
                'submitted_at': qw.submitted_at,
            }

    def drain_exit_events(self, strategy: Optional[str] = None) -> List[StopExitEvent]:
        """
        Drain pending exit events from the queue.

        Called from main thread each monitoring cycle. In the unified trader
        process, BOTH strategies drain the same queue, so each must pass its
        own `strategy` tag. Events for OTHER strategies are preserved (requeued)
        so the owning engine still sees them on its next drain.

        Args:
            strategy: optional strategy name ('bull_flag' | 'macd_wave'). If None,
                      drain everything regardless of tag (legacy behavior, tests).

        Returns:
            List of StopExitEvent objects matching `strategy` (or all, if None).
        """
        mine: List[StopExitEvent] = []
        others: List[StopExitEvent] = []
        while True:
            try:
                event = self._exit_events.get_nowait()
            except queue.Empty:
                break
            ev_strategy = getattr(event, 'strategy', 'bull_flag') or 'bull_flag'
            if strategy is None or ev_strategy == strategy:
                mine.append(event)
            else:
                others.append(event)
        # Re-queue events that don't belong to this caller's strategy so the
        # owning engine picks them up on its own drain. Ordering across
        # strategies is not meaningful (each engine processes its own chain).
        for ev in others:
            self._exit_events.put(ev)
        return mine

    def update_stop(self, symbol: str, new_stop_price: float) -> bool:
        """
        Update the stop price for a watched symbol. Only moves stop UP.

        Args:
            symbol: Stock symbol
            new_stop_price: New stop price (ignored if lower than current)

        Returns:
            True if stop was updated, False if not found or not higher
        """
        with self._watch_lock:
            watch = self._watches.get(symbol)
            if watch and new_stop_price > watch.stop_price:
                old = watch.stop_price
                watch.stop_price = new_stop_price
                logger.info(
                    f"StopMonitor: {symbol} stop updated "
                    f"${old:.2f} → ${new_stop_price:.2f}"
                )
                return True
        return False

    @property
    def watched_symbols(self) -> List[str]:
        """All currently watched symbols, regardless of which strategy added
        them. Callers in a multi-strategy context should prefer
        `watched_symbols_for(strategy)` to avoid processing other
        strategies' positions (e.g. bull flag's exhaustion-exit logic
        trying to sell an ORB-owned symbol on the main account — the
        2026-04-24 SMCX bug)."""
        with self._watch_lock:
            return list(self._watches.keys())

    def pending_profit_partials(self, strategy: str) -> List[str]:
        """Symbols whose profit partial is armed, not yet taken, and whose
        closed-bar high (highest_since_entry) has reached the level —
        the live twin of the BT `profit_partial_fires(bar_high, level)`
        check (trading/bf_profit_partial.py). The engine executes them."""
        from trading.bf_profit_partial import profit_partial_fires
        out: List[str] = []
        with self._watch_lock:
            for sym, w in self._watches.items():
                if (w.strategy == strategy and w.pp_level > 0 and not w.pp_taken
                        and not w.exhaustion_partial_taken
                        # entry bar excluded on both sides (trading/bf_trail.py):
                        # the tick path raises highest_since_entry inside the
                        # fill minute; BT's walk starts at entry+1.
                        and not (w.skip_exits_until_ts > 0
                                 and self._last_data_ts < w.skip_exits_until_ts)
                        and profit_partial_fires(w.highest_since_entry, w.pp_level)):
                    out.append(sym)
        return out

    def arm_profit_partial(self, symbol: str, r_multiple: float) -> float:
        """Set the watch's profit-partial level from the SAME R baseline the
        trail uses (r_baseline_and_unit via r_basis). Returns the level (0 = off)."""
        from trading.bf_profit_partial import partial_level
        with self._watch_lock:
            w = self._watches.get(symbol)
            if not w or r_multiple <= 0:
                return 0.0
            r_baseline, r_unit = self._r_baseline_and_unit(w)
            if r_unit <= 0:
                logger.warning(f"StopMonitor: {symbol} profit partial NOT armed — R unit <= 0")
                return 0.0
            w.pp_level = partial_level(r_baseline, r_unit, r_multiple)
            logger.info(f"StopMonitor: {symbol} profit partial armed at ${w.pp_level:.2f} "
                        f"(+{r_multiple}R on {w.r_basis}-R, {w.pp_fraction:.0%})")
            return w.pp_level

    def mark_profit_partial_shadow(self, symbol: str) -> None:
        """Shadow mode: record that the partial WOULD have fired (once), no order."""
        with self._watch_lock:
            w = self._watches.get(symbol)
            if w:
                w.pp_taken = True

    def watched_symbols_for(self, strategy: str) -> List[str]:
        """Currently watched symbols whose WatchEntry was tagged with the
        given strategy. Use this in any per-strategy loop that iterates
        over positions — otherwise a handler added by one strategy will
        see and act on symbols owned by another.
        """
        with self._watch_lock:
            return [s for s, w in self._watches.items()
                    if w.strategy == strategy]

    def get_watch_snapshot(self, symbol: str) -> Optional[Dict]:
        """
        Return a thread-safe dict copy of a WatchEntry's fields.

        Called from main thread (TradingEngine) to check R-gain and
        whether exhaustion partial was already taken.

        Args:
            symbol: Stock symbol

        Returns:
            Dict with watch fields, or None if not watched
        """
        with self._watch_lock:
            w = self._watches.get(symbol)
            if not w:
                return None
            return {
                'entry_price': w.entry_price,
                'risk_per_share': w.risk_per_share,
                'highest_since_entry': w.highest_since_entry,
                'shares': w.shares,
                'exhaustion_partial_taken': w.exhaustion_partial_taken,
                'pp_taken': w.pp_taken,
                'trade_db_id': w.trade_db_id,
                'stop_price': w.stop_price,
                'trail_r': w.trail_r,
                'trailing_active': w.trailing_active,
                'latest_bid': w.latest_bid,
                'latest_ask': w.latest_ask,
                'latest_bid_size': w.latest_bid_size,
                'latest_ask_size': w.latest_ask_size,
                'latest_quote_ts': w.latest_quote_ts,
                'ofi_cumulative': w.ofi_cumulative,
                # ORB winner-stack scale-out state (2026-08-22)
                'scale_at_px': w.scale_at_px,
                'scale_qty': w.scale_qty,
                'scale_done': w.scale_done,
                'scale_order_id': w.scale_order_id,
                'sl_leg_id': w.sl_leg_id,
                'tp_leg_id': w.tp_leg_id,
            }

    def execute_partial_exit(
        self,
        symbol: str,
        fraction: float,
        tighter_trail_r: float,
        reason: str = 'exhaustion_partial',
    ) -> Optional['StopExitEvent']:
        """
        Execute a partial exit: sell fraction of shares, tighten trail.
        reason='exhaustion_partial' (legacy) or 'profit_partial' (2026-09-06,
        trading/bf_profit_partial.py — moves the stop to breakeven after the fill).

        Thread-safe: reads watch under lock, releases for API call,
        re-acquires to update state.

        Called from main thread (TradingEngine._check_exhaustion_exits).

        Args:
            symbol: Stock symbol
            fraction: Fraction of shares to sell (e.g. 0.5)
            tighter_trail_r: New trail distance in R units for remainder

        Returns:
            StopExitEvent for the partial sell, or None on failure
        """
        # Step 1: Read watch state under lock + block concurrent stop exits.
        # CRITICAL: Set _exit_in_progress to prevent _execute_stop_exit from
        # firing on the WS thread while we hold an open partial sell order.
        # Without this, a simultaneous trail stop + partial sell = double sell = SHORT.
        with self._exit_lock:
            if self._exit_in_progress.get(symbol, False):
                logger.debug(
                    f"StopMonitor: {symbol} exit already in progress, skipping partial"
                )
                return None
            self._exit_in_progress[symbol] = True
            self._exit_started_at[symbol] = time_mod.time()

        with self._watch_lock:
            watch = self._watches.get(symbol)
            if not watch:
                logger.warning(
                    f"StopMonitor: execute_partial_exit({symbol}) — not watched"
                )
                with self._exit_lock:
                    self._exit_in_progress[symbol] = False
                return None
            if watch.exhaustion_partial_taken or watch.pp_taken:
                logger.debug(
                    f"StopMonitor: {symbol} a partial was already taken (one per trade)"
                )
                with self._exit_lock:
                    self._exit_in_progress[symbol] = False
                return None
            sell_shares = int(watch.shares * fraction)
            if sell_shares < 1:
                logger.warning(
                    f"StopMonitor: {symbol} partial shares < 1 "
                    f"({watch.shares} × {fraction})"
                )
                with self._exit_lock:
                    self._exit_in_progress[symbol] = False
                return None
            entry_price = watch.entry_price
            risk_per_share = watch.risk_per_share
            highest = watch.highest_since_entry
            trade_db_id = watch.trade_db_id

        # NOTE: We intentionally keep the safety-net SL ALIVE during partial sell.
        # The SL is at 5% below entry (~$4.75 on $5) while exhaustion fires at +3R
        # (~$6.50). Zero overlap risk in normal conditions.
        #
        # In a flash crash during the 30s wait:
        # - Partial sell limit (near $6.50) won't fill → we cancel it → no state change
        # - SL fires for full qty → closes everything → position safe
        # - If partial DID fill first (500), SL fires for remaining (Alpaca caps at position)
        #
        # After confirmed fill: replace SL qty to match remaining shares.
        # This eliminates the 30s naked window and SL-restore-on-cancelled-ID bugs.

        # Step 2: API call outside lock — get quote and submit sell
        exit_price = 0.0
        order_id = ""
        try:
            # Quote-based pricing: try NBBO, fall back to fixed offset
            quote = self._fetch_quote_for_exit(symbol)
            if quote:
                bid = quote.get('bid_price', 0.0)
                ask = quote.get('ask_price', 0.0)
                # D3 FIX 5: a partial that fires on an exhaustion candle is
                # selling into a reversal — it is an urgent exit, so it
                # never rests at or above the bid.
                limit_price, pricing_method = self.compute_limit_price_from_quote(
                    bid, ask, urgent=True)
                if limit_price <= 0:
                    limit_price = self.compute_limit_price(highest)
                    pricing_method = 'fixed_offset'
                else:
                    logger.info(
                        f"StopMonitor: {symbol} partial quote pricing — "
                        f"bid=${bid:.2f} ask=${ask:.2f} → ${limit_price:.2f} ({pricing_method})"
                    )
            else:
                limit_price = self.compute_limit_price(highest)
                pricing_method = 'fixed_offset'

            result = self._alpaca.submit_limit_sell_order(
                symbol=symbol,
                qty=sell_shares,
                limit_price=limit_price,
            )
            order_id = result.get("id", "")
            exit_price = limit_price
            logger.info(
                f"StopMonitor: {symbol} EXHAUSTION partial sell — "
                f"{sell_shares}sh @ limit ${limit_price:.2f} ({pricing_method}), "
                f"order={order_id}"
            )
        except Exception as e:
            logger.error(
                f"StopMonitor: {symbol} exhaustion partial sell FAILED: {e}"
            )
            with self._exit_lock:
                self._exit_in_progress[symbol] = False
            return None

        # Step 3: Wait for fill confirmation before updating state.
        # Without fill confirmation, StopMonitor would track reduced shares
        # while the full position still exists → orphaned shares on trail exit.
        actual_fill = None
        deadline = time_mod.time() + 30
        while time_mod.time() < deadline:
            time_mod.sleep(self._PARTIAL_FILL_POLL_S)
            try:
                order_status = self._alpaca.get_order(order_id)
                status = order_status.get('status', '')
                if status == 'filled':
                    actual_fill = order_status.get('filled_avg_price') or exit_price
                    logger.info(
                        f"StopMonitor: {symbol} partial sell FILLED at "
                        f"${actual_fill:.2f}"
                    )
                    break
                elif status == 'partially_filled':
                    # Some shares filled, cancel remainder and handle partial
                    logger.warning(
                        f"StopMonitor: {symbol} partial sell PARTIALLY filled — "
                        f"cancelling remainder"
                    )
                    try:
                        self._alpaca.cancel_order(order_id)
                    except Exception:
                        pass
                    actual_fill = order_status.get('filled_avg_price') or exit_price
                    break
                elif status in ('cancelled', 'expired', 'rejected'):
                    logger.warning(
                        f"StopMonitor: {symbol} partial sell {status} "
                        f"— aborting exhaustion exit"
                    )
                    with self._exit_lock:
                        self._exit_in_progress[symbol] = False
                    return None
            except Exception:
                pass

        if actual_fill is None:
            # Timeout — cancel and abort (don't update state)
            logger.warning(
                f"StopMonitor: {symbol} partial sell UNFILLED after 30s — "
                f"cancelling, keeping full position"
            )
            try:
                self._alpaca.cancel_order(order_id)
                # Check one more time (race with fill)
                order_status = self._alpaca.get_order(order_id)
                if order_status.get('status') == 'filled':
                    actual_fill = order_status.get('filled_avg_price') or exit_price
                    logger.info(
                        f"StopMonitor: {symbol} partial filled during cancel at "
                        f"${actual_fill:.2f}"
                    )
                else:
                    with self._exit_lock:
                        self._exit_in_progress[symbol] = False
                    return None
            except Exception:
                with self._exit_lock:
                    self._exit_in_progress[symbol] = False
                return None

        # Step 3b: Verify filled_qty matches sell_shares — handle partial-of-partial
        # close_shortfall_only=True: only sell the shortfall, keep remainder for trail
        actual_filled_qty, verified_fill_price = self._verify_fill_qty(
            symbol, order_id, sell_shares, close_shortfall_only=True
        )
        if actual_filled_qty <= 0:
            logger.error(
                f"StopMonitor: {symbol} partial sell fill verification failed"
            )
            with self._exit_lock:
                self._exit_in_progress[symbol] = False
            return None

        if actual_filled_qty != sell_shares:
            logger.warning(
                f"StopMonitor: {symbol} partial-of-partial: "
                f"wanted {sell_shares}, got {actual_filled_qty} "
                f"(emergency close handled remaining)"
            )
            sell_shares = actual_filled_qty

        exit_price = verified_fill_price if verified_fill_price > 0 else actual_fill

        # Step 4: Fill confirmed — NOW update watch state
        remaining = 0
        sl_leg_id = ""
        with self._watch_lock:
            watch = self._watches.get(symbol)
            if not watch:
                logger.warning(
                    f"StopMonitor: {symbol} removed during partial exit"
                )
                with self._exit_lock:
                    self._exit_in_progress[symbol] = False
                return None

            remaining = watch.shares - sell_shares
            watch.shares = remaining
            watch.exhaustion_partial_taken = True   # one partial per trade
            watch.trail_r = tighter_trail_r
            sl_leg_id = watch.sl_leg_id
            watch_strategy = watch.strategy
            if reason == 'profit_partial':
                # Shared spec (trading/bf_profit_partial.py): stop → the fill
                # price (true breakeven) on the remainder, never lowered.
                watch.pp_taken = True
                if watch.pp_breakeven and watch.entry_price > watch.stop_price:
                    logger.info(
                        f"StopMonitor: {symbol} PROFIT PARTIAL {sell_shares}sh — stop "
                        f"${watch.stop_price:.2f} → breakeven ${watch.entry_price:.2f}, "
                        f"remaining {remaining}sh"
                    )
                    watch.stop_price = watch.entry_price

            # Ratchet stop with tighter trail
            if risk_per_share > 0:
                new_stop = highest - risk_per_share * tighter_trail_r
                if new_stop > watch.stop_price:
                    old_stop = watch.stop_price
                    watch.stop_price = new_stop
                    logger.info(
                        f"StopMonitor: {symbol} trail tightened "
                        f"{tighter_trail_r}R — stop ${old_stop:.2f} → "
                        f"${new_stop:.2f}, remaining {remaining}sh"
                    )

        # Step 5: Update safety-net SL leg qty on Alpaca to match remaining shares.
        # Without this, a crash/gap-down would trigger the SL for the original full
        # qty, potentially shorting us or leaving a rejected order.
        if sl_leg_id and remaining > 0:
            try:
                self._alpaca.replace_order_qty(sl_leg_id, remaining)
                logger.info(
                    f"StopMonitor: {symbol} safety-net SL qty updated "
                    f"to {remaining} shares"
                )
            except Exception as e:
                logger.warning(
                    f"StopMonitor: {symbol} failed to update SL qty: {e} — "
                    f"SL leg may still be for original qty"
                )

        # Step 6: Clear exit-in-progress and emit event
        with self._exit_lock:
            self._exit_in_progress[symbol] = False

        event = StopExitEvent(
            symbol=symbol,
            stop_price=0.0,  # Not a stop exit — a partial
            exit_price=exit_price,
            shares=sell_shares,
            order_id=order_id,
            exit_reason=(ExitReason.PROFIT_PARTIAL.value if reason == 'profit_partial'
                         else ExitReason.EXHAUSTION_PARTIAL.value),
            trade_db_id=trade_db_id,
            submitted_at=time_mod.time(),
            pricing_method=pricing_method,
            filled_qty=sell_shares,  # verified by _verify_fill_qty
            strategy=watch_strategy,
        )
        self._exit_events.put(event)
        return event

    def compute_limit_price(
        self,
        current_price: float,
        ask: Optional[float] = None,
    ) -> float:
        """
        Compute the marketable limit sell price.

        Two paths:

        1. Spread-aware (ask is not None and ask > current_price):
           offset = max(exit_min_offset, spread × exit_spread_offset_factor)
           limit = round(current_price - offset, 2)

           This is the default for stop-loss exits where we have a fresh
           NBBO quote. With tight 3¢ spreads (FABC 2026-06-09) the legacy
           fixed-$0.03 offset placed the limit a full spread below bid;
           the spread-aware path caps the buffer near the actual spread.

        2. Legacy fixed/pct (ask is None, ask<=current_price, or zero/neg ask):
           offset = max(marketable_limit_offset, current_price × pct)
           limit  = round(current_price - offset, 2)

           Preserved for force-exit overrides + REST-failure last resorts
           where we don't have a trusted ask. An inverted quote (ask < bid)
           is treated as untrusted and falls back to legacy with a WARNING.

        Args:
            current_price: Treated as the bid in the spread-aware path; the
                last trade or stop-trigger price in the legacy path.
            ask: Current NBBO ask. None = use legacy formula.

        Returns:
            Limit price for the sell order (floored at $0.01).
        """
        if ask is not None:
            try:
                ask_f = float(ask)
            except (TypeError, ValueError):
                ask_f = 0.0
            if ask_f > 0 and ask_f < current_price:
                logger.warning(
                    f"compute_limit_price: inverted quote bid={current_price:.4f} "
                    f"ask={ask_f:.4f} — falling back to legacy fixed/pct formula"
                )
            elif ask_f > current_price:
                spread = ask_f - current_price
                offset = max(
                    self._exit_min_offset,
                    spread * self._exit_spread_offset_factor,
                )
                limit_price = round(current_price - offset, 2)
                return max(limit_price, 0.01)
            # else: ask_f <= 0 or ask_f == current_price (zero spread) — fall
            # through to legacy formula below.

        fixed_offset = self._marketable_limit_offset
        pct_offset = current_price * self._marketable_limit_offset_pct
        offset = max(fixed_offset, pct_offset)
        limit_price = round(current_price - offset, 2)
        return max(limit_price, 0.01)  # floor at $0.01

    @staticmethod
    def compute_limit_price_from_quote(
        bid: float, ask: float,
        ofi: float = 0.0,
        shares: int = 0,
        bid_size: int = 0,
        urgent: bool = True,
    ) -> tuple:
        """
        Compute limit sell price from current NBBO quote using spread tiers,
        with OFI and size-awareness for urgent exits.

        D3 FIX 5 (REPORT.md §M5). The tight and medium tiers price AT or
        ABOVE the bid — a NON-marketable sell limit. EEIQ 2026-03-26 was
        priced by the tight tier: bid 7.67 / ask 7.72 -> limit **$7.70,
        three cents ABOVE the bid**, on a stock printing an 8.8% range in
        its own entry minute. It sat 38.5 s and the position (9,375 sh,
        $75K notional on a $50K account) was market-closed at 7.6552.

        `urgent` (DEFAULT TRUE) makes those tiers unreachable: an exit that
        is happening because price went against us never rests above the
        bid. Pass `urgent=False` only from a path that is genuinely willing
        to wait for a better print — no production caller does today, and
        adding one is a decision, not an accident.

        Spread tiers (base pricing, `urgent=False` only):
        - Tight spread (<$0.05): sell at midpoint — liquid, saves vs fixed offset
        - Medium spread ($0.05-$0.15): sell at bid + $0.01 — fast fill, minimal give
        - Wide spread (>$0.15): sell at bid — take what's available on illiquid

        OFI override (selling pressure detection):
        - OFI < -1000: use bid (skip midpoint — sellers dominating, bid dropping)
        - OFI < -3000: use bid - $0.01 (urgent exit, accept walking the book)

        Size override (thin book detection):
        - shares > 5× bid_size: use bid (we'll walk the book regardless)

        Args:
            bid: Current best bid price
            ask: Current best ask price
            ofi: Order Flow Imbalance (negative = selling pressure)
            shares: Number of shares to sell
            bid_size: Depth at top of bid book
            urgent: True (default) = this is an exit that must fill; the
                midpoint / bid+1c tiers are skipped and the limit rests AT
                the bid ('quote_urgent'). False = the legacy spread tiers.

        Returns:
            Tuple of (limit_price, pricing_method) where pricing_method is
            'quote_urgent', 'quote_tight', 'quote_medium', 'quote_wide',
            'ofi_urgent', 'ofi_aggressive', or 'size_aggressive'.
            Returns (0.0, 'invalid') if quote data is invalid.
        """
        if bid <= 0 or ask <= 0 or ask < bid:
            return (0.0, 'invalid')

        spread = ask - bid

        # OFI override: heavy selling pressure → hit bid or lower
        if ofi < -3000:
            limit = round(bid - 0.01, 2)
            method = 'ofi_urgent'
        elif ofi < -1000:
            limit = round(bid, 2)
            method = 'ofi_aggressive'
        # Size override: we'd walk the book anyway
        elif bid_size > 0 and shares > 5 * bid_size:
            limit = round(bid, 2)
            method = 'size_aggressive'
        # D3 FIX 5: an urgent exit never rests at or above the bid.
        elif urgent:
            limit = round(bid, 2)
            method = 'quote_urgent'
        # Normal spread tiers (non-urgent callers only)
        elif spread < 0.05:
            limit = round((bid + ask) / 2, 2)
            method = 'quote_tight'
        elif spread <= 0.15:
            limit = round(bid + 0.01, 2)
            method = 'quote_medium'
        else:
            limit = round(bid, 2)
            method = 'quote_wide'

        return (max(limit, 0.01), method)

    def _verify_fill_qty(
        self, symbol: str, order_id: str, expected_qty: int,
        close_shortfall_only: bool = False,
        client=None,
    ) -> tuple:
        """
        Verify an order's filled_qty matches expected. Handle partial fills.

        If partial fill detected, sells the shortfall shares to complete
        the intended quantity.

        Args:
            symbol: Stock symbol
            order_id: Order to check
            expected_qty: How many shares we expected to fill
            close_shortfall_only: If True, only sell the shortfall qty
                (not the entire position). Used for exhaustion partials
                where we want to keep the remainder for trailing stop.
            client: AlpacaClient to place the remainder through. Defaults
                to `self._alpaca`. D3 FIX 3 added it because the stop-exit
                path routes orders per strategy (`_client_for`) — closing
                an ORB remainder through the bull-flag account would be a
                wrong-account order, not just wrong telemetry.

        Returns:
            Tuple of (total_filled_qty, avg_fill_price) after handling
            any partial fill remainder. (0, 0.0) if unable to determine.
        """
        cl = client if client is not None else self._alpaca
        try:
            order = cl.get_order(order_id)
            filled_qty = int(order.get('filled_qty', 0) or 0)
            fill_price = float(order.get('filled_avg_price', 0) or 0)

            if filled_qty <= 0:
                logger.warning(
                    f"StopMonitor: {symbol} filled_qty=0 — "
                    f"using expected_qty={expected_qty} as fallback"
                )
                return (expected_qty, fill_price)

            if filled_qty == expected_qty:
                return (filled_qty, fill_price)

            # PARTIAL FILL — close remaining shares immediately
            remaining = expected_qty - filled_qty
            logger.error(
                f"StopMonitor: {symbol} PARTIAL FILL — "
                f"filled {filled_qty}/{expected_qty}, "
                f"{remaining} shares UNPROTECTED — emergency closing"
            )

            # Verify actual position to use broker as source of truth
            try:
                positions = cl.get_open_positions()
                broker_qty = 0
                for pos in positions:
                    if pos.get('symbol') == symbol:
                        broker_qty = abs(int(float(pos.get('qty', 0))))
                        break

                if broker_qty > 0:
                    # For partial exits, only sell the shortfall — keep remainder
                    # for trailing stop. For full exits, close entire position.
                    sell_qty = remaining if close_shortfall_only else broker_qty
                    if close_shortfall_only:
                        close_result = cl.submit_limit_sell_order(
                            symbol=symbol,
                            qty=min(sell_qty, broker_qty),
                            limit_price=round(fill_price * 0.95, 2),  # aggressive limit
                        )
                    else:
                        close_result = cl.close_position(symbol)
                    close_id = close_result.get('id', '')
                    # Poll for market fill
                    for _ in range(10):
                        time_mod.sleep(0.5)
                        try:
                            close_order = cl.get_order(close_id)
                            if close_order.get('status') == 'filled':
                                close_fill = float(
                                    close_order.get('filled_avg_price', 0) or 0
                                )
                                close_qty = int(
                                    close_order.get('filled_qty', 0) or 0
                                )
                                # Blended fill price
                                total_qty = filled_qty + close_qty
                                if total_qty > 0 and fill_price > 0 and close_fill > 0:
                                    blended = (
                                        fill_price * filled_qty
                                        + close_fill * close_qty
                                    ) / total_qty
                                else:
                                    blended = fill_price
                                logger.info(
                                    f"StopMonitor: {symbol} partial fill resolved — "
                                    f"{filled_qty}@${fill_price:.2f} + "
                                    f"{close_qty}@${close_fill:.2f} = "
                                    f"{total_qty}@${blended:.2f}"
                                )
                                return (total_qty, blended)
                        except Exception:
                            pass

                    logger.error(
                        f"StopMonitor: {symbol} emergency close fill unknown"
                    )
                    return (filled_qty, fill_price)
                else:
                    logger.info(
                        f"StopMonitor: {symbol} position already 0 — "
                        f"partial fill was closed externally"
                    )
                    return (filled_qty, fill_price)

            except Exception as e:
                logger.error(
                    f"StopMonitor: {symbol} emergency close failed: {e} — "
                    f"only {filled_qty}/{expected_qty} filled"
                )
                return (filled_qty, fill_price)

        except Exception as e:
            logger.error(
                f"StopMonitor: {symbol} fill verification failed: {e}"
            )
            return (0, 0.0)

    def _fetch_quote_for_exit(self, symbol: str) -> Optional[Dict]:
        """
        Fetch latest NBBO quote for exit pricing. Returns None on failure.

        Logs a warning on failure — caller falls back to fixed-offset pricing.

        Args:
            symbol: Stock symbol

        Returns:
            Quote dict with bid_price, ask_price, or None
        """
        try:
            return self._alpaca.get_latest_quote(symbol)
        except Exception as e:
            logger.warning(
                f"StopMonitor: {symbol} quote fetch failed: {e} — "
                f"falling back to fixed-offset pricing"
            )
            return None

    # =========================================================================
    # Internal — REST polling mode (paper nodes)
    # =========================================================================

    def _run_polling_loop(self) -> None:
        """REST polling via single get_snapshots() call per cycle. Paper nodes only."""
        import time as time_mod
        logger.info(
            f"StopMonitor: REST polling mode — interval={self._polling_interval}s "
            f"(1 snapshot call per cycle, no WebSocket)"
        )
        self._ws_connected = True  # pretend connected for is_healthy()
        self._last_data_ts = time_mod.time()

        while self._running:
            try:
                with self._watch_lock:
                    watch_symbols = list(self._watches.keys())
                    quote_watch_symbols = list(self._quote_watches.keys())
                all_symbols = list(set(watch_symbols + quote_watch_symbols))

                if not all_symbols:
                    time_mod.sleep(self._polling_interval)
                    self._last_data_ts = time_mod.time()
                    continue

                # Single API call: snapshot returns trade price + bid/ask/sizes
                try:
                    snapshots = self._alpaca.get_snapshots(all_symbols)
                except Exception as e:
                    logger.debug(f"StopMonitor poll: snapshot failed: {e}")
                    time_mod.sleep(self._polling_interval)
                    continue

                self._last_data_ts = time_mod.time()

                # Update quote watches (passive entry monitoring)
                for sym in quote_watch_symbols:
                    snap = snapshots.get(sym)
                    if not snap:
                        continue
                    with self._watch_lock:
                        qw = self._quote_watches.get(sym)
                    if qw:
                        qw.latest_bid = snap.get('bid_price', 0)
                        qw.latest_ask = snap.get('ask_price', 0)
                        qw.latest_bid_size = snap.get('bid_size', 0)
                        qw.latest_ask_size = snap.get('ask_size', 0)

                # Process stop/trail watches
                for sym in watch_symbols:
                    snap = snapshots.get(sym)
                    if not snap:
                        continue
                    with self._watch_lock:
                        watch = self._watches.get(sym)
                    if not watch:
                        continue

                    price = snap.get('latest_price', 0)
                    if price <= 0:
                        continue

                    watch.latest_bid = snap.get('bid_price', 0)
                    watch.latest_ask = snap.get('ask_price', 0)

                    if price > watch.highest_since_entry:
                        watch.highest_since_entry = price

                    # Trail activation
                    if not watch.trailing_active and watch.entry_price > 0:
                        # CORD 5/8 fix: pct trails respect trail_arm_pct.
                        # Legacy (arm_pct=0): arm immediately, as before.
                        # New (arm_pct>0): arm only when high >= entry × (1+arm_pct).
                        if watch.trail_pct > 0:
                            if watch.trail_arm_pct <= 0:
                                watch.trailing_active = True
                            elif self._maybe_arm_pct_trail(watch, watch.highest_since_entry):
                                arm_level = watch.entry_price * (1 + watch.trail_arm_pct)
                                logger.info(
                                    f"StopMonitor poll: {sym} pct trail ARMED — "
                                    f"high=${watch.highest_since_entry:.2f} >= "
                                    f"arm=${arm_level:.2f}"
                                )
                        else:
                            # plan-R: use planned baseline+unit when set
                            _r_base, _r_unit = self._r_baseline_and_unit(watch)
                            risk = _r_unit if _r_unit > 0 else (watch.entry_price * 0.02)
                            if risk > 0:
                                r_gain = (watch.highest_since_entry - _r_base) / risk
                                if r_gain >= watch.activate_at_r:
                                    watch.trailing_active = True
                                    logger.info(f"StopMonitor poll: {sym} trail ACTIVATED +{r_gain:.1f}R")

                    # Ratchet trail. BOBS/ASPN 5/8 fix: pct trails ratchet
                    # stop ONLY on closed bar highs (BT parity). Poll-loop
                    # snapshots are tick-cadence so this branch skips
                    # pct ratcheting; bar handler is the sole source.
                    if watch.trailing_active and watch.trail_pct <= 0:
                        _r_base, _r_unit = self._r_baseline_and_unit(watch)
                        new_stop = watch.highest_since_entry - _r_unit * watch.trail_r
                        if new_stop > watch.stop_price:
                            old = watch.stop_price
                            watch.stop_price = new_stop
                            logger.debug(f"StopMonitor poll: {sym} trail ${old:.2f}→${new_stop:.2f}")

                    # Check stop
                    if price <= watch.stop_price:
                        reason = 'trail_stop' if watch.trailing_active else 'stop_loss'
                        # Experiment D: vol-confirmed trail gate. Only applies
                        # to trail exits with the flag enabled on this watch.
                        if reason == 'trail_stop' and watch.vol_confirmed_trail_enabled:
                            from trading.trail_vol_guard import should_skip_trail_exit_on_low_vol
                            if should_skip_trail_exit_on_low_vol(
                                bar_volume=watch.last_bar_volume,
                                flag_avg_volume=watch.avg_flag_volume,
                                min_vol_ratio=watch.vol_confirmed_trail_min_ratio,
                            ):
                                _bv_disp = (f"{watch.last_bar_volume:,}"
                                            if watch.last_bar_volume is not None else 'None')
                                logger.info(
                                    f"StopMonitor poll: {sym} TRAIL VOL-CONF SKIP "
                                    f"— bar_vol={_bv_disp} < "
                                    f"{watch.vol_confirmed_trail_min_ratio}×"
                                    f"flag_avg={watch.avg_flag_volume:,.0f}"
                                )
                                continue
                        logger.info(f"StopMonitor poll: {sym} {reason} @ ${price:.2f} (stop=${watch.stop_price:.2f})")
                        self._exit_events.put(StopExitEvent(
                            symbol=sym, stop_price=watch.stop_price,
                            exit_price=price, shares=watch.shares,
                            order_id=getattr(watch, 'order_id', ''),
                            exit_reason=reason, trade_db_id=watch.trade_db_id,
                            submitted_at=time_mod.time(), exit_trigger_price=price,
                            exit_quote_bid=watch.latest_bid, exit_quote_ask=watch.latest_ask,
                            exit_quote_bid_size=snap.get('bid_size', 0),
                            exit_quote_ask_size=snap.get('ask_size', 0),
                            pricing_method='poll_snapshot',
                            exit_limit_price=watch.latest_bid,
                            strategy=watch.strategy,
                        ))
                        continue

                    # ORB winner-stack scale-out (poll path) — AFTER the stop
                    # check, same as the tick path. Submission is synchronous
                    # here (no event loop in poll mode); the fill check below
                    # runs on the poll cadence instead of an async watcher.
                    if (watch.scale_at_px > 0 and watch.scale_qty > 0
                            and not watch.scale_done
                            and not watch.scale_in_flight
                            and not watch.scale_order_id
                            and price >= watch.scale_at_px):
                        logger.info(
                            f"StopMonitor poll: {sym} price ${price:.2f} >= "
                            f"scale ${watch.scale_at_px:.2f} — submitting "
                            f"scale-out"
                        )
                        self._execute_scale_out_sync(sym, watch)
                    if (watch.scale_order_id and not watch.scale_done
                            and (time_mod.time() - watch.scale_last_poll_ts
                                 >= self._SCALE_FILL_POLL_INTERVAL_S)):
                        self._check_scale_fill_once(sym)

                time_mod.sleep(self._polling_interval)
            except Exception as e:
                logger.error(f"StopMonitor poll error: {e}")
                time_mod.sleep(self._polling_interval)

        logger.info("StopMonitor polling loop stopped")

    # =========================================================================
    # Internal — WebSocket thread
    # =========================================================================

    def _run_stream_loop(self) -> None:
        """Entry point for the daemon thread. Runs asyncio event loop."""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)

        try:
            self._loop.run_until_complete(self._stream_with_reconnect())
        except Exception as e:
            self.last_error = f"stream loop crashed: {type(e).__name__}: {e}"; self.last_error_ts = time_mod.time()
            if self._running:
                logger.error(f"StopMonitor: stream loop crashed: {e}")
        finally:
            self._loop.close()
            self._loop = None

    async def _stream_with_reconnect(self) -> None:
        """Run the WebSocket stream with automatic reconnection."""
        from alpaca.data.live import StockDataStream

        reconnect_count = 0

        while self._running and reconnect_count < MAX_RECONNECT_ATTEMPTS:
            try:
                # Close previous stream to release TCP connection
                if self._stream is not None:
                    try:
                        await self._close_stream()
                    except Exception:
                        pass
                    self._stream = None

                from alpaca.data.enums import DataFeed
                self._stream = StockDataStream(
                    self._api_key, self._api_secret,
                    feed=DataFeed.SIP,
                )
                # Connect ONCE at startup with SPY as keepalive.
                # Dynamic symbol subscriptions happen via _subscribe_symbol().
                # No waiting for watches — the connection stays alive permanently.
                watched = self._get_watched_symbols()
                # Always include SPY as keepalive — prevents SDK busy-spin on empty handlers
                all_symbols = list(set(watched + ['SPY']))

                self._stream.subscribe_trades(
                    self._on_trade, *all_symbols
                )
                self._stream.subscribe_quotes(
                    self._on_quote, *all_symbols
                )
                # Subscribe to bars for pattern detection symbols
                if self._bar_symbols:
                    bar_syms = list(self._bar_symbols)
                    self._stream.subscribe_bars(
                        self._on_bar, *bar_syms
                    )
                    logger.info(f"StopMonitor: subscribing to bars for {len(bar_syms)} pattern detection symbols")
                logger.info(f"StopMonitor: WebSocket connecting with {len(all_symbols)} symbols ({len(watched)} watched + SPY keepalive)...")
                # Single connection attempt — don't use _run_forever (has uncontrollable internal retry)
                await self._stream._start_ws()
                # alpaca-py sends the subscribe message inside _run_forever, which this loop bypasses: after EVERY
                # connect (first or re-) the server holds zero subscriptions until we send them ourselves. Found
                # 2026-09-15 (review G): a reconnect left the bar stream silent for the rest of the day.
                try:
                    for s_ in list(self._bar_symbols):
                        self._stream._handlers["bars"][s_] = self._on_bar
                        if s_ in self._bulk_bar_symbols:
                            self._stream._handlers.setdefault("updatedBars", {})[s_] = self._on_updated_bar
                    await self._stream._send_subscribe_msg()
                    logger.info(f"StopMonitor: subscriptions sent after connect ({len(self._bar_symbols)} bar symbols, {len(all_symbols)} trade/quote symbols)")
                except Exception as e:
                    logger.error(f"StopMonitor: sending subscriptions after connect FAILED ({e}) — the stream may be silent")
                self._ws_connected = True
                self._ws_generation += 1
                self._last_data_ts = time_mod.time()
                logger.info(f"StopMonitor: WebSocket CONNECTED (generation {self._ws_generation})")
                await self._stream._consume()

            except Exception as e:
                self._ws_connected = False
                if not self._running:
                    break

                # Force-close any lingering TCP socket from failed connection
                if self._stream:
                    try:
                        if hasattr(self._stream, '_ws') and self._stream._ws:
                            await self._stream._ws.close()
                        await self._close_stream()
                    except Exception:
                        pass
                    self._stream = None

                reconnect_count += 1
                self.last_error = f"{type(e).__name__}: {e}"; self.last_error_ts = time_mod.time()
                error_msg = (
                    f"StopMonitor: WebSocket disconnected ({e}) — "
                    f"reconnecting in {RECONNECT_DELAY_SECONDS}s "
                    f"(attempt {reconnect_count}/{MAX_RECONNECT_ATTEMPTS})"
                )
                logger.error(error_msg)
                if self._notifier and reconnect_count <= 3:
                    try:
                        self._notifier.notify_error(
                            error_msg, component="StopMonitor"
                        )
                    except Exception:
                        pass

                await asyncio.sleep(RECONNECT_DELAY_SECONDS)

        if reconnect_count >= MAX_RECONNECT_ATTEMPTS:
            self._running = False
            self._stream = None
            error_msg = (
                f"StopMonitor: exhausted {MAX_RECONNECT_ATTEMPTS} reconnect "
                f"attempts — DEAD, emergency exit required"
            )
            logger.error(error_msg)
            if self._notifier:
                try:
                    self._notifier.notify_error(
                        error_msg, component="StopMonitor"
                    )
                except Exception:
                    pass

    async def _on_quote(self, quote) -> None:
        """
        WebSocket quote callback — update latest NBBO + compute OFI.

        OFI (Order Flow Imbalance) measures net buying/selling pressure
        from quote changes. Negative cumulative OFI = selling pressure
        building (bid deteriorating faster than ask improving).

        Lightweight: no logging, no lock held during field writes.
        """
        symbol = quote.symbol
        with self._watch_lock:
            watch = self._watches.get(symbol)
            qwatch = self._quote_watches.get(symbol)
        in_print_watch = symbol in self._print_watch_symbols   # unlocked membership read, same pattern as _bar_symbols
        if watch is None and qwatch is None and not in_print_watch:
            return

        bid = float(quote.bid_price)
        ask = float(quote.ask_price)
        bid_size = int(quote.bid_size)
        ask_size = int(quote.ask_size)
        now = time_mod.time()
        self._last_data_ts = now  # heartbeat — quotes flow even when no trades

        if in_print_watch:
            with self._print_watch_lock:
                if symbol in self._print_watch_symbols:      # re-check under lock: may have unsubscribed since
                    self._print_quotes[symbol] = (bid, ask, now)
                    self._print_quote_sizes[symbol] = (bid_size, ask_size)

        # Update all matching watches (stop watch and/or quote watch)
        for w in [watch, qwatch]:
            if w is None:
                continue

            # Compute OFI tick from quote change
            if w._prev_bid > 0:
                if bid > w._prev_bid:
                    delta_bid = bid_size
                elif bid < w._prev_bid:
                    delta_bid = -bid_size
                else:
                    delta_bid = bid_size - w._prev_bid_size

                if ask < w._prev_ask:
                    delta_ask = ask_size
                elif ask > w._prev_ask:
                    delta_ask = -ask_size
                else:
                    delta_ask = ask_size - w._prev_ask_size

                ofi_tick = delta_bid - delta_ask
                w.ofi_cumulative = w.ofi_cumulative * 0.95 + ofi_tick

            # Update quote cache
            w._prev_bid = w.latest_bid
            w._prev_ask = w.latest_ask
            w._prev_bid_size = w.latest_bid_size
            w._prev_ask_size = w.latest_ask_size
            w.latest_bid = bid
            w.latest_ask = ask
            w.latest_bid_size = bid_size
            w.latest_ask_size = ask_size
            w.latest_quote_ts = now

    async def _on_trade(self, trade) -> None:
        """
        WebSocket trade callback — check price against stop level,
        with optional trailing stop that ratchets up as price climbs.

        Trailing stop logic (when trail_r > 0):
        1. Track highest high since entry on every tick
        2. When gain reaches activate_at_r, trailing becomes active
        3. Ratchet stop up to (highest - risk * trail_r), never down
        4. Exit reason becomes 'trail_stop' when trailing is active

        Args:
            trade: Alpaca trade object with .symbol and .price
        """
        symbol = trade.symbol
        price = float(trade.price)
        now = time_mod.time()
        self._last_data_ts = now

        if symbol in self._print_watch_symbols:   # unlocked membership read, same pattern as _bar_symbols
            size = int(getattr(trade, 'size', 0) or 0)
            with self._print_watch_lock:
                handlers = list(self._print_handlers.items())
            for handler_id, cb in handlers:
                try:
                    cb(symbol, price, size, now)
                except Exception as e:
                    logger.error(f"StopMonitor: trade-print handler '{handler_id}' raised for {symbol}: {e}")

        with self._watch_lock:
            watch = self._watches.get(symbol)

        if watch is None:
            return

        # Print-sanity guard (2026-12-08 FTNT): ignore a print far through a fresh NBBO.
        dev_bps = implausible_print(price, watch.latest_bid, watch.latest_ask, watch.latest_quote_ts, now)
        if dev_bps is not None:
            watch.implausible_prints += 1
            if now - self._implausible_print_warned.get(symbol, 0.0) >= 60.0:
                self._implausible_print_warned[symbol] = now
                logger.warning(
                    f"StopMonitor: {symbol} IMPLAUSIBLE PRINT ${price:.2f} ignored — "
                    f"NBBO ${watch.latest_bid:.2f}/${watch.latest_ask:.2f} ({dev_bps:+.0f} bps vs bid/ask, "
                    f"quote age {int((now - watch.latest_quote_ts) * 1000)} ms); "
                    f"stop ${watch.stop_price:.2f} not evaluated on it"
                )
            return

        # Entry-bar skip (ORB BT parity): tick is within the entry bar — don't
        # evaluate arm/stop yet, but DO keep highest_since_entry updated so
        # when the skip window closes, arming can fire on the correct peak.
        if watch.skip_exits_until_ts > 0 and self._last_data_ts < watch.skip_exits_until_ts:
            if price > watch.highest_since_entry:
                watch.highest_since_entry = price
            return

        # Trail update — supports both R-based (bull flag) and pct-based
        # (MACD wave). Mirrors poll-loop semantics at line ~1402-1430.
        # 2026-04-28 bugfix: previously this entire block was gated on
        # `trail_r > 0 AND risk_per_share > 0`, which is False for MACD
        # wave (trail_pct only, both R-fields = 0). Result: in WebSocket
        # mode (production), MACD wave watches NEVER ratcheted their
        # stop. ONDG entered $6.94, peaked $7.06, exited $6.93 via
        # macd_flip with no trail event recorded — trail at $7.039
        # should have fired. See tests/test_stop_monitor.py
        # ::TestPercentTrailingStop for the regression contract.
        has_r_trail = watch.trail_r > 0 and watch.risk_per_share > 0
        has_pct_trail = watch.trail_pct > 0
        # 2026-09-05 BF trail unification: the R-trail (bull flag) advances
        # its state ONLY on closed 1-min bars (`_maybe_ratchet_from_bar_high`
        # → shared trading/bf_trail.arm_and_ratchet), exactly like the BT
        # simulator. Ticks no longer raise highest_since_entry, arm, or
        # ratchet an R-trail — they only TRIGGER the exit against the
        # bar-derived stop. Pct trails (MACD wave) keep their existing
        # tick semantics (BOBS 5/8: bar-only ratchet, tick-updated high).
        if has_pct_trail:
            if price > watch.highest_since_entry:
                watch.highest_since_entry = price

            # Activate trail. %-based trails activate immediately
            # (set at watch creation already, but re-confirm here for
            # clarity).
            if not watch.trailing_active:
                if has_pct_trail:
                    # CORD 5/8 fix: respect trail_arm_pct gate. Legacy
                    # (arm_pct=0) keeps immediate-arm behaviour.
                    if watch.trail_arm_pct <= 0:
                        watch.trailing_active = True
                    elif self._maybe_arm_pct_trail(watch, watch.highest_since_entry):
                        arm_level = watch.entry_price * (1 + watch.trail_arm_pct)
                        logger.info(
                            f"StopMonitor: {symbol} pct trail ARMED — "
                            f"high=${watch.highest_since_entry:.2f} >= "
                            f"arm=${arm_level:.2f} "
                            f"(entry=${watch.entry_price:.2f})"
                        )
            # BOBS/ASPN 5/8: pct trails ratchet stop_price ONLY on
            # closed-bar highs (see _maybe_ratchet_from_bar_high). The tick
            # path updates highest_since_entry (arming) and TRIGGERS the
            # exit below when price <= the bar-derived stop.
        elif has_r_trail:
            # Bull-flag R-trail: no tick-side state change at all (bar-only,
            # BT parity). Exit trigger below is the only tick action.
            pass

        # Static-lock arming (ORB strategy). When price first reaches
        # entry + lock_arm_at_r × R, move stop UP to entry + lock_stop_r × R
        # and NEVER lower it (one-shot, not trailing).
        # R unit precedence: watch.lock_r_unit (explicit) > risk_per_share (fallback).
        if watch.lock_arm_at_r > 0 and not watch.lock_armed:
            r_unit = watch.lock_r_unit if watch.lock_r_unit > 0 else watch.risk_per_share
            if r_unit > 0:
                # Track running high so arming uses the peak (not current tick)
                if watch.trail_r == 0 and price > watch.highest_since_entry:
                    watch.highest_since_entry = price
                arm_level = watch.entry_price + watch.lock_arm_at_r * r_unit
                if watch.highest_since_entry >= arm_level:
                    new_stop = watch.entry_price + watch.lock_stop_r * r_unit
                    if new_stop > watch.stop_price:
                        old_stop = watch.stop_price
                        watch.stop_price = new_stop
                        watch.lock_armed = True
                        logger.info(
                            f"StopMonitor: {symbol} LOCK ARMED at "
                            f"+{watch.lock_arm_at_r:.1f}R (R=${r_unit:.2f}) — stop moved "
                            f"${old_stop:.2f} → ${new_stop:.2f} "
                            f"(high=${watch.highest_since_entry:.2f}, "
                            f"entry=${watch.entry_price:.2f})"
                        )

        # Check stop level (works for fixed, trailing, and static-lock stops)
        if price <= watch.stop_price:
            # 2026-04-28 bugfix: previous gate `watch.trail_r > 0 and
            # watch.trailing_active` mis-classified MACD wave's %-based
            # trail exits as `stop_loss` (since trail_r=0). `trailing_active`
            # alone is the right discriminator — it's set by add_watch
            # when trail_pct>0, and by _on_trade when R-trail crosses
            # activate_at_r. Matches poll-path classification at line ~1430.
            if watch.trailing_active:
                exit_reason = ExitReason.TRAIL_STOP.value
            elif watch.lock_armed:
                exit_reason = ExitReason.LOCK_STOP.value
            else:
                exit_reason = ExitReason.STOP_LOSS.value
            # Experiment D: for trail exits (not initial hard stop), require
            # the last closed bar's volume to confirm active selling. Skip if
            # the bar looks like low-volume drift. Only applies when
            # trailing_active is True AND vol_confirmed_trail_enabled.
            if exit_reason == ExitReason.TRAIL_STOP.value and watch.vol_confirmed_trail_enabled:
                from trading.trail_vol_guard import should_skip_trail_exit_on_low_vol
                if should_skip_trail_exit_on_low_vol(
                    bar_volume=watch.last_bar_volume,
                    flag_avg_volume=watch.avg_flag_volume,
                    min_vol_ratio=watch.vol_confirmed_trail_min_ratio,
                ):
                    _bv_disp = (f"{watch.last_bar_volume:,}"
                                if watch.last_bar_volume is not None else 'None')
                    logger.info(
                        f"StopMonitor: {symbol} TRAIL VOL-CONF SKIP — "
                        f"bar_vol={_bv_disp} < "
                        f"{watch.vol_confirmed_trail_min_ratio}×flag_avg={watch.avg_flag_volume:,.0f}, "
                        f"price=${price:.2f} stop=${watch.stop_price:.2f} (holding)"
                    )
                    return
            logger.info(
                f"StopMonitor: {symbol} price ${price:.2f} "
                f"<= stop ${watch.stop_price:.2f} — triggering {exit_reason}"
            )
            await self._execute_stop_exit(symbol, price, watch, exit_reason=exit_reason)
            return

        # ORB winner-stack scale-out trigger — deliberately AFTER the stop
        # check (live is conservative vs BT's frozen same-bar convention
        # where the scale fills first on a both-hit bar — P0-1 documented
        # deviation, EoD dive attributes any such trade). Behind the same
        # skip_exits_until_ts gate as everything above (P1-1).
        if (watch.scale_at_px > 0 and watch.scale_qty > 0
                and not watch.scale_done and not watch.scale_in_flight
                and not watch.scale_order_id
                and price >= watch.scale_at_px):
            logger.info(
                f"StopMonitor: {symbol} price ${price:.2f} >= scale level "
                f"${watch.scale_at_px:.2f} — submitting scale-out"
            )
            await self._execute_scale_out(symbol, watch)

    # Shared constants for fill-confirmation polling. Short and aggressive —
    # on a stop we prefer getting flat fast over holding out for price.
    _STOP_EXIT_FILL_TIMEOUT_S = 10
    # Market-close (post-limit-fail) needs a longer budget than a limit poll.
    # On a thin stock the market sell has to walk the book, which can take
    # 30-60s vs the limit's sub-5s expected fill. We've already given up on
    # price by escalating to market — we just want the fill confirmation.
    # GSIT 2026-05-11: market close took ~25s to fill on 6363sh in a 15¢
    # spread; old 10s budget timed out and would have written trigger_price
    # ($10.63 instead of real $10.31) had downstream sync not caught it.
    _MARKET_CLOSE_FILL_TIMEOUT_S = 60
    _STOP_EXIT_POLL_INTERVAL_S = 1.0
    _PARTIAL_FILL_POLL_S = 1.0   # exhaustion partial-sell fill poll (tests shrink it)

    async def _poll_order_fill(
        self, client, order_id: str, fallback_price: float,
        timeout_s: Optional[float] = None,
    ) -> tuple:
        """Poll an Alpaca order until it fills, is cancelled, or timeout.

        D3 FIX 3 (REPORT.md §M2). This used to return a price or `None`,
        and ONLY `status == 'filled'` counted — "a brief `partially_filled`
        window won't short-circuit us". On a book thinner than the order
        that is not a brief window, it is the outcome: the order cleans out
        the displayed bid and stalls. Judged a TOTAL failure, it was
        cancelled and the WHOLE quantity was market-ordered into the hole
        the first slice had just made — and the DB then booked the market
        order's `filled_avg_price` against the full pre-cancel `shares`,
        pricing the better slice out of the book (EHGO 2026-06-25: about
        $67 of pessimism on top of -$301 of real slip).

        Returns:
            ``(filled_qty, avg_price, status)``.
            * ``filled_qty`` — shares filled so far (0 when nothing did).
            * ``avg_price``  — `filled_avg_price`, or `fallback_price` in
              the exotic case where Alpaca reports a fill without one;
              `None` when `filled_qty == 0`.
            * ``status``     — the last status seen: 'filled',
              'partially_filled', a terminal non-fill state, or 'timeout'.

        A partial is a partial SUCCESS: the caller books what filled and
        works only the remainder.
        """
        loop = asyncio.get_event_loop()
        deadline = time_mod.time() + (
            timeout_s if timeout_s is not None else self._STOP_EXIT_FILL_TIMEOUT_S
        )
        last_qty, last_px, last_status = 0, None, 'timeout'
        while time_mod.time() < deadline:
            await asyncio.sleep(self._STOP_EXIT_POLL_INTERVAL_S)
            try:
                status_info = await loop.run_in_executor(
                    None, client.get_order, order_id
                )
            except Exception as e:
                logger.debug(
                    f"StopMonitor: get_order({order_id[:8]}...) failed: {e}"
                )
                continue
            st = str(status_info.get('status', '')).lower()
            try:
                qty = int(status_info.get('filled_qty') or 0)
            except (TypeError, ValueError):
                qty = 0
            px = status_info.get('filled_avg_price')
            if qty > 0:
                last_qty = qty
                last_px = float(px) if px else float(fallback_price)
            if st == 'filled':
                return (last_qty or 0,
                        float(px or fallback_price), 'filled')
            if st in ('canceled', 'cancelled', 'rejected', 'expired'):
                logger.warning(
                    f"StopMonitor: order {order_id[:8]}... ended in state "
                    f"'{st}' with {last_qty} filled"
                )
                return last_qty, last_px, st
            last_status = st or 'timeout'
        if last_qty > 0:
            logger.warning(
                f"StopMonitor: order {order_id[:8]}... timed out "
                f"PARTIALLY FILLED — {last_qty} sh @ ${last_px:.4f}; "
                f"the remainder is worked separately (D3 FIX 3)"
            )
            return last_qty, last_px, 'partially_filled'
        return 0, None, last_status

    async def _poll_fill_price(
        self, client, order_id: str, fallback_price: float,
        timeout_s: Optional[float] = None,
    ) -> Optional[float]:
        """`_poll_order_fill` reduced to the pre-FIX-3 contract: a price on
        a COMPLETE fill, `None` otherwise.

        Used by the paths that ask a yes/no question about somebody else's
        order — "did the bracket SL leg win the race?", "did the market
        close land?" — where a partial answer is not actionable at that
        call site. The limit-sell path uses the full tuple.
        """
        qty, price, status = await self._poll_order_fill(
            client, order_id, fallback_price, timeout_s)
        if status == 'filled' and price is not None:
            return price
        if qty > 0:
            logger.warning(
                f"StopMonitor: order {order_id[:8]}... only PARTIALLY "
                f"filled ({qty} sh, status={status}) — not accepted as a "
                f"complete exit at this call site"
            )
        return None

    async def _sl_leg_fill_price(
        self, client, sl_leg_id: Optional[str],
    ) -> Optional[float]:
        """If the broker-side bracket SL leg won the exit race, its order record
        carries the real fill price. Look that up so a race-condition
        reconciliation doesn't fall back to a made-up price.

        Returns the SL leg's `filled_avg_price` or None if we can't recover it
        (missing id, API failure, or the leg isn't filled).
        """
        if not sl_leg_id:
            return None
        loop = asyncio.get_event_loop()
        try:
            status_info = await loop.run_in_executor(
                None, client.get_order, sl_leg_id
            )
        except Exception as e:
            logger.debug(
                f"StopMonitor: SL leg {sl_leg_id[:8]} lookup failed: {e}"
            )
            return None
        if str(status_info.get('status', '')).lower() != 'filled':
            return None
        price = status_info.get('filled_avg_price')
        return float(price) if price else None

    # Branch tags returned by `_escalate_to_market_close` so the caller
    # can pick the right exit_reason for downstream analytics.
    #   limit_race       — limit filled during our cancel attempt; order_id = limit
    #   market_close     — market close fired and fill confirmed; order_id = mkt
    #   sl_leg_race      — bracket SL race: position already flat, SL leg had fill
    #   last_resort      — no recovery path succeeded; using trigger_price (log ERROR)
    BRANCH_LIMIT_RACE = 'limit_race'
    BRANCH_MARKET_CLOSE = 'market_close'
    BRANCH_SL_LEG_RACE = 'sl_leg_race'
    BRANCH_LAST_RESORT = 'last_resort'

    # D3 FIX 6 — map the internal escalation tag onto the DB-visible
    # `exit_branch` vocabulary (trading/exit_reasons.ExitBranch). A
    # limit that filled during our cancel attempt is still a LIMIT fill.
    _EXIT_BRANCH_BY_ESCALATION = {
        BRANCH_LIMIT_RACE: ExitBranch.LIMIT.value,
        BRANCH_MARKET_CLOSE: ExitBranch.MARKET_FALLBACK.value,
        BRANCH_SL_LEG_RACE: ExitBranch.SL_LEG_RACE.value,
        BRANCH_LAST_RESORT: ExitBranch.LAST_RESORT.value,
    }

    async def _escalate_to_market_close(
        self, client, symbol: str, stale_limit_order_id: str,
        trigger_price: float, sl_leg_id: Optional[str] = None,
        watch: Optional['WatchEntry'] = None,
    ) -> tuple:
        """Cancel a stale limit, submit a market close, poll for its fill.

        Returns (fill_price, order_id, branch). branch is one of the
        BRANCH_* constants above — caller uses it to pick a distinct
        exit_reason so analytics can tell a "clean market fallback" fill
        apart from an SL-race-recovered fill or a trigger-price fallback.

        `sl_leg_id` is queried when `close_position` raises the race-condition
        error (Alpaca says "position not found"): the bracket SL leg probably
        won, and its order record has the real fill.

        Note: the bulk-cancel upstream in `_execute_stop_exit` already freed
        our shares by cancelling all open orders for the symbol before the
        limit submit — so by the time we reach this escalation, the SL leg
        is usually ALREADY cancelled and can't protect anything. The SL
        recovery below only pays off when the bulk-cancel itself errored
        and the SL survived long enough to fill.
        """
        loop = asyncio.get_event_loop()
        logger.warning(
            f"StopMonitor: {symbol} limit sell UNFILLED after "
            f"{self._STOP_EXIT_FILL_TIMEOUT_S}s — cancel + market close "
            f"(bid moved through limit)"
        )
        # D3 FIX 2: the ladder retires each rung as it goes, so it hands us
        # NO stale order. Cancelling / race-checking an empty id would at
        # best be a wasted REST call and at worst — with a loose test double
        # or a broker that answers optimistically — report somebody else's
        # fill as this exit's.
        cancel_ok = None
        if stale_limit_order_id:
            try:
                cancel_ok = await loop.run_in_executor(
                    None, client.cancel_order, stale_limit_order_id)
            except Exception as e:
                logger.debug(
                    f"StopMonitor: {symbol} cancel after fill-timeout: {e}"
                )
            # AlpacaClient.cancel_order returns False for 404 / 422 "not cancelable (may be filled)".
            is_leg = bool(sl_leg_id) and sl_leg_id == stale_limit_order_id
            if cancel_ok is False or is_leg:
                if cancel_ok is False:
                    logger.warning(
                        f"StopMonitor: {symbol} order {stale_limit_order_id[:8]} not cancelable — leg "
                        f"executing at the broker, waiting for its fill instead of fighting it"
                    )
                leg_price = await self._wait_for_leg_fill(
                    client, symbol, stale_limit_order_id, trigger_price)
                if leg_price is not None:
                    return leg_price, stale_limit_order_id, self.BRANCH_LIMIT_RACE
        # Race: limit may have filled during cancel — check one more time.
        try:
            if not stale_limit_order_id:
                raise ValueError('no stale order to race against')
            status_info = await loop.run_in_executor(
                None, client.get_order, stale_limit_order_id
            )
            if str(status_info.get('status', '')).lower() == 'filled':
                price = float(status_info.get('filled_avg_price') or trigger_price)
                logger.info(
                    f"StopMonitor: {symbol} limit filled during cancel race "
                    f"at ${price:.4f}"
                )
                return price, stale_limit_order_id, self.BRANCH_LIMIT_RACE
        except Exception:
            pass

        # Submit market close.
        # FABC 2026-06-09 fix: wrap close_position in
        # _submit_with_held_qty_retry. The bulk-cancel above is async at the
        # broker; if it hasn't fully released held_for_orders by the time we
        # call close_position, Alpaca returns 40310000. Pre-fix, that error
        # fell through to BRANCH_LAST_RESORT with no emergency stop — FABC
        # bled -$7,439 vs planned -$3,294. Retry budget = 2.2s cumulative
        # (0.2s, 0.5s, 1.5s); empirically enough for cancel propagation.
        try:
            close_result = await self._submit_with_held_qty_retry(
                loop,
                lambda: client.close_position(symbol),
                label=f"{symbol} escalate close",
            )
            mkt_order_id = (close_result or {}).get('id', '') or ''
            logger.info(
                f"StopMonitor: {symbol} market close submitted order={mkt_order_id} "
                f"— awaiting fill confirmation"
            )
        except Exception as e:
            if self._is_race_condition_error(e):
                logger.info(
                    f"StopMonitor: {symbol} market close race — position "
                    f"already flat; recovering fill from SL leg"
                )
                sl_price = await self._sl_leg_fill_price(client, sl_leg_id)
                if sl_price is not None:
                    logger.info(
                        f"StopMonitor: {symbol} bracket SL filled at "
                        f"${sl_price:.4f} — using as exit price"
                    )
                    # order_id for analytics points at the SL leg that actually
                    # filled, not the cancelled limit.
                    return sl_price, (sl_leg_id or ''), self.BRANCH_SL_LEG_RACE
                logger.error(
                    f"StopMonitor: {symbol} POSITION FLAT BUT FILL PRICE UNKNOWN — "
                    f"DB will record trigger_price=${trigger_price:.2f}. "
                    f"VERIFY POSITION MANUALLY on Alpaca."
                )
            else:
                # 2026-11-16 CLS: the SL leg may have been executing the whole time. Re-check before alarming.
                sl_price = await self._sl_leg_fill_price(client, sl_leg_id)
                if sl_price is not None:
                    logger.info(
                        f"StopMonitor: {symbol} market close failed ({e}) but SL leg filled at "
                        f"${sl_price:.4f} — using as exit, no emergency stop"
                    )
                    return sl_price, (sl_leg_id or ''), self.BRANCH_SL_LEG_RACE
                if await self._broker_position_state(client, symbol) is False:
                    logger.warning(
                        f"StopMonitor: {symbol} market close failed ({e}) and position is flat; leg fill "
                        f"price unavailable — using trigger ${trigger_price:.2f}, no emergency stop"
                    )
                    return trigger_price, (sl_leg_id or ''), self.BRANCH_SL_LEG_RACE
                # Includes 40310000 / held_for_orders after retry exhaust.
                # The position is ON the broker, not flat. Emergency stop
                # placed below before we return LAST_RESORT.
                logger.error(
                    f"StopMonitor: {symbol} market close failed after retry: {e}"
                )
            await self._place_emergency_stop_fallback(
                loop, client, symbol, trigger_price, watch=watch,
                reason=f"market close failed: {e}",
            )
            return trigger_price, '', self.BRANCH_LAST_RESORT

        if not mkt_order_id:
            logger.error(
                f"StopMonitor: {symbol} market close returned no order id"
            )
            await self._place_emergency_stop_fallback(
                loop, client, symbol, trigger_price, watch=watch,
                reason="close_position returned no order_id",
            )
            return trigger_price, '', self.BRANCH_LAST_RESORT

        price = await self._poll_fill_price(
            client, mkt_order_id, fallback_price=trigger_price,
            timeout_s=self._MARKET_CLOSE_FILL_TIMEOUT_S,
        )
        if price is None:
            # Final lookup: order may have filled in the poll-interval gap,
            # or the previous get_order calls hit transient errors. Cheap
            # one-shot — if it returns filled, we still got the real price.
            try:
                final = await loop.run_in_executor(
                    None, client.get_order, mkt_order_id,
                )
                if str(final.get('status', '')).lower() == 'filled':
                    price = float(
                        final.get('filled_avg_price') or trigger_price
                    )
                    logger.info(
                        f"StopMonitor: {symbol} market close fill confirmed "
                        f"on final retry @ ${price:.4f}"
                    )
                    return price, mkt_order_id, self.BRANCH_MARKET_CLOSE
            except Exception:
                pass
            # Downgraded from ERROR to WARNING (2026-05-11): downstream
            # sync_positions()/_try_get_fill() reconcile the real fill from
            # Alpaca order history within ~30s. The trigger_price write here
            # is a placeholder that gets overwritten — no manual intervention
            # required. Kept the trigger_price last-resort to preserve event-
            # consumer contract (price is non-None).
            logger.warning(
                f"StopMonitor: {symbol} market close ({mkt_order_id[:8]}) "
                f"did not confirm fill within "
                f"{self._MARKET_CLOSE_FILL_TIMEOUT_S}s — using "
                f"trigger_price=${trigger_price:.2f} as placeholder. "
                f"sync_positions() will reconcile from order history."
            )
            return trigger_price, mkt_order_id, self.BRANCH_LAST_RESORT
        return price, mkt_order_id, self.BRANCH_MARKET_CLOSE

    # ---- D3 FIX 2: the exit ladder -------------------------------------
    # DEFAULT OFF. `enabled: false` is the pre-2026-09-17 single-order path
    # byte for byte — that is the rollback contract, pinned by
    # tests/test_stop_exit_ladder.py::test_ladder_disabled_is_byte_identical.
    _EXIT_LADDER_DEFAULTS: Dict[str, Any] = {
        'enabled': False,
        'slice_to_bid_size': True,
        'min_slice': 100,
        'cross_factor': 0.25,
        'reprice_after_s': 2.0,
        'max_rounds': 3,
        'hard_deadline_s': 10.0,
        'fill_timeout_s': 0.0,
        'market_close_timeout_s': 0.0,
    }
    _TICK = 0.01

    @staticmethod
    def ladder_slice_qty(remaining: int, bid_size: int,
                         slice_to_bid_size: bool, min_slice: int) -> int:
        """Shares to show on the next rung.

        `min(remaining, max(bid_size, min_slice))` — REPORT §FIX 2. The
        `min_slice` floor exists so a 1-share displayed bid does not turn
        2,841 shares into 2,841 orders; the `remaining` cap exists so the
        last rung is never larger than what is left. `slice_to_bid_size:
        false` degenerates to one full-size order, which is today's
        behaviour and makes the knob's effect measurable in isolation.
        """
        remaining = max(0, int(remaining))
        if remaining == 0:
            return 0
        if not slice_to_bid_size:
            return remaining
        return min(remaining, max(int(bid_size or 0), max(1, int(min_slice))))

    @classmethod
    def ladder_limit_price(cls, bid: float, ask: float,
                           cross_factor: float) -> float:
        """`bid - max(tick, cross_factor x spread)`, floored at a cent.

        The concession is proportional to the spread, so a penny-wide book
        gives up a penny and a 128-bps book (RBNE) gives up proportionally
        more rather than resting one cent under a bid that is about to
        vanish. An absent or inverted ask degrades to one tick under the
        bid — never ABOVE it (that is the EEIQ midpoint defect, §M5).
        """
        bid = float(bid)
        spread = float(ask) - bid if (ask and float(ask) > bid) else 0.0
        offset = max(cls._TICK, float(cross_factor) * spread)
        return max(round(bid - offset, 2), 0.01)

    def _ladder_quote(self, watch: 'WatchEntry') -> tuple:
        """Freshest (bid, ask, bid_size) for the next rung — the WebSocket
        quote cache, which the exit path already keeps current."""
        return (float(watch.latest_bid or 0.0),
                float(watch.latest_ask or 0.0),
                int(watch.latest_bid_size or 0))

    async def _execute_exit_ladder(
        self, loop, client, symbol: str, watch: 'WatchEntry',
        qty_to_sell: int, trigger_price: float,
    ) -> Optional[tuple]:
        """Work the exit in rungs sized to the book, re-pricing as it moves.

        REPORT §M2/§M3. The old path put the WHOLE quantity into one order
        priced a cent under the bid and, when it stalled, market-ordered
        the rest into the hole the first slice had just made: RBNE sold
        2,841 shares against a 200-share bid, 46.8% of the minute's volume,
        -$304.91 vs the bid and -1.30R on a trade whose entire planned risk
        was $234.

        Returns ``(blended_price, filled_qty, order_id, branch)`` or
        ``None`` when the ladder is disabled (the caller then runs the
        legacy path unchanged). A ladder that ends with shares still held
        hands the remainder to `_escalate_to_market_close`, exactly as
        before — but only after `max_rounds` or `hard_deadline_s`, not on
        the first unfilled poll.
        """
        cfg = self._exit_ladder
        if not cfg.get('enabled'):
            return None

        deadline = time_mod.time() + float(cfg['hard_deadline_s'])
        remaining = int(qty_to_sell)
        filled_qty = 0
        notional = 0.0
        order_id = ''
        rounds = 0

        while (remaining > 0 and rounds < int(cfg['max_rounds'])
                and time_mod.time() < deadline):
            rounds += 1
            bid, ask, bid_size = self._ladder_quote(watch)
            if bid <= 0:
                logger.warning(
                    f"StopMonitor: {symbol} EXIT LADDER round {rounds} has no "
                    f"usable bid — handing the {remaining} sh remainder to "
                    f"the market-close escalation"
                )
                break
            price = self.ladder_limit_price(bid, ask, cfg['cross_factor'])
            slice_qty = self.ladder_slice_qty(
                remaining, bid_size, cfg['slice_to_bid_size'],
                cfg['min_slice'])
            logger.info(
                f"StopMonitor: {symbol} EXIT LADDER round {rounds}/"
                f"{cfg['max_rounds']} — slice {slice_qty} of {remaining} sh "
                f"@ ${price:.2f} (bid ${bid:.2f} x {bid_size}, "
                f"q/bid={remaining / bid_size if bid_size else float('inf'):.1f}x)"
            )
            try:
                res = await self._submit_with_held_qty_retry(
                    loop,
                    lambda: client.submit_limit_sell_order(
                        symbol=symbol, qty=slice_qty, limit_price=price),
                    label=f"{symbol} ladder r{rounds}",
                )
            except Exception as e:
                logger.error(
                    f"StopMonitor: {symbol} EXIT LADDER round {rounds} "
                    f"submit failed: {e} — escalating the remainder"
                )
                break
            order_id = str((res or {}).get('id') or '')
            if not order_id:
                logger.error(
                    f"StopMonitor: {symbol} EXIT LADDER round {rounds} "
                    f"returned no order id — escalating the remainder"
                )
                break

            budget = max(0.05, min(float(cfg['reprice_after_s']),
                                   deadline - time_mod.time()))
            f_qty, f_px, status = await self._poll_order_fill(
                client, order_id, fallback_price=price, timeout_s=budget)

            if status != 'filled' and time_mod.time() < deadline:
                # Re-price to the CURRENT bid rather than cancelling and
                # re-queueing: a replace keeps the order's place in line
                # and never opens a window with nothing working.
                nbid, nask, _ = self._ladder_quote(watch)
                new_price = (
                    self.ladder_limit_price(nbid, nask, cfg['cross_factor'])
                    if nbid > 0 else price)
                if abs(new_price - price) >= (self._TICK / 2):
                    try:
                        rep = await loop.run_in_executor(
                            None, client.replace_order_limit_price,
                            order_id, new_price)
                        order_id = str((rep or {}).get('id') or '') or order_id
                        logger.info(
                            f"StopMonitor: {symbol} EXIT LADDER re-priced "
                            f"${price:.2f} → ${new_price:.2f} "
                            f"(bid ${nbid:.2f}) order={order_id[:8]}"
                        )
                        price = new_price
                    except Exception as e:
                        logger.warning(
                            f"StopMonitor: {symbol} EXIT LADDER re-price "
                            f"failed ({e}) — leaving the rung at ${price:.2f}"
                        )
                budget = max(0.05, min(float(cfg['reprice_after_s']),
                                       deadline - time_mod.time()))
                f_qty, f_px, status = await self._poll_order_fill(
                    client, order_id, fallback_price=price, timeout_s=budget)

            if status != 'filled':
                # Retire the rung before the next one, then re-read it —
                # it may have completed during the cancel.
                try:
                    await loop.run_in_executor(
                        None, client.cancel_order, order_id)
                except Exception as e:
                    logger.warning(
                        f"StopMonitor: {symbol} EXIT LADDER cancel of rung "
                        f"{order_id[:8]}: {e}"
                    )
                try:
                    final = await loop.run_in_executor(
                        None, client.get_order, order_id)
                    fq = int(final.get('filled_qty') or 0)
                    if fq > f_qty:
                        f_qty = fq
                        f_px = float(final.get('filled_avg_price') or price)
                except Exception as e:
                    logger.warning(
                        f"StopMonitor: {symbol} EXIT LADDER final read of "
                        f"rung {order_id[:8]} failed: {e}"
                    )

            if f_qty > 0 and f_px:
                filled_qty += f_qty
                notional += f_qty * float(f_px)
                remaining -= f_qty

        blended = (notional / filled_qty) if filled_qty > 0 else None

        if remaining <= 0 and filled_qty > 0:
            logger.info(
                f"StopMonitor: {symbol} EXIT LADDER complete — {filled_qty} sh "
                f"in {rounds} round(s), blended ${blended:.4f}"
            )
            return blended, filled_qty, order_id, ExitBranch.LIMIT.value

        # Shares still held: hand the remainder to the existing escalation.
        logger.warning(
            f"StopMonitor: {symbol} EXIT LADDER exhausted after {rounds} "
            f"round(s) / {cfg['hard_deadline_s']}s with {remaining} sh left — "
            f"escalating to a market close"
        )
        # No stale order to hand over: every rung was either filled or
        # cancelled above, and a completed rung must NOT be re-read as the
        # whole exit's fill.
        esc_price, esc_id, esc_branch = await self._escalate_to_market_close(
            client, symbol, '', trigger_price,
            sl_leg_id=watch.sl_leg_id, watch=watch,
        )
        branch = self._EXIT_BRANCH_BY_ESCALATION.get(
            esc_branch, ExitBranch.MARKET_FALLBACK.value)
        if esc_branch == self.BRANCH_LAST_RESORT and filled_qty == 0:
            return esc_price, 0, (esc_id or order_id), branch
        if esc_price and esc_price > 0 and esc_branch != self.BRANCH_LAST_RESORT:
            notional += remaining * float(esc_price)
            filled_qty += remaining
            blended = notional / filled_qty
            return blended, filled_qty, (esc_id or order_id), branch
        # Escalation could not confirm: book only the rungs that did fill.
        return (blended if filled_qty else esc_price), filled_qty, \
            (esc_id or order_id), ExitBranch.LAST_RESORT.value

    # Order states in which a broker leg is still capable of protecting the
    # position. Anything else (filled / canceled / expired / rejected /
    # replaced) means the leg is gone and cannot be repriced.
    _LIVE_ORDER_STATES = frozenset({
        'new', 'accepted', 'held', 'pending_new', 'accepted_for_bidding',
        'partially_filled', 'calculated', 'pending_replace',
    })

    async def _exit_via_sl_leg(
        self, loop, client, symbol: str, watch: 'WatchEntry',
        target_stop: float, trigger_price: float,
    ) -> Optional[tuple]:
        """D3 FIX 1 — make the LIVE broker SL leg the exit.

        Instead of cancelling every open order for the symbol (the SL leg
        included) and then racing to fill our own limit, we move the leg's
        stop down to the marketable level and let the broker execute it.
        The position is protected for the whole window; `naked_window_ms`
        is 0 unless we later have to escalate.

        Alpaca's replace creates a NEW order id — the old one goes to
        `replaced`. We follow the new id (`watch.sl_leg_id` is updated in
        place) because the HOD-break engine already learned what happens
        when you keep polling the id you replaced: the fill is invisible
        and the flat-the-book path sells shares you no longer hold.

        Returns:
            ``(fill_price, order_id, branch)`` when the leg took the exit
            (or when escalating from it produced a terminal answer), or
            ``None`` meaning "not applicable — use the legacy
            cancel-and-place path". Every None return is logged with the
            reason, per the fallback-logging rule.
        """
        if not self._prefer_sl_leg_exit:
            return None
        if not watch.sl_leg_id:
            logger.info(
                f"StopMonitor: {symbol} no sl_leg_id on the watch — "
                f"cancel-and-place path (no broker stop to preserve)"
            )
            return None
        if not (target_stop and target_stop > 0):
            logger.warning(
                f"StopMonitor: {symbol} no usable target stop "
                f"({target_stop}) — cancel-and-place path"
            )
            return None

        # Is the leg actually alive, and does it cover the whole position?
        try:
            leg = await loop.run_in_executor(
                None, client.get_order, watch.sl_leg_id)
        except Exception as e:
            logger.warning(
                f"StopMonitor: {symbol} SL leg {watch.sl_leg_id[:8]} lookup "
                f"failed ({e}) — cancel-and-place path"
            )
            return None
        status = str(leg.get('status', '')).lower()
        if status not in self._LIVE_ORDER_STATES:
            logger.info(
                f"StopMonitor: {symbol} SL leg {watch.sl_leg_id[:8]} is "
                f"'{status}', not live — cancel-and-place path"
            )
            return None
        try:
            leg_qty = int(leg.get('qty') or 0) - int(leg.get('filled_qty') or 0)
        except (TypeError, ValueError):
            leg_qty = 0

        broker_qty = 0
        try:
            for _p in await loop.run_in_executor(None,
                                                 client.get_open_positions):
                if _p.get('symbol') == symbol:
                    broker_qty = abs(int(float(_p.get('qty', 0) or 0)))
                    break
        except Exception as e:
            logger.warning(
                f"StopMonitor: {symbol} position re-query failed ({e}) — "
                f"cancel-and-place path (cannot prove the SL leg covers "
                f"the whole position)"
            )
            return None
        if broker_qty <= 0:
            logger.info(
                f"StopMonitor: {symbol} broker shows no position — "
                f"cancel-and-place path handles the race"
            )
            return None
        if leg_qty != broker_qty:
            # A leg that covers only part of the position would strand the
            # rest with no exit. The legacy path re-queries the qty and
            # sells the broker's view, so hand it over.
            logger.warning(
                f"StopMonitor: {symbol} SL leg covers {leg_qty} sh but the "
                f"broker holds {broker_qty} — cancel-and-place path (a "
                f"partial leg would strand {broker_qty - leg_qty} sh)"
            )
            return None

        old_id = watch.sl_leg_id
        try:
            replaced = await loop.run_in_executor(
                None, client.replace_order_stop_price, old_id, target_stop)
        except Exception as e:
            # The ORIGINAL leg is untouched and still protecting — this is
            # the safe failure. Fall back to cancel-and-place.
            logger.warning(
                f"StopMonitor: {symbol} SL leg reprice to ${target_stop:.2f} "
                f"failed ({e}) — leg {old_id[:8]} still live; "
                f"cancel-and-place path"
            )
            return None

        new_id = str((replaced or {}).get('id') or '') or old_id
        watch.sl_leg_id = new_id
        logger.info(
            f"StopMonitor: {symbol} SL LEG REPLACED {old_id[:8]}→"
            f"{new_id[:8]} stop→${target_stop:.2f} qty={broker_qty} "
            f"(the broker leg IS the exit — naked_window_ms=0)"
        )

        fill = await self._poll_fill_price(
            client, new_id, fallback_price=target_stop)
        if fill is not None:
            return fill, new_id, ExitBranch.SL_LEG.value

        # The leg didn't elect inside the budget. Only NOW does protection
        # lapse, and only for the escalation — `_escalate_to_market_close`
        # cancels the leg, re-checks it for a fill race, then market-closes.
        logger.warning(
            f"StopMonitor: {symbol} SL leg {new_id[:8]} did not fill within "
            f"{self._STOP_EXIT_FILL_TIMEOUT_S}s at stop ${target_stop:.2f} — "
            f"escalating (naked window opens here, not at trigger)"
        )
        price, order_id, branch = await self._escalate_to_market_close(
            client, symbol, new_id, trigger_price,
            sl_leg_id=new_id, watch=watch,
        )
        if branch == self.BRANCH_LIMIT_RACE:
            # The leg filled during our cancel — it WAS the exit.
            return price, order_id, ExitBranch.SL_LEG.value
        return price, order_id, self._EXIT_BRANCH_BY_ESCALATION.get(
            branch, ExitBranch.MARKET_FALLBACK.value)

    def _emit_stop_exit_event(
        self, symbol: str, watch: 'WatchEntry', exit_price: float,
        qty: int, order_id: str, exit_reason: str, exit_branch: str,
        trigger_price: float, pricing_method: str, limit_price: float,
        bid: float, ask: float, bid_size: int, ask_size: int,
    ) -> None:
        """Queue the exit event and retire the watch.

        One emit site for both the SL-leg path and the cancel-and-place
        path, so the `confirmed` rule and the telemetry payload cannot
        drift between them.
        """
        event = StopExitEvent(
            symbol=symbol,
            stop_price=watch.stop_price,
            exit_price=exit_price,
            shares=qty,
            order_id=order_id,
            exit_reason=exit_reason,
            exit_branch=exit_branch,
            trade_db_id=watch.trade_db_id,
            submitted_at=time_mod.time(),
            pricing_method=pricing_method,
            exit_trigger_price=trigger_price,
            exit_quote_bid=bid,
            exit_quote_ask=ask,
            exit_quote_bid_size=bid_size,
            exit_quote_ask_size=ask_size,
            exit_limit_price=limit_price,
            exit_ofi=watch.ofi_cumulative,
            strategy=watch.strategy,
            # D3 FIX 6: key confirmation on the BRANCH, not on the reason
            # string. The reason now survives escalation, so
            # `exit_reason != 'stop_loss_unconfirmed'` would have reported
            # a last-resort trail_stop as a confirmed fill.
            confirmed=(exit_branch != ExitBranch.LAST_RESORT.value),
        )
        # `slip_vs_bid_bps` is THE number the D3 fix is judged on (REPORT
        # §6.1): median -58 bps today, worst -229 (RBNE), target >= -25.
        # Defensive numeric coercion for the same reason build_exit_update
        # has `_numf` — a stale/failed quote path can leave `bid` as a
        # MagicMock in tests or a None from the broker in production, and
        # a telemetry line must never break an exit.
        slip_bps = None
        try:
            if (isinstance(bid, (int, float)) and not isinstance(bid, bool)
                    and float(bid) > 0 and float(exit_price) > 0):
                slip_bps = (float(exit_price) - float(bid)) / float(bid) * 1e4
        except (TypeError, ValueError):
            slip_bps = None
        logger.info(
            f"StopMonitor: {symbol} EXIT BRANCH {exit_branch} "
            f"reason={exit_reason} qty={qty} fill={exit_price} "
            f"slip_vs_bid_bps="
            f"{'n/a' if slip_bps is None else format(slip_bps, '.1f')} "
            f"confirmed={event.confirmed}"
        )
        self._exit_events.put(event)
        with self._watch_lock:
            self._booked_exits[symbol] = (exit_reason, qty, exit_price, time_mod.time())
            self._watches.pop(symbol, None)
        with self._exit_lock:
            self._exit_in_progress[symbol] = False

    async def _execute_stop_exit(
        self, symbol: str, trigger_price: float, watch: WatchEntry,
        exit_reason: str = "stop_loss",
    ) -> None:
        """
        Execute a stop exit: cancel bracket legs, submit marketable limit sell.

        Uses _exit_in_progress flag to prevent double-fire from rapid ticks.
        All synchronous API calls are dispatched via run_in_executor to avoid
        blocking the WebSocket event loop (which would delay processing of
        other symbols' price ticks).

        Args:
            symbol: Stock symbol
            trigger_price: Price that triggered the stop
            watch: WatchEntry with position details
            exit_reason: 'stop_loss', 'trail_stop', or 'stop_loss_fallback'
        """
        with self._exit_lock:
            if self._exit_in_progress.get(symbol, False):
                logger.debug(
                    f"StopMonitor: {symbol} exit already in progress, skipping"
                )
                return
            self._exit_in_progress[symbol] = True
            self._exit_started_at[symbol] = time_mod.time()

        # ORB target-resting-limit (2026-09-29, rule 2): a touchgo target may
        # currently be resting as a real broker-side limit (watch.target_resting,
        # set by mark_target_resting). Cancel it FIRST, ack-wait bounded to
        # CANCEL_ACK_WAIT_S, and resolve the "already filled" race before any
        # stop-exit pricing/submission logic runs. Unreachable for every
        # non-ORB watch and for ORB with the flag OFF (target_resting defaults
        # False) — behaviour is byte-identical then.
        if getattr(watch, 'target_resting', False):
            loop0 = asyncio.get_event_loop()
            client0 = self._client_for(watch.strategy)
            try:
                cancel_result = await asyncio.wait_for(
                    loop0.run_in_executor(
                        None, cancel_resting_target, client0, symbol,
                        watch.tp_leg_id, exit_reason, watch.shares,
                    ),
                    timeout=CANCEL_ACK_WAIT_S,
                )
            except asyncio.TimeoutError:
                logger.error(
                    f"StopMonitor: {symbol} target cancel did not ack within "
                    f"{CANCEL_ACK_WAIT_S}s — proceeding with the stop exit "
                    f"unconfirmed (belt-and-suspenders: worst case the bulk "
                    f"cancel-bracket-legs step below retries it)"
                )
                cancel_result = None
            watch.target_resting = False
            if cancel_result is not None and cancel_result.outcome == CancelOutcome.ALREADY_FILLED:
                self._emit_stop_exit_event(
                    symbol, watch, cancel_result.fill_price,
                    qty=cancel_result.filled_qty or watch.shares,
                    order_id=watch.tp_leg_id,
                    exit_reason=ExitReason.TARGET_RESTED.value,
                    exit_branch=ExitBranch.LIMIT.value,
                    trigger_price=trigger_price, pricing_method='target_rested_limit',
                    limit_price=watch.target_price, bid=0.0, ask=0.0,
                    bid_size=0, ask_size=0,
                )
                return
            if cancel_result is not None and cancel_result.outcome == CancelOutcome.PARTIALLY_FILLED:
                # rule 6 money-correctness fix (2026-09-29): book ONLY the
                # filled portion at the target; watch.shares (mutated in
                # place by book_target_partial_fill, same WatchEntry object)
                # shrinks to the remainder BEFORE the stop-exit logic below
                # reads it — never a full close on a partial fill.
                booked = self.book_target_partial_fill(
                    symbol, cancel_result.filled_qty, cancel_result.fill_price,
                    watch.target_price,
                )
                if not booked:
                    logger.error(
                        f"StopMonitor: {symbol} book_target_partial_fill "
                        f"failed for a cancel-race partial "
                        f"({cancel_result.filled_qty}sh @ "
                        f"${cancel_result.fill_price:.2f}) — watch.shares "
                        f"NOT reduced; the stop exit below will oversell "
                        f"unless sync_positions reconciles the broker qty "
                        f"first. Investigate immediately."
                    )
                # Falls through — the stop-exit logic below now runs for
                # watch.shares (the reduced remainder), exactly as an
                # ordinary stop trigger would.

        loop = asyncio.get_event_loop()
        # Route order-submission calls to the correct Alpaca account when
        # alpaca_clients_by_strategy was configured. Market-data calls below
        # (get_latest_quote) stay on the default client — quotes are public.
        client = self._client_for(watch.strategy)
        order_id = ""

        try:
            # NOTE on naked-window: Alpaca holds shares inside active bracket
            # legs, blocking a separate limit sell. So the bulk-cancel below
            # (before submit) must kill the SL leg too, which means there's
            # NO broker-side stop active during the fill-poll window (up to
            # ~10s limit poll + ~10s market-close fallback = 20s max). This
            # is an accepted trade-off: we're *actively* exiting via our own
            # limit + market-close fallback, and the max window is short vs
            # the 10% bracket buffer. The trailing `watch.sl_leg_id` cancel
            # after fill confirmation is a best-effort backstop in case the
            # bulk-cancel's get_orders call errored and left the SL alive.

            # Compute limit price: use cached quote from stream (sub-50ms),
            # fall back to REST if stale, then fixed offset as last resort.
            # Exception: if force_exit set a one-shot override (e.g., ORB
            # touchgo filter passing the helper-computed exit price), use
            # that as the starting point and apply the standard buffer.
            bid, ask, bid_size, ask_size = 0.0, 0.0, 0, 0
            pricing_method = 'fixed_offset'
            quote_age_ms = (time_mod.time() - watch.latest_quote_ts) * 1000 if watch.latest_quote_ts > 0 else float('inf')

            # Consume the one-shot force_exit override BEFORE quote logic.
            # The helper passes a target price (e.g., bb_close or entry-0.5R);
            # we still buffer it through compute_limit_price for marketable
            # submission. Override cleared after consumption.
            forced = getattr(watch, 'force_exit_limit_price', None)
            if forced is not None and forced > 0:
                limit_price = self.compute_limit_price(float(forced))
                pricing_method = 'force_exit_override'
                watch.force_exit_limit_price = None  # consume one-shot
                logger.info(
                    f"StopMonitor: {symbol} force-exit pricing — "
                    f"target=${forced:.2f} → limit=${limit_price:.2f} "
                    f"(reason={exit_reason}, {pricing_method})"
                )
            elif watch.latest_bid > 0 and watch.latest_ask > 0 and quote_age_ms < 5000:
                # Use cached quote from WebSocket stream
                bid, ask = watch.latest_bid, watch.latest_ask
                bid_size, ask_size = watch.latest_bid_size, watch.latest_ask_size
                # Stop exits: always price BELOW bid (selling into weakness on a
                # falling stock). Pricing AT bid was the 2026-04-23 BMNZ bug —
                # limit at $14.03 never filled because bid dropped to $13.86
                # within seconds of submission. compute_limit_price now takes
                # the ask so it can size the offset proportional to the spread
                # rather than the legacy fixed $0.03 — FABC 2026-06-09: 3¢
                # spread + 3¢ fixed offset placed the limit a full spread
                # below bid (+5¢/sh slippage). Spread-aware: 30% of spread,
                # floor $0.01.
                limit_price = self.compute_limit_price(bid, ask=ask)
                pricing_method = 'stop_bid'
                if limit_price > 0:
                    logger.info(
                        f"StopMonitor: {symbol} stop-exit pricing — "
                        f"bid=${bid:.2f} ask=${ask:.2f} spread=${ask-bid:.3f} "
                        f"age={quote_age_ms:.0f}ms ofi={watch.ofi_cumulative:.0f} "
                        f"depth={bid_size}×{ask_size} → limit=${limit_price:.2f} ({pricing_method})"
                    )
                else:
                    limit_price = self.compute_limit_price(trigger_price)
                    pricing_method = 'fixed_offset'
            else:
                # Fallback: REST call if quote stream data is stale/missing
                try:
                    quote = await loop.run_in_executor(
                        None, self._alpaca.get_latest_quote, symbol
                    )
                    bid = quote.get('bid_price', 0.0)
                    ask = quote.get('ask_price', 0.0)
                    bid_size = quote.get('bid_size', 0)
                    ask_size = quote.get('ask_size', 0)
                    if bid <= 0:
                        raise ValueError(f"invalid quote: bid={bid}, ask={ask}")
                    # Same spread-aware buffer rationale as the WS-cache path
                    # above (FABC 2026-06-09).
                    limit_price = self.compute_limit_price(bid, ask=ask)
                    pricing_method = 'stop_bid_rest'
                    logger.info(
                        f"StopMonitor: {symbol} REST stop-exit pricing — "
                        f"bid=${bid:.2f} ask=${ask:.2f} spread=${ask-bid:.3f} "
                        f"→ limit=${limit_price:.2f} ({pricing_method})"
                    )
                except Exception as e:
                    limit_price = self.compute_limit_price(trigger_price)
                    pricing_method = 'fixed_offset'
                    logger.warning(
                        f"StopMonitor: {symbol} quote failed ({e}) — "
                        f"fixed-offset limit=${limit_price:.2f}"
                    )

            # D3 FIX 1 — try the broker's own SL leg FIRST. It is already
            # resting, it already holds the shares, and repricing it keeps
            # the position protected for the whole exit. Only if there is
            # no live leg (or it can't cover the position) do we fall
            # through to the cancel-and-place path below, which is the
            # pre-2026-09-17 behaviour byte for byte.
            sl_exit = await self._exit_via_sl_leg(
                loop, client, symbol, watch,
                target_stop=limit_price, trigger_price=trigger_price,
            )
            if sl_exit is not None:
                sl_price, sl_order_id, sl_branch = sl_exit
                if sl_branch == ExitBranch.SL_LEG_RACE.value:
                    exit_reason = ExitReason.STOP_LOSS_BRACKET_SL_RACE.value
                elif sl_branch == ExitBranch.LAST_RESORT.value:
                    exit_reason = ExitReason.STOP_LOSS_UNCONFIRMED.value
                # The TP sibling is cancelled by the broker's own OCO when
                # the SL leg fills; on an escalation the bulk cancel inside
                # `_escalate_to_market_close` took it. Best-effort tidy-up
                # only — never before the position is flat.
                if watch.tp_leg_id:
                    try:
                        await loop.run_in_executor(
                            None, client.cancel_order, watch.tp_leg_id)
                    except Exception as e:
                        logger.debug(
                            f"StopMonitor: {symbol} post-exit TP cancel: {e}")
                self._emit_stop_exit_event(
                    symbol, watch, sl_price,
                    qty=watch.shares, order_id=sl_order_id,
                    exit_reason=exit_reason, exit_branch=sl_branch,
                    trigger_price=trigger_price, pricing_method=pricing_method,
                    limit_price=limit_price, bid=bid, ask=ask,
                    bid_size=bid_size, ask_size=ask_size,
                )
                return

            # ---- cancel-and-place path (legacy; also the fallback above)

            # Cancel TP leg first (safe — doesn't protect downside)
            if watch.tp_leg_id:
                try:
                    await loop.run_in_executor(
                        None, client.cancel_order, watch.tp_leg_id
                    )
                    logger.info(
                        f"StopMonitor: {symbol} cancelled TP leg {watch.tp_leg_id}"
                    )
                except Exception as e:
                    logger.warning(
                        f"StopMonitor: {symbol} TP cancel failed (may be filled): {e}"
                    )

            # Cancel bracket legs BEFORE sell (they hold shares, blocking limit sell)
            try:
                from alpaca.trading.requests import GetOrdersRequest
                from alpaca.trading.enums import QueryOrderStatus
                open_orders = await loop.run_in_executor(
                    None,
                    lambda: client.trading_client.get_orders(
                        GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol])
                    ),
                )
                for oo in open_orders:
                    try:
                        await loop.run_in_executor(
                            None, client.cancel_order, str(oo.id)
                        )
                        logger.info(f"StopMonitor: {symbol} cancelled bracket leg {str(oo.id)[:8]}")
                    except Exception:
                        pass
            except Exception as cancel_err:
                logger.warning(f"StopMonitor: {symbol} cancel bracket legs: {cancel_err}")

            # ORB winner-stack P0-5.4: the bulk-cancel above also killed any
            # RESTING scale limit — but it may have (partially) filled first.
            # Cancel-confirm-or-adopt: book the filled scale leg NOW (reduces
            # watch.shares to the true runner qty and queues the scale event
            # ahead of this exit's event) before the qty reconciliation +
            # final sell below.
            if watch.scale_order_id and not watch.scale_done:
                try:
                    await loop.run_in_executor(
                        None, self.adopt_resting_scale, symbol)
                except Exception as e:
                    logger.warning(
                        f"StopMonitor: {symbol} resting-scale adoption "
                        f"failed: {e} — broker-qty requery below still "
                        f"rights the share count; scale columns reconcile "
                        f"later"
                    )

            # Defense-in-depth qty reconciliation (APT/MLTX 2026-05-11 class):
            # Query the broker for the symbol's actual position qty right
            # before the sell. If the broker has MORE shares than we tracked,
            # use the broker's view to avoid leaving an orphan residual.
            # Catches: ORB partial-fill orphans, restart-state drift, any
            # other case where watch.shares diverges from reality. Cost is
            # one extra REST call per stop exit (~50ms) — worth it.
            #
            # KNOWN LIMITATION: this is a SNAPSHOT, not a lock. Between
            # get_open_positions returning broker_qty and submit_limit_sell
            # firing, the parent buy could fill MORE shares if it's still
            # working. The bracket-cancel above kills the parent for the
            # typical bracket flow; ORB's partial-fill cancel-parent fix
            # (orb_engine.py:_process_pending_fills) closes the other
            # main source. Residual race window: ~100ms after get_orders
            # if a parent slipped through both cancels. Acceptable trade-
            # off vs the complexity of a hold/lock primitive.
            # Broker-truth guard (9/25 CDNA incident, trading/exit_qty_guard.py): use the SIGNED
            # qty -- a negative broker qty means we are already short and must sell NOTHING more.
            qty_to_sell = watch.shares
            try:
                positions = await loop.run_in_executor(
                    None, client.get_open_positions,
                )
                broker_qty_signed = 0
                for _p in positions:
                    if _p.get('symbol') == symbol:
                        try:
                            broker_qty_signed = int(_p.get('qty', 0))
                        except (TypeError, ValueError):
                            broker_qty_signed = 0
                        break
                qty_to_sell = _exit_qty_guard.resolve_broker_capped_sell_qty(
                    symbol, watch.shares, broker_qty_signed, f"[{watch.strategy}]",
                ) or 0
            except Exception as _e:
                logger.warning(
                    f"StopMonitor: {symbol} broker position re-query "
                    f"failed: {_e} — falling back to watch.shares="
                    f"{watch.shares}"
                )

            # Submit marketable limit sell (in executor)
            # After submit, we POLL for fill with a timeout. If the limit
            # hasn't filled within STOP_EXIT_FILL_TIMEOUT_S (bid moved
            # through our limit, thin book, etc.), we cancel and escalate
            # to a market close. Only after a confirmed fill do we write
            # the exit event — so DB never records a phantom close that
            # Alpaca didn't actually execute.
            #
            # Previously (pre-2026-04-23): we set `exit_price = limit_price`
            # on SUBMIT, emitted the event, and wrote the DB as closed. When
            # the limit sat unfilled (as with BMNZ on 2026-04-23), DB said
            # closed while Alpaca was still long — a silent desync that cost
            # us $288 extra loss on BMNZ before we noticed it manually.
            exit_price: Optional[float] = None
            # D3 FIX 6: assume the intended path (our limit filled) and let
            # each recovery branch below overwrite it. Never left unset —
            # a NULL exit_branch on a StopMonitor row would read as
            # "pre-split" in the histogram and hide a regression.
            exit_branch = ExitBranch.LIMIT.value

            # D3 FIX 2 — the sliced, re-priced ladder. DEFAULT OFF; when
            # disabled this returns None immediately and the single-order
            # path below runs byte for byte as it did pre-2026-09-17.
            ladder = await self._execute_exit_ladder(
                loop, client, symbol, watch, qty_to_sell, trigger_price)
            if ladder is not None:
                lad_price, lad_qty, lad_order_id, lad_branch = ladder
                if lad_branch == ExitBranch.SL_LEG_RACE.value:
                    exit_reason = ExitReason.STOP_LOSS_BRACKET_SL_RACE.value
                elif lad_branch == ExitBranch.LAST_RESORT.value:
                    exit_reason = ExitReason.STOP_LOSS_UNCONFIRMED.value
                if watch.sl_leg_id:
                    try:
                        await loop.run_in_executor(
                            None, client.cancel_order, watch.sl_leg_id)
                    except Exception as e:
                        logger.warning(
                            f"StopMonitor: {symbol} SL cancel after ladder "
                            f"(may be filled): {e}"
                        )
                self._emit_stop_exit_event(
                    symbol, watch,
                    lad_price if lad_price is not None else trigger_price,
                    qty=(lad_qty or qty_to_sell), order_id=lad_order_id,
                    exit_reason=exit_reason, exit_branch=lad_branch,
                    trigger_price=trigger_price, pricing_method=pricing_method,
                    limit_price=limit_price, bid=bid, ask=ask,
                    bid_size=bid_size, ask_size=ask_size,
                )
                return

            if qty_to_sell <= 0:
                # Broker showed no long position (or a short) on the requery above -- there is
                # nothing safe to sell. Emit the event anyway (qty=0) so the owning engine's
                # registry/DB row closes instead of staying open forever (the 9/25 CDNA gap);
                # never submit an order here.
                logger.warning(
                    f"StopMonitor: {symbol} broker-truth guard blocked the stop exit — "
                    f"qty_to_sell=0, no order submitted; emitting a flat-close event only"
                )
                self._emit_stop_exit_event(
                    symbol, watch, trigger_price, qty=0, order_id='',
                    exit_reason=exit_reason, exit_branch=ExitBranch.LIMIT.value,
                    trigger_price=trigger_price, pricing_method='broker_flat_skip',
                    limit_price=limit_price, bid=bid, ask=ask,
                    bid_size=bid_size, ask_size=ask_size,
                )
                return

            # HOD/exit-guard bookkeeping fix (9/25 CDNA): every StopMonitor-submitted exit order
            # must carry a strategy-prefixed client_order_id, never a broker-assigned bare uuid --
            # the earlier CDNA stop exit filled under a bare uuid, invisible to any prefix-keyed
            # order-stream reconciliation.
            exit_coid = f"{_coid_prefix_for_strategy(watch.strategy)}-exit-{symbol}-{uuid_mod.uuid4().hex[:10]}"[:48]
            try:
                # CORD 5/8 fix: retry-with-backoff on held_for_orders race
                # (40310000) so we ride out Alpaca's async OCO release window
                # instead of falling through to close_position(), which fails
                # for the same reason and leaves the position naked.
                result = await self._submit_with_held_qty_retry(
                    loop,
                    lambda: client.submit_limit_sell_order(
                        symbol=symbol,
                        qty=qty_to_sell,
                        limit_price=limit_price,
                        client_order_id=exit_coid,
                    ),
                    label=f"{symbol} limit_sell",
                )
                order_id = result.get("id", "")
                logger.info(
                    f"StopMonitor: {symbol} limit sell submitted — "
                    f"qty={qty_to_sell}, limit=${limit_price:.2f} ({pricing_method}), "
                    f"order={order_id} coid={exit_coid} — awaiting fill confirmation"
                )
                # D3 FIX 3 — a partial fill is a partial SUCCESS.
                filled_qty, filled_px, fill_status = await self._poll_order_fill(
                    client, order_id, fallback_price=limit_price,
                )
                if fill_status == 'filled' and filled_px is not None:
                    exit_price = filled_px
                elif filled_qty > 0:
                    # The limit took the top of book and stalled. Book what
                    # filled, work ONLY the remainder, and emit the BLENDED
                    # price. Pre-fix this was judged a total failure: the
                    # whole quantity was market-ordered into the hole the
                    # first slice had just made, and the DB priced the good
                    # slice out of the book entirely.
                    logger.error(
                        f"StopMonitor: {symbol} limit PARTIAL — "
                        f"{filled_qty}/{qty_to_sell} @ ${filled_px:.4f}; "
                        f"cancelling the stale limit and working the "
                        f"{qty_to_sell - filled_qty} sh remainder"
                    )
                    try:
                        await loop.run_in_executor(
                            None, client.cancel_order, order_id)
                    except Exception as ce:
                        logger.warning(
                            f"StopMonitor: {symbol} stale-limit cancel "
                            f"before remainder: {ce}"
                        )
                    # The limit may have completed during the cancel — read
                    # its FINAL state before assuming a market order is
                    # needed, so the branch histogram doesn't record a
                    # market_fallback that never happened.
                    final_qty, final_px = filled_qty, filled_px
                    try:
                        final = await loop.run_in_executor(
                            None, client.get_order, order_id)
                        final_qty = int(final.get('filled_qty') or filled_qty)
                        final_px = float(
                            final.get('filled_avg_price') or filled_px)
                    except Exception as fe:
                        logger.warning(
                            f"StopMonitor: {symbol} final read of the stale "
                            f"limit failed ({fe}) — using the last poll "
                            f"snapshot {filled_qty} @ ${filled_px:.4f}"
                        )
                    if final_qty >= qty_to_sell:
                        exit_price = final_px
                        qty_to_sell = final_qty
                        logger.info(
                            f"StopMonitor: {symbol} limit completed during "
                            f"the cancel — {final_qty} sh @ ${final_px:.4f}, "
                            f"no market order needed"
                        )
                    else:
                        # _verify_fill_qty (the partial-exit path's helper
                        # since 2026-04) closes the broker's remaining
                        # shares and returns the qty-weighted blend.
                        # Reused, not reimplemented.
                        total_qty, blended = await loop.run_in_executor(
                            None, self._verify_fill_qty, symbol, order_id,
                            qty_to_sell, False, client,
                        )
                        if total_qty >= qty_to_sell and blended and blended > 0:
                            exit_price = blended
                            qty_to_sell = total_qty
                            exit_branch = ExitBranch.MARKET_FALLBACK.value
                            logger.info(
                                f"StopMonitor: {symbol} partial resolved — "
                                f"{total_qty} sh, blended ${exit_price:.4f}"
                            )
                        else:
                            # We know some shares left; we cannot prove the
                            # rest did. Book only what is certain and let
                            # the orphan reconciler own the row — a
                            # confirmed full exit here would be the SMU/QBTZ
                            # lie in a new costume.
                            booked_qty = max(int(total_qty or 0), final_qty)
                            booked_px = (blended if (blended and blended > 0)
                                         else final_px)
                            logger.error(
                                f"StopMonitor: {symbol} partial remainder "
                                f"NOT resolved (booked {booked_qty} of "
                                f"{qty_to_sell}) — row goes to "
                                f"exit_pending_verification. VERIFY THE "
                                f"POSITION ON ALPACA."
                            )
                            exit_price = booked_px
                            qty_to_sell = booked_qty
                            exit_reason = ExitReason.STOP_LOSS_UNCONFIRMED.value
                            exit_branch = ExitBranch.LAST_RESORT.value
                if exit_price is None:
                    # Limit unfilled within timeout — escalate to market close.
                    # Pass sl_leg_id so we can recover the real price if the
                    # broker-side bracket SL won the race (rare but possible
                    # when the bulk-cancel above errored).
                    exit_price, mkt_order_id, branch = await self._escalate_to_market_close(
                        client, symbol, order_id, trigger_price,
                        sl_leg_id=watch.sl_leg_id,
                        watch=watch,
                    )
                    if mkt_order_id:
                        order_id = mkt_order_id
                    # D3 FIX 6 — the branch is recorded in `exit_branch`;
                    # `exit_reason` keeps saying WHAT fired. Pre-fix this
                    # block overwrote the reason with
                    # 'stop_loss_market_fallback' for every escalation, so
                    # FJET's +$122.84 trail_stop and HCAI's
                    # stage_force_flat were booked as stop losses.
                    #
                    # Two branches still SET the reason, deliberately:
                    #   sl_leg_race  — the broker's SL leg, not our order,
                    #                  executed the sale; that is a
                    #                  different exit, not just a
                    #                  different route to the same one.
                    #   last_resort  — "we never saw a fill" is a fact
                    #                  about the reason, and
                    #                  'stop_loss_unconfirmed' is what the
                    #                  orphan reconciler
                    #                  (orphan_reconciler.STALE_EXIT_REASONS)
                    #                  and scripts/report_common read to
                    #                  know the row needs follow-up.
                    exit_branch = self._EXIT_BRANCH_BY_ESCALATION.get(
                        branch, ExitBranch.MARKET_FALLBACK.value)
                    if branch == self.BRANCH_SL_LEG_RACE:
                        exit_reason = ExitReason.STOP_LOSS_BRACKET_SL_RACE.value
                    elif branch == self.BRANCH_LAST_RESORT:
                        exit_reason = ExitReason.STOP_LOSS_UNCONFIRMED.value
            except Exception as e:
                # Bracket SL may have won the race — position already flat.
                if self._is_race_condition_error(e):
                    # PN 2026-05-07 fix: previously this branch returned
                    # without emitting an exit event, leaving the trade
                    # row to be reconciled later as 'unknown_exit' with
                    # P&L=0 — silently masking the real loss. Recover the
                    # SL leg's actual fill price (poll briefly because the
                    # leg's status may be eventually-consistent for a few
                    # hundred ms after the position becomes 0).
                    recovered = None
                    if watch.sl_leg_id:
                        try:
                            recovered = await self._poll_fill_price(
                                client, watch.sl_leg_id,
                                fallback_price=trigger_price,
                                timeout_s=3.0,
                            )
                        except Exception as poll_err:
                            logger.warning(
                                f"StopMonitor: {symbol} SL leg poll "
                                f"error: {poll_err}"
                            )
                    if recovered is not None:
                        logger.info(
                            f"StopMonitor: {symbol} bracket SL won race — "
                            f"recovered exit ${recovered:.2f} from SL leg "
                            f"{watch.sl_leg_id[:8]}"
                        )
                        exit_price = recovered
                        order_id = watch.sl_leg_id
                        exit_reason = ExitReason.STOP_LOSS_BRACKET_SL_RACE.value
                        exit_branch = ExitBranch.SL_LEG_RACE.value
                        # FALL THROUGH to the exit-event emit path below
                    else:
                        logger.error(
                            f"StopMonitor: {symbol} bracket SL won race "
                            f"AND fill-price recovery failed (sl_leg_id="
                            f"{watch.sl_leg_id or 'MISSING'}) — DB will "
                            f"record 'unknown_exit'. RECONCILE MANUALLY."
                        )
                        with self._watch_lock:
                            self._watches.pop(symbol, None)
                        with self._exit_lock:
                            self._exit_in_progress[symbol] = False
                        return
                else:
                    logger.error(
                        f"StopMonitor: {symbol} limit sell failed: {e} — "
                        f"falling back to close_position()"
                    )
                    # Fallback: market close. Same held_for_orders race
                    # applies — retry with backoff before giving up.
                    try:
                        fallback = await self._submit_with_held_qty_retry(
                            loop,
                            lambda: client.close_position(symbol),
                            label=f"{symbol} close_position",
                        )
                        order_id = fallback.get("id", "")
                        # D3 FIX 6: the limit could not even be SUBMITTED
                        # and close_position took over — that is a
                        # market_fallback BRANCH, not a new reason. Pre-fix
                        # this overwrote the reason with
                        # 'stop_loss_fallback', erasing the trigger the
                        # same way the escalation path did.
                        exit_branch = ExitBranch.MARKET_FALLBACK.value
                        logger.info(
                            f"StopMonitor: {symbol} fallback close_position — "
                            f"order={order_id} — awaiting fill confirmation"
                        )
                        exit_price = await self._poll_fill_price(
                            client, order_id, fallback_price=trigger_price,
                            timeout_s=self._MARKET_CLOSE_FILL_TIMEOUT_S,
                        )
                        if exit_price is None:
                            # Final retry — order may have filled in the
                            # poll-interval gap (same logic as escalate path).
                            try:
                                final = await loop.run_in_executor(
                                    None, client.get_order, order_id,
                                )
                                if str(final.get('status', '')).lower() == 'filled':
                                    exit_price = float(
                                        final.get('filled_avg_price')
                                        or trigger_price
                                    )
                                    logger.info(
                                        f"StopMonitor: {symbol} fallback close "
                                        f"fill confirmed on final retry "
                                        f"@ ${exit_price:.4f}"
                                    )
                            except Exception:
                                pass
                            if exit_price is None:
                                # Downgraded ERROR→WARNING (2026-05-11):
                                # sync_positions()/_try_get_fill() will
                                # reconcile from Alpaca order history.
                                logger.warning(
                                    f"StopMonitor: {symbol} fallback close "
                                    f"({order_id[:8]}) did not confirm fill "
                                    f"within {self._MARKET_CLOSE_FILL_TIMEOUT_S}s "
                                    f"— using trigger_price=${trigger_price:.2f} "
                                    f"as placeholder. sync_positions() will "
                                    f"reconcile from order history."
                                )
                                exit_price = trigger_price
                                # D3 FIX 6/7: we never observed a fill, so
                                # this is the LAST_RESORT branch — same
                                # contract as the escalation path. Pre-fix
                                # this wrote a CONFIRMED exit at
                                # trigger_price (reason 'stop_loss_fallback'
                                # ≠ 'stop_loss_unconfirmed'), i.e. a
                                # fabricated fill price + P&L, exactly the
                                # SMU/QBTZ failure the confirmed=False
                                # contract exists to prevent.
                                exit_reason = (
                                    ExitReason.STOP_LOSS_UNCONFIRMED.value)
                                exit_branch = ExitBranch.LAST_RESORT.value
                    except Exception as e2:
                        # Race condition: bracket closed the position before our
                        # fallback ran. Try the same SL-leg recovery used by the
                        # outer race branch — same root cause (PN 5/7 incident).
                        if self._is_race_condition_error(e2):
                            recovered2 = None
                            if watch.sl_leg_id:
                                try:
                                    recovered2 = await self._poll_fill_price(
                                        client, watch.sl_leg_id,
                                        fallback_price=trigger_price,
                                        timeout_s=3.0,
                                    )
                                except Exception as poll_err:
                                    logger.warning(
                                        f"StopMonitor: {symbol} SL leg poll "
                                        f"error: {poll_err}"
                                    )
                            if recovered2 is not None:
                                logger.info(
                                    f"StopMonitor: {symbol} bracket SL won race "
                                    f"during fallback — recovered exit "
                                    f"${recovered2:.2f}"
                                )
                                exit_price = recovered2
                                order_id = watch.sl_leg_id
                                exit_reason = ExitReason.STOP_LOSS_BRACKET_SL_RACE.value
                                exit_branch = ExitBranch.SL_LEG_RACE.value
                                # Fall through to exit-event emit
                            else:
                                logger.error(
                                    f"StopMonitor: {symbol} bracket SL race "
                                    f"during fallback AND recovery failed "
                                    f"(sl_leg_id="
                                    f"{watch.sl_leg_id or 'MISSING'}) — DB "
                                    f"will record 'unknown_exit'. RECONCILE."
                                )
                                with self._watch_lock:
                                    self._watches.pop(symbol, None)
                                with self._exit_lock:
                                    self._exit_in_progress[symbol] = False
                                return
                        else:
                            # CORD 5/8: bracket OCO gone (bulk-cancel killed
                            # both legs), position naked. FABC 2026-06-09:
                            # consolidated into _place_emergency_stop_fallback
                            # so the same safety net fires from EVERY failed
                            # exit branch.
                            await self._place_emergency_stop_fallback(
                                loop, client, symbol, trigger_price,
                                watch=watch,
                                reason=f"limit_err={e}; close_err={e2}",
                            )
                            with self._watch_lock:
                                self._watches.pop(symbol, None)
                            with self._exit_lock:
                                self._exit_in_progress[symbol] = False
                            return

            # Position confirmed flat (or we've exhausted retries with a
            # known-bad price). NOW safe to cancel any surviving SL leg and
            # use the actual fill price in the exit event. Every exit path
            # above either set exit_price to a real fill or to trigger_price
            # as a last-resort; `None` is impossible here, but defensive.
            if exit_price is None:
                exit_price = trigger_price
            if watch.sl_leg_id:
                try:
                    await loop.run_in_executor(
                        None, client.cancel_order, watch.sl_leg_id
                    )
                    logger.info(
                        f"StopMonitor: {symbol} cancelled SL leg {watch.sl_leg_id}"
                    )
                except Exception as e:
                    logger.warning(
                        f"StopMonitor: {symbol} SL cancel failed (may be filled): {e}"
                    )

            # Emit exit event for main thread. shares = qty_to_sell (the
            # reconciled broker qty), not watch.shares, so downstream P&L
            # math reflects the ACTUAL qty closed (catches APT/MLTX-class
            # orphans where watch.shares lagged the broker view).
            #
            # confirmed=False ONLY for BRANCH_LAST_RESORT (stop_loss_unconfirmed)
            # — that's the path where every retry failed and we have NO actual
            # fill report from the broker. Consumer must NOT write a confirmed
            # exit_price/pnl/exited_at — the orphan reconciler picks it up.
            self._emit_stop_exit_event(
                symbol, watch, exit_price,
                qty=qty_to_sell, order_id=order_id,
                exit_reason=exit_reason, exit_branch=exit_branch,
                trigger_price=trigger_price, pricing_method=pricing_method,
                limit_price=limit_price, bid=bid, ask=ask,
                bid_size=bid_size, ask_size=ask_size,
            )

        except Exception as e:
            logger.error(f"StopMonitor: {symbol} exit execution error: {e}")
            with self._exit_lock:
                self._exit_in_progress[symbol] = False

    async def _subscribe_symbol(self, symbol: str) -> None:
        """Subscribe to trade and quote updates for a symbol.

        IMPORTANT: Cannot call self._stream.subscribe_trades() here because
        that method uses asyncio.run_coroutine_threadsafe().result() which
        deadlocks when called from the same event loop. Instead, we directly
        register handlers and send the subscribe message asynchronously.
        """
        if self._stream:
            try:
                # Register handlers directly (bypass sync .subscribe_trades)
                self._stream._handlers["trades"][symbol] = self._on_trade
                self._stream._handlers["quotes"][symbol] = self._on_quote
                # Send subscribe message asynchronously (no .result() deadlock)
                # Guard: _ws may be None if stream hasn't connected yet —
                # _run_forever will pick up handlers on next reconnect via
                # _send_subscribe_msg() after _start_ws().
                if self._stream._ws:
                    await self._stream._send_subscribe_msg()
                    logger.debug(f"StopMonitor: subscribed to {symbol} (trades+quotes)")
                else:
                    logger.info(
                        f"StopMonitor: {symbol} handlers registered, "
                        f"WS not connected yet — will subscribe on connect"
                    )
            except Exception as e:
                logger.error(
                    f"StopMonitor: failed to subscribe {symbol}: {e}"
                )

    async def _unsubscribe_symbol(self, symbol: str) -> None:
        """Unsubscribe from trade and quote updates for a symbol.

        Uses SDK's _send_unsubscribe_msg (action=unsubscribe) instead of
        re-sending subscribe with the symbol removed — avoids Alpaca 400
        'invalid syntax' error when unsubscribing the last symbol.
        """
        if self._stream:
            try:
                self._stream._handlers["trades"].pop(symbol, None)
                self._stream._handlers["quotes"].pop(symbol, None)
                if self._stream._ws:
                    await self._stream._send_unsubscribe_msg("trades", [symbol])
                    await self._stream._send_unsubscribe_msg("quotes", [symbol])
                logger.debug(f"StopMonitor: unsubscribed from {symbol}")
            except Exception as e:
                logger.warning(
                    f"StopMonitor: failed to unsubscribe {symbol}: {e}"
                )

    async def _close_stream(self) -> None:
        """Close the WebSocket stream."""
        if self._stream:
            try:
                await self._stream.close()
            except Exception as e:
                logger.warning(f"StopMonitor: error closing stream: {e}")

    def _get_watched_symbols(self) -> list:
        """Get all symbols needing WebSocket subscription (stop + quote + print watches)."""
        with self._watch_lock:
            syms = set(self._watches.keys()) | set(self._quote_watches.keys())
        with self._print_watch_lock:
            syms |= set(self._print_watch_symbols)
        return list(syms)
