"""ORB (Opening Range Breakout) live trading engine.

Third strategy alongside bull flag + MACD wave in main.py process.
Fires at 9:35 ET on gap-up movers breaking the first 5-minute range high.

Lifecycle (per trading day):
  08:30 ET  build_universe() — seed candidates from bull flag cache
  09:30 ET  market open; bars start streaming via shared StopMonitor
  09:35 ET  5-min range closes; on_bar_close() computes range_high/low per symbol
  09:35+    check_entries() — features → filter → rank → dedup → plan → submit
  09:35+    check_exits()   — drain StopMonitor queue (lock/stop/force_close)
  15:45 ET  force_close_all()
  16:00+    reset_daily()

Config: orb.yaml. Feature flag: strategy.enabled (master kill switch).

Trade tagging: every DB row has strategy='orb' so per-strategy P&L filtering works.
"""
from __future__ import annotations

import contextlib
import copy
import logging
import math
import queue
import re
import threading
import time
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, time as dtime, timedelta, timezone
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from trading.buy_stop_guard import (
    BuyStopAction, BuyStopDecision, evaluate_buy_stop,
)
from trading import orb_correlation
from trading.orb_correlation import (asset_name, dedup_candidates, dedup_dropped, register_asset_name,
                                     symbol_family, symbol_super_group, wrapper_family_from_name)
from trading.orb_gap_gate import resolve_gap_input, gap_input_needs_today_open
from trading.orb_filter import (
    FeatureParam, assign_quintile, composite_score, load_feature_params,
)
from trading.orb_conviction import apply_adaptive_mult, load_adaptive_mults
from trading.orb_asset_class import (
    UNKNOWN as CLASS_UNKNOWN, classify_asset, effective_has_news,
    load_class_map, underlying_anchor,
)
from trading.orb_catalyst_veto import (
    DEFAULT_MIN_COHORT, anchor_cohort_counts, catalyst_veto_applies,
)
from trading.orb_pm_mult import (
    DEFAULT_HIGH_CUT_USD, DEFAULT_HIGH_MULT, DEFAULT_HIGH_MULT_NEWS,
    compute_pm_dollar_vol, pm_size_multiplier,
)
from trading.orb_rvol_tilt import (
    DEFAULT_EDGES as RVOL_TILT_DEFAULT_EDGES,
    DEFAULT_MULTS as RVOL_TILT_DEFAULT_MULTS,
    resolve_rel_volume_0935, resolve_rvol_tilt_mult,
)
from trading.orb_range_size_veto import (
    DEFAULT_MIN_RANGE_SIZE_PCT, range_size_veto_applies,
)
from trading.orb_pdr_veto import (
    DEFAULT_MIN_PDR_PCT, compute_prev_day_range_pct, pdr_veto_applies,
)
from trading.orb_g1_veto import (
    DEFAULT_PDR_MIN as G1_DEFAULT_PDR_MIN,
    DEFAULT_RV20_MIN as G1_DEFAULT_RV20_MIN,
    g1_reject,
)
from trading import orb_submit_timing as _submit_timing
from trading.orb_planner import OrbTradePlan, OrbTradePlanner, PlannerReject
from trading.orb_winner_stack import (
    DEFAULT_ATR_K, DEFAULT_SCALE_FRAC, DEFAULT_SCALE_LEVEL_R,
    FLOOR_BOUND, atr14_t1, floored_stop, scale_params,
)
from trading.orb_touchgo_filter import (
    TouchgoConfig, evaluate_rule_d, evaluate_rule_m, find_breakout_bar_ts,
    load_touchgo_config,
)
from trading.exit_reasons import ExitReason
from trading.orb_target_limit import (
    RestOutcome, cancel_resting_target, reconcile_orphan_targets, reprice_target,
    target_client_order_id,
)
from trading import touchgo_audit as _tg_audit
from trading import live_guardrail
from trading.orphan_reconciler import (
    ReconcilerConfig, peer_strategies_for, reconcile_strategy_orphans,
)
from trading.stop_monitor import build_exit_update
from trading import orb_add_on
from trading import exit_qty_guard as _exit_qty_guard


logger = logging.getLogger(__name__)


# Runtime output paths (dry-run ledger, selection audit, news-lag snapshot
# dir). Relative paths resolve against the repo root at write time
# (_resolve_orb_path). Same defect class as the 9/25 HOD ledger incident
# (trading/hod_break_engine.py): tests that build an ORBEngine and exercise
# these code paths without redirection append fixture rows to the LIVE
# files. tests/conftest.py::_isolated_orb_state monkeypatches all three to
# tmp_path for every test — do not read these constants directly in a test
# expecting the production path.
DEFAULT_DRY_LEDGER_PATH = 'logs/orb_dry_ledger.csv'
DEFAULT_SELECTION_AUDIT_PATH = 'logs/orb_selection_audit.jsonl'
DEFAULT_NEWS_SNAPSHOT_DIR = 'logs'


def _resolve_orb_path(path_str: str):
    """Resolve a configured/default ORB output path.

    Absolute paths (as monkeypatched by tests, e.g. str(tmp_path / '...'))
    are returned as-is. A relative path (the production default) resolves
    against the repo root (parent of trading/), using the module's own
    __file__ so the legacy `patch('trading.orb_engine.__file__', ...)`
    style still redirects it too.
    """
    from pathlib import Path as _Path
    p = _Path(path_str)
    if p.is_absolute():
        return p
    return _Path(__file__).resolve().parent.parent / p


# Max calendar-day age tolerated for a cached prev-day daily bar before the
# ORB feature path force-refetches it from Alpaca. The prior *trading* day is
# at most 4 calendar days behind "today" (Tue after a Monday market holiday:
# prev trading day = Friday). A newest cached bar older than that means the
# nightly broad-universe refresh skipped this symbol — and silently using its
# stale close corrupts gap_pct / prev_day_close_position, which flips the
# composite quintile and changes which symbols ORB trades (ASTN/PLTG on
# 2026-05-29: prod's daily_bars were frozen at 05-22).
_PREV_BAR_STALENESS_MAX_DAYS = 4
# Vendor-corpse gate tolerance (2026-09-21): a snapshot daily bar older than
# this many calendar days before today ET = dead symbol. Must cover a long
# weekend plus one holiday; "< today" was wrong (see build_orb_universe_from_snapshots).
STALE_SNAPSHOT_MAX_AGE_DAYS = 4


def _newest_bar_date(bars) -> Optional[date]:
    """Most-recent bar date from a list of daily-bar dicts/rows, or None.

    Normalizes the 'date' field, which is a 'YYYY-MM-DD' string from the DB
    cache but a datetime.date from the Alpaca range fetch.
    """
    latest: Optional[date] = None
    for b in bars:
        raw = b.get('date') if isinstance(b, dict) else getattr(b, 'date', None)
        if raw is None:
            continue
        if isinstance(raw, datetime):
            d = raw.date()
        elif isinstance(raw, date):
            d = raw
        else:
            try:
                d = datetime.strptime(str(raw)[:10], '%Y-%m-%d').date()
            except (ValueError, TypeError):
                continue
        if latest is None or d > latest:
            latest = d
    return latest

STRATEGY_NAME = 'orb'

# Market hours (ET)
ET_OFFSET_EDT_HOURS = 4   # Mar-Nov (EDT: ET+4 = UTC)
ET_OFFSET_EST_HOURS = 5   # Nov-Mar (EST: ET+5 = UTC)


@dataclass
class RangeData:
    """5-min opening range for one symbol (9:30-9:35 ET).

    range_open: price at the open of the 9:30 bar — used as the REFERENCE
    price for gap/size/high_20d features (matches BT's study_orb_features.py,
    where `open_p = rb['open'].iloc[0]` is the denominator for these features).
    Do NOT use range_high as the reference — on breakout days this systematically
    shifts gap_pct and range_size_pct.
    """
    symbol: str
    range_high: float
    range_low: float
    range_volume: int        # total volume across the 5 range bars
    range_avg_bar_range_pct: float  # avg (high-low)/close across bars
    range_close: float       # close of the 5th bar (9:34 bar)
    range_start_ts: pd.Timestamp
    bars_green: int = 0      # count of green bars in range
    last_bar_green: bool = False
    range_open: float = 0.0  # open price of 9:30 bar (reference for gap features)


@dataclass
class CandidateState:
    """Per-symbol state for one trading day. State is ADDITIVE across ticks —
    build_universe is idempotent and preserves fields already populated."""
    symbol: str
    # Range data populated when 5-min range closes (once, then immutable)
    range_data: Optional[RangeData] = None
    # Features computed at 9:35 (one-shot)
    features: Optional[Dict[str, float]] = None
    composite: Optional[float] = None
    quintile: Optional[str] = None
    # Plan / order tracking
    plan_submitted: bool = False
    order_id: Optional[str] = None        # Alpaca order_id for the stop-buy entry
    order_submitted_at: Optional[datetime] = None  # for 10:35 ET time-stop cancellation
    rejected_reason: Optional[str] = None
    bars_subscribed: bool = False         # tracks whether we've asked StopMonitor to stream bars
    # Add-on pool gate telemetry (PREREG_LIVE_UNION.md gate extension,
    # 2026-10-01): the resolved gate inputs that admitted (or would have
    # admitted) this candidate into its matched add-on pool, set by
    # ORBEngine._run_pool_selection just before scoring. None for
    # production / pools with no gates configured.
    pool_gate_values: Optional[Dict[str, object]] = None
    # RVOL-at-09:35 (sizing.rvol_tilt, owner 2026-10-01): range_total_volume
    # / ADV20-scaled 5-min expectation -- SAME formula/value as the add-on
    # gate system's rel_volume_0935 (trading.orb_rvol_tilt.
    # resolve_rel_volume_0935). Set once at 9:35 feature time, alongside
    # `features`. None when ADV20/range volume unavailable (fail-open).
    rel_volume_0935: Optional[float] = None


@dataclass
class OpenPosition:
    """Tracked ORB position.

    While order_id is non-empty: entry order is PENDING (no fill yet).
    Once order_id is cleared: position is filled + StopMonitor watching.
    Matches the MACD wave pattern.
    """
    symbol: str
    entry_price: float             # fill_price when filled; limit_price while pending
    stop_price: float
    shares: int
    trade_id: int
    order_id: str                  # cleared ('') once fill confirmed + stop_monitor armed
    entry_time: datetime           # submit time while pending; fill time once filled
    range_high: float
    range_low: float
    lock_arm_at_r: float
    lock_stop_r: float
    composite_score: float
    quintile: str
    # Safety-net leg IDs for cleanup on exit (populated from submit response)
    tp_leg_id: str = ''
    sl_leg_id: str = ''
    # 2026-10-27 (LABX): set by the partial-fill stall cancel when the entry was a
    # bracket; _confirm_fill then re-protects the filled shares if the cancel
    # took the bracket legs down with the parent.
    legs_replace_pending: bool = False
    # Slippage attribution — set at entry submit, consumed at fill time.
    # bar_close_price: BT reference level (range_high — what BT uses as the
    #   fill trigger; anything above it is real slippage on top of the 30bps
    #   planner buffer). drift_bar_to_fill_bps = (fill - this) / this × 10000.
    # order_submitted_at: submit timestamp (UTC) — enables submit_to_fill_ms.
    # entry_quote_ask: NBBO ask at submit — enables drift_ask_to_fill_bps.
    bar_close_price: Optional[float] = None
    order_submitted_at: Optional[datetime] = None
    entry_quote_ask: Optional[float] = None
    # Touchgo filter state (Rule M / Rule D).
    # breakout_bar_ts = the MARKET breakout bar (first 1-min bar with
    # high > range_high), captured during the pending/early phase by
    # _ensure_breakout_bar_ts — what BT keys touchgo to (parity). Rule M is
    # evaluated at the bar event with timestamp == breakout_bar_ts, Rule D at
    # +1min. Under the legacy breakout_bar_source='fill' rollback it is instead
    # the minute-floor of the fill time (pre-2026-06 behaviour).
    breakout_bar_ts: Optional[datetime] = None
    rule_m_evaluated: bool = False
    rule_d_evaluated: bool = False
    # FABC 2026-06-09 fix: track when we first saw a partial fill, so we can
    # tell the difference between "broker is still working the order" and
    # "broker stalled mid-fill, time to cancel + accept the partial". None
    # until first partial observed; reset on terminal-state transition.
    first_partial_at: Optional[datetime] = None
    # KOLD/PLTU/TSDD 2026-07-03 fix: the position's own range-end timestamp
    # (range_start + range_minutes), captured at entry submit from the
    # candidate's range_data. Breakout-bar keying uses THIS as the search
    # anchor instead of re-deriving a "session open" from the current bars
    # window — streamed windows usually lack the 9:30 bar (Alpaca WS delivers
    # from subscribe-time forward), which made the old anchor heuristic fall
    # through to the 14:30Z bar (10:30 ET during EDT) and key Rule M/D one
    # hour late. None on rehydrated positions → capture declines (touchgo
    # correctly inert for positions recovered mid-session).
    range_end_ts: Optional[datetime] = None
    # Highest filled_qty observed so far on this order. Used by the
    # partial-fill polling loop to suppress duplicate INFO logs when the
    # broker reports the same qty across multiple polls.
    last_observed_filled_qty: int = 0
    # AAOZ 2026-10-07: partial-fill stall cancel state. `stall_cancel_sent_at`
    # = first stall-cancel attempt (starts the "cancel must be confirmed
    # within the stall timeout" clock); `stall_cancel_acked` = a cancel call
    # returned without raising (a raised cancel is retried on the next tick).
    stall_cancel_sent_at: Optional[datetime] = None
    stall_cancel_acked: bool = False
    # --- ORB winner stack (2026-08-22) ---------------------------------
    # ATR14 ending T-1 (shared trading/orb_winner_stack.atr14_t1), computed
    # at SUBMIT time (T-1 data — fill-independent); the floored stop itself
    # anchors on the ACTUAL FILL price at _confirm_fill (review P1-3).
    # None = unavailable => floor fail-open to range_low.
    atr14: Optional[float] = None
    # Scale-out lifecycle. `pos.shares` is reduced to the runner qty when a
    # scale fill books (P0-2); the final exit writes pnl ONCE as
    # scale_pnl + runner leg (P0-3). scaled_at != None means a scale leg is
    # booked — this drives FLAG-INDEPENDENT rehydration (review P1-7).
    scale_armed: bool = False
    scale_qty: int = 0
    scale_price: Optional[float] = None
    scale_pnl: float = 0.0
    scaled_at: Optional[datetime] = None
    # Touchgo retry payload when force_exit was no-op'd by an in-flight
    # scale submission (P1-1 race): (reason, exit_price, detail) retried on
    # the next bar event instead of silently losing the cut.
    touchgo_retry: Optional[tuple] = None
    # --- ORB target-resting-limit (2026-09-29) -------------------------
    # docs/orb_target_limit_spec_20260929.md, trading/orb_target_limit.py.
    # target_resting=True once a touchgo target has been rested as a real
    # broker-side limit (the entry bracket's TP leg repriced from the
    # unreachable safety price). tp_leg_id is repointed to the NEW leg id on
    # every successful reprice (Alpaca replace mints a fresh order id).
    target_resting: bool = False
    target_price: float = 0.0
    target_rested_at: Optional[datetime] = None
    target_last_replace_ts: float = 0.0
    # Delta-tracking for _poll_target_fills (rule 6, 2026-09-29 follow-up):
    # cumulative filled_qty already booked (as a partial or the final full
    # close) off this resting leg, so a repeated poll on a still-resting,
    # still-partially-filled order books only the NEW shares each tick —
    # mirrors last_observed_filled_qty's role on the entry side.
    target_last_booked_qty: int = 0
    # 2026-09-30 fix (docs/orb_parity_20260930.md, ported from HOD's
    # 1b3584f): True once _confirm_fill has persisted fill_price/filled_at
    # for this position, OR the position was rehydrated from a DB row that
    # already carried a fill (boot recovery of a still-open trade). A
    # restart-triggered reconciliation that calls _confirm_fill again on
    # such a position must not re-stamp fill_price/filled_at/filled_qty —
    # see the guard in _confirm_fill. Defaults False so every pre-existing
    # call site (fresh pending -> first fill) is unaffected.
    already_confirmed: bool = False
    # ORB add-on pool exit overrides (owner 2026-10-01, P1 half-out at
    # +1R). Resolved ONCE at entry (trading.orb_addon_gates.
    # resolve_pool_exit_params) and carried on the position + persisted to
    # pattern_data.pool_exit so a restart re-hydrates the SAME pool's exit
    # behaviour instead of silently falling back to production. Empty
    # dict (production / ungated pools) -> every consumer's own
    # pool_exit.get(key, production_default) is unchanged (byte-identical).
    pool_id: str = 'production'
    pool_exit: Dict[str, float] = field(default_factory=dict)
    # --- ORB one-more-entry-after-R "ADD" (owner 2026-10-01) -----------
    # trading/orb_add_on.py (pure sizing/trigger/stop-mode module), config
    # exit.add_on / pool override exit_add_on. add_on_cfg resolved ONCE at
    # submit (same post-hoc-attribute convention as pool_exit) -- {} means
    # "no pool override", every read falls back to ORBEngine.add_on_cfg via
    # orb_add_on.add_on_param. Runtime state (adds/add_count/combined_avg_
    # price) persisted to pattern_data.add_on so a restart rehydrates the
    # SAME combined position instead of reverting to the base fill alone.
    add_on_cfg: Dict = field(default_factory=dict)
    add_count: int = 0
    adds: List[Dict] = field(default_factory=list)       # [{at_r, px, qty, ts}, ...]
    combined_avg_price: Optional[float] = None             # None until the first add books
    add_be_leg: Optional[Dict] = None                       # stop_mode='add_breakeven' tracking
    add_be_pnl: float = 0.0                                 # booked once the add_be_leg exits
    add_pending_order_id: str = ''                          # in-flight add buy; '' = none
    # 2026-11-24 (RAMZ): a bracket leg's qty can never change (Alpaca 42210000), so the added
    # shares get their OWN plain stop-sell; its order ids live here (persisted in add_on).
    add_stop_leg_ids: List[str] = field(default_factory=list)


ADVANCED_ORDER_CLASSES = frozenset({'bracket', 'oco', 'oto'})


def _add_on_pdata(row: Dict) -> Dict:
    """The `add_on` block of a trades row's pattern_data (JSON string or dict), {} when absent or
    unparseable (WARNING: the caller then prices the row off its base fill). Module-level so test
    harnesses that borrow engine methods onto a fake engine keep working."""
    raw = (row or {}).get('pattern_data')
    if not raw:
        return {}
    import json as _json
    try:
        pdata = _json.loads(raw) if isinstance(raw, str) else dict(raw)
    except (TypeError, ValueError) as e:
        logger.warning(f"FC DB SYNC: pattern_data unreadable for row {(row or {}).get('id')} ({e}) -- "
                       f"pricing off the base fill")
        return {}
    return dict(pdata.get('add_on') or {})


def _add_stop_ids_from_pdata(pdata: Dict) -> List[str]:
    """Rehydrate OpenPosition.add_stop_leg_ids from a trade's pattern_data (empty when absent)."""
    ids = dict((pdata or {}).get('add_on') or {}).get('add_stop_leg_ids') or []
    return [str(i) for i in ids]


class ORBEngine:
    """Opening Range Breakout trading engine.

    Thread model:
      * Main thread calls build_universe / check_entries / check_exits / force_close.
      * StopMonitor daemon thread emits bar-close events (via register_on_stop_monitor)
        and stop-exit events (via drain_exit_events filtered by strategy).
      * Bounded queue buffers bar events; main loop drains each tick.
    """

    STRATEGY_NAME = STRATEGY_NAME

    def __init__(
        self,
        alpaca_client,
        db,
        stop_monitor,
        notifier=None,
        config: Optional[dict] = None,
        order_stream=None,
        position_manager=None,
        dry_run: bool = False,
    ):
        """Initialize.

        Args:
            alpaca_client: AlpacaClient authenticated to ORB's account (paper in Phase 1).
            db: Database for trade persistence (shared across strategies).
            stop_monitor: Shared StopMonitor (market-data WS on main account, exits routed
                by strategy via alpaca_clients_by_strategy dict — see main.py wiring).
            notifier: Optional TelegramNotifier for alerts (prefixes with [ORB]).
            config: Parsed orb.yaml dict.
            order_stream: OrderStreamWatcher for this account's fills (optional but
                strongly recommended for fast fill detection).
            position_manager: Optional PositionManager for cross-strategy risk gates.
            dry_run: If True, logs plans but does NOT submit orders (for paper sanity).
        """
        cfg = config or {}
        self.alpaca = alpaca_client
        self.db = db
        self.stop_monitor = stop_monitor
        self.order_stream = order_stream
        self.notifier = notifier
        self.position_manager = position_manager
        self.dry_run = dry_run

        # Master kill switch — matches orb.yaml `strategy.enabled`
        self.enabled = bool(cfg.get('strategy', {}).get('enabled', False))
        # Production dry-run mode (docs/orb_dry_run_spec_20260925.md, 9/25):
        # full pipeline runs (universe/scoring/vetoes/ranking/slots) but at
        # the submit call it logs `[ORB DRY] WOULD BUY ...` + ledger row
        # instead of calling _submit_entry — zero orders, zero DB rows.
        # Mirrors addon_pools_dry_run's mechanism (one submit call, dry
        # branch), scoped to the 'production' pool. Requires `enabled: true`
        # to have any effect (an engine that's off never reaches submit).
        self.strategy_dry_run = bool(cfg.get('strategy', {}).get('dry_run', False))
        # Config baseline `strategy_dry_run` reverts to at each reset_daily —
        # the latency tripwire (below) or a guardrail pause may force True
        # mid-session/at boot, and that override must NOT survive into a day
        # where neither condition holds (docs/live_guardrails_spec_20260925.md G2).
        self._strategy_dry_run_cfg = self.strategy_dry_run
        self._tripwire_forced_dry_today = False

        # G1 pre-open check (docs/live_guardrails_spec_20260925.md): a book
        # the guardrail has PAUSED (data/guardrail_state.json) boots straight
        # into dry mode — zero real orders — until the owner clears it with
        # scripts/guardrail.py --clear orb "<reason>". Fail-open (never
        # raises): an unreadable state file is treated as UNPAUSED by
        # live_guardrail.is_paused itself (logs its own ERROR there).
        if live_guardrail.is_paused('orb'):
            self.strategy_dry_run = True
            logger.warning(
                "[ORB] guardrail: book is PAUSED (data/guardrail_state.json) "
                "— booting in DRY mode (zero real orders) until "
                "`scripts/guardrail.py --clear orb \"<reason>\"`")

        # Config sections
        uni = cfg.get('universe', {})
        entry_cfg = cfg.get('entry', {})
        exit_cfg = cfg.get('exit', {})
        # ORB target-resting-limit (2026-09-29, docs/orb_target_limit_spec_20260929.md).
        # Default False — byte-identical to today's chase-and-sell touchgo
        # exit when off (parity enforced by tests/test_orb_target_limit.py).
        self.target_resting_limit_enabled = bool(
            exit_cfg.get('target_resting_limit', False)
        )
        sizing_cfg = cfg.get('sizing', {})
        risk_cfg = cfg.get('risk', {})
        dedup_cfg = cfg.get('dedup', {})
        conflict_cfg = cfg.get('conflict', {})
        notifications_cfg = cfg.get('notifications', {}).get('telegram', {})
        safety_cfg = cfg.get('safety_net', {})
        # FABC 2026-06-09: how long to keep polling a partially-filled order
        # before giving up and accepting whatever filled. Set high enough that
        # a normal multi-fill order ("partial 1438 → partial 3188 → filled
        # 3188" inside a couple seconds) always reaches terminal `filled`
        # before timing out. Set low enough that a truly stuck broker order
        # doesn't strand the engine in a never-confirms state.
        fill_handling_cfg = cfg.get('fill_handling', {})
        self.partial_fill_stall_seconds_max = int(
            fill_handling_cfg.get('partial_fill_stall_seconds_max', 60)
        )
        # 2026-07-03 selection-race fix (CRCD/AVEX/FABC/RGNX): the 9:35:01
        # first-ranking event must see the FULL candidate field, not just the
        # subset whose 9:34 bars happened to have consolidated. Two layers:
        #   sweep_retry_delay_s  — post-open sweep re-fetches still-rangeless
        #                          candidates once after this delay (0=off).
        #   first_rank_grace_s   — check_entries defers the day's FIRST
        #                          placement burst while pool candidates are
        #                          still rangeless within this many seconds
        #                          after the range end (backstop; 0=off).
        self.sweep_retry_delay_s = float(entry_cfg.get('sweep_retry_delay_s', 4.0))
        # 2026-11-10 range-sweep hardening (docs/orb_range_sweep_hardening_spec_20261110.md):
        # the sweep keeps re-fetching still-rangeless names (one re-entrant pass
        # per tick, >= sweep_retry_delay_s apart) until this ET clock time.
        _dl = str(entry_cfg.get('sweep_deadline_et', '09:40:00')).split(':')
        self.sweep_deadline_et = dtime(int(_dl[0]), int(_dl[1]),
                                       int(_dl[2]) if len(_dl) > 2 else 0)
        self.first_rank_grace_s = float(entry_cfg.get('first_rank_grace_s', 25.0))
        # 2026-10-08 grace-waitlist fix (docs/orb_grace_waitlist_fix_20261008.md):
        # the grace waits ONLY for names that can still be ranked and placed.
        # Session volume below this floor (shares) = phantom print, never waited on.
        self.grace_min_session_volume = int(entry_cfg.get('grace_min_session_volume', 1000))
        # A cached spread older than this (s) is not trusted to exclude a name
        # (a 09:31 wide open-auction quote must not drop a name that tightens by 09:35).
        self.grace_quote_max_age_s = float(entry_cfg.get('grace_quote_max_age_s', 60.0))

        self.range_minutes = int(entry_cfg.get('range_minutes', 5))
        self.entry_slip_bps = float(entry_cfg.get('entry_slip_bps', 30))

        # Preplace-at-close (owner 2026-09-28, "1 sec latency is what we
        # need", docs/orb_preplace_spec_20260928.md). Default OFF —
        # byte-identical to today's post-09:35 ranking path when False.
        # When True: a provisional top-K is ranked off the Alpaca snapshot
        # daily-bar (== the opening range, only preplace_rank_lead_s before
        # 09:35:00) by a scheduled thread, buy-stop orders are submitted
        # CONCURRENTLY at 09:35:00.000 ET + preplace_submit_delay_s (never
        # earlier than 09:35:00.000 — a stop placed before the range closes
        # could trigger inside the range), then reconciled against the
        # FINAL range on the normal 09:35 tick.
        #
        # Submit-delay ordering hazard (2026-09-29, docs/orb_preplace_spec_
        # 20260928.md "Submit delay"): preplace_submit_delay_s widens the
        # gap between "provisional rank ready" (_preplace_state populated)
        # and "submit fired" (_preplace_submitted_today True). A normal
        # scanner tick CAN land inside that gap — it must not re-rank and
        # place its own order for a symbol the delayed submit already owns
        # (duplicate order). The guard lives in `_check_entries_locked`'s
        # eligible-candidate loop: any symbol still in `_preplace_state`
        # with `submitted=False` while `_preplace_submitted_today` is False
        # is skipped (`rejected_reason='preplace_submit_pending'`) and
        # logged, never passed to `_run_pool_selection`. Reconciliation
        # (`_reconcile_preplaced`, gated on `_preplace_submitted_today`)
        # takes over on the first tick after the submit callback returns —
        # success or failure. A per-symbol submit failure is never retried
        # by the normal path as a "new" entry with a fresh slot: it simply
        # stops being "pending" once `_preplace_submitted_today` flips
        # True, so it falls through to the ordinary eligibility check on
        # the very next tick (its `plan_submitted` was never set) — the
        # existing `[ORB PREPLACE] {sym} submit failed — no refill`
        # WARNING in `_preplace_submit_at_close` documents the failure.
        self.preplace_enabled = bool(entry_cfg.get('preplace_at_close', False))
        self.preplace_rank_lead_s = float(entry_cfg.get('preplace_rank_lead_s', 3.0))
        _preplace_submit_delay = float(entry_cfg.get('preplace_submit_delay_s', 0.0))
        if _preplace_submit_delay < 0:
            logger.warning(
                f"ORB: entry.preplace_submit_delay_s={_preplace_submit_delay} < 0 "
                f"— clamped to 0.0 (a preplace submit can never fire before "
                f"09:35:00.000 ET)")
            _preplace_submit_delay = 0.0
        self.preplace_submit_delay_s = _preplace_submit_delay
        self._preplace_armed_today = False       # scheduler armed once/day
        self._preplace_ranked_today = False      # provisional rank ran once/day
        self._preplace_submitted_today = False   # 09:35:00.0 submit fired once/day
        self._preplace_reconciled_today = False  # reconciliation ran once/day
        self._preplace_state: Dict[str, dict] = {}  # sym -> {plan, provisional_range_high/low, submitted, order_id}
        # 2026-10-06 (FIX_engine_preplace_budget_spec): provisional-pass vetoes
        # (sym -> reason) live HERE, never in `_pdr_vetoed_today`. A sibling dict,
        # not a key of `_preplace_state` (that dict is symbol-keyed and iterated).
        self._preplace_vetoed: Dict[str, str] = {}
        # Preplaced names the reconcile cancelled for being OUTSIDE the final
        # top-N: never in the BT's top-N, so they hold no budget slot (their DB
        # trade row would otherwise count as 'entered' and shrink the final pass).
        self._preplace_dropped_today: Set[str] = set()
        self._preplace_timers: tuple = ()        # (rank_timer, submit_timer) — kept so tests can inspect/cancel
        self.time_stop_minutes = int(entry_cfg.get('time_stop_minutes', 60))
        self.max_spread_bps = float(entry_cfg.get('max_spread_bps', 300))

        # Universe criteria (BT-parity: gap >= 5%, vol >= 500K, price $3-30)
        self.universe_source = uni.get('source', 'bull_flag_cache')
        self.universe_min_price = float(uni.get('min_price', 3.0))
        self.universe_max_price = float(uni.get('max_price', 30.0))
        self.universe_min_gap_pct = float(uni.get('min_gap_pct', 5.0))
        self.universe_min_prev_volume = int(uni.get('min_prev_volume', 500_000))

        # Add-on pools (PREREG_LIVE_UNION.md, owner GO 2026-09-21): symbols the
        # production gap/price thresholds exclude, admitted into their OWN
        # pool and run through the unchanged selection chain SEPARATELY
        # (never one shared pool — cell 1,327 showed a shared pool displaces
        # production picks through a pool-dependent stage). Default OFF;
        # dry_run defaults True so a new pool always ships silent first.
        from trading.orb_pool_defs import parse_addon_pools
        _addon = parse_addon_pools(uni)  # shared with the nightly BT (orb_pool_defs)
        self.addon_pools_enabled = _addon['enabled']
        self.addon_pools_dry_run = _addon['dry_run']
        self.addon_pools: List[Dict] = _addon['pools']
        # Gate extension (2026-10-01): loud WARNING on any pool key neither
        # membership matching nor evaluate_pool_gates reads — the 9/25
        # dropped-key lesson applied forward (docs/live_guardrails_spec_20260925.md).
        from trading.orb_addon_gates import warn_unknown_pool_keys
        for _pool_cfg in self.addon_pools:
            warn_unknown_pool_keys(_pool_cfg)
        logger.info(
            "ORB add-on pools: enabled=%s dry_run=%s pools=%s",
            self.addon_pools_enabled, self.addon_pools_dry_run,
            [p.get('name') for p in self.addon_pools],
        )
        # WARM-phase seed prewarming (docs/orb_latency_fix_spec_20260925.md).
        # Default OFF until the owner's GO. When True, build_orb_universe_
        # from_snapshots reuses snapshots already fetched on an earlier tick
        # instead of re-fetching the FULL candidate list every ~60s tick —
        # the 09:35 tick that gates the day's first submit measured 55-64s
        # (LATENCY TRIPWIRE, 9/22-9/23) almost entirely inside that one
        # bulk REST call. Flag false preserves the exact pre-9/25 behavior.
        execution_cfg = cfg.get('execution', {}) if isinstance(cfg.get('execution', {}), dict) else {}
        self.prewarm_seed_enabled = bool(execution_cfg.get('prewarm_seed', False))
        # G2 (docs/live_guardrails_spec_20260925.md): 'warn' is today's
        # behaviour (LATENCY TRIPWIRE logs + telegrams, orders keep flowing —
        # this is the defect the spec fixes: it fired for weeks as only a log
        # line). 'dry' forces the REST OF THE SESSION into strategy_dry_run.
        self.tripwire_action = str(execution_cfg.get('tripwire_action', 'warn')).strip().lower()
        if self.tripwire_action not in ('warn', 'dry'):
            logger.warning(
                f"ORB execution.tripwire_action={self.tripwire_action!r} is not "
                f"'warn'/'dry' — falling back to 'warn' (today's behaviour)")
            self.tripwire_action = 'warn'
        self._snapshot_cache: Dict[str, Dict] = {}   # symbol -> raw snapshot dict
        self._snapshot_cache_date: Optional[str] = None
        # Latency pass 2 (docs/orb_latency_pass2_spec_20260925.md), default
        # OFF — byte-identical to pre-9/25 behaviour when False. When True:
        # (1) the post-open range sweep never falls back to a REST bars
        # call — WS-delivered bars only, stragglers logged WARNING and left
        # rangeless for this burst; (2) ranked picks submit concurrently
        # (small thread pool) instead of serially.
        self.fast_submit_enabled = bool(execution_cfg.get('fast_submit', False))
        # Open-tick hard budget (docs/orb_open_tick_stall_20261002.md): the
        # 09:35 decision must never wait behind a slow universe scan.
        # build_orb_universe_from_snapshots derives a deadline from this.
        self.open_tick_budget_sec = float(execution_cfg.get('open_tick_budget_sec', 20.0))
        self._open_tick_exhausted_streak = 0   # consecutive exhausted open ticks this session
        logger.info(f"ORB WARM-phase seed prewarming: prewarm_seed={self.prewarm_seed_enabled} "
                    f"fast_submit={self.fast_submit_enabled} "
                    f"open_tick_budget_sec={self.open_tick_budget_sec}")

        # Day-scoped: symbol -> 'production' | pool.name (set by
        # build_orb_universe_from_snapshots; cleared in reset_daily).
        self._symbol_pool: Dict[str, str] = {}
        # 2026-09-30 fix (docs/orb_parity_20260930.md): gap-gate provenance
        # per symbol (gap_input_open/gap_input_prev_close/gap_pct/source/
        # timestamp) — set in build_orb_universe_from_snapshots, read by
        # _record_orb_dry_entry so the dry ledger carries the exact inputs
        # the gate used (a BT rebuild can then replay live's observed gap).
        self._gap_gate_inputs: Dict[str, dict] = {}

        self.max_concurrent = int(sizing_cfg.get('max_concurrent', 4))

        self.daily_loss_limit_usd = float(risk_cfg.get('daily_loss_limit_usd', -5000))
        self.safety_sl_pct = float(safety_cfg.get('sl_pct', 0.10))

        # Pre-committed kill rails (B+ 2026-08-15, design §5). ALL DB-derived
        # (restart-safe), ET-dated, realized-ORB-P&L only. Daily gates the LIVE
        # entry path; weekly flattens + pings; month pings ABANDON. Mirrors the
        # ignition _kill_blocked pattern incl. fail-closed on query error.
        # Env kill: ORB_KILL_RAILS=0.
        kr_cfg = risk_cfg.get('kill_rails', {}) or {}
        self.kill_rails_enabled = bool(kr_cfg.get('enabled', True))
        self.kill_daily_usd = float(kr_cfg.get('daily_usd', -500))
        self.kill_weekly_usd = float(kr_cfg.get('weekly_usd', -750))
        self.kill_month_abandon_usd = float(kr_cfg.get('month_abandon_usd', -1500))
        _kr_env = os.environ.get('ORB_KILL_RAILS')
        if _kr_env is not None:
            self.kill_rails_enabled = _kr_env.strip().lower() not in (
                '0', 'false', 'no', 'off', '')
        # Notify/act-once latches (reset on period roll in reset_daily; reset
        # on restart => at most one re-notify per still-breached period, like
        # ignition). _kill_query_fail_notified rate-limits the fail-safe log.
        self._kill_daily_notified = False
        self._kill_weekly_notified = False
        self._kill_weekly_flattened = False
        self._kill_month_notified = False
        self._kill_query_fail_notified = False
        self._kill_week_key: Optional[str] = None
        self._kill_month_key: Optional[str] = None
        # Boot line so a rail change is verifiable in the journal (2026-11-04: the rails were rescaled to the
        # $375-R sizing after the -$750 weekly rail flattened the paper book on ordinary noise).
        logger.info(f"[ORB] kill rails: enabled={self.kill_rails_enabled} daily=${self.kill_daily_usd:,.0f} "
                    f"weekly=${self.kill_weekly_usd:,.0f} month_abandon=${self.kill_month_abandon_usd:,.0f}")

        # PDT guard (B+ 2026-08-15, design §P1-10). Every ORB trade is a same-day
        # round trip = 1 day trade. On a MARGIN account with equity < threshold,
        # block the entry that would be the 4th day-trade in a rolling
        # 5-business-day window (DB-derived count, restart-safe). Account type +
        # multiplier read once at first entry check (init_account_guards).
        # Env kill: ORB_PDT_GUARD=0.
        pdt_cfg = risk_cfg.get('pdt_guard', {}) or {}
        self.pdt_guard_enabled = bool(pdt_cfg.get('enabled', True))
        self.pdt_max_daytrades_5d = int(pdt_cfg.get('max_daytrades_5d', 3))
        self.pdt_equity_threshold_usd = float(
            pdt_cfg.get('equity_threshold_usd', 25000))
        _pdt_env = os.environ.get('ORB_PDT_GUARD')
        if _pdt_env is not None:
            self.pdt_guard_enabled = _pdt_env.strip().lower() not in (
                '0', 'false', 'no', 'off', '')
        # Resolved at boot from the Alpaca account (multiplier + equity):
        #   None  -> not yet read; True/False -> PDT counter active this session.
        self._pdt_active: Optional[bool] = None
        self._pdt_account_type: Optional[str] = None   # 'cash'|'margin'|'unknown'
        self._pdt_block_notified = False

        # Latency tripwire (B+ 2026-08-15, design precondition #1 / item H).
        # WARNING + Telegram if the FIRST ORB order submit lands > this many
        # seconds after 09:35:00 ET. The PM/news prefetch is off the entry path
        # (B+ disables PM sizing), so the 32-73s regression should be gone —
        # this is the tripwire that proves it.
        self.latency_warn_secs = float(
            (cfg.get('entry', {}) or {}).get('first_submit_latency_warn_secs', 10.0))
        self._first_submit_latency_logged = False
        # Submit-timing instrumentation (2026-10-17, logging only): broker `submitted_at` of every order
        # submitted today (the tripwire reads the earliest) + (http_start, http_end) spans per _submit_entry call.
        self._broker_submit_ts: List[datetime] = []
        self._submit_spans: List[Tuple[float, float]] = []
        self._submit_timing_lock = threading.Lock()

        self.dedup_by_family = bool(dedup_cfg.get('by_family', True))
        self.dedup_by_super_group = bool(dedup_cfg.get('by_super_group', True))
        # 12/07: name-derived super-group is a NEW rule with no BT evidence — default OFF (spec orb_name_dedup_parity).
        self.dedup_name_super_group = bool(dedup_cfg.get('name_super_group', False))
        orb_correlation.set_name_super_group(self.dedup_name_super_group)
        logger.info(f"[ORB] dedup rule: by_family={self.dedup_by_family} by_super_group={self.dedup_by_super_group} "
                    f"name_super_group={self.dedup_name_super_group} (name-derived families ON, name-derived "
                    f"super-group {'ON' if self.dedup_name_super_group else 'OFF — static lists only'})")

        self.skip_if_any_strategy_has_symbol = bool(
            conflict_cfg.get('skip_if_any_strategy_has_symbol', True))

        # Filter + conviction params (loaded once, used repeatedly)
        filter_cfg = cfg.get('filter', {})
        self.filter_threshold = float(filter_cfg.get('threshold', 0.0))
        # Q1 filter — drop bottom-quintile candidates at ranking time. Default on.
        # Q1 was TRAIN-positive (+$6K) but OOS-negative (VAL -$5.1K, HOQ1+ -$3.4K).
        # BT validation: study_orb_q1q2_filter.py.
        self.skip_q1 = bool(filter_cfg.get('skip_q1', True))
        # PDR veto — skip picks whose PREV day range was quiet (<= min pct).
        # NO-REFILL: the vetoed pick's slot stays empty (backfill tested
        # toxic — see trading/orb_pdr_veto.py docstring for evidence).
        # Replica-validated +$55K / MDD −31% over Jan'25–Jul'26. Default on.
        pdr_cfg = filter_cfg.get('prev_day_range_veto', {}) or {}
        self.pdr_veto_enabled = bool(pdr_cfg.get('enabled', True))
        self.pdr_veto_min_pct = float(
            pdr_cfg.get('min_prev_day_range_pct', DEFAULT_MIN_PDR_PCT))
        _pdr_env = os.environ.get('ORB_PDR_VETO')
        if _pdr_env is not None:
            self.pdr_veto_enabled = _pdr_env.strip().lower() not in (
                '0', 'false', 'no', 'off', '')
        _pdr_min_env = os.environ.get('ORB_PDR_VETO_MIN_PCT')
        if _pdr_min_env:
            self.pdr_veto_min_pct = float(_pdr_min_env)
        self._pdr_vetoed_today: Set[str] = set()
        # G1 volatility-fingerprint veto (B+ 2026-08-15, frozen yaml §3).
        # KEEP iff BOTH return_volatility_20d >= rv20_min AND prev_day_range_pct
        # >= pdr_min; fail-open (keep) on rv20 None/NaN/0.0 or pdr None/NaN.
        # Post-ranking, slot consumed, NO refill (same as PDR). Shared math:
        # trading/orb_g1_veto.py. Env kill: ORB_G1_VETO=0.
        g1_cfg = filter_cfg.get('g1_veto', {}) or {}
        self.g1_veto_enabled = bool(g1_cfg.get('enabled', True))
        self.g1_rv20_min = float(
            g1_cfg.get('return_volatility_20d_min', G1_DEFAULT_RV20_MIN))
        self.g1_pdr_min = float(
            g1_cfg.get('prev_day_range_pct_min', G1_DEFAULT_PDR_MIN))
        _g1_env = os.environ.get('ORB_G1_VETO')
        if _g1_env is not None:
            self.g1_veto_enabled = _g1_env.strip().lower() not in (
                '0', 'false', 'no', 'off', '')
        # 2026-09-08 (V1 veto study): the rv20==0.0 short-history marker is
        # vetoed when this is on; NaN/missing still fails open.
        self.g1_short_history_veto = bool(g1_cfg.get('short_history_veto', False))
        # Opening-range-size veto (2026-09-08, V1 veto study). Post-ranking,
        # slot consumed, NO refill. Shared math: trading/orb_range_size_veto.py.
        # Env: ORB_RANGE_SIZE_VETO=0 disables; ORB_RANGE_SIZE_VETO_MIN_PCT overrides.
        rs_cfg = filter_cfg.get('range_size_veto', {}) or {}
        self.range_size_veto_enabled = bool(rs_cfg.get('enabled', False))
        self.range_size_veto_min_pct = float(
            rs_cfg.get('min_range_size_pct', DEFAULT_MIN_RANGE_SIZE_PCT))
        _rs_env = os.environ.get('ORB_RANGE_SIZE_VETO')
        if _rs_env is not None:
            self.range_size_veto_enabled = _rs_env.strip().lower() not in (
                '0', 'false', 'no', 'off', '')
        _rs_min_env = os.environ.get('ORB_RANGE_SIZE_VETO_MIN_PCT')
        if _rs_min_env:
            self.range_size_veto_min_pct = float(_rs_min_env)
        # Premarket dollar-volume sizing mult (2026-07-04, upsize-only).
        # Shared math: trading/orb_pm_mult.py. Cut frozen from H1-2025 TRAIN.
        sizing_pm_cfg = (cfg.get('sizing', {}) or {}).get('pm_dollar_vol_mult', {}) or {}
        self.pm_mult_enabled = bool(sizing_pm_cfg.get('enabled', True))
        self.pm_mult_high_cut = float(sizing_pm_cfg.get('high_cut_usd', DEFAULT_HIGH_CUT_USD))
        self.pm_mult_high = float(sizing_pm_cfg.get('high_mult', DEFAULT_HIGH_MULT))
        _pm_env = os.environ.get('ORB_PM_MULT')
        if _pm_env is not None:
            self.pm_mult_enabled = _pm_env.strip().lower() not in (
                '0', 'false', 'no', 'off', '')
        self._pm_dollar_vols: Dict[str, Optional[float]] = {}
        self._pm_fetch_done_day: Optional[date] = None
        # News gate on the PM mult (2026-07-10 A2 ship,
        # research/orb_news_catalyst_jul2026.md): above-cut trades WITH
        # premarket news → high_mult_news (2.0); WITHOUT news → high_mult
        # (de-boosted to 1.0 — the flat bucket). Fail-open: news fetch
        # failure → has_news None → no news boost. Rollback:
        # news_gate: false + high_mult: 1.5 (legacy), or ORB_PM_NEWS_GATE=0.
        self.pm_news_gate = bool(sizing_pm_cfg.get('news_gate', True))
        self.pm_mult_high_news = float(
            sizing_pm_cfg.get('high_mult_news', DEFAULT_HIGH_MULT_NEWS))
        _ng_env = os.environ.get('ORB_PM_NEWS_GATE')
        if _ng_env is not None:
            self.pm_news_gate = _ng_env.strip().lower() not in (
                '0', 'false', 'no', 'off', '')
        # RVOL-at-09:35 risk tilt (owner 2026-10-01, sizing.rvol_tilt, cell
        # 1,694 Part B, research/orb_freq/RESULT_1694.md): EV/risk
        # +20.1%/+12.7% in both selection directions. Disabled by default.
        # Shared math: trading/orb_rvol_tilt.py. Never refit edges/mults
        # without a walk-forward harness (same doctrine as orb_pm_mult.py).
        sizing_rvol_cfg = (cfg.get('sizing', {}) or {}).get('rvol_tilt', {}) or {}
        self.rvol_tilt_enabled = bool(sizing_rvol_cfg.get('enabled', False))
        _rvol_edges = sizing_rvol_cfg.get('edges', RVOL_TILT_DEFAULT_EDGES)
        self.rvol_tilt_edges = (float(_rvol_edges[0]), float(_rvol_edges[1]))
        _rvol_mults = sizing_rvol_cfg.get('mults', RVOL_TILT_DEFAULT_MULTS)
        self.rvol_tilt_mults = (
            float(_rvol_mults[0]), float(_rvol_mults[1]), float(_rvol_mults[2]))
        self.rvol_tilt_applies_to = set(
            sizing_rvol_cfg.get('applies_to', ['production']))
        logger.info(
            f"ORB RVOL tilt: enabled={self.rvol_tilt_enabled} "
            f"edges={self.rvol_tilt_edges[0]}/{self.rvol_tilt_edges[1]} "
            f"mults={self.rvol_tilt_mults[0]}/{self.rvol_tilt_mults[1]}/"
            f"{self.rvol_tilt_mults[2]} "
            f"applies_to={sorted(self.rvol_tilt_applies_to)}"
        )
        # symbol -> {'n_articles': int, 'headline': str} | None (fetch failed)
        self._news_flags: Dict[str, Optional[Dict]] = {}
        self._news_fetch_done_day: Optional[date] = None
        # 9:33 indexing-lag second pass (once/day, upgrade-only)
        self._news_refresh_done_day: Optional[date] = None
        # EoD lag-audit snapshot target (cwd-independent; tests override via
        # DEFAULT_NEWS_SNAPSHOT_DIR, monkeypatched by
        # tests/conftest.py::_isolated_orb_state)
        self._news_snapshot_dir = str(_resolve_orb_path(DEFAULT_NEWS_SNAPSHOT_DIR))
        # Asset-class rule (2026-07-11): news boost requires POSITIVE
        # identification as a common stock — wrappers/unknown are
        # structurally ineligible (trading/orb_asset_class.py).
        self._asset_class: Dict[str, str] = {}
        self._class_map: Optional[Dict[str, str]] = None
        # Catalyst-required veto (2026-07-18, owner-approved −$36K):
        # newsless-and-alone picks vetoed, slot consumed. Rollback:
        # filter.catalyst_veto.enabled: false or ORB_CATALYST_VETO=0.
        _cv_cfg = (filter_cfg.get('catalyst_veto', {}) or {})
        self.catalyst_veto_enabled = bool(_cv_cfg.get('enabled', True))
        self.catalyst_min_cohort = int(
            _cv_cfg.get('min_cohort', DEFAULT_MIN_COHORT))
        _cv_env = os.environ.get('ORB_CATALYST_VETO')
        if _cv_env is not None:
            self.catalyst_veto_enabled = _cv_env.strip().lower() not in (
                '0', 'false', 'no', 'off', '')
        self._anchor_cache: Dict[str, Optional[str]] = {}
        self._class_names: Dict[str, str] = {}
        # Touchgo filter (Rule M = entry-bar close-pos < 0.5; Rule D = bar-1
        # revert ≥ 0.75R → exit at entry -0.5R). Shared module
        # trading/orb_touchgo_filter.py imported by both LIVE and BT for parity.
        # Walk-forward validated +$27K OOS / +$44K full-timeline. Default on.
        self.touchgo_cfg: TouchgoConfig = load_touchgo_config(
            filter_cfg.get('touchgo', {})
        )
        # ORB winner stack (2026-08-22): TWO independent default-OFF exit
        # flags — SZ1 ATR stop-floor + 40%@+3R scale-out. Frozen semantics in
        # trading/orb_winner_stack.py (shared with the BT pipeline — parity
        # by construction). Env kills: ORB_ATR_FLOOR=0 / ORB_SCALE_OUT=0.
        # Flags OFF = byte-identical legacy behavior (validation gate 3.1).
        ws_atr_cfg = (exit_cfg.get('atr_stop_floor') or {})
        self.atr_floor_enabled = bool(ws_atr_cfg.get('enabled', False))
        self.atr_floor_k = float(ws_atr_cfg.get('k', DEFAULT_ATR_K))
        _af_env = os.environ.get('ORB_ATR_FLOOR')
        if _af_env is not None:
            self.atr_floor_enabled = _af_env.strip().lower() not in (
                '0', 'false', 'no', 'off', '')
        ws_sc_cfg = (exit_cfg.get('scale_out') or {})
        self.scale_out_enabled = bool(ws_sc_cfg.get('enabled', False))
        self.scale_frac = float(ws_sc_cfg.get('frac', DEFAULT_SCALE_FRAC))
        self.scale_level_r = float(
            ws_sc_cfg.get('level_r', DEFAULT_SCALE_LEVEL_R))
        _sc_env = os.environ.get('ORB_SCALE_OUT')
        if _sc_env is not None:
            self.scale_out_enabled = _sc_env.strip().lower() not in (
                '0', 'false', 'no', 'off', '')
        # ORB ADD-ON (owner 2026-10-01, "one more entry after R"): resolved
        # ONCE here as the PRODUCTION defaults dict (fully defaulted, unlike
        # a pool override which stays partial) — trading/orb_add_on.py.
        # Absent from orb.yaml entirely -> enabled False -> every add-on
        # code path below is a no-op, byte-identical to pre-feature
        # behaviour (tests/test_orb_add_on.py::TestByteIdentical).
        self.add_on_cfg: Dict = {
            **orb_add_on.DEFAULT_ADD_ON,
            **orb_add_on.resolve_add_on_params(exit_cfg.get('add_on') or {}),
        }
        if self.atr_floor_enabled or self.scale_out_enabled:
            logger.info(
                f"[ORB] WINNER STACK: atr_stop_floor="
                f"{'ON' if self.atr_floor_enabled else 'off'} "
                f"(k={self.atr_floor_k}) scale_out="
                f"{'ON' if self.scale_out_enabled else 'off'} "
                f"(frac={self.scale_frac}, level_r={self.scale_level_r})"
            )
        # Buy-stop rejection guard (shared with bull flag via
        # trading/buy_stop_guard.py — parity by construction). Reads
        # config.yaml::trading.marketable_limit_fallback for enabled flag +
        # rebump_buffer. Defaults to enabled with $0.02 buffer.
        # See docs/irez_ttgt_paper_vs_prod_divergence.md.
        try:
            from config import Config as _Config
            self._buy_stop_guard_cfg = _Config().marketable_limit_fallback_cfg
        except Exception as e:
            logger.warning(
                f"ORBEngine: failed to load marketable_limit_fallback_cfg: {e} "
                f"— defaulting to enabled with $0.02 buffer"
            )
            self._buy_stop_guard_cfg = {"enabled": True, "rebump_buffer": 0.02}
        self.z_params: Dict[str, FeatureParam] = (
            load_feature_params(filter_cfg) if filter_cfg.get('features') else {}
        )
        self.quintile_cutoffs: List[float] = list(cfg.get('quintile_cutoffs', []))
        if len(self.quintile_cutoffs) != 4:
            raise ValueError(
                f"orb.yaml quintile_cutoffs must be length 4, got {self.quintile_cutoffs}"
            )
        self.adaptive_mults = load_adaptive_mults(cfg.get('adaptive_mults', {}))

        # Ranking order
        ranking_cfg = cfg.get('ranking', {})
        self.ranking_order = ranking_cfg.get('order', ['Q4', 'Q5', 'Q3', 'Q2', 'Q1'])

        # Force close time (ET)
        fc_str = exit_cfg.get('force_close_time_et', '15:45')
        hour, minute = [int(x) for x in fc_str.split(':')]
        self.force_close_hour_et = hour
        self.force_close_minute_et = minute

        # EOD exit pricing mode (trading/eod_exit.py) — default 'market' is
        # TODAY's behaviour (close_position, unchanged below); absent from
        # orb.yaml, so this key defaults byte-identical. 'limit_then_market'
        # and 'moc' are measurement options, flag-gated OFF by default.
        self.eod_exit_mode = str(exit_cfg.get('eod_exit_mode', 'market'))
        self.eod_limit_timeout_s = float(exit_cfg.get('eod_limit_timeout_s', 20.0))

        # Last-entry cutoff (ET). BT picks top-K once at 9:35 ET and never
        # submits new entries afterward. Live allows a short window for
        # bar-stream latency / backfill / candidates arriving slowly, but
        # hard-blocks new submits past this time. Default 10:00 ET = 25-min
        # window post range-close. Raise to be more permissive; lower to
        # tighten to BT-exact behavior. See `check_entries` for the guard.
        le_str = entry_cfg.get('last_entry_submit_time_et', '10:00')
        le_hour, le_minute = [int(x) for x in le_str.split(':')]
        self.last_entry_hour_et = le_hour
        self.last_entry_minute_et = le_minute
        self._late_entry_cutoff_logged = False
        # Post-open range-sweep done flag (one-shot per day). See _ensure_ranges_post_open.
        self._post_open_range_sweep_done = False
        # Bumped by every daily reset: a sweep whose REST fetch ran outside
        # `_lock` compares it at ingest to discard a prior day's result.
        self._daily_epoch = 0
        # Serialises concurrent outside-the-lock sweeps (scanner tick vs drain
        # thread): the 2nd caller waits here (as it used to wait on `_lock`)
        # and then sees the sweep done. Never acquired while holding `_lock`.
        self._sweep_flight_lock = threading.Lock()
        self._sweep_tls = threading.local()  # .release_lock set by _sweep_outside_lock
        # The 4s consolidation-lag retry inside the sweep runs at most once
        # per day, even when the grace gate re-arms the sweep (2026-07-04).
        self._sweep_retry_used_today = False
        self._sweep_retry_count_today = 0          # retry passes run today (11/10 hardening)
        self._sweep_pass_count_today = 0           # fetch passes run today
        self._sweep_last_pass_mono = 0.0           # monotonic time of the last pass end
        self._sweep_initial_missing: List[str] = []  # rangeless at the first pass today
        self._sweep_classes_today: Dict[str, str] = {}  # sym -> no_bars/short_window_interior_gap/short_window_trailing/no_open_bar
        self._standin_skip_logged: Set[str] = set()  # symbols whose 'stand-in not ranked' INFO fired today
        self._sweep_degraded_alarmed_today = False  # the ERROR fires once per day

        # Planner (stateless, built once)
        self.planner = OrbTradePlanner(cfg)

        # Universe (refreshed daily at 8:30 ET)
        self.universe: Set[str] = set()
        self._universe_cutoff_logged_date: Optional[str] = None
        self.universe_date: Optional[str] = None  # 'YYYY-MM-DD'

        # Per-day state
        self.candidates: Dict[str, CandidateState] = {}   # symbol -> state
        self.open_positions: Dict[str, OpenPosition] = {}  # symbol -> position
        self.daily_pnl: float = 0.0
        self.daily_loss_limit_logged: bool = False

        # Fill-rate telemetry. Backtest expects ~73% overall fill rate on
        # top-K picks (see study_orb_fill_rate.py validation). Alerts if
        # live numbers diverge meaningfully from expectation.
        self.daily_n_placed: int = 0      # orders submitted today
        self.daily_n_filled: int = 0      # orders that actually filled today
        self.daily_n_time_stop_canceled: int = 0  # unfilled past 10:35 ET
        self.daily_summary_sent: bool = False

        # Graceful shutdown flag (set by signal handler in main.py).
        # Checked in check_entries / check_exits to bail early.
        self.shutdown_requested: bool = False

        # Bar event queue (fed by StopMonitor bar handler, drained by scanner tick)
        self._bar_event_queue: "queue.Queue" = queue.Queue(maxsize=1000)
        self._bar_queue_full_logged = False
        self._bar_handler_registered = False

        # --- 09:35 entry path: dedicated drain thread (2026-09-18) ---------
        # The scanner's cycle owns its thread for 20-45s at 09:35 ET (broad
        # 5,973-symbol bars+trades fetch, criteria pass, account poll) and
        # _orb_tick then spends another ~15s inside the daily_bars universe
        # query BEFORE it reaches check_entries. On 2026-09-18 that sequenced
        # the day's first order submit to 09:35:48.9 ET (measured; see
        # _check_first_submit_latency). ORB's 09:35 evaluation must never
        # wait on either, so it runs on its own thread — the same pattern the
        # HOD-break engine uses (hod_break_engine.start_drain_thread).
        #
        # `_lock` serialises candidate/position mutation between that thread
        # and the scanner's engine-pool tick. It is deliberately NOT held
        # across the slow universe source_loader() call (see build_universe).
        self._lock = threading.RLock()
        self._entry_drain_thread: Optional[threading.Thread] = None
        # First-rank grace bookkeeping — the drain thread re-evaluates the
        # moment the grace window expires (or the field completes). Before
        # this, the ONLY trigger was a fresh websocket bar event, and the
        # 09:35 bars had already been consumed by the deferring call, so the
        # deferral silently became "wait for whatever ran next".
        self._first_rank_defer_active: bool = False
        self._first_rank_defer_started: Optional[float] = None
        self._first_rank_grace_end_utc: Optional[datetime] = None
        # 2026-10-10: True once the day's first production ranking of a
        # non-empty field has run (daily; cleared in _reset_daily_locked).
        # Until then a subset-scoped check_entries ranks the FULL field.
        self._first_burst_done: bool = False
        # Grace-waitlist state (2026-10-08), all DAILY, cleared in _reset_daily_locked:
        #   _provisional_veto_reason   sym -> veto name from the ~09:34:57 preplace pass
        #   _spread_quote_cache        sym -> (time.time(), spread_bps) of the last live quote
        #   _grace_skip_logged         symbols whose "GRACE skip" INFO line was already emitted
        #   _first_rank_grace_waited_on  names the deferral actually waited on (tripwire cause)
        self._provisional_veto_reason: Dict[str, str] = {}
        self._provisional_state: Dict[str, 'CandidateState'] = {}   # sym -> 09:34:57 temp (stand-in)
        self._spread_quote_cache: Dict[str, tuple] = {}
        self._grace_skip_logged: Set[str] = set()
        self._first_rank_grace_waited_on: List[str] = []
        # Measured latency attribution for the tripwire (seconds per phase,
        # accumulated until the day's first submit). Plain float adds — this
        # is diagnostics, never a control input.
        self._latency_phases: Dict[str, float] = {}

        # Rolling 1-min bars per symbol (kept in-memory; used to build range data)
        self._bar_windows: Dict[str, List[dict]] = {}

        # Notification toggles
        self.notify_on_startup = bool(notifications_cfg.get('notify_on_startup', True))
        self.notify_on_entry = bool(notifications_cfg.get('notify_on_entry', True))
        self.notify_on_exit = bool(notifications_cfg.get('notify_on_exit', True))
        self.notify_on_spread_skip = bool(notifications_cfg.get('notify_on_spread_skip', True))
        self.notify_on_capital_exhausted = bool(notifications_cfg.get('notify_on_capital_exhausted', True))
        self.notify_on_daily_loss_limit = bool(notifications_cfg.get('notify_on_daily_loss_limit', True))
        self.notify_on_force_close = bool(notifications_cfg.get('notify_on_force_close', True))

        # FC verify/retry tunables (2026-05-07 hardening). Defaults matched to
        # Alpaca paper ACK latency; tests can shrink these for fast execution.
        fc_cfg = notifications_cfg.get('force_close_verify', {}) if isinstance(
            notifications_cfg.get('force_close_verify', {}), dict) else {}
        self.fc_verify_max_wait_s = float(fc_cfg.get('max_wait_s', 10.0))
        self.fc_verify_poll_interval_s = float(fc_cfg.get('poll_interval_s', 1.0))
        self.fc_retry_count = int(fc_cfg.get('retry_count', 3))
        self.fc_retry_backoffs_s = list(fc_cfg.get('retry_backoffs_s', [5, 10, 15]))

        tg_prefix = notifications_cfg.get('prefix', '[ORB]')
        self.tg_prefix = tg_prefix

        logger.info(
            f"ORBEngine init: enabled={self.enabled}, dry_run={self.dry_run}, "
            f"max_concurrent={self.max_concurrent}, "
            f"risk_per_trade=${self.planner.risk_per_trade_usd:,.0f}, "
            f"per_pos_cap=${self.planner.per_pos_cap_usd:,.0f}, "
            f"filter_features={list(self.z_params.keys())}"
        )
        # veto arming is grep-verifiable at boot (deliberate-rules
        # doctrine: a silently-disarmed gate must be visible)
        logger.info(
            f"ORBEngine gates: catalyst_veto={self.catalyst_veto_enabled} "
            f"(min_cohort={self.catalyst_min_cohort}), "
            f"pdr_veto={self.pdr_veto_enabled} (min={self.pdr_veto_min_pct:.1f}), "
            f"g1_short_history_veto={self.g1_short_history_veto}, "
            f"range_size_veto={self.range_size_veto_enabled} (min={self.range_size_veto_min_pct:.3f}), "
            f"g1_veto={self.g1_veto_enabled} "
            f"(rv20>={self.g1_rv20_min}, pdr>={self.g1_pdr_min}), "
            f"touchgo={self.touchgo_cfg.master_enabled}, "
            f"skip_q1={self.skip_q1}, "
            f"pm_mult={self.pm_mult_enabled} "
            f"(news_gate={self.pm_news_gate})"
        )

    # =====================================================================
    # Universe management
    # =====================================================================

    def universe_build_due(self) -> bool:
        """False once ORB can no longer act on a new candidate (the caller skips the build).

        Past last_entry_submit_time_et check_entries() returns [] for the rest
        of the day (orb.yaml entry.last_entry_submit_time_et), so a candidate
        added now can never be entered: the seed + snapshot + gap-gate build
        is pure cost (2026-10-02: 120-233 s cycles, 210K WARNINGs, 279 tick
        TIMEOUTs after a 10:03 ET restart). ONE INFO per ET day when it skips.
        Plumbing only: no selection, gate threshold, sizing or exit changes.
        """
        if not self._past_last_entry_time():
            return True
        from zoneinfo import ZoneInfo
        _today = datetime.now(timezone.utc).astimezone(
            ZoneInfo('America/New_York')).date().isoformat()
        if self._universe_cutoff_logged_date != _today:
            self._universe_cutoff_logged_date = _today
            logger.info(
                f"ORB: past last_entry_submit_time "
                f"{self.last_entry_hour_et:02d}:{self.last_entry_minute_et:02d} ET — "
                f"universe build + gap gate skipped for the rest of the day "
                f"(no new entries possible; universe stays at {len(self.universe)})")
        return False

    def build_universe(self, source_loader=None) -> int:
        """Seed or EXTEND today's candidate symbols.

        IDEMPOTENT: can be called repeatedly; preserves range_data, composite,
        etc. for symbols already in the universe. New symbols get a fresh
        CandidateState + bar-stream subscription. Day-boundary reset happens
        via reset_daily().

        Args:
            source_loader: callable returning List[str] of candidate symbols.

        Returns:
            Total number of symbols in the universe after this call.
        """
        if source_loader is None:
            logger.warning("ORBEngine.build_universe: no source_loader — universe unchanged")
            return len(self.universe)
        # A5 (2026-10-03): the scanner's 50 s tick timeout can let a second
        # tick start while the first build is still running; never overlap.
        if getattr(self, '_build_in_progress', False):
            logger.info("ORBEngine.build_universe: previous build still in progress — "
                        "skipping this tick's build")
            return len(self.universe)
        self._build_in_progress = True
        try:
            return self._build_universe_locked(source_loader)
        finally:
            self._build_in_progress = False

    def _build_universe_locked(self, source_loader) -> int:
        """Body of build_universe, run under the `_build_in_progress` guard."""
        # The loader is the SLOW part (daily_bars window-function scan +
        # a few-thousand-symbol snapshot call — measured 15.3s + 3.4s on
        # 2026-09-18) and it touches no engine state, so it runs OUTSIDE
        # `_lock`: the entry drain thread must never queue behind it.
        _t0 = time.time()
        try:
            symbols = list(source_loader())
        except Exception as e:
            logger.error(f"ORBEngine.build_universe: loader failed: {e}")
            return len(self.universe)
        finally:
            self._record_latency_phase('universe_seed', time.time() - _t0)

        with self._lock:
            new_syms = set(symbols) - self.universe
            if not new_syms:
                return len(self.universe)

            for sym in new_syms:
                self.candidates[sym] = CandidateState(symbol=sym)
                self._subscribe_bars(sym)
            self.universe |= new_syms
            self.universe_date = datetime.now(timezone.utc).date().isoformat()
        logger.info(
            f"ORBEngine.build_universe: +{len(new_syms)} new candidates "
            f"(universe now {len(self.universe)}) for {self.universe_date}"
        )
        return len(self.universe)

    def _get_snapshots_warm(self, candidate_symbols: List[str],
                             deadline: Optional[float] = None) -> Dict[str, Dict]:
        """WARM-phase snapshot cache (flag: orb.yaml execution.prewarm_seed).

        docs/orb_latency_fix_spec_20260925.md: the 09:35 hot path must be
        pure in-memory. ORB ticks run every ~60s from market open, and each
        tick used to re-fetch Alpaca snapshots for the FULL candidate list —
        including the 09:35 tick that gates the day's first submit (measured
        55.3s and 64.1s on 9/22 and 9/23, LATENCY TRIPWIRE). This caches
        every snapshot fetched on an earlier tick and fetches ONLY symbols
        not yet warmed (new qualifiers). Byte-identical admission logic in
        the caller (build_orb_universe_from_snapshots) is untouched — only
        the SOURCE of the snapshot dict differs, so this cannot change which
        symbols are admitted, only when their snapshot was captured.

        Cache resets on a UTC date rollover so a stale prior-day snapshot can
        never leak into today's admission decision.

        A cached snapshot is reused ONLY if it is COMPLETE: open > 0 and its
        daily_bar_date is today (ET). A symbol that had not printed yet when
        first cached (pre-open snap: open == 0, or a daily bar still dated
        yesterday) would otherwise keep that stale dict all day — the old
        (flag-off) path re-fetches every tick and would have picked up the
        real open once it printed; an incomplete cache entry must get the
        same treatment, so it is put back in the re-fetch list every tick
        until it completes (review finding, 2026-09-25).
        """
        today = datetime.now(timezone.utc).date().isoformat()
        if self._snapshot_cache_date != today:
            if self._snapshot_cache:
                logger.info(
                    f"ORB prewarm cache: day rolled ({self._snapshot_cache_date} "
                    f"-> {today}), clearing {len(self._snapshot_cache)} cached snapshots"
                )
            self._snapshot_cache = {}
            self._snapshot_cache_date = today

        try:
            from zoneinfo import ZoneInfo
            today_et = datetime.now(timezone.utc).astimezone(
                ZoneInfo('America/New_York')).date().isoformat()
        except Exception:
            _n = datetime.now(timezone.utc)
            today_et = (_n - timedelta(hours=_et_offset_hours(_n))).date().isoformat()

        def _is_complete(snap: Dict) -> bool:
            if not isinstance(snap, dict):
                return False
            try:
                open_price = float(snap.get('open', 0) or 0)
            except (TypeError, ValueError):
                return False
            return open_price > 0 and snap.get('daily_bar_date') == today_et

        stale_cached = [
            s for s in candidate_symbols
            if s in self._snapshot_cache and not _is_complete(self._snapshot_cache[s])
        ]
        if stale_cached:
            # Two very different events share this code path (2026-09-28,
            # docs/orb_latency_day1_20260928.md): (a) the ROUTINE case — a
            # rolling ~250-symbol tail of names that genuinely have not
            # printed a bar yet this tick (open<=0), which fires every ~60s
            # tick and is expected, harmless noise; (b) the FULL FLIP — every
            # previously-cached snapshot in this candidate set goes stale in
            # the same tick (seen once, ~09:31 right after the open, when
            # Alpaca's snapshot feed still tagged the daily bar with
            # yesterday's date for one beat). (b) is worth a WARNING; (a) is
            # not — downgraded to INFO so it stops drowning out real signal.
            cached_candidates = [s for s in candidate_symbols if s in self._snapshot_cache]
            full_flip = bool(cached_candidates) and len(stale_cached) == len(cached_candidates)
            _log = logger.warning if full_flip else logger.info
            _log(
                f"ORB prewarm cache STALE"
                f"{' (ALL cached snapshots flipped)' if full_flip else ''}: "
                f"{len(stale_cached)}/{len(cached_candidates)} cached snapshot(s) "
                f"incomplete (open<=0 or daily_bar_date != {today_et}) — "
                f"re-fetching this tick: {stale_cached[:10]}"
                f"{'...' if len(stale_cached) > 10 else ''}"
            )
        uncached = [
            s for s in candidate_symbols
            if s not in self._snapshot_cache or s in stale_cached
        ]
        if uncached and deadline is not None and time.time() >= deadline:
            logger.warning(
                f"ORB prewarm: open-tick budget exhausted — deferring "
                f"{len(uncached)} symbol snapshot refresh(es) to the next tick "
                f"(serving last cached value for this tick)")
            return {s: self._snapshot_cache[s] for s in candidate_symbols
                    if s in self._snapshot_cache}
        if uncached:
            _t0 = time.time()
            try:
                fresh = self.alpaca.get_snapshots(uncached) \
                    if hasattr(self.alpaca, 'get_snapshots') else {}
            except Exception as e:
                logger.warning(
                    f"ORB prewarm: get_snapshots failed for {len(uncached)} "
                    f"uncached symbols: {e}"
                )
                fresh = {}
            elapsed = time.time() - _t0
            logger.warning(
                f"ORB prewarm cache MISS: {len(uncached)}/{len(candidate_symbols)} "
                f"symbols not yet warmed — fetched fresh in {elapsed:.2f}s "
                f"(cache already had {len(self._snapshot_cache)})"
            )
            self._snapshot_cache.update(fresh or {})
        return {s: self._snapshot_cache[s] for s in candidate_symbols if s in self._snapshot_cache}

    def _min_prev_volume_any(self) -> float:
        """Lowest prev-volume floor across production and add-on pools (prefilter for the open fetch)."""
        floors = [float(self.universe_min_prev_volume)]
        if self.addon_pools_enabled:
            floors += [float(p.get('min_prev_volume', self.universe_min_prev_volume))
                       for p in self.addon_pools]
        return min(floors)

    @staticmethod
    def _bar_open_at_0930(bar) -> Optional[float]:
        """Open of a bar dict iff its timestamp is 09:30 ET, else None."""
        from zoneinfo import ZoneInfo
        from dateutil.parser import isoparse
        ts = bar.get('timestamp') if isinstance(bar, dict) else None
        if not ts:
            return None
        dt = ts if isinstance(ts, datetime) else isoparse(str(ts))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        et = dt.astimezone(ZoneInfo('America/New_York'))
        if et.hour == 9 and et.minute == 30:
            o = bar.get('open')
            return float(o) if o else None
        return None

    @staticmethod
    def _open_at_0930_from_frame(df, s0_utc: datetime) -> Optional[float]:
        """Open of the row whose timestamp IS 09:30 ET (`s0_utc`), else None.

        A symbol with no 09:30 print must be a miss, never the 09:31 open
        (A2, 2026-10-03). Handles tz-aware and naive (assumed UTC) stamps and
        a `timestamp` column or a datetime index.
        """
        if df is None or len(df) == 0:
            return None
        ts = df['timestamp'] if 'timestamp' in df.columns else df.index.to_series()
        ts = pd.to_datetime(ts)
        ts = ts.dt.tz_localize('UTC') if ts.dt.tz is None else ts.dt.tz_convert('UTC')
        hit = (ts.values == pd.Timestamp(s0_utc).tz_convert('UTC').to_datetime64())
        if not hit.any():
            return None
        o = df['open'].to_numpy()[hit.argmax()]
        return float(o) if o and o == o else None

    def _fetch_today_open_bars(self, symbols: List[str], now_et: datetime,
                               deadline: float) -> Dict[str, float]:
        """09:30 ET one-minute bar opens for stale-snapshot symbols: batched REST, budgeted, cached.

        Per-day cache of found opens; misses are retried at most every 60 s. Nothing
        is fetched before 09:31 ET (the bar has not closed). A request failure logs
        ONE WARNING and yields no opens for the unfetched chunks (callers then do not
        admit — never fall back to a prior day's open). Stops at `deadline`.
        """
        day = now_et.date().isoformat()
        if getattr(self, '_open_bar_day', None) != day:
            self._open_bar_day, self._open_bar_cache, self._open_bar_miss = day, {}, {}
        if not symbols or (now_et.hour, now_et.minute) < (9, 31) \
                or not hasattr(self.alpaca, 'get_1min_bars_range_multi'):
            return {s: self._open_bar_cache[s] for s in symbols if s in self._open_bar_cache}
        now = time.time()
        todo = [s for s in symbols if s not in self._open_bar_cache
                and now - self._open_bar_miss.get(s, 0.0) > 60.0]
        s0 = now_et.replace(hour=9, minute=30, second=0, microsecond=0).astimezone(timezone.utc)
        s1 = s0 + timedelta(minutes=1)
        failed = 0
        for i in range(0, len(todo), 200):
            # A1 (2026-10-03): the budget is enforced INSIDE a chunk too — each
            # call gets min(remaining - 1, 20) s and NO retry, so one slow
            # chunk can never run the client's 90 s x retry default past the
            # open-tick deadline.
            remaining = deadline - time.time()
            if remaining < 5.0:
                logger.warning(f"ORB GAP_GATE: open-tick budget exhausted before the 09:30 bar fetch "
                               f"finished — {len(todo) - i} symbol(s) deferred to the next tick"
                               f" ({failed} symbol(s) in failed/timed-out chunks)")
                break
            chunk = todo[i:i + 200]
            try:
                res = self.alpaca.get_1min_bars_range_multi(
                    chunk, s0, s1, timeout_s=min(remaining - 1.0, 20.0), retries=0) or {}
            except Exception as e:
                failed += len(chunk)
                logger.warning(f"ORB GAP_GATE: batched 09:30 bar fetch failed for {len(chunk)} symbols "
                               f"({failed} failed so far; no admission from stale snapshots this tick): {e}")
                for sym in chunk:
                    self._open_bar_miss[sym] = time.time()
                continue
            for sym in chunk:
                df = res.get(sym)
                o930 = self._open_at_0930_from_frame(df, s0)
                if o930 is not None:
                    self._open_bar_cache[sym] = o930
                else:
                    self._open_bar_miss[sym] = time.time()
        return {s: self._open_bar_cache[s] for s in symbols if s in self._open_bar_cache}

    # Preplace needs the universe by 09:35:05 ET; an exhausted tick that ends at/after this time is an ERROR.
    OPEN_TICK_ERROR_FROM_ET = (9, 34)

    @classmethod
    def open_tick_exhaustion_level(cls, streak: int, now_et: datetime) -> int:
        """Log level for an exhausted open-tick budget (2026-10-23 Telegram-noise fix). `streak` counts consecutive
        exhausted ticks INCLUDING this one. First exhaustion before 09:34 ET is self-healing (the next tick
        resumes, 10/23 13:31 admitted 34 candidates 100 s later) -> WARNING. The SECOND consecutive exhaustion, or
        any exhaustion at/after 09:34 ET (the preplace needs the universe by 09:35:05), -> ERROR."""
        if streak >= 2 or (now_et.hour, now_et.minute) >= cls.OPEN_TICK_ERROR_FROM_ET:
            return logging.ERROR
        return logging.WARNING

    def _report_open_tick_budget_exhausted(self, msg: str, now_et: Optional[datetime] = None) -> None:
        """Count this exhausted tick on the per-session streak and log `msg` at the level the streak and the
        clock dictate (see `open_tick_exhaustion_level`). The streak is reset by a tick that finishes inside its
        budget and by `_reset_daily_locked` (session start)."""
        if now_et is None:
            from zoneinfo import ZoneInfo as _ZI2
            now_et = datetime.now(timezone.utc).astimezone(_ZI2('America/New_York'))
        self._open_tick_exhausted_streak = getattr(self, '_open_tick_exhausted_streak', 0) + 1
        level = self.open_tick_exhaustion_level(self._open_tick_exhausted_streak, now_et)
        logger.log(level, f"{msg} [exhausted tick #{self._open_tick_exhausted_streak} of the streak, "
                          f"{now_et.strftime('%H:%M:%S')} ET]")

    _SEED_TEST_TICKER_RE = re.compile(r'^Z[A-Z]ZZT$')

    def bulk_subscribe_seed(self, seed_symbols) -> int:
        """Bulk-subscribe the daily universe seed so StopMonitor keeps every symbol's session-open bars.

        The gap gate admits candidates only AFTER the 09:30 bar, so a per-symbol subscribe_bars() would start an
        empty window (docs/orb_ws_range_path_diagnosis_20261110_RESULT.md). Streaming the whole seed from the
        pre-market lets StopMonitor record 09:30.. bars for all of it; subscribe_bars() then seeds the window.
        Idempotent: StopMonitor.subscribe_bars_many only subscribes names it does not already stream; INFO only when > 0.
        NYSE test tickers (^Z[A-Z]ZZT$) are excluded. Returns the number of newly subscribed symbols.
        """
        sm = self.stop_monitor
        if sm is None or not hasattr(sm, 'subscribe_bars_many') or not seed_symbols:
            return 0
        syms = sorted({s for s in seed_symbols if s and not self._SEED_TEST_TICKER_RE.match(s)})
        try:
            n_new = int(sm.subscribe_bars_many(syms))
        except Exception as e:
            logger.error(f"ORB: bulk subscribe of {len(syms)} seed symbols failed: {e} - the websocket "
                         f"range path will start late for names admitted after the open bar (REST sweep only)")
            return 0
        if n_new > 0:
            logger.info(f"[ORB] bulk-subscribed {n_new} seed symbols for session-open bars")
        return n_new

    def build_orb_universe_from_snapshots(self, candidate_symbols: Optional[List[str]] = None,
                                           deadline: Optional[float] = None) -> List[str]:
        """Build ORB universe by querying Alpaca snapshots matching BT criteria.

        BT validated on: gap >= 5%, prev-day volume >= 500K, price $3-30.
        (study_orb_broad.py `load_broad_universe`)

        Args:
            candidate_symbols: optional pre-filter (e.g., scanner's active list).
                If None, queries all active US equities (slow — ~8000 symbols).
            deadline: wall-clock time.time() cutoff, default now +
                open_tick_budget_sec. Past it, the snapshot re-fetch is skipped
                and the candidate loop stops with a WARNING carrying the
                deferred count (docs/orb_open_tick_stall_20261002.md).

        Returns:
            List of symbols passing ORB's universe criteria today.
        """
        # Fetch snapshots for candidates — single API call, up to a few hundred symbols.
        if candidate_symbols is None or len(candidate_symbols) == 0:
            logger.info("ORB: build_orb_universe_from_snapshots called with no candidates")
            return []
        if deadline is None:
            deadline = time.time() + self.open_tick_budget_sec
        self.bulk_subscribe_seed(candidate_symbols)
        try:
            if self.prewarm_seed_enabled:
                snapshots = self._get_snapshots_warm(list(candidate_symbols), deadline=deadline)
            else:
                snapshots = self.alpaca.get_snapshots(list(candidate_symbols)) \
                    if hasattr(self.alpaca, 'get_snapshots') else {}
        except Exception as e:
            logger.warning(f"ORB: get_snapshots failed: {e}")
            return []

        # ONE batched minute-bar lookup for today's candidates instead of one SQL
        # round-trip per symbol inside the loop. Root cause 2026-10-02: the
        # per-symbol query let SQLite pick the (symbol, timestamp) index and scan
        # each symbol's whole history (measured 86 ms mean -> 261 s for 3,041
        # symbols; 1.7 ms with the (symbol, bar_date) index). Never
        # get_intraday_bars_bulk here: that is a date-range scan of the whole
        # 84M-row table. Same data, same admission logic.
        _bulk_bars: Dict[tuple, List[Dict]] = {}
        from zoneinfo import ZoneInfo as _ZI
        _now_et = datetime.now(timezone.utc).astimezone(_ZI('America/New_York'))
        _today_et_bulk = _now_et.date().isoformat()
        # 2026-10-02 gap-input parity (docs/orb_parity_20260930.md): the gap
        # gate must use TODAY's official open vs the prior session's close,
        # the BT quantity. (i) a snapshot whose daily bar is dated today
        # carries both; (ii) otherwise the 09:30 ET bar open (REST, batched,
        # inside the open-tick budget) vs the stale bar's close; (iii) else
        # the symbol is NOT admitted this tick — never gated on a prior
        # day's open (ASTX/AEHG 9/30).
        _need_open = [s for s, sn in (snapshots or {}).items()
                      if gap_input_needs_today_open(sn, _today_et_bulk, self._min_prev_volume_any(),
                                                    self.universe_min_price, self.universe_max_price)]
        _today_opens = self._fetch_today_open_bars(_need_open, _now_et, deadline)
        _missing_open = [s for s in _need_open if s not in _today_opens]
        if _missing_open and self.db is not None and hasattr(self.db, 'get_intraday_bars_for_date'):
            try:
                _by_symbol = self.db.get_intraday_bars_for_date(_missing_open, _today_et_bulk) or {}
                _bulk_bars = {(s, _today_et_bulk): bars for s, bars in _by_symbol.items()}
            except Exception as e:
                logger.warning(f"ORB GAP_GATE: batched cached-bar lookup failed for "
                               f"{len(_missing_open)} symbols (non-fatal): {e}")
        keep: List[str] = []
        _admission_errors: List[tuple] = []   # (symbol, exception) — aggregated, never silent (A4)
        _snapshot_fallback_syms: List[str] = []   # fresh-snapshot symbols (informational only)
        _no_open_syms: List[str] = []   # liquid stale-snapshot symbols with no valid today-open
        _n_cand = len(snapshots or {})
        _budget_hit = False
        for _i, (sym, snap) in enumerate((snapshots or {}).items()):
            if time.time() >= deadline:
                self._report_open_tick_budget_exhausted(
                    f"ORB: open-tick budget ({self.open_tick_budget_sec}s) exhausted — PARTIAL universe this tick: "
                    f"{_n_cand - _i} of {_n_cand} candidates not evaluated this tick "
                    f"(deferred, not rejected); {len(keep)} admitted so far")
                _budget_hit = True
                break
            try:
                # AlpacaClient.get_snapshots returns a FLAT dict per symbol:
                #   {'open', 'high', 'low', 'close', 'volume',           # today's daily bar
                #    'prev_close', 'prev_volume',                         # yesterday's daily bar
                #    'latest_price', 'bid_price', 'ask_price', ...}       # latest trade/quote
                # Prior code tried `snap.daily_bar.open` nested access — that's how
                # Alpaca's raw SDK object looks, but alpaca_client.py flattens it.
                if not isinstance(snap, dict):
                    continue
                open_price = float(snap.get('open', 0) or 0)
                prev_close = float(snap.get('prev_close', 0) or 0)
                prev_volume = int(snap.get('prev_volume', 0) or 0)
                # Vendor-corpse gate (2026-07-23: ORIS/CUK/MIGI entered on
                # snapshots whose daily bar was WEEKS old — dead symbols
                # can't trade, but they consumed news/PM/anchor prefetch
                # work and false-alarmed the selection observer). A daily
                # bar dated before today = no market data today = skip.
                # Fail-open: missing date field passes (older client).
                bar_date = snap.get('daily_bar_date') if isinstance(snap, dict) else None
                if bar_date:
                    try:
                        from zoneinfo import ZoneInfo
                        today_et = datetime.now(timezone.utc).astimezone(
                            ZoneInfo('America/New_York')).date().isoformat()
                    except Exception:
                        _n = datetime.now(timezone.utc)
                        today_et = (_n - timedelta(
                            hours=_et_offset_hours(_n))).date().isoformat()
                    # 2026-09-21 defect: at 09:30:36 ET the daily bar of any
                    # symbol that has not printed yet is still dated the PREVIOUS
                    # session, so "< today" rejected ~2,950 symbols a day incl.
                    # real gappers (AMCI/GOSS/GLNK, 5/5 range bars) — the
                    # selection observer's daily "CAUGHT n REAL dropped" since
                    # 7/23 was this rule. A corpse is a bar older than the last
                    # session: tolerance covers a long weekend + one holiday.
                    cutoff = (date.fromisoformat(today_et)
                              - timedelta(days=STALE_SNAPSHOT_MAX_AGE_DAYS)).isoformat()
                    if bar_date < cutoff:
                        logger.info(
                            f"ORB: {sym} stale-snapshot reject — daily bar "
                            f"dated {bar_date} < {cutoff} (vendor corpse)")
                        continue
                # Apply BT criteria (production) OR an add-on pool's own
                # thresholds (PREREG_LIVE_UNION.md). Production admission is
                # UNCHANGED: computed first, exactly as before, and always
                # wins the pool tag when it matches. Add-on pools only ever
                # catch symbols production rejects.
                # Gap input (2026-10-02, docs/orb_parity_20260930.md): today's
                # official open vs the prior session's close, as the BT.
                # Fresh snapshot (daily bar dated today, open>0): its own open
                # and prev_close. Stale (bar dated an earlier session): that
                # bar IS the prior session, so prev_close = its close, prev
                # volume = its volume, and the open must be today's 09:30 bar
                # open; without one the symbol is not admitted (never gated on
                # a prior day's open, never on latest_price).
                _fresh = open_price > 0 and bar_date == _today_et_bulk
                minute_bar_open = None
                if not _fresh:
                    prev_close = float(snap.get('close', 0) or 0)
                    prev_volume = int(snap.get('volume', 0) or 0)
                    minute_bar_open = _today_opens.get(sym)
                    if minute_bar_open is None:
                        for _b in (_bulk_bars.get((sym, _today_et_bulk), []) or []):
                            _bo = self._bar_open_at_0930(_b)
                            if _bo:
                                minute_bar_open = _bo
                                break
                    if not minute_bar_open:
                        if prev_volume >= self._min_prev_volume_any():
                            _no_open_syms.append(sym)
                        continue
                    open_price = float(minute_bar_open)
                if prev_close <= 0:
                    continue
                _gate_input = resolve_gap_input(sym, open_price, prev_close, minute_bar_open,
                                                fallback_sink=_snapshot_fallback_syms)
                if _gate_input is not None:
                    self._gap_gate_inputs[sym] = _gate_input.as_dict()
                    gap_pct = _gate_input.gap_pct
                else:
                    gap_pct = (open_price - prev_close) / prev_close * 100.0
                # ONE gate with the BT builder (trading/orb_universe_gate.admit, spec 2026-11-11). gap_pct
                # was resolved above (resolve_gap_input); admit re-derives the same number from the same
                # inputs and applies the min-gap / prev-volume / price-band cuts.
                is_production = self._production_universe_cfg_admit(
                    sym, prev_close, open_price, prev_volume).ok
                matched_pool = None
                if is_production:
                    matched_pool = 'production'
                elif self.addon_pools_enabled:
                    from trading.orb_pool_defs import pool_matches
                    for pool in self.addon_pools:
                        # Membership bounds live in trading/orb_pool_defs.py (shared with the nightly BT);
                        # per-pool min_prev_volume override, absent -> the production floor.
                        if pool_matches(pool, open_price, gap_pct, prev_volume,
                                        self.universe_min_prev_volume):
                            matched_pool = pool.get('name', 'addon')
                            break
                if matched_pool is None:
                    continue
                self._symbol_pool[sym] = matched_pool
                keep.append(sym)
            except Exception as e:
                _admission_errors.append((sym, e))
                continue
        if not _budget_hit:
            self._open_tick_exhausted_streak = 0   # a tick that finished inside the budget ends the streak
        if _admission_errors:
            _msg = (f"ORB admission: {len(_admission_errors)} symbol(s) skipped on exception "
                    f"(first: {_admission_errors[0][0]}: {_admission_errors[0][1]!r})")
            if len(_admission_errors) >= _n_cand:
                logger.error(_msg + f" — EVERY one of {_n_cand} candidates failed")
            else:
                logger.warning(_msg)
        if _no_open_syms:
            logger.warning(
                f"ORB GAP_GATE: {len(_no_open_syms)} of {_n_cand} symbols NOT admitted this tick — "
                f"snapshot daily bar is not dated {_today_et_bulk} and no 09:30 ET bar open is "
                f"available (not printed yet, before 09:31 ET, or the batched fetch failed); "
                f"never gated on a prior day's open (docs/orb_parity_20260930.md); "
                f"first 10: {', '.join(_no_open_syms[:10])}")
        logger.info(
            f"ORB: snapshot universe — {len(keep)}/{len(snapshots)} symbols pass "
            f"(gap>={self.universe_min_gap_pct}%, vol>={self.universe_min_prev_volume:,}, "
            f"${self.universe_min_price}-${self.universe_max_price})"
        )
        return keep

    def _production_universe_cfg_admit(self, symbol: str, prev_close: float, open_price: float,
                                       prev_volume: float):
        """Production-pool universe admission via the shared gate (parity with the BT builder)."""
        from trading.orb_universe_gate import admit
        return admit(prev_close, open_price, prev_volume, open_price, {
            'min_gap_pct': self.universe_min_gap_pct,
            'min_prev_volume': self.universe_min_prev_volume,
            'min_price': self.universe_min_price,
            'max_price': self.universe_max_price,
        }, symbol=symbol)

    @staticmethod
    def _recheck_gap_admission(feats: dict, cand: 'CandidateState', gap_floor: float):
        """Scoring-time phantom-gap re-check through the shared gate: judges ``feats['gap_pct']`` (the REAL
        bar1.open vs the daily prev_close, the number the composite scores) against ``gap_floor``. It uses the
        feature value itself, never re-derives it from providers, so admission is identical to the pre-gate
        ``gap_pct < floor`` check on every input (a missing/NaN gap is not admitted here; callers skip it)."""
        from trading.orb_universe_gate import admit_gap_value
        return admit_gap_value((feats or {}).get('gap_pct'), {'min_gap_pct': gap_floor}, symbol=cand.symbol)

    def _log_final_ranges(self) -> None:
        """One INFO line per day with every candidate's final opening range, so the selection observer can
        compare the live range with the BT's (cell 1,733 class V). ``[ORB] final ranges: SYM h/l, ...``."""
        today = datetime.now(timezone.utc).date().isoformat()
        if getattr(self, '_final_ranges_logged_for', None) == today:
            return
        rows = [f"{s} {c.range_data.range_high:.4f}/{c.range_data.range_low:.4f}"
                for s, c in sorted(self.candidates.items()) if c.range_data is not None]
        if not rows:
            return
        self._final_ranges_logged_for = today
        logger.info(f"[ORB] final ranges: {', '.join(rows)}")

    def _subscribe_bars(self, symbol: str) -> None:
        """Subscribe a symbol to StopMonitor's 1-min bar stream.

        Required so _on_bar_close fires for this symbol and range_data can be
        computed when the first 5 bars close. MACD wave uses the same API.

        If we're already past 9:35 ET when subscribing, we've missed the live
        bar stream for the range window. Attempt to backfill historical 1-min
        bars 9:30 → now so `_ingest_bars` can synthesize range_data for this
        late-added candidate.
        """
        if self.stop_monitor is None:
            return
        try:
            if hasattr(self.stop_monitor, 'subscribe_bars'):
                self.stop_monitor.subscribe_bars(symbol)
                cand = self.candidates.get(symbol)
                if cand:
                    cand.bars_subscribed = True
        except Exception as e:
            logger.warning(f"ORB: subscribe_bars({symbol}) failed: {e}")

        # Backfill historical bars if we're past 9:35 (range already closed).
        self._backfill_range_if_needed(symbol)

    def _backfill_range_if_needed(self, symbol: str) -> None:
        """Fetch historical 1-min bars to synthesize range_data for a symbol
        added AFTER the 9:30-9:35 ET range window closed.

        No-op if: already have range_data, or we're before 9:35 ET (live stream
        will handle it), or past 11:00 ET (late enough that ORB wouldn't trade
        this day — stale universe addition).
        """
        cand = self.candidates.get(symbol)
        if cand is None or cand.range_data is not None:
            return

        now_utc = datetime.now(timezone.utc)
        try:
            from zoneinfo import ZoneInfo
            et_now = now_utc.astimezone(ZoneInfo('America/New_York'))
        except Exception:
            et_now = now_utc - timedelta(hours=_et_offset_hours(now_utc))

        # Only backfill if we're past 9:35 ET AND before 11:00 ET (ORB time-stop is 10:35;
        # give 25 min buffer for post-close reconciliation).
        if et_now.time() < dtime(9, 35) or et_now.time() > dtime(11, 0):
            return

        # Fetch historical bars from Alpaca
        try:
            # Compute UTC start = 9:30 ET today. Convert via zoneinfo or offset.
            try:
                from zoneinfo import ZoneInfo
                et_930 = datetime.combine(et_now.date(), dtime(9, 30), tzinfo=ZoneInfo('America/New_York'))
                start_utc = et_930.astimezone(timezone.utc)
            except Exception:
                offset = _et_offset_hours(now_utc)
                start_utc = datetime(et_now.year, et_now.month, et_now.day,
                                     9 + offset, 30, tzinfo=timezone.utc)
            end_utc = now_utc
            if not hasattr(self.alpaca, 'get_historical_1min_bars') \
                    and not hasattr(self.alpaca, 'get_bars'):
                return
            # Prefer purpose-built helper (bull flag uses get_historical_1min_bars)
            bars = None
            if hasattr(self.alpaca, 'get_historical_1min_bars'):
                try:
                    bars = self.alpaca.get_historical_1min_bars(symbol, start_utc, end_utc)
                except Exception:
                    bars = None
            if bars is None and hasattr(self.alpaca, 'get_bars'):
                try:
                    bars = self.alpaca.get_bars(symbol, '1Min', start_utc, end_utc)
                except Exception:
                    bars = None
            if bars is None:
                return
            # Normalize to DataFrame
            if isinstance(bars, pd.DataFrame):
                bars_df = bars
            else:
                try:
                    bars_df = pd.DataFrame([
                        {
                            'timestamp': getattr(b, 'timestamp', None) or b.get('timestamp'),
                            'open': getattr(b, 'open', None) or b.get('open'),
                            'high': getattr(b, 'high', None) or b.get('high'),
                            'low': getattr(b, 'low', None) or b.get('low'),
                            'close': getattr(b, 'close', None) or b.get('close'),
                            'volume': getattr(b, 'volume', None) or b.get('volume', 0),
                        }
                        for b in bars
                    ])
                except Exception:
                    return
            if bars_df.empty or 'timestamp' not in bars_df.columns:
                return
            bars_df['timestamp'] = pd.to_datetime(bars_df['timestamp'], utc=True)
            bars_df = bars_df.sort_values('timestamp').reset_index(drop=True)
            logger.info(f"ORB: {symbol} backfilling {len(bars_df)} historical bars")
            self._ingest_bars(symbol, bars_df)
        except Exception as e:
            logger.warning(f"ORB: backfill for {symbol} failed: {e}")

    def _fetch_sweep_bars(self, symbols: List[str],
                          lookback_minutes: int) -> Dict[str, pd.DataFrame]:
        """REST-fetch 1-min bars for `symbols` (the slow, network-bound part
        of the post-open sweep). Never touches engine state, so it is safe to
        call with or without `_lock` held. Failures are logged and yield {}.
        """
        bars_by_sym: Dict[str, pd.DataFrame] = {}
        try:
            if hasattr(self.alpaca, 'get_1min_bars_multi'):
                bars_by_sym = self.alpaca.get_1min_bars_multi(
                    symbols, lookback_minutes=lookback_minutes
                ) or {}
            else:
                for sym in symbols:
                    try:
                        b = self.alpaca.get_1min_bars(sym, lookback_minutes=lookback_minutes)
                        if b is not None and not b.empty:
                            bars_by_sym[sym] = b
                    except Exception:
                        continue
        except Exception as e:
            logger.warning(f"ORB: post-open sweep bar fetch failed: {e}")
        return bars_by_sym

    def _ensure_ranges_post_open(self) -> Set[str]:
        """Post-open sweep entry point (kept argument-free: tests and callers
        stub it). Runs lock-released only when `_sweep_outside_lock` set the
        thread-local flag on this thread; otherwise the caller holds `_lock`.
        """
        return self._post_open_sweep(
            release_lock=bool(getattr(self._sweep_tls, 'release_lock', False)))

    def _post_open_sweep(self, release_lock: bool = False) -> Set[str]:
        """One-shot post-9:35 ET sweep — backfill range_data for any candidate
        that didn't get it via the WebSocket bar stream.

        Context: universe_build runs at ~9:31 ET and subscribes symbols to the
        WS bar stream. But Alpaca's WS only delivers bars from subscribe-time
        forward — the 9:30 bar (closed at 9:31:00) is already gone. Late-arriving
        or low-volume bars can also delay the 5-bar range from completing. Result
        on 2026-04-21: 7 of 11 candidates had INCOMPLETE ranges 13 minutes after
        range close, even though all 5 bars existed in Alpaca's historical feed.

        Fix: on the first check_entries call after 9:35 ET, batch-fetch historical
        1-min bars for every candidate still missing range_data. One API call via
        get_1min_bars_multi. Then ingest each — which computes range_data.

        Idempotent via self._post_open_range_sweep_done; resets daily.

        Lock discipline (docs/orb_preplace_lock_wait_fix_20261017.md): the REST
        fetch (7.3-7.8 s) and the straggler-retry sleep+fetch used to run under
        `_lock`, queueing the 09:35:05 preplace submit behind them. With
        `release_lock=True` (the caller does NOT hold `_lock`; `check_entries`
        passes it) state is read and ingested under short `_lock` sections and
        every network wait runs outside; bars fetched while the lock was free are
        re-validated at ingest (stream-filled names are never overwritten, a
        daily reset discards the fetch). With the default `release_lock=False`
        the caller holds `_lock` and the whole sweep runs under it as before.

        Returns:
            Set of symbols whose range_data was just filled by this sweep.
            Callers (check_entries) should widen their eligible set with these
            so a subset-scoped check_entries(symbols=subset) doesn't skip them
            — was the 2026-04-22 bug: WS drain fired check_entries with the
            Q5 subset {CRMX,BKKT,RGTX,BITU}, sweep filled ETHT/RDTL/NBIG/VNCE
            (all Q4 — should rank FIRST per orb.yaml), but those never scored
            because cand_pool=symbols didn't include them.
        """
        guard = self._lock if release_lock else contextlib.nullcontext()
        with guard:
            if self._post_open_range_sweep_done:
                return set()
            now_utc = datetime.now(timezone.utc)
            try:
                from zoneinfo import ZoneInfo
                et_now = now_utc.astimezone(ZoneInfo('America/New_York'))
            except Exception:
                et_now = now_utc - timedelta(hours=_et_offset_hours(now_utc))
            # Gate: only run between 9:35 and 11:00 ET (same window as
            # _backfill_range_if_needed — past 11:00, ORB shouldn't trade anyway).
            if et_now.time() < dtime(9, 35) or et_now.time() > dtime(11, 0):
                return set()

            missing = [
                sym for sym, cand in self.candidates.items()
                if cand.range_data is None
            ]
            if not missing:
                self._post_open_range_sweep_done = True
                return set()

            # Re-entrant retry pacing (11/10 hardening): passes after the first
            # call are one fetch per tick, never closer than sweep_retry_delay_s.
            if (self._sweep_pass_count_today > 0
                    and time.monotonic() - self._sweep_last_pass_mono
                    < self.sweep_retry_delay_s):
                return set()
            is_retry_call = self._sweep_pass_count_today > 0
            if not self._sweep_initial_missing:
                self._sweep_initial_missing = list(missing)

            logger.info(
                f"ORB: post-open range sweep — backfilling {len(missing)} candidates "
                f"missing range_data at {et_now.time().strftime('%H:%M:%S')} ET: "
                f"{','.join(missing[:10])}{'...' if len(missing) > 10 else ''}"
            )

            if self.fast_submit_enabled:
                # docs/orb_latency_pass2_spec_20260925.md item 2: the sweep must
                # never issue a REST bars call at 09:35 — WS-delivered bars
                # (drain_bar_events -> _ingest_bars) are the only source. A
                # symbol still missing range_data here simply hasn't had its
                # 09:34 bar consolidate at the vendor yet; log it and move on —
                # do NOT block the sweep on stragglers. The WS drain thread
                # will fill it (and widen the eligible set) on a later tick if
                # it arrives before the first-rank grace expires.
                logger.warning(
                    f"ORB: fast_submit — REST fallback disabled, {len(missing)} "
                    f"candidate(s) still missing WS bars at "
                    f"{et_now.time().strftime('%H:%M:%S')} ET: "
                    f"{','.join(missing[:10])}{'...' if len(missing) > 10 else ''}"
                )
                self._post_open_range_sweep_done = True
                return set()
            epoch = self._daily_epoch

        # Batch fetch: 1 API call for all missing symbols. Lookback covers
        # 9:30 ET → now with headroom. Generous (60 min) is fine — we only
        # look at the 9:30-9:34 slice for range computation; extra bars are
        # just stored in the rolling window.
        minutes_since_open = 60
        t_fetch = time.time()
        bars_by_sym = self._fetch_sweep_bars(missing, minutes_since_open)
        fetch_s = time.time() - t_fetch

        filled_syms: Set[str] = set()
        counts = {'fetched': 0, 'applied': 0, 'superseded': 0,
                  'short_window_interior_gap': 0, 'short_window_trailing': 0,
                  'no_open_bar': 0}

        def _ingest_batch(sym_list, bars_map):
            """Apply fetched bars; caller holds `_lock` (or owns the engine).
            The sweep clock (`datetime.now`) is captured once per batch for the
            overdue-minute bound of `_classify_rangeless`."""
            batch_now = datetime.now(timezone.utc)
            for sym in sym_list:
                bars = bars_map.get(sym)
                if bars is None or bars.empty:
                    self._sweep_classes_today[sym] = 'no_bars'
                    continue
                counts['fetched'] += 1
                cand = self.candidates.get(sym)
                if cand is not None and cand.range_data is not None:
                    # The WS stream completed this range while the REST fetch
                    # was out — the stream value wins; never overwrite it.
                    counts['superseded'] += 1
                    filled_syms.add(sym)
                    continue
                try:
                    b = bars.copy()
                    b['timestamp'] = pd.to_datetime(b['timestamp'], utc=True)
                    b = b.sort_values('timestamp').reset_index(drop=True)
                    self._ingest_bars(sym, b)
                    if self.candidates.get(sym) and self.candidates[sym].range_data is not None:
                        filled_syms.add(sym)
                        counts['applied'] += 1
                        self._sweep_classes_today.pop(sym, None)
                    else:
                        # Bars present but the 5-bar range did not complete:
                        # count WHY instead of silently continuing.
                        why = _classify_rangeless(b, now=batch_now)
                        counts[why] += 1
                        if (why == 'short_window_interior_gap'
                                and self._sweep_classes_today.get(sym) != why):
                            by_bars = _interior_missing_minutes(b)
                            miss_ts = _interior_missing_minutes(b, now=batch_now)
                            miss = ','.join(
                                t.tz_convert('America/New_York').strftime('%H:%M')
                                for t in miss_ts)
                            if len(miss_ts) > len(by_bars):
                                miss += ' (overdue by the clock)'
                            logger.info(
                                f"ORB: {sym} opening range can never complete — "
                                f"minute(s) {miss} inside the 09:30-09:34 window never "
                                f"printed; the BT drops it (fewer than 5 bars), no "
                                f"stand-in slot")
                        self._sweep_classes_today[sym] = why
                except Exception as e:
                    logger.warning(f"ORB: post-open sweep ingest({sym}) failed: {e}")

        def _log_fetch(seconds: float, tag: str = '') -> None:
            logger.info(
                f"ORB: post-open sweep{tag} fetched {counts['fetched']} ranges in "
                f"{seconds:.1f}s outside the lock ({counts['applied']} applied, "
                f"{counts['superseded']} superseded by the stream)"
                if release_lock else
                f"ORB: post-open sweep{tag} fetched {counts['fetched']} ranges in "
                f"{seconds:.1f}s (lock held by caller)")
            if seconds > 10.0:
                logger.warning(
                    f"ORB: post-open sweep{tag} fetch took {seconds:.1f}s (> 10s)")

        def _day_rolled() -> bool:
            """True (and logged) when a daily reset happened during the fetch."""
            if self._daily_epoch != epoch:
                logger.warning(
                    "ORB: post-open sweep discarded — daily reset during the "
                    "fetch (no cross-day ingest)")
                return True
            return False

        with guard:
            if _day_rolled():
                return set()
            _ingest_batch(missing, bars_by_sym)
            if is_retry_call:
                self._sweep_retry_count_today += 1
                self._sweep_retry_used_today = True
                _log_fetch(fetch_s, tag=f' retry {self._sweep_retry_count_today}')
            else:
                _log_fetch(fetch_s)
            self._sweep_pass_count_today += 1
            still_missing = [s for s in missing if s not in filled_syms]
            do_retry = bool(still_missing) and self.sweep_retry_delay_s > 0 \
                and not self._sweep_retry_used_today
            if do_retry:
                self._sweep_retry_used_today = True
                self._sweep_retry_count_today += 1

        # 2026-07-03 selection-race fix (CRCD/AVEX/FABC/RGNX incidents): the
        # 9:34 bar consolidates at the vendor with 2-10s lag, so the first
        # sweep routinely leaves ~20% of candidates rangeless (7/2: 21/27
        # filled). check_entries then ranked the READY subset and burned all
        # max_concurrent daily slots within 3s — late-consolidating names
        # (BT-selected winners: CRCD +$15.8K on 6/30) were locked out for the
        # day. Retry the unfilled remainder ONCE after a short delay so the
        # first ranking sees the full field. Bounded: adds <= retry_delay+
        # fetch time (~5s) to the opening tick, only when stragglers exist.
        if do_retry:
            logger.info(
                f"ORB: post-open sweep — {len(still_missing)} candidates still "
                f"rangeless ({','.join(still_missing[:8])}"
                f"{'...' if len(still_missing) > 8 else ''}); retrying once in "
                f"{self.sweep_retry_delay_s:.0f}s (bar-consolidation lag)"
            )
            time.sleep(self.sweep_retry_delay_s)
            t_retry = time.time()
            retry_bars = self._fetch_sweep_bars(still_missing, minutes_since_open)
            retry_s = time.time() - t_retry
            counts.update(fetched=0, applied=0, superseded=0,
                          short_window_interior_gap=0, short_window_trailing=0,
                          no_open_bar=0)
            with guard:
                if _day_rolled():
                    return set()
                _ingest_batch(still_missing, retry_bars)
                _log_fetch(retry_s, tag=f' retry {self._sweep_retry_count_today}')
                self._sweep_pass_count_today += 1

        # STRUCTURE (11/10 hardening): RE-ENTRANT, not a sleep loop. This runs on
        # the check_entries tick/drain thread (_sweep_outside_lock), so blocking
        # until 09:40 would stall ranking; instead the first call keeps today's
        # sleep+retry (<= retry_delay + fetch) and, if names are still rangeless
        # before sweep_deadline_et, returns WITHOUT setting `done`: the next tick
        # re-enters, fetches only the leftovers (paced >= retry_delay apart) and
        # the late fills are returned so check_entries widens its eligible set.
        with guard:
            if _day_rolled():
                return set()
            self._sweep_last_pass_mono = time.monotonic()
            leftovers = [s for s in missing
                         if self.candidates.get(s) is not None
                         and self.candidates[s].range_data is None]
            et_end = self._et_now()
            if leftovers and et_end.time() < self.sweep_deadline_et:
                logger.info(
                    f"ORB: post-open sweep — {len(leftovers)} still rangeless at "
                    f"{et_end.time().strftime('%H:%M:%S')} ET; re-entrant retry on the "
                    f"next tick until {self.sweep_deadline_et.strftime('%H:%M:%S')} ET")
                return filled_syms
            self._finalize_sweep(leftovers, et_end)
            # Mark done even if some failed — next tick's WS bars will handle
            # any stragglers through the normal flow (and the first-rank grace
            # gate in check_entries holds the daily cap until they arrive or
            # the grace window expires).
            self._post_open_range_sweep_done = True
            return filled_syms

    def _finalize_sweep(self, leftovers: List[str], et_end: datetime) -> None:
        """Log the post-open sweep's final outcome (caller holds the guard).

        All filled -> INFO. Leftovers -> WARNING with the three classes
        (first 8 names each). Fewer than 50 % of the day's rangeless
        candidates filled with >= 10 of them -> one ERROR per day (vendor bars
        late; ORB is trading a thin field).
        """
        # Denominator = every candidate that was rangeless at any pass today: the
        # first-pass set plus any late joiner (2026-11-19: TETH entered the universe
        # at 09:39 and the line read "12/11 rangeless").
        initial = set(self._sweep_initial_missing or leftovers) | set(leftovers)
        n = len(initial)
        filled = n - len(set(leftovers))
        hhmmss = et_end.time().strftime('%H:%M:%S')
        if not leftovers:
            logger.info(f"ORB: post-open range sweep — filled {filled}/{n} ranges")
            return
        groups: Dict[str, List[str]] = {'short_window': [], 'no_bars': [],
                                        'no_open_bar': []}
        n_interior = 0
        for sym in leftovers:
            cls = self._sweep_classes_today.get(sym, 'no_bars')
            n_interior += cls == 'short_window_interior_gap'
            groups['short_window' if cls.startswith('short_window') else cls].append(sym)

        def _fmt(names: List[str]) -> str:
            return f"[{','.join(names[:8])}{'...' if len(names) > 8 else ''}]"

        logger.warning(
            f"ORB: post-open range sweep gave up at {hhmmss} ET — "
            f"{len(leftovers)}/{n} rangeless: short_window {_fmt(groups['short_window'])} "
            f"(interior {n_interior} / trailing {len(groups['short_window']) - n_interior}), "
            f"no_bars {_fmt(groups['no_bars'])}, no_open_bar {_fmt(groups['no_open_bar'])} "
            f"(filled {filled}/{n})")
        # The alarm measures VENDOR lateness: a `short_window` leftover had bars on
        # every retry and simply never printed five 09:30-09:35 minutes — a property
        # of the name, not of the feed (2026-11-19: 11/11 short_window while 130
        # other candidates had ranges fired "ORB is trading a thin field today").
        # Only no_bars / no_open_bar count; they must be the majority of the set.
        vendor_late = len(groups['no_bars']) + len(groups['no_open_bar'])
        if n >= 10 and vendor_late > 0.5 * n and not self._sweep_degraded_alarmed_today:
            self._sweep_degraded_alarmed_today = True
            logger.error(
                f"[ORB] post-open range sweep: vendor bars late — only {filled}/{n} "
                f"candidates have a range by {hhmmss[:5]} ET "
                f"(no_bars {len(groups['no_bars'])}, no_open_bar {len(groups['no_open_bar'])}, "
                f"short_window {len(groups['short_window'])}) — ORB is trading a thin "
                f"field today")

    # =====================================================================
    # Bar stream integration
    # =====================================================================

    def register_on_stop_monitor(self) -> None:
        """Register bar-close handler on the shared StopMonitor.

        StopMonitor emits bar-close events for subscribed symbols via
        registered handlers. ORB's handler enqueues (symbol, bars_df) for
        main-thread drain (queue is thread-safe; no DB/Alpaca from WS thread).
        """
        if self._bar_handler_registered:
            return
        if self.stop_monitor is None:
            logger.warning("ORBEngine.register_on_stop_monitor: no stop_monitor — skipping")
            return
        if getattr(self.stop_monitor, 'polling_mode', False):
            logger.warning("ORBEngine: stop_monitor in polling_mode — bar events disabled")
            return
        try:
            self.stop_monitor.register_bar_handler('orb', self._on_bar_close)
            self._bar_handler_registered = True
            logger.info("ORBEngine: bar handler registered on shared StopMonitor")
        except Exception as e:
            logger.error(f"ORBEngine.register_on_stop_monitor failed: {e}")

    def _on_bar_close(self, symbol: str, bars_df: pd.DataFrame) -> None:
        """Bar-close handler (runs in StopMonitor's daemon thread).

        Enqueues event for main thread; does NO heavy work here (no DB, no Alpaca).
        """
        if not self.enabled:
            return
        if symbol not in self.universe:
            return
        try:
            self._bar_event_queue.put_nowait((symbol, bars_df))
        except queue.Full:
            if not self._bar_queue_full_logged:
                logger.error(
                    "ORBEngine: bar event queue FULL — main loop may be stuck. "
                    "Dropping events."
                )
                self._bar_queue_full_logged = True

    # Entry drain thread poll interval. Short enough that the first-rank
    # grace expiry is serviced within a quarter second of the deadline;
    # each idle pass is a queue poll and two in-memory checks.
    ENTRY_DRAIN_INTERVAL_S = 0.25

    def start_entry_drain_thread(self) -> None:
        """Run ORB's bar drain + entry evaluation on a dedicated thread.

        The scanner's cycle thread is busy 20-45s at 09:35 ET (broad-universe
        fetch, criteria pass, account poll) and its engine tick then spends
        ~15s in the daily_bars universe query before reaching check_entries.
        ORB's 09:35 selection must act on the bar close, not on whatever the
        scanner finishes next — so it blocks on its own queue here, exactly
        like HodBreakEngine.start_drain_thread.
        """
        if self._entry_drain_thread is not None:
            if self._entry_drain_thread.is_alive():
                return
            if not self.shutdown_requested:
                # A dead drain thread means the 09:35 evaluation has silently
                # fallen back to the scanner cycle — the exact regression this
                # thread exists to prevent. Never fail quietly.
                logger.error("ORB: entry drain thread is DEAD — restarting it "
                             "(09:35 entries were falling back to the scan cycle)")
        self._entry_drain_thread = threading.Thread(
            target=self._entry_drain_loop, name='orb-entry-drain', daemon=True)
        self._entry_drain_thread.start()
        logger.info("ORB: entry drain thread started (09:35 evaluation "
                    "runs off the scanner cycle)")

    def _entry_drain_loop(self) -> None:
        """Drain bars and evaluate entries independently of the scan cycle.

        Two triggers, both off the scanner's thread:
          * fresh bars -> targeted check_entries(symbols=touched)
          * first-rank grace expiry (or the field completing) -> full
            check_entries. Before 2026-09-18 the grace had NO timer: the only
            re-entry into check_entries was another websocket bar event, and
            the 09:35 bars were already consumed by the deferring call, so
            the 25s grace became "until the scanner cycle happens to finish".
        """
        while not self.shutdown_requested:
            try:
                touched = self.drain_bar_events(_from_drain_thread=True)
                if touched:
                    self.check_entries(symbols=touched)
                elif self._first_rank_grace_elapsed():
                    # Disarm BEFORE the call: the deferral has now been
                    # serviced whatever check_entries decides. Without this a
                    # check_entries that returns early (kill rail, daily cap,
                    # past last-entry time) would leave the flag set and this
                    # loop would hammer the DB/broker 4x a second. The gate
                    # re-arms itself if it defers again.
                    self._first_rank_defer_active = False
                    self.check_entries()
            except Exception as e:
                logger.error(f"ORB: entry drain loop failed: {e}", exc_info=True)
            time.sleep(self.ENTRY_DRAIN_INTERVAL_S)

    def _first_rank_grace_elapsed(self) -> bool:
        """True iff a deferred first rank is now due (cheap, no I/O).

        Due = the rangeless PRODUCTION field completed, or the grace window
        ended. 2026-09-28 grace-scope fix: add-on pool candidates never
        count (see `_production_rangeless`), so a pool-only stall can no
        longer hold a completed production field past `range_end`.
        """
        if not self._first_rank_defer_active:
            return False
        if not self._production_rangeless():
            return True
        end = self._first_rank_grace_end_utc
        return end is None or datetime.now(timezone.utc) >= end

    def _record_latency_phase(self, phase: str, seconds: float) -> None:
        """Accumulate measured seconds for the 09:35 latency tripwire.

        Diagnostics only — never read by a trading decision. Stops
        accumulating once the day's first submit has been reported.
        """
        if self._first_submit_latency_logged:
            return
        self._latency_phases[phase] = self._latency_phases.get(phase, 0.0) + seconds

    def _log_order_submit_latency(self, sym: str, t_rank: float) -> None:
        """Per-order submit latency (rank-pass-start -> submit), every order,
        both dry and real (docs/live_guardrails_spec_20260925.md G2 bullet 2).

        `t_rank` is captured once per tick at the top of `_rank_and_submit` —
        the rank pass starts immediately after that tick's bars are ingested,
        so this is a lower bound on bar-close-to-submit, not the same
        09:35-anchored number as the first-submit tripwire. Tagged
        `ORB SUBMIT LATENCY` so the EOD report can grep the day's log for the
        median/p90 distribution across all orders, not just the first.
        """
        latency = time.time() - t_rank
        logger.info(f"[ORB] SUBMIT LATENCY sym={sym} seconds={latency:.2f}")

    def drain_bar_events(self, _from_drain_thread: bool = False) -> Set[str]:
        """Drain queued bar events; update range data + candidate state.

        While the dedicated entry drain thread is alive this is a NO-OP for
        the scanner-cycle caller: one consumer keeps a symbol's bars in
        arrival order (two consumers could ingest a later bar first).

        Returns:
            Set of symbols with fresh bar data (caller may use for targeted re-eval).
        """
        if not _from_drain_thread and self._entry_drain_thread is not None \
                and self._entry_drain_thread.is_alive():
            return set()
        touched: Set[str] = set()
        _t0 = time.time()
        with self._lock:
            while True:
                try:
                    symbol, bars_df = self._bar_event_queue.get_nowait()
                except queue.Empty:
                    break
                self._ingest_bars(symbol, bars_df)
                touched.add(symbol)
        # Latency pass 2: cost of draining + ingesting whatever bars the WS
        # thread queued since the last drain — the "bar arrival" leg of the
        # 09:35 breakdown (docs/orb_latency_pass2_spec_20260925.md).
        self._record_latency_phase('bar_arrival', time.time() - _t0)
        return touched

    def _ingest_bars(self, symbol: str, bars_df: pd.DataFrame) -> None:
        """Process fresh bars for a symbol: maintain rolling window, detect range close."""
        if bars_df is None or len(bars_df) == 0:
            return
        # Keep rolling window (latest ~60 bars is enough for ORB)
        self._bar_windows[symbol] = bars_df.tail(60).to_dict('records')

        # Capture the MARKET breakout bar (first bar high>range_high) for any
        # position on this symbol — pending OR filled — so touchgo Rule M/D
        # evaluate the BT-parity bar regardless of fill latency. Runs every bar
        # event from the pending phase onward, so the breakout bar is captured
        # while still in the streamed window (robust to late fills).
        try:
            self._ensure_breakout_bar_ts(symbol, bars_df)
        except Exception as e:
            logger.warning(f"ORB: _ensure_breakout_bar_ts({symbol}) failed: {e}")

        # Evaluate touchgo filter on any open position for this symbol.
        # Runs before range-complete check so it fires even for already-filled
        # positions (range was completed at fill time).
        try:
            self._evaluate_touchgo(symbol, bars_df)
        except Exception as e:
            logger.warning(f"ORB: _evaluate_touchgo({symbol}) failed: {e}")

        # Winner stack: retry a touchgo cut that was no-op'd by an in-flight
        # scale submission (P1-1 race), then (re-)attempt scale arming once
        # the touchgo bars are resolved.
        pos_ws = self.open_positions.get(symbol)
        if pos_ws is not None:
            if pos_ws.touchgo_retry is not None and pos_ws.order_id == '':
                reason, exit_price, detail = pos_ws.touchgo_retry
                pos_ws.touchgo_retry = None
                logger.warning(
                    f"ORB: {symbol} retrying touchgo {reason} exit that was "
                    f"blocked by an in-flight scale submission"
                )
                try:
                    self._fire_touchgo_exit(pos_ws, reason=reason,
                                            exit_price=exit_price,
                                            detail=detail + ' (retry)')
                except Exception as e:
                    logger.error(f"ORB: {symbol} touchgo retry failed: {e}")
            try:
                self._maybe_arm_scale(pos_ws)
            except Exception as e:
                logger.warning(f"ORB: _maybe_arm_scale({symbol}) failed: {e}")
            try:
                self._maybe_fire_add_on(pos_ws, bars_df)
            except Exception as e:
                logger.warning(f"ORB: _maybe_fire_add_on({symbol}) failed: {e}")

        cand = self.candidates.get(symbol)
        if cand is None or cand.range_data is not None:
            return  # already processed or not in universe

        # Check if the first `range_minutes` bars (from session open) are complete
        session_open_ts = _first_session_open_ts_utc(bars_df)
        if session_open_ts is None:
            return
        range_end_ts = session_open_ts + timedelta(minutes=self.range_minutes)
        range_mask = (bars_df['timestamp'] >= session_open_ts) & (bars_df['timestamp'] < range_end_ts)
        range_bars = bars_df.loc[range_mask]
        if len(range_bars) < self.range_minutes:
            return  # range incomplete

        rh = float(range_bars['high'].max())
        rl = float(range_bars['low'].min())
        if rh <= 0 or rl <= 0 or rh <= rl:
            return  # degenerate
        total_vol = int(range_bars['volume'].sum())
        avg_bar_range_pct = float(
            ((range_bars['high'] - range_bars['low']) / range_bars['close']).mean() * 100.0
        ) if len(range_bars) > 0 else 0.0
        range_close = float(range_bars.iloc[-1]['close'])
        range_open = float(range_bars.iloc[0]['open'])  # 9:30 bar open — BT-parity
        green_bars = int((range_bars['close'] > range_bars['open']).sum())
        last_green = bool(range_bars.iloc[-1]['close'] > range_bars.iloc[-1]['open'])

        cand.range_data = RangeData(
            symbol=symbol,
            range_high=rh, range_low=rl,
            range_volume=total_vol,
            range_avg_bar_range_pct=avg_bar_range_pct,
            range_close=range_close,
            range_start_ts=session_open_ts,
            bars_green=green_bars,
            last_bar_green=last_green,
            range_open=range_open,
        )
        logger.info(
            f"ORB: {symbol} range complete — "
            f"H=${rh:.2f} L=${rl:.2f} range%={(rh-rl)/rl*100:.2f}% vol={total_vol:,}"
        )

    # =====================================================================
    # Touchgo filter (Rule M + Rule D)
    # =====================================================================

    def _market_breakout_bar_ts(self, bars_df: pd.DataFrame, range_high: float):
        """Market breakout bar timestamp from a bars DataFrame.

        The first 1-min bar (at/after the 9:35 ET range end) whose high exceeds
        range_high — identical definition to BT (study_orb_pipeline_static_lock).
        Delegates to the shared trading.orb_touchgo_filter.find_breakout_bar_ts.
        Returns a tz-aware pd.Timestamp or None.

        Requires the 9:30 session-open bar to be present so the search can be
        anchored at the range end. If it is absent — e.g. a position rehydrated
        after a mid-session restart, where the fresh StopMonitor window starts
        mid-day — we DECLINE (return None) rather than do an unanchored search
        that could match a random later bar trading above range_high. Declining
        leaves breakout_bar_ts None, so _evaluate_touchgo stays inert for that
        position (touchgo is a first-1-2-min filter; a position recovered hours
        in is past it anyway). Mirrors the same 9:30 anchor that range detection
        in _ingest_bars already depends on.
        """
        session_open_ts = _first_session_open_ts_utc(bars_df)
        if session_open_ts is None:
            return None
        range_end_ts = session_open_ts + timedelta(minutes=self.range_minutes)
        return find_breakout_bar_ts(bars_df, range_high, range_end_ts)

    def _ensure_breakout_bar_ts(self, symbol: str, bars_df: pd.DataFrame) -> None:
        """Set pos.breakout_bar_ts to the MARKET breakout bar (BT-parity).

        Runs on every bar event for pending or filled positions. No-op in
        legacy breakout_bar_source='fill' mode, once breakout_bar_ts is set, or
        when there's no position.

        2026-07-03 fix (KOLD/PLTU/TSDD false tag exits): the search anchor is
        the POSITION'S OWN range_end_ts (stored at entry submit), passed
        straight to the shared find_breakout_bar_ts. The old path re-derived a
        "session open" from the current bars window — but streamed windows
        usually lack the 9:30 bar (Alpaca WS delivers from subscribe-time
        forward), so the anchor heuristic fell through to the first :30 bar it
        saw (14:30Z = 10:30 ET during EDT) and keyed Rule M/D to a bar an hour
        after the real breakout (tag_bb firings at 14:36:2xZ on KOLD 6/29,
        PLTU 7/1, TSDD 6/23). The window-anchor path remains only as a
        fallback for positions without range_end_ts (rehydrated after a
        restart), where declining is the correct conservative outcome.
        """
        if self.touchgo_cfg.breakout_bar_source != 'market':
            return
        pos = self.open_positions.get(symbol)
        if pos is None or pos.breakout_bar_ts is not None:
            return
        if pos.range_end_ts is not None:
            bb_ts = find_breakout_bar_ts(bars_df, pos.range_high, pos.range_end_ts)
            source = 'pos_range'
        else:
            bb_ts = self._market_breakout_bar_ts(bars_df, pos.range_high)
            source = 'window_anchor'
        if bb_ts is not None:
            pos.breakout_bar_ts = bb_ts
            # Confirmation log — one line per position, greppable:
            # journalctl -u onemil-trader | grep "breakout bar keyed"
            logger.info(
                f"ORB: {symbol} breakout bar keyed {bb_ts} "
                f"(range_end={pos.range_end_ts}, source={source})"
            )

    def _evaluate_touchgo(self, symbol: str, bars_df: pd.DataFrame) -> None:
        """Evaluate Rule M and Rule D for any open position on this symbol.

        Called from _ingest_bars on every bar event. The bar event's last row
        is the just-closed 1-min bar.

        Rule M: at the close of the breakout bar (the bar containing the fill
            timestamp), if bb_close_pos < threshold, force-exit.
        Rule D: at the close of the next bar (breakout_bar + 1min), if bar's
            low reverted ≥ revert_R below entry, force-exit at entry + exit_R*R.

        Both rules dedup via rule_*_evaluated flags so the same bar can't
        trigger twice.
        """
        pos = self.open_positions.get(symbol)
        if pos is None or pos.order_id != '':
            return  # no position or not yet filled
        if pos.breakout_bar_ts is None:
            return
        if pos.rule_m_evaluated and pos.rule_d_evaluated:
            return  # both already evaluated
        if bars_df is None or len(bars_df) == 0:
            return

        # The latest bar is the just-closed one.
        last_bar = bars_df.iloc[-1]
        last_ts = last_bar['timestamp']
        if last_ts.tzinfo is None:
            last_ts = last_ts.tz_localize('UTC')

        bb_ts = pos.breakout_bar_ts
        if bb_ts.tzinfo is None:
            bb_ts = bb_ts.replace(tzinfo=timezone.utc)
        b1_ts = bb_ts + timedelta(minutes=1)

        # Late-fill guard (market mode only): if we filled long after the
        # breakout bar, the entry is no longer a clean opening-range breakout.
        # Rule M/D are a first-1-2-minute failed-breakout detector — do NOT fire
        # a retroactive tag exit on a bar that closed long before we held the
        # position. BT never sees this (instant fill at the breakout bar), so
        # this guards live's pathological late stop-limit fills only.
        if (self.touchgo_cfg.breakout_bar_source == 'market'
                and pos.entry_time is not None):
            et = pos.entry_time
            if getattr(et, 'tzinfo', None) is None:
                et = et.replace(tzinfo=timezone.utc)
            age_min = (et - bb_ts).total_seconds() / 60.0
            if age_min > self.touchgo_cfg.max_breakout_age_min:
                if not (pos.rule_m_evaluated and pos.rule_d_evaluated):
                    logger.info(
                        f"ORB: {symbol} touchgo SKIP — fill lagged breakout bar "
                        f"by {age_min:.0f}min (> {self.touchgo_cfg.max_breakout_age_min:.0f}min "
                        f"cap); stale entry, no retroactive tag exit"
                    )
                pos.rule_m_evaluated = True
                pos.rule_d_evaluated = True
                return
            # Negative-age tripwire (2026-07-03): a breakout bar can never
            # meaningfully POSTDATE the fill — our stop-limit fill IS in (or
            # within a few minutes of) the bar that broke the range. A large
            # negative age means the keying is insane (the KOLD/PLTU/TSDD
            # incidents keyed bars 53-84min after the fill via the false
            # 14:30Z anchor). Decline touchgo loudly rather than fire a
            # first-2-minute rule on a random mid-session bar. Tolerance
            # -5min allows the rare touch-without-exceed fill where the true
            # breakout bar legitimately closes a few minutes after entry.
            if age_min < -5.0:
                logger.warning(
                    f"ORB: {symbol} touchgo DECLINED — breakout_bar_ts "
                    f"{bb_ts} postdates fill {et} by {-age_min:.0f}min; "
                    f"keying is invalid (see 2026-07-03 false-anchor "
                    f"incident). No tag exit for this position."
                )
                pos.rule_m_evaluated = True
                pos.rule_d_evaluated = True
                return

        range_size = max(pos.range_high - pos.range_low, 0.0)

        # Rule M: evaluated as soon as the breakout bar is in our window.
        # We do NOT gate on last_ts < b1_ts — if bars arrive late, batched,
        # or the engine restarts mid-trade after both bars have closed, the
        # rolling bars_df can have last_ts >= b1_ts on the very first event
        # we see. The bb_row lookup below is robust to this (it searches
        # bars_df for the breakout bar by timestamp range, regardless of
        # last_ts). The rule_m_evaluated flag dedups against re-firing.
        if not pos.rule_m_evaluated and last_ts >= bb_ts:
            try:
                bb_row = bars_df[bars_df['timestamp'].between(bb_ts, b1_ts, inclusive='left')]
                if len(bb_row) > 0:
                    bb_bar = bb_row.iloc[-1]
                    bb_o = float(bb_bar['open']); bb_high = float(bb_bar['high'])
                    bb_low = float(bb_bar['low']); bb_close = float(bb_bar['close'])
                    fire, exit_p = evaluate_rule_m(
                        bb_o, bb_high, bb_low, bb_close, self.touchgo_cfg,
                    )
                    pos.rule_m_evaluated = True
                    close_pos = ((bb_close - bb_low) / (bb_high - bb_low)
                                 if bb_high > bb_low else 0.0)
                    # Audit EVERY Rule-M eval (fire + no-fire) for BT↔live
                    # divergence diagnosis — see trading/touchgo_audit.py.
                    self._audit_touchgo(
                        pos, 'M', fire, exit_p, last_ts, bb_ts, range_size,
                        bb_ohlc=(bb_o, bb_high, bb_low, bb_close),
                        bb_close_pos=close_pos,
                    )
                    if fire and exit_p is not None:
                        self._fire_touchgo_exit(
                            pos, reason=ExitReason.TAG_BB.value, exit_price=exit_p,
                            detail=f"bb_close_pos={close_pos:.3f} (threshold {self.touchgo_cfg.rule_m_threshold})",
                        )
                        return  # position is being exited; don't evaluate D
            except Exception as e:
                logger.warning(f"ORB: Rule M eval failed for {symbol}: {e}")

        # Rule D: triggered when the bar event for b1_ts arrives.
        if not pos.rule_d_evaluated and last_ts >= b1_ts:
            try:
                b1_end = b1_ts + timedelta(minutes=1)
                b1_row = bars_df[bars_df['timestamp'].between(b1_ts, b1_end, inclusive='left')]
                if len(b1_row) > 0:
                    b1_bar = b1_row.iloc[-1]
                    b1_low = float(b1_bar['low'])
                    fire, exit_p = evaluate_rule_d(
                        pos.entry_price, b1_low, range_size, self.touchgo_cfg,
                    )
                    pos.rule_d_evaluated = True
                    revert_R = ((pos.entry_price - b1_low) / range_size
                                if range_size > 0 else 0.0)
                    self._audit_touchgo(
                        pos, 'D', fire, exit_p, last_ts, bb_ts, range_size,
                        b1_ts=b1_ts, b1_low=b1_low, b1_revert_R=revert_R,
                    )
                    if fire and exit_p is not None:
                        self._fire_touchgo_exit(
                            pos, reason=ExitReason.TAG_B1.value, exit_price=exit_p,
                            detail=f"b1_revert={revert_R:.2f}R (threshold ≥{self.touchgo_cfg.rule_d_revert_R}R)",
                        )
                # Even if no bar found, mark evaluated so we don't keep checking.
                # We'll catch it on the NEXT event if we mis-aligned.
                elif last_ts >= b1_end:
                    pos.rule_d_evaluated = True
            except Exception as e:
                logger.warning(f"ORB: Rule D eval failed for {symbol}: {e}")

    # Fallback for _maybe_arm_scale: if touchgo hasn't resolved this many
    # minutes after fill, arm anyway — bars 0/1 have long closed; a touchgo
    # that still hasn't evaluated by now is stalled bar delivery, and the
    # retry path above covers the residual late-fire race.
    _SCALE_ARM_FALLBACK_MIN = 3.0

    def _maybe_arm_scale(self, pos: 'OpenPosition') -> None:
        """Arm the StopMonitor scale-out trigger once it is safe (P1-1).

        Frozen rule: BT's scale search starts at bar 1 and touchgo prefire
        pre-empts any scale — so live must not evaluate the scale until the
        touchgo bars (0/1) are resolved. Resolution = both rules evaluated,
        touchgo structurally inert for this position (disabled / no breakout
        bar on a rehydrated position), or the time fallback above. One-shot
        per position (scale_armed latch); the tiny-qty rule (scale_params
        qty < 1) leaves the trade all-runner with an INFO line.
        """
        _pool_scale_active = (pos.pool_exit or {}).get('scale_out_pct') is not None
        if not (getattr(self, 'scale_out_enabled', False) or _pool_scale_active) \
                or self.stop_monitor is None:
            return
        if pos.scale_armed or pos.order_id != '':
            return
        if pos.scaled_at is not None:
            # Rehydrated already-scaled position — nothing to arm (P1-7:
            # scale STATE handling is flag-independent; this latch is only
            # about NEW arming).
            pos.scale_armed = True
            return
        touchgo_inert = (not self.touchgo_cfg.master_enabled
                         or pos.breakout_bar_ts is None)
        resolved = (pos.rule_m_evaluated and pos.rule_d_evaluated)
        if not (resolved or touchgo_inert):
            # Time fallback: bars 0/1 are 2 minutes of trade life.
            try:
                et = pos.entry_time
                if getattr(et, 'tzinfo', None) is None:
                    et = et.replace(tzinfo=timezone.utc)
                age_min = (datetime.now(timezone.utc) - et).total_seconds() / 60.0
            except Exception:
                age_min = 0.0
            if age_min < self._SCALE_ARM_FALLBACK_MIN:
                return
            logger.info(
                f"[ORB] SCALE OUT {pos.symbol}: touchgo unresolved "
                f"{age_min:.1f}min after fill — arming on time fallback"
            )
        range_size = max(pos.range_high - pos.range_low, 0.0)
        if range_size <= 0:
            logger.warning(
                f"[ORB] SCALE OUT {pos.symbol}: degenerate range_size "
                f"({pos.range_high}/{pos.range_low}) — not arming")
            pos.scale_armed = True
            return
        _frac = float((pos.pool_exit or {}).get('scale_out_pct', self.scale_frac))
        _level_r = float((pos.pool_exit or {}).get('scale_out_at_r', self.scale_level_r))
        scale_px, scale_qty = scale_params(
            pos.entry_price, range_size, _frac, _level_r, pos.shares)
        pos.scale_armed = True
        if scale_qty < 1:
            logger.info(
                f"[ORB] SCALE OUT {pos.symbol}: qty<1 "
                f"({_frac}x{pos.shares}sh) — all-runner (frozen "
                f"tiny-qty rule)")
            return
        try:
            ok = self.stop_monitor.arm_scale_out(
                pos.symbol, scale_px, scale_qty)
        except Exception as e:
            logger.error(f"[ORB] SCALE OUT {pos.symbol}: arm failed: {e}")
            return
        if ok:
            logger.info(
                f"[ORB] SCALE OUT ARMED {pos.symbol}: {scale_qty}/{pos.shares}"
                f"sh at ${scale_px:.2f} (+{_level_r}R, "
                f"frac={_frac})"
            )

    # =====================================================================
    # ORB ADD-ON: one more entry after +R (owner 2026-10-01 ask)
    # trading/orb_add_on.py owns every pure decision (trigger, sizing,
    # stop-mode, rails math); everything here is I/O — submit, resize,
    # Telegram, persistence. config exit.add_on / pool override
    # exit_add_on (resolved onto pos.add_on_cfg at submit, see _submit_
    # entry). Disabled (the default) -> _maybe_fire_add_on returns on its
    # first line -> byte-identical to pre-feature behaviour.
    # =====================================================================

    def _add_on_param(self, pos: 'OpenPosition', key: str):
        """ONE read path for an add_on value: pos.add_on_cfg (pool
        override) -> self.add_on_cfg (production) -> hard default."""
        return orb_add_on.add_on_param(
            getattr(pos, 'add_on_cfg', None), self.add_on_cfg, key)

    def _maybe_fire_add_on(self, pos: 'OpenPosition', bars_df: pd.DataFrame) -> None:
        """Bar-close hook (called from _ingest_bars, next to
        _maybe_arm_scale): fire the ADD once the position's mark-to-market
        first reaches +at_r R at a bar CLOSE. R = range_high - range_low
        (parity with the existing scale-out/lock mechanisms, NOT entry-to-
        stop distance, which drifts once a lock ratchets pos.stop_price —
        see trading/orb_add_on.py module docstring).
        """
        if pos.order_id != '' or pos.add_pending_order_id:
            return  # base still pending, or an add already in flight
        if pos.add_be_leg is not None and not pos.add_be_leg.get('done'):
            # A stop_mode='add_breakeven' leg exists from an earlier add —
            # manage it regardless of the enabled/eligibility gates below
            # (those gate NEW adds only; an existing leg must still be
            # watched even if config changed since it was opened).
            try:
                bcp = float(bars_df['close'].iloc[-1])
            except (KeyError, IndexError, TypeError, ValueError) as e:
                logger.warning(f"[ORB] ADD {pos.symbol}: no closed-bar price for add_be check ({e})")
                bcp = None
            if bcp is not None and orb_add_on.add_breakeven_triggered(bcp, pos.add_be_leg):
                self._exit_add_breakeven_leg(pos, bcp)
        if not self._add_on_param(pos, 'enabled'):
            return
        if not orb_add_on.is_pool_eligible(
                getattr(pos, 'pool_id', 'production'),
                self._add_on_param(pos, 'applies_to')):
            return
        max_adds = self._add_on_param(pos, 'max_adds')
        if not orb_add_on.adds_remaining(pos.add_count, max_adds):
            return
        try:
            bar_close_price = float(bars_df['close'].iloc[-1])
        except (KeyError, IndexError, TypeError, ValueError) as e:
            logger.warning(f"[ORB] ADD {pos.symbol}: no closed-bar price available ({e})")
            return
        range_size = max(pos.range_high - pos.range_low, 0.0)
        at_r = float(self._add_on_param(pos, 'at_r'))
        # Ladder the trigger level by add_count so a max_adds>1 config gets
        # a fresh level per add (at_r, 2*at_r, ...) instead of re-firing
        # on the very next bar at the SAME level already crossed.
        level_r = at_r * (pos.add_count + 1)
        if not orb_add_on.has_reached_add_trigger(
                bar_close_price, pos.entry_price, range_size, level_r):
            return
        self._execute_add_on(pos, bar_close_price)

    def _execute_add_on(self, pos: 'OpenPosition', bar_close_price: float) -> None:
        """Submit + book ONE add-on leg once _maybe_fire_add_on's trigger
        has fired. Synchronous: the add is a marketable limit (crosses the
        spread). The booking acts on the order's RESULT (`_settle_add_order`:
        poll to terminal, cancel a resting remainder, read filled_qty and
        filled_avg_price from the broker) — never on the submit response, which
        on the paper OMS is 'accepted' with filled_qty 0 (2026-11-09 BEX).
        """
        now_utc = datetime.now(timezone.utc)
        # 2026-11-09 BEX: the cutoff used `now_utc + offset` (UTC+5) while every other caller
        # SUBTRACTS the offset; _et_now() is the one ET clock (ZoneInfo).
        now_et = self._et_now()
        if orb_add_on.is_past_add_cutoff(now_et):
            logger.warning(f"[ORB] ADD {pos.symbol}: blocked — past the 15:00 ET cutoff")
            return
        try:
            kill_reason = self._kill_rails_blocked()
        except Exception as e:
            logger.error(f"[ORB] ADD {pos.symbol}: kill-rail check failed ({e}) — blocking add, fail closed")
            return
        if kill_reason:
            logger.warning(f"[ORB] ADD {pos.symbol}: blocked — day-kill tripped ({kill_reason})")
            return
        units = float(self._add_on_param(pos, 'units'))
        add_qty = orb_add_on.compute_add_qty(pos.shares, units)
        if add_qty < 1:
            logger.info(f"[ORB] ADD {pos.symbol}: qty<1 ({units}x{pos.shares}sh) — skipping")
            return
        est_notional = add_qty * bar_close_price
        if not self._has_buying_power(est_notional):
            logger.warning(
                f"[ORB] ADD {pos.symbol}: blocked — insufficient buying power "
                f"for ${est_notional:,.0f} ({add_qty}sh @ ${bar_close_price:.2f})")
            return
        _pool_tag = getattr(pos, 'pool_id', 'production') or 'prod'
        coid = f"orb-add-{_pool_tag}-{pos.symbol}-{int(time.time() * 1000)}"[:48]
        limit_price = round(bar_close_price * 1.005, 2)  # marketable: cross the spread
        pos.add_pending_order_id = '__submitting__'  # reentrancy guard for this tick
        try:
            result = self.alpaca.submit_limit_buy_order(
                symbol=pos.symbol, qty=add_qty, limit_price=limit_price,
                client_order_id=coid,
            )
        except Exception as e:
            logger.error(f"[ORB] ADD {pos.symbol}: submit failed: {e}")
            pos.add_pending_order_id = ''
            return
        if not result or not result.get('id'):
            logger.error(f"[ORB] ADD {pos.symbol}: submit returned no order id")
            pos.add_pending_order_id = ''
            return
        order_id = str(result['id'])
        filled_qty, fill_px = self._settle_add_order(pos, order_id, add_qty, limit_price, result)
        pos.add_pending_order_id = ''
        if filled_qty < 1:
            return  # nothing bought: pos.shares, legs, watch and add_count stay as they were
        add_qty = filled_qty
        at_r = float(self._add_on_param(pos, 'at_r'))
        stop_mode = self._add_on_param(pos, 'stop_mode')

        combined_qty, combined_avg = orb_add_on.compute_combined_position(
            pos.shares, pos.entry_price, add_qty, fill_px)
        applied_qty = self._resize_exit_legs_for_add(pos, combined_qty)
        pos.shares = applied_qty
        pos.combined_avg_price = combined_avg
        pos.add_count += 1
        add_record = orb_add_on.build_add_record(at_r, fill_px, add_qty, now_utc)
        pos.adds.append(add_record)

        if stop_mode == 'add_breakeven':
            pos.add_be_leg = orb_add_on.resolve_add_breakeven_leg(stop_mode, fill_px, add_qty)
        # 'original': position's stop is left exactly as-is over the
        # combined qty. 'live_lock': the existing lock_arm_at_r/lock_stop_r
        # mechanism already governs the combined qty (pos.shares/pos.
        # entry_price-based) — no separate leg needed either way.

        logger.info(
            f"[ORB] ADD {pos.symbol} +{at_r}R px={fill_px:.2f} qty={add_qty} "
            f"stop_mode={stop_mode} (combined {combined_qty}sh @ ${combined_avg:.4f})"
        )
        self._notify(
            f"{self.tg_prefix} ADD {pos.symbol}: +{add_qty}sh @ ${fill_px:.2f} "
            f"(+{at_r}R, stop_mode={stop_mode}) — combined {combined_qty}sh "
            f"@ ${combined_avg:.4f}"
        )
        self._persist_add_on_state(pos)

    def _settle_add_order(self, pos: 'OpenPosition', order_id: str, requested_qty: int,
                          limit_price: float, submit_result: dict) -> Tuple[int, float]:
        """Wait for the add order's RESULT and return (filled_qty, avg_fill_price).

        Polls to a terminal status (<= 10 s); if still resting, cancels and polls again (<= 5 s) so a
        fill landing during the broker's cancel queue is counted (same posture as the preplace fix
        813797a). The price is the broker's `filled_avg_price`, never the limit. Returns (0, limit)
        when nothing filled; the caller then changes nothing. Never raises."""
        status, filled = self._await_terminal(order_id, max_wait_s=10.0)
        if status not in self._TERMINAL_ORDER_STATUSES:
            try:
                self.alpaca.cancel_order(order_id)
            except Exception as e:
                logger.error(f"[ORB] ADD {pos.symbol}: cancel of add order {order_id[:8]} failed: {e}")
            status, filled = self._await_terminal(order_id, max_wait_s=5.0)
        if status not in self._TERMINAL_ORDER_STATUSES:
            logger.error(
                f"[ORB] ADD {pos.symbol}: add order still '{status}' after cancel — booked the "
                f"{filled} sh filled so far, remainder unknown")
        try:
            final = self.alpaca.get_order(order_id)
            raw_q = self._order_field(final, 'filled_qty')
            final_q = int(float(raw_q)) if isinstance(raw_q, (int, float, str)) and raw_q != '' else filled
            filled = max(filled, final_q)
            raw_px = self._order_field(final, 'filled_avg_price')
            px = float(raw_px) if isinstance(raw_px, (int, float, str)) and raw_px not in ('', None) else 0.0
        except Exception as e:
            logger.error(f"[ORB] ADD {pos.symbol}: final get_order({order_id[:8]}) failed ({e}) — "
                         f"using the polled filled_qty {filled}")
            px = 0.0
        if filled < 1:
            logger.info(f"[ORB] ADD {pos.symbol}: add did not fill (status '{status}') — no change")
            return 0, limit_price
        if px <= 0.0:
            px = float(submit_result.get('filled_avg_price') or 0.0)
        if px <= 0.0:
            logger.error(f"[ORB] ADD {pos.symbol}: filled {filled} sh but no filled_avg_price from the "
                         f"broker — booking at the limit ${limit_price:.2f} (upper bound)")
            px = limit_price
        return min(filled, requested_qty), px

    def _persist_add_on_state(self, pos: 'OpenPosition') -> None:
        """Read-modify-write pattern_data.add_on with the position's
        CURRENT adds/combined-price/add_be_leg state. Reads the row by
        trade_id (not order_id, which is '' once filled) so an existing
        pool_id/pool_exit/pool_gates/rvol_tilt key already in pattern_data
        is preserved, never clobbered."""
        try:
            import json as _json
            existing = self.db.get_trade_by_id(pos.trade_id)
            pdata = {}
            if existing and existing.get('pattern_data'):
                raw = existing['pattern_data']
                pdata = _json.loads(raw) if isinstance(raw, str) else (raw or {})
            pdata['add_on'] = {
                'adds': pos.adds,
                'add_qty': sum(a['qty'] for a in pos.adds),
                'add_avg_px': pos.combined_avg_price,
                'add_be_leg': pos.add_be_leg,
                'add_be_pnl': pos.add_be_pnl,
                'add_stop_leg_ids': list(pos.add_stop_leg_ids),
            }
            _upd = {
                'shares': pos.shares,
                'pattern_data': _json.dumps(pdata),
            }
            if pos.combined_avg_price is not None:
                # D3 (DAMD 2026-11-13): trades.entry_price = share-weighted average of the
                # combined position; the base fill stays in fill_price (rehydrate reads that).
                _upd['entry_price'] = float(pos.combined_avg_price)
            self.db.update_trade(pos.trade_id, {
                **_upd,
            })
        except Exception as e:
            logger.error(f"[ORB] ADD {pos.symbol}: DB persistence failed ({e}) — "
                         f"combined position is live but will NOT rehydrate correctly on restart")

    def _exit_add_breakeven_leg(self, pos: 'OpenPosition', exit_price: float) -> None:
        """stop_mode='add_breakeven': the add qty's own breakeven level has
        been touched — sell JUST the add qty (never the base), resize the
        SL/TP legs + StopMonitor watch back down, and book the leg's own
        pnl into pos.add_be_pnl (composed exactly once into the FINAL exit
        pnl at _handle_exit_event, same convention as scale_pnl).
        """
        leg = pos.add_be_leg
        qty = int(leg['qty'])
        try:
            result = self.alpaca.submit_limit_sell_order(
                symbol=pos.symbol, qty=qty, limit_price=round(exit_price * 0.995, 2),
                client_order_id=f"orb-addbe-{pos.symbol}-{int(time.time() * 1000)}"[:48],
            )
        except Exception as e:
            logger.error(f"[ORB] ADD-BE {pos.symbol}: sell submit failed: {e}")
            return
        if not result or not result.get('id'):
            logger.error(f"[ORB] ADD-BE {pos.symbol}: sell submit returned no order id")
            return
        fill_px = float(result.get('filled_avg_price') or 0.0) or exit_price
        remaining = max(pos.shares - qty, 0)
        applied = self._resize_exit_legs_for_add(pos, remaining)
        pos.shares = applied
        pos.add_be_pnl += (fill_px - leg['price']) * qty
        leg['done'] = True
        logger.info(
            f"[ORB] ADD-BE {pos.symbol}: exited add leg {qty}sh @ ${fill_px:.2f} "
            f"(breakeven ${leg['price']:.2f}) — {remaining}sh remain"
        )
        self._notify(
            f"{self.tg_prefix} ADD-BE {pos.symbol}: {qty}sh @ ${fill_px:.2f} "
            f"(breakeven exit) — {remaining}sh remain"
        )
        self._persist_add_on_state(pos)

    def _resize_exit_legs_for_add(self, pos: 'OpenPosition', new_qty: int) -> int:
        """Resize pos's resting SL/TP broker legs (and the StopMonitor
        watch) UP to `new_qty`, capped by the broker's ACTUAL signed qty
        for the symbol (trading/exit_qty_guard — the SAME broker-truth cap
        StopMonitor's own scale-leg resize uses). Returns the qty actually
        applied (<= new_qty). Never raises; a replace failure is logged and
        leaves that leg at its previous qty (degrades the safety-net cover,
        loudly, never silently). A 42210000 / 'advanced orders' reject on a
        readable leg the wrapper did not classify (CBRZ 2026-12-04) is routed to
        _handle_advanced_leg (WARNING, add-stop path); an unreadable leg
        (info None) keeps the ERROR and places NO stop (delta unknown).
        """
        broker_qty = _exit_qty_guard.get_signed_broker_qty(self.alpaca, pos.symbol)
        applied = int(new_qty)
        if broker_qty is None:        # lookup failed (None = UNKNOWN, review B1): same skip as 'no long position', loudly
            logger.warning(
                f"[ORB] ADD {pos.symbol}: broker position lookup failed — "
                f"cannot resize exit legs to {new_qty}sh (unknown broker qty)")
            return pos.shares
        if broker_qty <= 0:
            logger.warning(
                f"[ORB] ADD {pos.symbol}: broker shows no long position — "
                f"cannot resize exit legs to {new_qty}sh (add fill may still be settling)")
            return pos.shares
        if broker_qty < new_qty:
            # Callers settle the fill first (_settle_add_order), so this is a REAL mismatch now.
            logger.error(
                f"[ORB] ADD {pos.symbol}: broker shows only {broker_qty}sh long "
                f"(wanted legs at {new_qty}sh) — capping to the broker's qty")
            applied = broker_qty
        sym = pos.symbol
        if applied < int(pos.shares):
            self._cancel_add_stops(pos)       # shrink (ADD-BE): the add shares' own stops go first
        for attr in ('sl_leg_id', 'tp_leg_id'):
            leg_id = getattr(pos, attr, '')
            if not leg_id:
                continue
            try:
                info = self._leg_info(leg_id)
                leg_qty = info['qty'] if info else None
                if leg_qty == applied:
                    logger.info(f"[ORB] ADD {sym}: {attr} ({leg_id[:8]}) already covers "
                                f"{applied}sh — replace skipped")
                    continue
                if info and info['order_class'] in ADVANCED_ORDER_CLASSES:
                    self._handle_advanced_leg(pos, attr, leg_id, info, applied)
                    continue
                res = self.alpaca.replace_order_qty(leg_id, applied)
                new_id = (res or {}).get('id') or ''
                if new_id:
                    setattr(pos, attr, new_id)
            except Exception as e:
                if info is not None and ('42210000' in str(e) or 'advanced orders' in str(e)):
                    logger.warning(
                        f"[ORB] ADD {sym}: {attr} ({leg_id[:8]}) is an advanced-order leg the wrapper "
                        f"did not classify — routing to the add-stop path")
                    self._handle_advanced_leg(pos, attr, leg_id, info, applied)
                    continue
                logger.error(
                    f"[ORB] ADD {sym}: resize {attr} ({leg_id[:8]}) FAILED: {e} — "
                    f"safety leg still covers only the pre-add qty")
        if self.stop_monitor is not None:
            try:
                self.stop_monitor.resize_watch_qty(pos.symbol, applied)
            except Exception as e:
                logger.error(f"[ORB] ADD {pos.symbol}: StopMonitor resize_watch_qty failed: {e}")
        return applied

    def _handle_advanced_leg(self, pos: 'OpenPosition', attr: str, leg_id: str,
                             info: Dict, applied: int) -> None:
        """A bracket/oco/oto leg can never change qty (Alpaca 42210000): never call replace.
        Growth: the SL leg gets ONE dedicated plain stop-sell for the delta shares (tracked in
        pos.add_stop_leg_ids); the TP leg is left alone (the exit cancels every open order of the
        symbol and sells the combined qty). Shrink: the add stops were cancelled by the caller."""
        sym = pos.symbol
        delta = applied - int(info['qty'] or 0)
        if attr == 'tp_leg_id':
            logger.info(f"[ORB] ADD {sym}: bracket TP leg {leg_id[:8]} keeps {info['qty']}sh — the "
                        f"StopMonitor exit cancels every open order of the symbol and sells the combined qty")
            return
        if delta < 0:
            logger.info(f"[ORB] ADD {sym}: bracket SL leg {leg_id[:8]} exceeds the remaining qty — the "
                        f"exit path's symbol-wide cancel handles it")
            return
        px = 0.0
        try:
            snap = self.stop_monitor.get_watch_snapshot(sym) if self.stop_monitor is not None else None
            px = float((snap or {}).get('stop_price') or 0.0)
        except Exception as e:
            logger.warning(f"[ORB] ADD {sym}: watch stop unreadable ({e}) — using the leg's own stop")
        if px <= 0:
            px = float(info.get('stop_price') or 0.0)
        try:
            res = self.alpaca.submit_stop_sell_order(sym, delta, px)
            new_id = (res or {}).get('id') or ''
            if not new_id:
                raise RuntimeError('broker returned no order id')
        except Exception as e:
            logger.error(f"[ORB] ADD {sym}: add stop for {delta}sh could not be placed ({e}) — "
                         f"add shares NAKED until exit coverage repairs")
            return
        pos.add_stop_leg_ids.append(new_id)
        if self.stop_monitor is not None:
            self.stop_monitor.register_extra_stop(sym, new_id)   # 2026-12-04: a scale-out may shrink it
        logger.info(f"[ORB] ADD {sym}: bracket SL leg {leg_id[:8]} keeps {info['qty']}sh (Alpaca 42210000: "
                    f"an advanced-order leg's qty cannot change) — add stop {new_id[:8]} placed for "
                    f"{delta}sh @ ${px:.2f}")

    def _cancel_add_stops(self, pos: 'OpenPosition') -> None:
        """Cancel the position's dedicated add stops (ADD-BE shrink); a failed cancel keeps the id."""
        for oid in list(pos.add_stop_leg_ids):
            try:
                self.alpaca.cancel_order(oid)
                pos.add_stop_leg_ids.remove(oid)
                if self.stop_monitor is not None:
                    self.stop_monitor.unregister_extra_stop(pos.symbol, oid)
                logger.info(f"[ORB] ADD {pos.symbol}: add stop {oid[:8]} cancelled (position shrinks)")
            except Exception as e:
                logger.warning(f"[ORB] ADD {pos.symbol}: add stop {oid[:8]} cancel failed ({e}) — id kept")

    def _leg_info(self, leg_id: str) -> Optional[Dict]:
        """One get_order -> {'qty', 'order_class', 'stop_price'} of an exit leg, or None when it
        cannot be read (the caller then proceeds with the replace, the legacy path; WARNING logged)."""
        try:
            order = self.alpaca.get_order(leg_id)
            raw = self._order_field(order, 'qty')
            if not (isinstance(raw, (int, float, str)) and raw != ''):
                return None
            oc = str(getattr(self._order_field(order, 'order_class'), 'value',
                             self._order_field(order, 'order_class')) or '').lower().rsplit('.', 1)[-1]
            sp = self._order_field(order, 'stop_price')
            return {'qty': int(float(raw)), 'order_class': oc,
                    'stop_price': float(sp) if isinstance(sp, (int, float, str)) and sp != '' else None}
        except Exception as e:
            logger.warning(f"[ORB] ADD: could not read leg {leg_id[:8]} ({e}) — will replace")
        return None

    def _leg_qty(self, leg_id: str) -> Optional[int]:
        """Current broker qty of an exit leg (thin wrapper over _leg_info), None when unreadable."""
        info = self._leg_info(leg_id)
        return info['qty'] if info else None

    def _audit_touchgo(self, pos: 'OpenPosition', rule: str, fired: bool,
                       exit_p, last_ts, bb_ts, range_size: float,
                       bb_ohlc=None, bb_close_pos=None,
                       b1_ts=None, b1_low=None, b1_revert_R=None) -> None:
        """Emit a diagnostic record for one Rule M / Rule D evaluation.

        Captures the exact bar live keyed to + the computed decision so a
        divergence vs the consolidated market bars (the EIDO/OSCR/TSDD
        false-positive class) can be diagnosed post-hoc by
        scripts/audit_touchgo_live_vs_consolidated.py. Best-effort: never
        raises into the trade path.
        """
        try:
            def _iso(t):
                if t is None:
                    return None
                return t.isoformat() if hasattr(t, 'isoformat') else str(t)

            entry_time = getattr(pos, 'entry_time', None)
            bb_age_min = None
            if entry_time is not None and bb_ts is not None:
                try:
                    et = entry_time
                    if getattr(et, 'tzinfo', None) is None:
                        et = et.replace(tzinfo=timezone.utc)
                    _bb = bb_ts
                    if getattr(_bb, 'tzinfo', None) is None:
                        _bb = _bb.replace(tzinfo=timezone.utc)
                    bb_age_min = (et - _bb).total_seconds() / 60.0
                except Exception:
                    bb_age_min = None

            rec = {
                'ts_utc': datetime.now(timezone.utc).isoformat(),
                'trade_date': (_iso(bb_ts) or '')[:10],
                'symbol': pos.symbol,
                'trade_id': getattr(pos, 'trade_id', None),
                'rule': rule,
                'fired': bool(fired),
                'exit_price': float(exit_p) if exit_p is not None else None,
                'breakout_bar_ts': _iso(bb_ts),
                'breakout_bar_source': getattr(self.touchgo_cfg, 'breakout_bar_source', None),
                'bb_age_min': round(bb_age_min, 2) if bb_age_min is not None else None,
                'max_breakout_age_min': getattr(self.touchgo_cfg, 'max_breakout_age_min', None),
                'range_high': float(pos.range_high),
                'range_low': float(pos.range_low),
                'range_size': float(range_size),
                'entry_price': float(pos.entry_price),
                'entry_time': _iso(entry_time),
                'last_bar_ts': _iso(last_ts),
            }
            if rule == 'M':
                o, h, l, c = (bb_ohlc if bb_ohlc else (None, None, None, None))
                rec.update({
                    'bb_open': o, 'bb_high': h, 'bb_low': l, 'bb_close': c,
                    'bb_close_pos': (round(bb_close_pos, 4)
                                     if bb_close_pos is not None else None),
                    'rule_m_threshold': getattr(self.touchgo_cfg, 'rule_m_threshold', None),
                })
            else:  # 'D'
                rec.update({
                    'b1_ts': _iso(b1_ts),
                    'b1_low': b1_low,
                    'b1_revert_R': (round(b1_revert_R, 4)
                                    if b1_revert_R is not None else None),
                    'rule_d_revert_R': getattr(self.touchgo_cfg, 'rule_d_revert_R', None),
                })
            _tg_audit.record(rec)
        except Exception as e:  # diagnostic must never break the trade path
            logger.debug(f"ORB: touchgo audit record failed for {pos.symbol}: {e}")

    def _rest_touchgo_target(self, pos: 'OpenPosition', target_price: float,
                              reason: str, detail: str) -> bool:
        """Rest (or move) the touchgo target as a real broker-side limit
        instead of chasing it with a marketable sell (rules 1 + 4,
        docs/orb_target_limit_spec_20260929.md).

        Reprices the entry bracket's TP leg (trading/orb_target_limit.py
        `reprice_target`) — never a second resting sell for one position.

        Returns True iff the resting order is now live at `target_price`;
        the caller (`_fire_touchgo_exit`) must NOT also call `force_exit` in
        that case. False means the reprice did not happen (no leg, rate
        limited, or the broker call failed) — already logged at WARNING by
        `reprice_target` — and the caller falls back to today's chase path.
        """
        result = reprice_target(
            self.alpaca, pos.symbol, pos.tp_leg_id, target_price,
            last_replace_ts=pos.target_last_replace_ts,
            force_first=not pos.target_resting,
        )
        if result.outcome != RestOutcome.RESTED:
            return False
        old_leg = pos.tp_leg_id
        pos.tp_leg_id = result.new_leg_id
        pos.target_resting = True
        pos.target_price = target_price
        pos.target_rested_at = datetime.now(timezone.utc)
        pos.target_last_replace_ts = time.time()
        if self.stop_monitor is not None:
            try:
                self.stop_monitor.mark_target_resting(
                    pos.symbol, result.new_leg_id, target_price,
                    rested_at=pos.target_rested_at,
                )
            except Exception as e:
                logger.error(
                    f"ORB: {pos.symbol} stop_monitor.mark_target_resting "
                    f"failed after a successful broker reprice "
                    f"({old_leg[:8]} -> {result.new_leg_id[:8]}): {e} — "
                    f"StopMonitor's watch still points at the OLD leg id; a "
                    f"stop trigger may try to cancel a dead order. "
                    f"Investigate before the next session."
                )
        logger.info(
            f"[ORB TP] rested {pos.symbol} qty {pos.shares} @ "
            f"${target_price:.2f} (touchgo {reason}, {detail})"
        )
        return True

    def _fire_touchgo_exit(self, pos: 'OpenPosition', reason: str,
                            exit_price: float, detail: str) -> None:
        """Route a touchgo exit through StopMonitor.force_exit + Telegram alert.

        reason: 'tag_bb' or 'tag_b1'.
        exit_price: target limit price from the shared helper.
        detail: human-readable diagnostic string (e.g., 'bb_close_pos=0.32').

        ORB target-resting-limit (exit.target_resting_limit, default False):
        when enabled, this rests exit_price as a real broker-side limit
        (_rest_touchgo_target) instead of chasing it — see
        docs/orb_target_limit_spec_20260929.md. On any failure to rest
        (no leg / rate limited / broker error, all WARNING-logged by
        reprice_target), falls back to the unchanged chase-and-sell path
        below so a target is never silently lost.
        """
        if getattr(self, 'target_resting_limit_enabled', False):
            if self._rest_touchgo_target(pos, exit_price, reason, detail):
                return  # resting instead of chasing — never both
            logger.warning(
                f"ORB: {pos.symbol} touchgo {reason} target-resting-limit "
                f"did not rest — falling back to the chase-and-sell path"
            )
        # Estimate $-impact vs holding to full -1R stop, for Telegram message.
        full_stop_pnl = (pos.stop_price - pos.entry_price) * pos.shares
        est_exit_pnl = (exit_price - pos.entry_price) * pos.shares
        saved_vs_stop = est_exit_pnl - full_stop_pnl  # +ve = filter helped

        logger.info(
            f"ORB: {pos.symbol} TOUCHGO {reason.upper()} fired — "
            f"{detail}, entry=${pos.entry_price:.2f} exit≈${exit_price:.2f} "
            f"est_pnl=${est_exit_pnl:+,.2f} saved_vs_stop=${saved_vs_stop:+,.2f}"
        )

        # Route exit through StopMonitor's force_exit (new public wrapper).
        if self.stop_monitor is not None:
            try:
                scheduled = self.stop_monitor.force_exit(
                    symbol=pos.symbol,
                    reason=reason,
                    limit_price=exit_price,
                )
                if not scheduled:
                    # Winner stack P1-1 race: an in-flight scale submission
                    # holds _exit_in_progress briefly and force_exit no-ops.
                    # Do NOT silently lose the cut — queue a retry for the
                    # next bar event (_ingest_bars drains touchgo_retry).
                    pos.touchgo_retry = (reason, exit_price, detail)
                    logger.warning(
                        f"ORB: {pos.symbol} touchgo {reason} force_exit "
                        f"no-op'd (exit in progress — likely scale "
                        f"submission); retry queued for next bar event"
                    )
                    return
            except Exception as e:
                logger.error(
                    f"ORB: {pos.symbol} touchgo exit force_exit failed: {e}"
                )
                return

        # Telegram alert (fire-and-forget; failure is non-fatal).
        # Use self._notify which handles both sync TelegramNotifier and the
        # async TelegramNotifier.send_message coroutine correctly. Calling
        # send_message directly (without await) was the 2026-05-19 bug —
        # coroutine was created and discarded, alert never delivered.
        if self.notifier is not None:
            try:
                rule_label = 'TAG_BB EXIT' if reason == ExitReason.TAG_BB.value else 'TAG_B1 EXIT'
                rule_desc = (
                    'Breakout bar closed weak'
                    if reason == ExitReason.TAG_BB.value
                    else 'Bar-1 reverted deep'
                )
                # 2026-07-09 copy fix (PLTZ/AAOX): the old message headlined
                # "Est P&L: $-20" and the fill then printed +$87 — one exit,
                # two contradicting numbers (the estimate is next-bar-open
                # based and systematically pessimistic: the sell limit fills
                # at market-or-better). Frame this message as a CUT IN
                # PROGRESS; the real P&L arrives with the fill message.
                msg = (
                    f"[ORB] {rule_label}: {pos.symbol} — cutting failed "
                    f"breakout\n"
                    f"{rule_desc} ({detail})\n"
                    f"Entry ${pos.entry_price:.2f} → exit order placed "
                    f"(limit ≈${exit_price:.2f}; fills at market-or-better)\n"
                    f"Avoids riding to stop ${pos.stop_price:.2f} "
                    f"(≈${saved_vs_stop:+,.0f} protected)\n"
                    f"Final P&L follows on fill confirmation."
                )
                self._notify(msg)
            except Exception as e:
                logger.warning(
                    f"ORB: {pos.symbol} touchgo Telegram send failed: {e}"
                )

    # =====================================================================
    # Feature extraction
    # =====================================================================

    def _get_feature_context(self, symbol: str) -> Dict[str, dict]:
        """Fetch prev_day_bar + 20d daily stats from DB for one candidate.

        Cached per-symbol-per-day via self._feature_context_cache to avoid N
        DB queries per tick. Cache cleared by reset_daily.

        Returns empty dict on error — composite_score will then reject the
        candidate via feature_missing path.
        """
        if not hasattr(self, '_feature_context_cache'):
            self._feature_context_cache = {}
        if symbol in self._feature_context_cache:
            return self._feature_context_cache[symbol]

        ctx: Dict[str, dict] = {}
        try:
            # Fetch ~25 daily bars (need 20d + T-1 + buffer).
            # Preferred: DB cache (populated by nightly universe build — fast + free).
            # Fallback: alpaca.get_daily_bars_range (NB: plain get_daily_bars returns
            # only a summary dict per symbol, NOT a bar list — don't use here).
            daily_bars = None
            today = datetime.now(timezone.utc).date()
            start_d = today - timedelta(days=40)
            end_d = today - timedelta(days=1)
            if hasattr(self.db, 'get_daily_bars_cached'):
                try:
                    bulk = self.db.get_daily_bars_cached(
                        [symbol], str(start_d), str(end_d))
                    daily_bars = bulk.get(symbol) if isinstance(bulk, dict) else None
                except Exception as e:
                    logger.debug(f"ORB: db.get_daily_bars_cached({symbol}) failed: {e}")

            # Freshness guard. The old code only refetched when the symbol was
            # ENTIRELY absent from cache, so a STALE most-recent bar (nightly
            # broad-universe refresh dropped this symbol) slipped through and
            # silently fed a days-old prev_close into the gap/feature math.
            # Refetch on demand when the newest cached bar predates the last
            # trading day. (See ASTN/PLTG 2026-05-29 prod incident.)
            stale = False
            if daily_bars:
                newest = _newest_bar_date(daily_bars)
                if newest is not None and (today - newest).days > _PREV_BAR_STALENESS_MAX_DAYS:
                    logger.warning(
                        f"ORB: {symbol} cached prev-day bar is stale "
                        f"(newest={newest}, today={today}, "
                        f">{_PREV_BAR_STALENESS_MAX_DAYS}d) — refetching daily "
                        f"bars from Alpaca to avoid a stale-gap mispick"
                    )
                    stale = True

            if (not daily_bars or stale) and hasattr(self.alpaca, 'get_daily_bars_range'):
                try:
                    bulk = self.alpaca.get_daily_bars_range(
                        [symbol], start_d, end_d)
                    fresh = bulk.get(symbol) if isinstance(bulk, dict) else None
                    if fresh:
                        daily_bars = fresh
                    elif stale:
                        logger.warning(
                            f"ORB: {symbol} stale-bar Alpaca refetch returned no "
                            f"data — falling back to stale cache"
                        )
                except Exception as e:
                    # On the stale path, keep the stale cache as last resort but
                    # log loudly: a silent stale-gap pick is worse than a logged
                    # refetch failure.
                    (logger.warning if stale else logger.debug)(
                        f"ORB: alpaca.get_daily_bars_range({symbol}) failed: {e}"
                    )

            if not daily_bars:
                self._feature_context_cache[symbol] = ctx
                return ctx

            # Normalize: accept list-of-dicts or list-of-rows
            # Expected keys on each bar: open/high/low/close/volume, sorted by date asc
            bars_list = list(daily_bars) if not isinstance(daily_bars, list) else daily_bars
            if not bars_list:
                self._feature_context_cache[symbol] = ctx
                return ctx

            def _get(b, key, default=0.0):
                if isinstance(b, dict):
                    return float(b.get(key, default) or default)
                return float(getattr(b, key, default) or default)

            # T-1 bar (last bar before today)
            prev_bar = bars_list[-1]  # most recent trading day
            ctx['prev_day_bar'] = {
                'open':   _get(prev_bar, 'open'),
                'high':   _get(prev_bar, 'high'),
                'low':    _get(prev_bar, 'low'),
                'close':  _get(prev_bar, 'close'),
                'volume': _get(prev_bar, 'volume'),
            }
            # 20d high + avg volume over the most recent 20 bars (excluding today)
            window = bars_list[-20:] if len(bars_list) >= 20 else bars_list
            highs = [_get(b, 'high') for b in window]
            # return_volatility_20d — EXACT BT parity with
            # study_orb_features.py:308-314: std(ddof=0) of the prior-20-day
            # close-to-close returns, *100. < 5 bars -> 0.0 (the
            # "history too short" marker at :294,299,314 that G1 fail-opens on).
            # numpy .std() defaults to ddof=0, matching `rets.std()` there.
            rv20 = 0.0
            if len(window) >= 5:
                closes = np.array([_get(b, 'close') for b in window],
                                  dtype=float)
                if len(closes) > 1 and np.all(closes[:-1] != 0):
                    rets = np.diff(closes) / closes[:-1]
                    rv20 = float(rets.std() * 100.0)
            ctx['daily_stats_20d'] = {
                'high_20d': max(highs) if highs else 0.0,
                'volume_20d': (sum(_get(b, 'volume') for b in window) / len(window))
                    if window else 0.0,
                'return_volatility_20d': rv20,
            }
            # Winner stack (2026-08-22): keep the RAW bar list — the ATR14
            # stop-floor needs the full ~26-bar history (>= 15 bars before
            # today), which the derived stats above discard. Same fetch, no
            # extra I/O; bars are all strictly before today (end_d = T-1).
            ctx['daily_bars_raw'] = bars_list
        except Exception as e:
            logger.warning(f"ORB: _get_feature_context({symbol}) failed: {e}")

        self._feature_context_cache[symbol] = ctx
        return ctx

    def _atr14_for(self, symbol: str) -> Optional[float]:
        """ATR14 ending T-1 for the SZ1 stop floor (shared atr14_t1 over the
        feature-context daily bars — all strictly before today). Returns
        None (fail-open, WARNING) when history is short or the fetch failed;
        the caller then keeps stop = range_low per the frozen §1.1 rule."""
        ctx = self._get_feature_context(symbol)
        bars = ctx.get('daily_bars_raw')
        if not bars:
            logger.warning(
                f"[ORB] ATR FLOOR {symbol}: no daily-bar history in feature "
                f"context — ATR unavailable, floor fail-open (stop=range_low)"
            )
            return None
        atr = atr14_t1(bars)
        if atr is None:
            logger.warning(
                f"[ORB] ATR FLOOR {symbol}: <15 daily bars before today "
                f"({len(bars)} fetched) — ATR unavailable, floor fail-open "
                f"(stop=range_low)"
            )
        return atr

    def _high_52wk_for(self, symbol: str) -> Optional[float]:
        """52-week high ending T-1 (daily bars), cached per symbol-per-day.

        Separate fetch/cache from `_get_feature_context` (which only pulls a
        ~40-calendar-day window for the 20d stats + ATR14) — a 52-week gate
        needs a genuinely longer window, not a reuse of the 20d one. None +
        WARNING on fetch failure/no history: a gate configured against it
        then fails closed (never silently passes), same convention as
        `_atr14_for`.
        """
        if not hasattr(self, '_high_52wk_cache'):
            self._high_52wk_cache: Dict[str, Optional[float]] = {}
        if symbol in self._high_52wk_cache:
            return self._high_52wk_cache[symbol]
        high: Optional[float] = None
        try:
            if self.db is not None and hasattr(self.db, 'get_daily_bars_cached'):
                today = datetime.now(timezone.utc).date()
                start_d = today - timedelta(days=370)
                end_d = today - timedelta(days=1)
                bulk = self.db.get_daily_bars_cached([symbol], str(start_d), str(end_d))
                bars = bulk.get(symbol) if isinstance(bulk, dict) else None
                if bars:
                    highs = [
                        float((b.get('high') if isinstance(b, dict)
                               else getattr(b, 'high', 0.0)) or 0.0)
                        for b in bars
                    ]
                    if highs:
                        high = max(highs)
        except Exception as e:
            logger.warning(f"ORB ADDON GATE: {symbol} 52wk-high fetch failed: {e}")
        if high is None:
            logger.warning(
                f"ORB ADDON GATE: {symbol} 52wk-high unavailable — "
                f"max_dist_to_52wk_high_pct fails closed for this symbol")
        self._high_52wk_cache[symbol] = high
        return high

    def _is_day2_gapper(self, symbol: str) -> Optional[bool]:
        """True if YESTERDAY's (T-1) own gap — T-1 open vs T-2 close — was
        >= trading.orb_addon_gates.DAY2_GAPPER_MIN_PCT (10%).

        Reuses the feature-context daily-bar list (`daily_bars_raw`, already
        fetched for ATR14/20d stats — bars_list[-1]=T-1, bars_list[-2]=T-2):
        no extra I/O. None (fails closed, WARNING) with <2 bars of history
        or a non-positive T-2 close.
        """
        ctx = self._get_feature_context(symbol)
        bars = ctx.get('daily_bars_raw')
        if not bars or len(bars) < 2:
            logger.warning(
                f"ORB ADDON GATE: {symbol} <2 daily bars of history — "
                f"require_day2_gapper fails closed")
            return None

        def _get(b, key):
            return float((b.get(key) if isinstance(b, dict)
                          else getattr(b, key, 0.0)) or 0.0)
        t1_open = _get(bars[-1], 'open')
        t2_close = _get(bars[-2], 'close')
        if t2_close <= 0:
            logger.warning(
                f"ORB ADDON GATE: {symbol} T-2 close <= 0 — "
                f"require_day2_gapper fails closed")
            return None
        gap_pct = (t1_open - t2_close) / t2_close * 100.0
        from trading.orb_addon_gates import DAY2_GAPPER_MIN_PCT
        return gap_pct >= DAY2_GAPPER_MIN_PCT

    def _build_pool_gate_inputs(self, cand: CandidateState,
                                 feats: Dict[str, float],
                                 providers: Optional[Dict[str, dict]]):
        """Resolve every add-on-pool gate input at the 09:35 pre-placement
        instant — only data closed by then (the range just closed; T-1/T-2
        daily bars, 20d stats and the 52wk high are all strictly before
        today; premarket dollar volume is the same pre-9:30 print already
        used for sizing).
        """
        from trading.orb_addon_gates import PoolGateInputs, RANGE_MINUTES, SESSION_MINUTES
        rd = cand.range_data
        providers = providers or {}
        prev_day_bar = providers.get('prev_day_bar') or {}
        daily_stats_20d = providers.get('daily_stats_20d') or {}
        prev_close = float(prev_day_bar.get('close', 0.0) or 0.0)
        prev_high = float(prev_day_bar.get('high', 0.0) or 0.0)
        prev_low = float(prev_day_bar.get('low', 0.0) or 0.0)

        move_to_range_high_pct = None
        if rd is not None and prev_close > 0:
            move_to_range_high_pct = (rd.range_high - prev_close) / prev_close * 100.0

        rel_volume_0935 = None
        adv20 = float(daily_stats_20d.get('volume_20d', 0.0) or 0.0)
        range_total_volume = feats.get('range_total_volume')
        if adv20 > 0 and range_total_volume is not None:
            expected_5min_vol = adv20 * (RANGE_MINUTES / SESSION_MINUTES)
            if expected_5min_vol > 0:
                rel_volume_0935 = range_total_volume / expected_5min_vol

        premarket_dollar_vol = self._pm_dollar_vols.get(cand.symbol)

        range_close_position = feats.get('range_close_position')
        range_close_top_half = (
            range_close_position >= 0.5 if range_close_position is not None else None)
        above_vwap_0935 = None
        if rd is not None and rd.range_high > rd.range_low:
            # No sub-minute bar history is retained on RangeData (only the
            # aggregated 5-min OHLCV) — the standard typical-price proxy
            # (H+L+C)/3 stands in for a true tick-level VWAP. Documented
            # here, not silent: this is NOT a tick-accurate VWAP.
            vwap_proxy = (rd.range_high + rd.range_low + rd.range_close) / 3.0
            above_vwap_0935 = rd.range_close > vwap_proxy

        ref_open = rd.range_open if (rd is not None and rd.range_open > 0) else (
            rd.range_high if rd is not None else 0.0)
        # Positive = this far BELOW the 52wk high; <=0 = at/above it (new
        # 52wk high intraday). max_dist_to_52wk_high_pct caps this positive
        # magnitude — "within X% of the 52-week high".
        dist_to_52wk_high_pct = None
        high_52wk = self._high_52wk_for(cand.symbol)
        if high_52wk and high_52wk > 0 and ref_open > 0:
            dist_to_52wk_high_pct = (high_52wk - ref_open) / high_52wk * 100.0

        prev_day_range_atr = None
        atr14 = self._atr14_for(cand.symbol)
        if atr14 and atr14 > 0 and prev_high > prev_low > 0:
            prev_day_range_atr = (prev_high - prev_low) / atr14

        is_day2_gapper = self._is_day2_gapper(cand.symbol)

        return PoolGateInputs(
            move_to_range_high_pct=move_to_range_high_pct,
            rel_volume_0935=rel_volume_0935,
            premarket_dollar_vol=premarket_dollar_vol,
            above_vwap_0935=above_vwap_0935,
            range_close_top_half=range_close_top_half,
            dist_to_52wk_high_pct=dist_to_52wk_high_pct,
            prev_day_range_atr=prev_day_range_atr,
            is_day2_gapper=is_day2_gapper,
        )

    def _compute_features(self, cand: CandidateState,
                          prev_day_bar: Optional[dict] = None,
                          daily_stats_20d: Optional[dict] = None) -> Dict[str, float]:
        """Compute filter features from range data + (optional) prior-day context.

        Args:
            cand: CandidateState with range_data populated.
            prev_day_bar: dict with 'open', 'high', 'low', 'close', 'volume' — T-1 daily bar.
            daily_stats_20d: dict with 'high_20d', 'range_pct_20d', 'volume_20d' — 20d stats.

        Returns:
            dict of feature_name -> float. Missing features default to 0.0 but return
            None from composite_score (which rejects the candidate).
        """
        rd = cand.range_data
        if rd is None:
            return {}
        # BT parity: denominator for gap/size/high20 features is the 9:30 bar open
        # (NOT range_high). This matches study_orb_features.py:
        #   open_p = rb['open'].iloc[0]
        #   feat['range_size_pct'] = range_size / open_p * 100
        #   feat['gap_pct'] = (open_p - prev_close) / prev_close * 100
        #   feat['price_vs_20d_high_pct'] = (open_p - high_20d) / high_20d * 100
        ref_open = rd.range_open if rd.range_open > 0 else rd.range_high
        features: Dict[str, float] = {
            'range_size_pct': (rd.range_high - rd.range_low) / ref_open * 100.0,
            'range_total_volume': float(rd.range_volume),
            'range_avg_bar_range_pct': rd.range_avg_bar_range_pct,
            'range_close_position': (
                (rd.range_close - rd.range_low) / (rd.range_high - rd.range_low)
                if rd.range_high > rd.range_low else 0.5
            ),
        }
        # Prior-day features
        if prev_day_bar:
            pc = float(prev_day_bar.get('close', 0.0))
            ph = float(prev_day_bar.get('high', 0.0))
            pl = float(prev_day_bar.get('low', 0.0))
            if pc > 0:
                features['gap_pct'] = (ref_open - pc) / pc * 100.0
            if ph > pl > 0:
                features['prev_day_close_position'] = (pc - pl) / (ph - pl)
            pdr = compute_prev_day_range_pct(ph, pl, pc)
            if pdr is not None:
                features['prev_day_range_pct'] = pdr
        # 20d features
        if daily_stats_20d:
            h20 = float(daily_stats_20d.get('high_20d', 0.0))
            if h20 > 0:
                features['price_vs_20d_high_pct'] = (ref_open - h20) / h20 * 100.0
            # return_volatility_20d feeds the G1 veto (B+ 2026-08-15). Emitted
            # whenever the 20d context was fetched — including the 0.0
            # history-too-short marker, on which G1 fail-opens (keeps).
            if 'return_volatility_20d' in daily_stats_20d:
                features['return_volatility_20d'] = float(
                    daily_stats_20d['return_volatility_20d'])
        return features

    # =====================================================================
    # Entry flow
    # =====================================================================

    def check_entries(self, symbols: Optional[Iterable[str]] = None,
                      feature_providers: Optional[Dict[str, dict]] = None) -> List[str]:
        """Evaluate candidates for entry (serialised against the drain thread).

        Entry evaluation now runs from TWO threads — the scanner's engine
        tick and ORB's own entry drain thread (start_entry_drain_thread) —
        so candidate/position mutation is serialised on `_lock`. The lock is
        re-entrant: check_exits and the drain take the same one.
        """
        # The post-open sweep's REST fetch must not hold `_lock` (it queued the
        # 09:35:05 preplace submit behind a 7+ s fetch): run it first, outside
        # the lock, and hand its result to the locked body.
        pre_swept = self._sweep_outside_lock()
        with self._lock:
            return self._check_entries_locked(symbols, feature_providers,
                                              pre_swept=pre_swept)

    def _sweep_outside_lock(self) -> Optional[Set[str]]:
        """Run the post-open range sweep with `_lock` released during its
        network waits. Returns the filled set, or None when the sweep does not
        apply (engine disabled / no params / already running under a caller
        that holds `_lock`), in which case the locked body runs it legacy-style.
        """
        if not self.enabled or self.shutdown_requested or not self.z_params:
            return None
        if self._post_open_range_sweep_done:
            return None
        t0 = time.time()
        with self._sweep_flight_lock:
            self._sweep_tls.release_lock = True
            try:
                filled = self._ensure_ranges_post_open()
            finally:
                self._sweep_tls.release_lock = False
        self._record_latency_phase('post_open_range_sweep', time.time() - t0)
        return filled

    def _check_entries_locked(
            self, symbols: Optional[Iterable[str]] = None,
            feature_providers: Optional[Dict[str, dict]] = None,
            pre_swept: Optional[Set[str]] = None) -> List[str]:
        """Entry evaluation body — caller holds `_lock`.

        Args:
            symbols: Subset to check; if None, evaluates all candidates with
                range_data populated and not yet plan_submitted.
            feature_providers: optional override dict sym -> {prev_day_bar,
                daily_stats_20d}. When None, ORBEngine fetches from DB/alpaca
                on demand (with per-day caching).

        Returns:
            list of symbols for which entries were SUBMITTED.
        """
        if not self.enabled or self.shutdown_requested:
            return []
        if not self.z_params:
            logger.warning("ORBEngine.check_entries: no filter params loaded — skipping")
            return []

        # Preplace-at-close (docs/orb_preplace_spec_20260928.md): arm the
        # 09:34:57 / 09:35:00.0 Timer threads once/day. No-op when the flag
        # is off or already armed today — cheap on every tick.
        self._maybe_arm_preplace_scheduler()

        # PM-mult prefetch (2026-07-06): warm the premarket dollar-volume
        # cache on early ticks (>=9:31 ET) so the 9:35 burst never blocks.
        try:
            self._maybe_prefetch_pm()
        except Exception as e:
            logger.warning(f"ORB: PM prefetch failed: {e} — lazy path remains")

        # Catalyst-veto anchor pre-warm — deliberately INDEPENDENT of the
        # PM prefetch above (the veto must not degrade if pm sizing or the
        # news gate is ever disabled).
        try:
            self._prewarm_anchors()
        except Exception as e:
            logger.warning(f"ORB: anchor pre-warm failed: {e} — "
                           f"submit loop resolves offline (no-anchor)")

        # Process pending fills BEFORE evaluating new entries. This transitions
        # pending_new trades to filled state + adds StopMonitor watches.
        self._process_pending_fills()

        # Cancel any unfilled stop-buy orders past the 10:35 ET time stop.
        self._cancel_stale_pending_orders()

        # Post-9:35 range sweep: any candidate without range_data gets
        # backfilled via REST. Runs ONCE per day, triggered on the first
        # check_entries call after 9:35 ET. Prevents the 2026-04-21 bug
        # where bars subscribed at 9:31 via WS missed the 9:30/9:31 bars
        # (WS only delivers from subscribe-time forward) and ranges stayed
        # incomplete for 10-15 minutes until a late scanner tick noticed.
        # Direct REST fetch with a single batch call is instant + reliable.
        #
        # 2026-04-22 bug fix: when called via scanner's WS drain path,
        # check_entries gets `symbols=<subset>` — only WS-touched symbols.
        # The sweep populates ranges for symbols that DIDN'T arrive via WS
        # (e.g. 9:30 bars already closed by subscribe-time). Without this
        # widening, those sweep-filled candidates are never scored and top-K
        # collapses to whatever the WS happened to deliver. On 4/22 that
        # meant Q4 winners (ETHT/RDTL/NBIG/VNCE) were skipped and four Q5s
        # filled all 4 slots — against orb.yaml ranking.order=[Q4,Q5,...].
        if pre_swept is not None:
            sweep_filled = pre_swept  # ran outside the lock (check_entries)
        else:
            _t_sweep = time.time()
            sweep_filled = self._ensure_ranges_post_open()
            self._record_latency_phase('post_open_range_sweep', time.time() - _t_sweep)
        if sweep_filled and symbols is not None:
            symbols = set(symbols) | sweep_filled

        # Preplace-at-close reconciliation (design item 3): runs once, on
        # the first normal tick after the 09:35:00.0 preplace submit has
        # fired — i.e. AFTER real bars give cand.range_data its final
        # value. `_preplace_counters` is None (no PARITY line) whenever
        # preplace never ran today (flag off, or nothing survived ranking).
        _preplace_counters = None
        if (self.preplace_enabled and self._preplace_submitted_today
                and not self._preplace_reconciled_today):
            try:
                _preplace_counters = self._reconcile_preplaced()
            except Exception as e:
                logger.error(f"[ORB PREPLACE] reconciliation failed: {e}")
                self._preplace_reconciled_today = True

        if self._daily_loss_limit_hit():
            return []

        # Pre-committed kill rails (B+ 2026-08-15, design §5): DB-derived
        # realized-ORB-P&L gates. Daily/weekly/month breach or a fail-closed
        # pnl-query error blocks all new entries (weekly also flattens).
        if self._kill_rails_blocked():
            return []

        # PDT guard (B+ 2026-08-15): on a margin account under the equity
        # threshold, never submit the entry that would be the 4th day-trade in
        # a rolling 5-business-day window (would flag the account).
        if self._pdt_would_block():
            return []

        # Hard time-of-day cutoff on NEW entry submissions. BT picks top-K
        # once at 9:35 ET; live needs a short window for bar-stream latency
        # + backfill but must block late-afternoon entries (see 2026-04-20:
        # QBTZ submitted 12:30 ET, BATL 1:11 PM ET — well outside BT's
        # time_stop window of 10:35 ET). Defaults to 10:00 ET (25-min window).
        if self._past_last_entry_time():
            if not self._late_entry_cutoff_logged:
                logger.info(
                    f"ORB: past last_entry_submit_time "
                    f"{self.last_entry_hour_et:02d}:{self.last_entry_minute_et:02d} ET "
                    f"— no new entries for the rest of the day"
                )
                self._late_entry_cutoff_logged = True
            return []

        # BT parity: pick top-K ONCE at 9:35, then no new entries ever.
        #   (a) at most max_concurrent TOTAL entries per day
        #   (b) at most 1 entry per symbol per day — even after an exit
        # The in-memory counters (daily_n_placed, CandidateState.plan_submitted)
        # are lost on restart, so rely on DB state as the source of truth.
        # This was the bug on 2026-04-20: two mid-morning restarts wiped the
        # in-memory flags → BMNZ/SKYQ re-entered after stopping out, and
        # QBTZ/BATL slipped in as brand-new entries at 12:30 / 1:11 PM ET.
        symbols_entered_today = self._symbols_entered_today_db()
        # Daily cap counts ENTERED plus PDR-VETOED picks: BT's selection is
        # one-shot top-K, and a vetoed pick's slot is dead for the day
        # (2026-07-07 IREZ fix). The vetoed set is in-memory; after a
        # mid-day restart it self-heals — the same names re-rank, re-veto,
        # and re-consume their slots on the first post-restart burst.
        _slots_used = len((symbols_entered_today
                           | getattr(self, '_pdr_vetoed_today', set()))
                          - getattr(self, '_preplace_dropped_today', set()))
        if _slots_used >= self.max_concurrent:
            return []  # daily cap exhausted (restart-safe via DB + re-veto)

        # 2026-07-03 first-rank grace gate (selection-race fix): before the
        # day's FIRST placement burst, if any pool candidate is still
        # rangeless (its 9:34 bar hadn't consolidated when the sweep ran),
        # DEFER ranking until the field completes or the grace window
        # expires. Without this, the 9:35:01 ranking burned all
        # max_concurrent slots on the ready subset and late-consolidating
        # BT-winners (CRCD +$15.8K 6/30, RGNX 6/22, FABC 6/11) were locked
        # out for the day. Only gates when NOTHING has been placed yet —
        # once the first burst happens the day's selection is committed.
        # NOTE (2026-07-04 review fix): the gate inspects the FULL candidate
        # pool internally — NOT the `symbols` subset. The day's first burst
        # usually arrives via the WS drain with symbols=<ready subset>, whose
        # members by construction all have ranges; scoping the rangeless
        # check to that subset made the gate blind on exactly the racing
        # path. When deferring, re-arm the post-open sweep so stragglers are
        # actively re-fetched (WS alone can't complete them — it lacks the
        # 9:30 anchor bar), otherwise the defer is pure entry delay.
        if not symbols_entered_today and self._should_defer_first_rank():
            self._post_open_range_sweep_done = False
            return []
        # Gate passed (or never armed): close the grace window. The drain
        # thread stops re-triggering, and the waited time is attributed to
        # the tripwire so a slow 09:35 names the grace, not a guess.
        if self._first_rank_defer_active:
            self._first_rank_defer_active = False
            if self._first_rank_defer_started is not None:
                self._record_latency_phase(
                    'first_rank_grace',
                    time.time() - self._first_rank_defer_started)
                self._first_rank_defer_started = None

        _t_rank = time.time()
        # 1. Build candidate set
        eligible: List[CandidateState] = []
        cand_pool = symbols if symbols is not None else self.candidates.keys()
        # 2026-10-10 fix (10/9 CIEG incident): the day's FIRST burst must rank
        # the FULL field, like the BT's one-shot top-K. A drain event that
        # clears the first-rank grace carries only ITS OWN touched subset;
        # names whose ranges completed during an earlier grace-deferred call
        # were never scored (CIEG ranked #2 by reconcile, never seen by the
        # burst). Preplaced names are already in symbols_entered_today at that
        # point, so the condition is an explicit daily flag, not slot count.
        # After the first burst, subset-scoped calls are unchanged. The
        # add-on pools derive their symbols from `eligible` (built from
        # cand_pool below), so they inherit this widening.
        if symbols is not None and not self._first_burst_done:
            _full = set(self.candidates.keys())
            if _full - set(symbols):
                logger.info(
                    f"ORB: first burst — ranking the full field "
                    f"({len(_full)} candidates, caller subset had "
                    f"{len(set(symbols))})")
                cand_pool = self.candidates.keys()
        current_positions = len(self.open_positions)
        if current_positions >= self.max_concurrent:
            return []
        # Preplace-at-close ordering guard (docs/orb_preplace_spec_20260928.md
        # "Submit delay"): `preplace_submit_delay_s` can push the CONCURRENT
        # submit timer well past 09:35:00.000, so a normal tick can land
        # while a preplace submit is armed but not yet fired
        # (`_preplace_state` populated, `_preplace_submitted_today` still
        # False). Any such symbol must be excluded here — otherwise this
        # path re-ranks and places its OWN order for the same symbol the
        # delayed submit is about to fire for (duplicate order). Once the
        # submit callback returns (success or failure) `_preplace_submitted_
        # today` flips True and this set is empty again; `_reconcile_
        # preplaced` (gated on that same flag, above) takes over from the
        # first tick after that. A symbol whose delayed submit FAILED is
        # simply no longer "pending" — it falls through to ordinary
        # eligibility below on the next tick since its `plan_submitted` was
        # never set (the WARNING is logged by `_preplace_submit_at_close`).
        _preplace_pending = (
            {s for s, st in self._preplace_state.items() if not st.get('submitted')}
            if self.preplace_enabled and not self._preplace_submitted_today
            else set()
        )
        _preplace_deferred: List[str] = []
        for sym in cand_pool:
            cand = self.candidates.get(sym)
            if cand is None or cand.plan_submitted:
                continue
            if cand.range_data is None:
                continue
            if sym in self.open_positions:
                continue  # already have ORB position (pending or filled)
            # DB-backed per-symbol dedup: if this symbol has ANY ORB trade row
            # today (any status — even closed), skip. Prevents re-entry after
            # exit and survives restart.
            if sym in symbols_entered_today:
                cand.rejected_reason = 'already_entered_today'
                continue
            if sym in _preplace_pending:
                cand.rejected_reason = 'preplace_submit_pending'
                _preplace_deferred.append(sym)
                continue
            # Cross-strategy FCFS
            if self.skip_if_any_strategy_has_symbol and self._symbol_has_any_open_trade(sym):
                logger.info(f"ORB: {sym} FCFS skip — already open in another strategy")
                cand.rejected_reason = 'fcfs_other_strategy'
                continue
            eligible.append(cand)

        if _preplace_deferred:
            logger.info(
                "[ORB PREPLACE] normal-tick deferral — submit armed but not "
                "yet fired for %d symbol(s), skipping this tick: %s",
                len(_preplace_deferred), _preplace_deferred)

        if not eligible:
            return []

        # PREREG_LIVE_UNION.md: the selection chain runs ONCE PER POOL, never
        # one shared pool (cell 1,327 showed a shared pool displaces
        # production picks through a pool-dependent stage). Production runs
        # first with UNCHANGED logic/order; add-on pools (if enabled) each
        # run afterward against the SAME shared slot cap, in config order.
        # A symbol with no pool tag (candidates seeded outside
        # build_orb_universe_from_snapshots, as most unit tests do) defaults
        # to 'production' — backward compatible, byte-identical when
        # addon_pools.enabled is False.
        production_syms = [
            c.symbol for c in eligible
            if self._symbol_pool.get(c.symbol, 'production') == 'production'
        ]
        submitted: List[str] = list(self._run_pool_selection(
            'production', production_syms, symbols_entered_today,
            feature_providers, dry_run=self.strategy_dry_run, t_rank=_t_rank))
        if production_syms:
            self._first_burst_done = True  # first production ranking of a non-empty field

        # Preplace-at-close PARITY summary (design item 3): preplaced
        # symbols are excluded from `eligible` above via plan_submitted /
        # open_positions / `_pdr_vetoed_today`, so `submitted` here already
        # IS exactly this tick's new entrants — n_added by construction,
        # no separate bookkeeping needed.
        if _preplace_counters is not None:
            _preplace_counters['n_added'] = len(submitted)
            logger.info(
                "[ORB PREPLACE] PARITY n_preplaced=%d n_kept=%d n_replaced=%d "
                "n_cancelled=%d n_added=%d n_filled_before_reconcile=%d",
                _preplace_counters['n_preplaced'], _preplace_counters['n_kept'],
                _preplace_counters['n_replaced'], _preplace_counters['n_cancelled'],
                _preplace_counters['n_added'], _preplace_counters['n_filled_before_reconcile'])

        if self.addon_pools_enabled:
            for pool_cfg in self.addon_pools:
                pname = pool_cfg.get('name')
                if not pname:
                    continue
                pool_syms = [
                    c.symbol for c in eligible
                    if self._symbol_pool.get(c.symbol) == pname
                ]
                if not pool_syms:
                    continue
                submitted += self._run_pool_selection(
                    pname, pool_syms, symbols_entered_today,
                    feature_providers, dry_run=self.addon_pools_dry_run,
                    t_rank=_t_rank)

        return submitted

    def _run_pool_selection(
            self, pool_label: str, cand_syms: List[str],
            symbols_entered_today: Set[str],
            feature_providers: Optional[Dict[str, dict]],
            dry_run: bool, t_rank: float) -> List[str]:
        """Feature -> filter -> rank -> dedup -> veto -> plan -> submit chain
        for ONE pool (production, or one add-on pool).

        PREREG_LIVE_UNION.md: called once per pool with that pool's OWN
        candidate subset. The chain, filters and ranking are byte-identical
        to the pre-union code for `pool_label == 'production'`. Add-ons run
        the SAME chain, separately, so a pool-dependent stage (the catalyst
        "alone" cohort, `_catalyst_veto_reject`) never mixes symbols across
        pools. The dedup slot budget is recomputed at call time from
        `self.open_positions` / DB state, so an EARLIER pool's submissions
        in the same burst reduce what's left for a LATER pool automatically
        (production always runs first — the shared cap, PREREG "Slot
        arithmetic").

        Add-on picks (`pool_label != 'production'`) carry `plan.pool` (read
        by `_save_pending_trade` into `pattern_data.pool` and by
        `_submit_entry` for the `[ORB+]` telegram prefix). When `dry_run` is
        True the pick is logged/telegrammed as `[ORB+ DRY] WOULD BUY ...`
        and NO order is submitted (PREREG: the dry day must show zero
        orders).
        """
        eligible = [self.candidates[s] for s in cand_syms if s in self.candidates]
        if not eligible:
            return []
        # Parity (2026-10-08): production keeps a provisional stand-in for each
        # rangeless vetoed / spread-gated name so it burns its top-K slot like
        # the BT. A stand-in is NEVER placed (see the top_syms loop).
        standins: Dict[str, CandidateState] = {}
        if pool_label == 'production':
            standins = {t.symbol: t for t in self._provisional_standins(
                symbols_entered_today, log=True) if t.symbol not in cand_syms}
            eligible = eligible + list(standins.values())

        # This pool's own gap floor for the phantom-gap re-validation below.
        # PREREG_LIVE_UNION.md: an add-on pool's real gap can legitimately
        # sit BELOW the production threshold (that's the whole point of the
        # pool) — re-validating against `self.universe_min_gap_pct` here
        # would phantom-gap-reject every genuine add-on pick.
        if pool_label == 'production':
            gap_floor = self.universe_min_gap_pct
        else:
            gap_floor = next(
                (float(p.get('min_gap_pct', self.universe_min_gap_pct))
                 for p in self.addon_pools if p.get('name') == pool_label),
                self.universe_min_gap_pct)

        # 2. Compute composite + quintile for each
        if pool_label == 'production':
            self._log_final_ranges()
        _t_scoring = time.time()
        scored: List[CandidateState] = []
        for cand in eligible:
            # Feature-provider precedence: explicit override > DB fetch.
            providers = (feature_providers or {}).get(cand.symbol)
            if providers is None:
                providers = self._get_feature_context(cand.symbol)
            feats = self._compute_features(
                cand,
                prev_day_bar=providers.get('prev_day_bar'),
                daily_stats_20d=providers.get('daily_stats_20d'),
            )
            cand.features = feats
            cand.rel_volume_0935 = resolve_rel_volume_0935(
                feats.get('range_total_volume'),
                (providers.get('daily_stats_20d') or {}).get('volume_20d'))
            # 2026-05-08 fix: phantom-gap guard at scoring time.
            # Universe filter at 9:30 used snapshot.open (line 392) which can
            # be a phantom-print or pre-open quote. We now have the real
            # bar1.open via range_open, so re-validate gap_pct here.
            # Without this guard, symbols whose real bar1.open == prev_close
            # (no gap) get scored — and because gap_pct sign=-1 in the
            # composite, low-gap entries SCORE HIGHER, ranking phantom-gap
            # symbols above legit ones. LYG 5/7 was a textbook case:
            # snapshot.open showed +5% gap, real bar1.open = prev_close,
            # yet LYG ranked Q5 in LIVE.
            real_gap_pct = feats.get('gap_pct', None)
            if real_gap_pct is None:
                logger.warning(
                    f"ORB: {cand.symbol} phantom-gap re-check SKIPPED ({pool_label}) — feats has no gap_pct "
                    f"(no prev_day_bar / prev_close <= 0); candidate stays admitted on the 09:30 gap only")
            elif not self._recheck_gap_admission(feats, cand, gap_floor).ok:
                logger.info(
                    f"ORB: {cand.symbol} phantom-gap reject ({pool_label}) — "
                    f"real gap {real_gap_pct:.2f}% < {gap_floor}% "
                    f"(snapshot universe was satisfied via phantom snap.open)"
                )
                cand.rejected_reason = 'phantom_gap'
                continue
            # Add-on pool gate extension (2026-10-01, PREREG_LIVE_UNION.md):
            # OPTIONAL per-pool admission gates evaluated HERE — the 09:35
            # pre-placement instant, now that the range has closed and
            # `feats` carries range_total_volume/range_close_position. No-op
            # (byte-identical) for production and for any pool with no gate
            # keys configured.
            if pool_label != 'production':
                from trading.orb_addon_gates import evaluate_pool_gates
                pool_cfg = next(
                    (p for p in self.addon_pools if p.get('name') == pool_label),
                    {})
                gate_inputs = self._build_pool_gate_inputs(cand, feats, providers)
                gate_admitted, gate_values = evaluate_pool_gates(pool_cfg, gate_inputs)
                gate_values['min_prev_volume_used'] = pool_cfg.get(
                    'min_prev_volume', self.universe_min_prev_volume)
                cand.pool_gate_values = gate_values
                if not gate_admitted:
                    cand.rejected_reason = 'addon_gate_reject'
                    continue
            score = composite_score(feats, self.z_params)
            if score is None:
                logger.debug(f"ORB: {cand.symbol} dropped — missing feature")
                cand.rejected_reason = 'feature_missing'
                continue
            if score < self.filter_threshold:
                # 2026-07-07: was SILENT — TDTH (+65% gap, composite-penalized)
                # vanished without a line and cost an hour of forensics. Every
                # candidate exit must leave a trace. DEBUG: re-scored per tick.
                if cand.rejected_reason != 'below_filter_threshold':
                    logger.info(
                        f"ORB: {cand.symbol} below filter threshold — "
                        f"comp={score:.4f} < {self.filter_threshold} "
                        f"(gap={feats.get('gap_pct', float('nan')):.1f}%)")
                cand.rejected_reason = 'below_filter_threshold'
                continue
            cand.composite = score
            cand.quintile = assign_quintile(score, self.quintile_cutoffs)
            scored.append(cand)
            # Telemetry for live-vs-BT parity debugging. 2026-04-22: live
            # composites ran ~0.09 below BT on same symbols/data, cause
            # unknown. Dump each feature so next session we can diff against
            # analysis_results/orb_features_*.csv to identify the divergent
            # input (likely a stale T-1 daily bar or 20d-high at 9:35 ET).
            # Abbrev: rtv=range_total_volume, rabr=range_avg_bar_range_pct,
            # rs=range_size_pct, p20h=price_vs_20d_high_pct,
            # pdcp=prev_day_close_position, rcp=range_close_position.
            # Names match column headers in orb_features_*.csv.
            logger.info(
                "ORB SCORED: %s comp=%.4f %s | "
                "gap=%.3f rtv=%.0f rabr=%.3f rs=%.3f p20h=%.3f pdcp=%.3f rcp=%.3f "
                "| prev_close=%.4f range_open=%.4f pool=%s",
                cand.symbol, score, cand.quintile,
                feats.get('gap_pct', float('nan')),
                feats.get('range_total_volume', float('nan')),
                feats.get('range_avg_bar_range_pct', float('nan')),
                feats.get('range_size_pct', float('nan')),
                feats.get('price_vs_20d_high_pct', float('nan')),
                feats.get('prev_day_close_position', float('nan')),
                feats.get('range_close_position', float('nan')),
                float((providers.get('prev_day_bar') or {}).get('close') or 0.0),
                cand.range_data.range_open if cand.range_data else 0.0,
                pool_label,
            )

        self._record_latency_phase('scoring', time.time() - _t_scoring)
        if not scored:
            return []

        _t_ranking = time.time()
        # 3a. Q1 filter — drop bottom-quintile candidates if configured.
        # Q1 is net-negative OOS (see filter.skip_q1 comment in orb.yaml).
        # Single-pass partition keeps semantics identical to the prior two-pass
        # version while making the data flow obvious.
        if self.skip_q1:
            kept_scored = []
            q1_dropped = []
            for c in scored:
                if c.quintile == 'Q1':
                    c.rejected_reason = 'q1_filter'
                    q1_dropped.append(c)
                else:
                    kept_scored.append(c)
            if q1_dropped:
                logger.info(
                    "[ORB] Q1 filter dropped %d candidate(s): %s",
                    len(q1_dropped),
                    ', '.join(f"{c.symbol}(comp={c.composite:.3f})" for c in q1_dropped)
                )
            scored = kept_scored
            if not scored:
                return []

        # 3b. Rank — quintile order first, then composite DESC inside bucket
        q_rank = {q: i for i, q in enumerate(self.ranking_order)}
        scored.sort(key=lambda c: (q_rank.get(c.quintile, 99), -c.composite))
        ranked_symbols = [c.symbol for c in scored]

        # 4. Dedup by family + super-group.
        # 2026-07-07 review fix: the pick budget must subtract ENTERED and
        # VETOED slots too, not just open positions — otherwise a mid-window
        # restart (vetoed set is in-memory) or a multi-burst morning can
        # overshoot the daily slot invariant and replay the IREZ backfill
        # within a single burst.
        taken = self._slot_holders_today(symbols_entered_today)
        budget = self.max_concurrent - len(taken)
        if budget <= 0:
            return []
        self._ensure_asset_names(ranked_symbols)
        top_syms = dedup_candidates(
            ranked_symbols,
            max_keep=budget,
            by_family=self.dedup_by_family,
            by_super_group=self.dedup_by_super_group,
            taken=taken,
        )
        self._log_dedup_drops(ranked_symbols, top_syms, taken)

        # 2026-07-03 selection audit: persist the full ranked field at every
        # placement-burst so any future BT↔live selection divergence
        # (CRCD/AVEX/FABC/RGNX class) is post-mortemable from disk instead of
        # racing journald rotation. One JSON line per burst; ~1-3/day.
        self._audit_selection(ranked_symbols, top_syms, scored)
        self._record_latency_phase('ranking', time.time() - _t_ranking)

        # 5. For each kept candidate, build plan + submit (vetoes are pure
        # in-memory — timed separately below, excluding plan build / buying
        # power / the REST submit call itself, which already have their own
        # phases: 'rank_and_submit' + the per-order SUBMIT LATENCY line).
        _t_vetoes = 0.0
        # fast_submit only (docs/orb_latency_pass2_spec_20260925.md item 4):
        # (sym, cand, plan) for real (non-dry) picks whose REST submit is
        # deferred to the concurrent pool below, in ranked order.
        _pending_submits = []
        submitted: List[str] = []
        _burst_idx = len(self._submit_spans)   # SUBMIT BURST line covers the submits made by THIS call
        for sym in top_syms:
            cand = standins.get(sym) or self.candidates[sym]
            # Vetoes — post-ranking, NO backfill: a vetoed pick already
            # consumed its slot/dedup place; the slot stays empty (refill
            # form is toxic — trading/orb_pdr_veto.py docstring). All four
            # are pure in-memory checks (PDR, G1 fingerprint, range-size,
            # catalyst); `or` short-circuits at the first True, identical
            # to the prior sequential-if form. Timed together as 'vetoes'
            # (docs/orb_latency_pass2_spec_20260925.md item 3).
            _t_v0 = time.time()
            vetoed = (
                self._pdr_veto_reject(cand)
                or self._g1_veto_reject(cand)
                or self._range_size_veto_reject(cand)
                or self._catalyst_veto_reject(cand, cohort_symbols=cand_syms)
            )
            _t_vetoes += time.time() - _t_v0
            if sym in standins:
                # Burn the slot, never place: no real range exists. A veto
                # (record=True above) already consumed the day-level slot on
                # the stand-in; mirror it onto the real candidate so a late
                # range cannot re-enter the name. Not vetoed = spread-gated
                # name: the planner gate would reject it, slot burned here.
                real = self.candidates[sym]
                if vetoed:
                    real.plan_submitted = cand.plan_submitted
                    real.rejected_reason = cand.rejected_reason
                else:
                    real.rejected_reason = 'standin_spread_slot_burn'
                logger.info(
                    f"ORB: GRACE stand-in {sym} burned its top-K slot "
                    f"({real.rejected_reason}); not placed (no real range)")
                continue
            if vetoed:
                continue
            _t_size0 = time.time()
            spread_bps = self._get_spread_bps(sym)
            rvol_tilt_mult, rvol_tercile = self._get_rvol_tilt_mult(cand)
            plan = self.planner.build(
                symbol=sym,
                range_high=cand.range_data.range_high,
                range_low=cand.range_data.range_low,
                range_open=cand.range_data.range_open,  # BT-parity sizing denominator
                composite_score=cand.composite,
                quintile=cand.quintile,
                adaptive_mult=apply_adaptive_mult(cand.quintile, self.adaptive_mults),
                spread_bps=spread_bps,
                pm_mult=self._get_pm_mult(sym),
                rvol_tilt_mult=rvol_tilt_mult,
            )
            if isinstance(plan, PlannerReject):
                cand.rejected_reason = plan.reason
                self._handle_reject(sym, plan)
                continue
            self._log_rvol_tilt(sym, cand.rel_volume_0935, rvol_tercile, plan)
            # Check buying power live
            if not self._has_buying_power(plan.position_dollars):
                logger.warning(
                    f"ORB: {sym} insufficient buying power for ${plan.position_dollars:,.0f}"
                )
                cand.rejected_reason = 'insufficient_bp'
                if self.notify_on_capital_exhausted and self.notifier:
                    self._notify(f"{self.tg_prefix} {sym} skipped — insufficient buying power")
                continue
            plan.pool = pool_label  # 'production' | addon pool name (not a dataclass field — set post-hoc)
            # SUBMIT TIMING (log-only, 2026-10-17): decision stamp = the rank-pass stamp the SUBMIT LATENCY
            # line uses; size_ms = spread/tilt lookup + plan build + buying-power (account) check.
            plan.timing_decision_ts = t_rank
            plan.timing_size_ms = (time.time() - _t_size0) * 1000.0
            # Short pool identifier (owner 2026-10-01, "be clear on its trades"):
            # feeds the client_order_id prefix (_submit_entry), the
            # [ORB <pool_id>] log/Telegram tag below and in _submit_entry, and
            # pattern_data.pool_id / the dry-ledger pool_id column — ONE
            # resolution, same post-hoc-attribute convention as plan.pool.
            from trading.orb_addon_gates import pool_id_for as _pool_id_for
            plan.pool_id = (pool_label if pool_label == 'production' else
                             _pool_id_for(next((p for p in self.addon_pools
                                                 if p.get('name') == pool_label), {})))
            # Gate extension (2026-10-01): the gate values that admitted this
            # pick into its pool (empty for production / ungated pools) —
            # not a dataclass field, same post-hoc-attribute convention as
            # plan.pool above. Persisted into the dry ledger / pattern_data.
            plan.pool_gates = cand.pool_gate_values or {}
            # Per-pool exit overrides (owner 2026-10-01, P1 half-out at
            # +1R): resolved ONCE here, same post-hoc-attribute convention
            # as plan.pool/plan.pool_id/plan.pool_gates. {} for production
            # / pools that set none of EXIT_OVERRIDE_KEYS -> every
            # downstream consumer (_maybe_arm_scale, _handle_scale_fill_
            # event, the lock override just below) falls back to the
            # production default, unchanged (byte-identical).
            from trading.orb_addon_gates import (
                resolve_pool_exit_params as _resolve_pool_exit)
            _pool_cfg_for_exit = (
                next((p for p in self.addon_pools
                      if p.get('name') == pool_label), {})
                if pool_label != 'production' else {})
            plan.pool_exit = _resolve_pool_exit(_pool_cfg_for_exit)
            # ORB ADD-ON per-pool override (owner 2026-10-01): SAME
            # _pool_cfg_for_exit dict, SAME post-hoc-attribute convention —
            # {} for production / pools that set no exit_add_on block, so
            # _maybe_fire_add_on's orb_add_on.add_on_param() falls back to
            # ORBEngine.add_on_cfg (production), unchanged (byte-identical).
            plan.add_on_cfg = orb_add_on.resolve_add_on_params(
                (_pool_cfg_for_exit or {}).get('exit_add_on') or {})
            # lock_arm_at_r/lock_stop_r already flow straight from plan to
            # OpenPosition and to pattern_data (unchanged code below) --
            # so overriding them HERE, before either read happens, is the
            # ENTIRE wiring needed to pool-ize the existing lock mechanism.
            plan.lock_arm_at_r = plan.pool_exit.get(
                'lock_arm_at_r', plan.lock_arm_at_r)
            plan.lock_stop_r = plan.pool_exit.get(
                'lock_stop_r', plan.lock_stop_r)
            if pool_label != 'production' and dry_run:
                # PREREG_LIVE_UNION.md dry day: zero orders, telegram/log
                # only. cand.plan_submitted still latches so the pick isn't
                # re-logged every tick, but NO DB row / NO order exists.
                logger.info(
                    f"[ORB {plan.pool_id} DRY] WOULD BUY {sym} pool={pool_label} "
                    f"qty={plan.shares} @ stop-limit ${plan.entry_price:.2f} "
                    f"(stop=${plan.stop_price:.2f}, {plan.quintile} "
                    f"comp={plan.composite_score:+.2f})"
                )
                if self.notify_on_entry and self.notifier:
                    self._notify(
                        f"[ORB {plan.pool_id} DRY] WOULD BUY {sym} x{plan.shares} "
                        f"@ stop-limit ${plan.entry_price:.2f} "
                        f"(stop ${plan.stop_price:.2f}, pool={pool_label})"
                    )
                # Telemetry for the forward read (PREREG_LIVE_UNION.md gate
                # extension): addon-pool dry picks now get a ledger row too
                # (previously log/telegram only), carrying the pool id and
                # the gate values that admitted this name. bid/ask are not
                # quote-fetched on this path (unlike the production dry
                # branch below) — unchanged, lighter-weight addon-dry design.
                self._append_dry_ledger_row(
                    sym=sym, ts_et=self._et_now(), trigger=plan.range_high,
                    limit=plan.entry_price, shares=plan.shares,
                    risk_usd=plan.total_risk, bid=0.0, ask=0.0,
                    composite=plan.composite_score, quintile=plan.quintile,
                    pool=pool_label, pool_gates=plan.pool_gates,
                    pool_id=plan.pool_id,
                )
                cand.rejected_reason = 'addon_dry_run'
                cand.plan_submitted = True
                continue
            if pool_label == 'production' and dry_run:
                # docs/orb_dry_run_spec_20260925.md: production dry-run —
                # zero orders, zero DB rows, no StopMonitor registration.
                # Same mechanism as the addon branch above (one submit
                # call, dry branch at the point of submission), but the
                # log/ledger carries the fields the latency rehearsal needs
                # (quote + would-be submit timestamp) that addon dry-run
                # does not.
                bid, ask = 0.0, 0.0
                try:
                    quote = (self.alpaca.get_latest_quote(sym)
                              if hasattr(self.alpaca, 'get_latest_quote') else None)
                    if quote:
                        bid = float(quote.get('bid_price', 0.0) or 0.0)
                        ask = float(quote.get('ask_price', 0.0) or 0.0)
                except Exception as e:
                    logger.warning(f"[ORB DRY] {sym} quote fetch failed ({e}) — logging bid/ask=0")
                et_now = self._et_now()
                ts_et = et_now.strftime('%H:%M:%S.%f')[:-3]
                logger.info(
                    f"[ORB DRY] WOULD BUY {sym} stop ${plan.range_high:.2f} "
                    f"limit ${plan.entry_price:.2f} shares {plan.shares} "
                    f"risk ${plan.total_risk:.2f} | quote {bid:.2f}/{ask:.2f} "
                    f"at {ts_et} ET"
                )
                if self.notify_on_entry and self.notifier:
                    self._notify(
                        f"[ORB DRY] WOULD BUY {sym} x{plan.shares} "
                        f"@ stop-limit ${plan.entry_price:.2f} "
                        f"(stop ${plan.range_high:.2f}, risk ${plan.total_risk:.2f})"
                    )
                self._append_dry_ledger_row(
                    sym=sym, ts_et=et_now, trigger=plan.range_high,
                    limit=plan.entry_price, shares=plan.shares,
                    risk_usd=plan.total_risk, bid=bid, ask=ask,
                    composite=plan.composite_score, quintile=plan.quintile,
                    pool=pool_label, pool_gates=plan.pool_gates,
                    pool_id=plan.pool_id,
                )
                self._record_orb_dry_entry(sym, et_now, plan)
                cand.rejected_reason = 'production_dry_run'
                cand.plan_submitted = True
                self._record_latency_phase('rank_and_submit', time.time() - t_rank)
                self._log_order_submit_latency(sym, t_rank)
                self._check_first_submit_latency()
                continue
            if self.fast_submit_enabled:
                # Slot is assigned now (plan built, all vetoes/buying-power
                # cleared, position in top_syms fixes its ranking order) —
                # only the REST round-trip itself is deferred to the
                # concurrent pool below.
                _pending_submits.append((sym, cand, plan))
                continue
            order_id = self._submit_entry(plan)
            if order_id:
                cand.plan_submitted = True
                submitted.append(sym)
                self._record_latency_phase('rank_and_submit', time.time() - t_rank)
                self._log_order_submit_latency(sym, t_rank)
                self._check_first_submit_latency()
        self._record_latency_phase('vetoes', _t_vetoes)

        if _pending_submits:
            # Concurrent submit (<= 8 workers, one REST call each). Ranking
            # order is preserved by iterating `_pending_submits` in order —
            # NOT completion order — so slot arithmetic (submitted list,
            # first-submit latency) matches what a serial pass would have
            # produced. A failed submit (order_id falsy) simply leaves its
            # slot empty; no refill (same invariant as every post-ranking
            # veto above).
            _t_submit0 = time.time()
            workers = min(8, len(_pending_submits))
            with ThreadPoolExecutor(
                    max_workers=workers, thread_name_prefix='orb-submit') as pool:
                futures = [pool.submit(self._submit_entry, plan)
                           for _, _, plan in _pending_submits]
                results = [f.result() for f in futures]
            self._record_latency_phase('concurrent_submit', time.time() - _t_submit0)
            for (sym, cand, _plan), order_id in zip(_pending_submits, results):
                if order_id:
                    cand.plan_submitted = True
                    submitted.append(sym)
                self._record_latency_phase('rank_and_submit', time.time() - t_rank)
                self._log_order_submit_latency(sym, t_rank)
                self._check_first_submit_latency()
        self._flush_submit_burst(_burst_idx)
        return submitted

    # =====================================================================
    # Preplace-at-close (docs/orb_preplace_spec_20260928.md, flag
    # entry.preplace_at_close, default OFF). Three phases, each its own
    # method so they can be unit-tested independently:
    #   _maybe_arm_preplace_scheduler  — arms the two Timer threads once/day
    #   _preplace_provisional_rank     — ~09:34:57 ET: rank + build plans
    #   _preplace_submit_at_close      — 09:35:00.0 ET: concurrent submit
    #   _reconcile_preplaced           — normal 09:35 tick: diff vs final
    # =====================================================================

    def _maybe_arm_preplace_scheduler(self) -> None:
        """Arm the provisional-rank and submit-at-close Timer threads, once
        per day, on the first tick that lands inside the pre-close window
        (09:20-09:35 ET). Uses `threading.Timer` — a SCHEDULED thread, not
        the scanner tick — so submission timing is independent of scanner
        cycle latency (the entire point of this feature). Delays are
        clamped at >= 0: a late-armed cycle (e.g. the engine's first tick
        of the day lands at 09:34:59) fires both callbacks immediately,
        which is still >= their targets — NEVER earlier than
        09:35:00.000 ET + preplace_submit_delay_s for the submit timer,
        matching the design's hard requirement (a stop placed before the
        range closes could trigger inside the range). Default
        preplace_submit_delay_s is 0.0, so the submit target is
        09:35:00.000 ET unless configured otherwise.
        Caller holds `_lock` (called from `_check_entries_locked`).
        """
        if not self.preplace_enabled or self._preplace_armed_today:
            return
        et_now = self._et_now()
        if et_now.time() >= dtime(9, 35) or et_now.time() < dtime(9, 20):
            return  # only ever arm inside the pre-close window
        self._preplace_armed_today = True
        rank_target = et_now.replace(hour=9, minute=34, second=0, microsecond=0) \
            + timedelta(seconds=max(0.0, 60.0 - self.preplace_rank_lead_s))
        submit_target = (et_now.replace(hour=9, minute=35, second=0, microsecond=0)
                          + timedelta(seconds=self.preplace_submit_delay_s))
        rank_delay = max(0.0, (rank_target - et_now).total_seconds())
        submit_delay = max(0.0, (submit_target - et_now).total_seconds())
        logger.info(
            f"[ORB PREPLACE] scheduler armed at {et_now.strftime('%H:%M:%S')} ET — "
            f"provisional rank in {rank_delay:.1f}s, submit in {submit_delay:.1f}s "
            f"(targets {rank_target.strftime('%H:%M:%S')} / "
            f"{submit_target.strftime('%H:%M:%S.%f')[:-3]} ET, "
            f"submit_delay_s={self.preplace_submit_delay_s:.1f})")
        t_rank = threading.Timer(rank_delay, self._preplace_provisional_rank)
        t_rank.daemon = True
        t_submit = threading.Timer(submit_delay, self._preplace_submit_at_close)
        t_submit.daemon = True
        self._preplace_timers = (t_rank, t_submit)
        t_rank.start()
        t_submit.start()

    def _provisional_range_for(self, symbol: str, snap: Optional[Dict]) -> Optional['RangeData']:
        """Provisional 09:30-09:34 range from the Alpaca snapshot's daily
        bar — which, at 09:34:57 ET, only has ~5 minutes of the regular
        session printed into it, so dailyBar high/low IS the opening range
        high/low so far. Widened with any 1-min bars this engine has
        already ingested via the WS stream this morning (self._bar_windows)
        — the "minuteBar for completed bars" the design calls for, taken
        from data the engine already holds in memory rather than a second
        network fetch (same client build_universe/the range computation
        use: self.alpaca.get_snapshots / self._get_snapshots_warm).

        Returns None when there isn't enough data yet (degenerate range) —
        that symbol is simply absent from the provisional top-K; it still
        gets its normal shot at 09:35 through the unchanged path once its
        real range_data completes.
        """
        daily_high = daily_low = daily_open = 0.0
        if isinstance(snap, dict):
            daily_high = float(snap.get('high', 0) or 0)
            daily_low = float(snap.get('low', 0) or 0)
            daily_open = float(snap.get('open', 0) or 0)
        bars = self._bar_windows.get(symbol) or []
        bar_highs = [float(b['high']) for b in bars if b.get('high')]
        bar_lows = [float(b['low']) for b in bars if b.get('low')]
        bar_open = float(bars[0]['open']) if bars and bars[0].get('open') else 0.0
        bar_vol = sum(int(b.get('volume', 0) or 0) for b in bars)
        highs = [v for v in (daily_high, *bar_highs) if v > 0]
        lows = [v for v in (daily_low, *bar_lows) if v > 0]
        range_high = max(highs) if highs else 0.0
        range_low = min(lows) if lows else 0.0
        range_open = bar_open if bar_open > 0 else daily_open
        if range_high <= 0 or range_low <= 0 or range_high <= range_low:
            return None
        range_close = float(bars[-1]['close']) if bars and bars[-1].get('close') else range_high
        if bars:
            avg_bar_range_pct = float(np.mean([
                (float(b['high']) - float(b['low'])) / float(b['close']) * 100.0
                for b in bars if b.get('close')
            ])) if any(b.get('close') for b in bars) else 0.0
        else:
            avg_bar_range_pct = (
                (range_high - range_low) / range_close * 100.0 if range_close else 0.0
            )
        return RangeData(
            symbol=symbol, range_high=range_high, range_low=range_low,
            range_volume=bar_vol, range_avg_bar_range_pct=avg_bar_range_pct,
            range_close=range_close, range_start_ts=pd.Timestamp.now(tz='UTC'),
            range_open=range_open,
        )

    def _preplace_provisional_rank(self) -> None:
        """Timer callback ~09:34:57 ET (preplace_rank_lead_s before the
        range closes). Scores + ranks the provisional top-K on the
        snapshot-derived provisional range so the 09:35:00.0 submit timer
        has fully-built plans ready with zero ranking work on the critical
        path. Runs the SAME composite/quintile/Q1-filter/rank/dedup/veto/
        plan-build chain as `_run_pool_selection`'s production branch, function
        by function (composite_score, assign_quintile, dedup_candidates,
        the veto methods, self.planner.build) — never a re-implementation.

        Never mutates CandidateState.range_data: each candidate is scored
        on a throwaway `copy.copy` with `.range_data` set to the provisional
        RangeData, so the REAL 09:35 ingestion path (_ingest_bars) and
        reconciliation both still see a clean, untouched final range.
        """
        if not self.preplace_enabled:
            return
        try:
            with self._lock:
                prod_syms = [
                    s for s, c in self.candidates.items()
                    if self._symbol_pool.get(s, 'production') == 'production'
                    and not c.plan_submitted
                ]
                if not prod_syms:
                    logger.info("[ORB PREPLACE] provisional rank — no candidates yet")
                    self._preplace_ranked_today = True
                    return
                try:
                    snapshots = (self._get_snapshots_warm(prod_syms)
                                 if self.prewarm_seed_enabled
                                 else self.alpaca.get_snapshots(prod_syms))
                except Exception as e:
                    logger.warning(f"[ORB PREPLACE] snapshot fetch failed: {e}")
                    snapshots = {}
                scored = []
                for sym in prod_syms:
                    cand = self.candidates[sym]
                    prov_rd = self._provisional_range_for(sym, (snapshots or {}).get(sym))
                    if prov_rd is None:
                        continue
                    temp = copy.copy(cand)
                    temp.range_data = prov_rd
                    providers = self._get_feature_context(sym)
                    feats = self._compute_features(
                        temp, prev_day_bar=providers.get('prev_day_bar'),
                        daily_stats_20d=providers.get('daily_stats_20d'))
                    temp.features = feats
                    temp.rel_volume_0935 = resolve_rel_volume_0935(
                        feats.get('range_total_volume'),
                        (providers.get('daily_stats_20d') or {}).get('volume_20d'))
                    score = composite_score(feats, self.z_params)
                    if score is None or score < self.filter_threshold:
                        continue
                    temp.composite = score
                    temp.quintile = assign_quintile(score, self.quintile_cutoffs)
                    if self.skip_q1 and temp.quintile == 'Q1':
                        continue
                    scored.append((temp, prov_rd))

                q_rank = {q: i for i, q in enumerate(self.ranking_order)}
                scored.sort(key=lambda t: (q_rank.get(t[0].quintile, 99), -t[0].composite))
                entered = self._symbols_entered_today_db()
                taken = self._slot_holders_today(entered)
                budget = self.max_concurrent - len(taken)
                if budget <= 0:
                    logger.info("[ORB PREPLACE] provisional rank — no slot budget left")
                    self._preplace_ranked_today = True
                    return
                prov_ranked = [t[0].symbol for t in scored]
                self._ensure_asset_names(prov_ranked)
                top_syms = dedup_candidates(
                    prov_ranked, max_keep=budget,
                    by_family=self.dedup_by_family, by_super_group=self.dedup_by_super_group,
                    taken=taken)
                self._log_dedup_drops(prov_ranked, top_syms, taken)
                by_sym = {t[0].symbol: t for t in scored}
                planned = []
                self._preplace_vetoed = {}
                for sym in top_syms:
                    temp, prov_rd = by_sym[sym]
                    self._provisional_state[sym] = temp
                    veto = self._provisional_veto(temp, top_syms)
                    if veto:
                        # 2026-10-06: provisional vetoes NEVER touch day-level
                        # slot state (`_pdr_vetoed_today`); the final reconcile
                        # + selection re-decide every veto once on final data.
                        self._preplace_vetoed[sym] = veto
                        self._provisional_veto_reason[sym] = veto
                        logger.info("[ORB PREPLACE] provisional veto %s (%s) — "
                                    "not planned; final selection re-decides", sym, veto)
                        continue
                    rvol_tilt_mult, rvol_tercile = self._get_rvol_tilt_mult(temp)
                    plan = self.planner.build(
                        symbol=sym, range_high=prov_rd.range_high,
                        range_low=prov_rd.range_low, range_open=prov_rd.range_open,
                        composite_score=temp.composite, quintile=temp.quintile,
                        adaptive_mult=apply_adaptive_mult(temp.quintile, self.adaptive_mults),
                        spread_bps=self._get_spread_bps(sym), pm_mult=self._get_pm_mult(sym),
                        rvol_tilt_mult=rvol_tilt_mult)
                    if isinstance(plan, PlannerReject):
                        continue
                    if not self._has_buying_power(plan.position_dollars):
                        continue
                    self._log_rvol_tilt(sym, temp.rel_volume_0935, rvol_tercile, plan)
                    plan.pool = 'production'
                    planned.append((sym, plan, prov_rd))

                self._preplace_state = {
                    sym: {'plan': plan, 'provisional_range_high': prov_rd.range_high,
                          'provisional_range_low': prov_rd.range_low,
                          'submitted': False, 'order_id': None}
                    for sym, plan, prov_rd in planned
                }
                self._preplace_ranked_today = True
                if planned:
                    logger.info(
                        "[ORB PREPLACE] provisional top-%d @ %s ET: %s",
                        len(planned), self._et_now().strftime('%H:%M:%S.%f')[:-3],
                        ', '.join(f"{s}(rh=${rd.range_high:.2f},{p.quintile})"
                                  for s, p, rd in planned))
                else:
                    logger.info(
                        "[ORB PREPLACE] provisional rank — 0 candidates survived filters/vetoes")
        except Exception as e:
            logger.error(f"[ORB PREPLACE] provisional rank failed: {e}")

    def _provisional_veto(self, temp: CandidateState,
                          cohort_symbols: List[str]) -> Optional[str]:
        """Name of the first veto that rejects `temp` on provisional data
        (pdr / g1 / range_size / catalyst, same order and short-circuit as
        `_run_pool_selection`), or None. Pure: every veto runs with
        `record=False`, so no day-level slot/veto state is mutated."""
        if self._pdr_veto_reject(temp, record=False):
            return 'pdr_veto'
        if self._g1_veto_reject(temp, record=False):
            return 'g1_veto'
        if self._range_size_veto_reject(temp, record=False):
            return 'range_size_veto'
        if self._catalyst_veto_reject(temp, cohort_symbols=cohort_symbols, record=False):
            return 'catalyst_veto'
        return None

    def _preplace_submit_at_close(self) -> None:
        """Timer callback at EXACTLY 09:35:00.0 ET — fires from a dedicated
        scheduled thread, never the scanner tick, so submit latency is
        independent of scanner cycle time. Submits every provisional-top-K
        plan CONCURRENTLY via the same bounded ThreadPoolExecutor pattern
        `execution.fast_submit` uses, calling the UNCHANGED `_submit_entry`
        for each — identical order parameters, chase guard and sizing as
        the normal (09:35+) path. In `strategy_dry_run`, logs
        `[ORB DRY] WOULD PREPLACE ...` and writes the same dry-ledger row
        (preplaced=1) + dry_trades DB row instead of submitting.
        """
        if not self.preplace_enabled:
            return
        fire_ts_et = self._et_now()
        try:
            with self._lock:
                pending = list(self._preplace_state.items())
                if not pending:
                    logger.info(
                        "[ORB PREPLACE] submit @ %s ET — nothing to preplace",
                        fire_ts_et.strftime('%H:%M:%S.%f')[:-3])
                    self._preplace_submitted_today = True
                    return
                target = fire_ts_et.replace(hour=9, minute=35, second=0, microsecond=0)
                _t_rank = time.time()
                if self.strategy_dry_run:
                    for sym, st in pending:
                        plan = st['plan']
                        ts_et = self._et_now()
                        logger.info(
                            f"[ORB DRY] WOULD PREPLACE {sym} stop ${plan.range_high:.2f} "
                            f"limit ${plan.entry_price:.2f} shares {plan.shares} "
                            f"risk ${plan.total_risk:.2f} at "
                            f"{ts_et.strftime('%H:%M:%S.%f')[:-3]} ET")
                        if self.notify_on_entry and self.notifier:
                            self._notify(
                                f"[ORB DRY] WOULD PREPLACE {sym} x{plan.shares} "
                                f"@ stop-limit ${plan.entry_price:.2f}")
                        self._append_dry_ledger_row(
                            sym=sym, ts_et=ts_et, trigger=plan.range_high,
                            limit=plan.entry_price, shares=plan.shares,
                            risk_usd=plan.total_risk, bid=0.0, ask=0.0,
                            composite=plan.composite_score, quintile=plan.quintile,
                            pool='production', preplaced=1)
                        self._record_orb_dry_entry(sym, ts_et, plan)
                        st['submitted'] = True
                        self.candidates[sym].plan_submitted = True
                        self._record_latency_phase('rank_and_submit', time.time() - _t_rank)
                        self._log_order_submit_latency(sym, _t_rank)
                        self._check_first_submit_latency()
                else:
                    workers = min(8, len(pending))
                    _burst_idx = len(self._submit_spans)
                    with ThreadPoolExecutor(
                            max_workers=workers,
                            thread_name_prefix='orb-preplace-submit') as pool:
                        for _, st in pending:   # log-only SUBMIT TIMING tags, read by _submit_entry
                            st['plan'].timing_path = 'preplace'
                            st['plan'].timing_decision_ts = _t_rank
                        futures = [pool.submit(self._submit_entry, st['plan'])
                                   for _, st in pending]
                        results = [f.result() for f in futures]
                    self._flush_submit_burst(_burst_idx)
                    for (sym, st), order_id in zip(pending, results):
                        latency = (self._et_now() - target).total_seconds()
                        if order_id:
                            st['order_id'] = order_id
                            st['submitted'] = True
                            self.candidates[sym].plan_submitted = True
                            logger.info(
                                f"[ORB] SUBMIT LATENCY sym={sym} "
                                f"seconds={latency:.2f} preplaced=1")
                        else:
                            logger.warning(
                                f"[ORB PREPLACE] {sym} submit failed — no refill")
                        self._record_latency_phase('rank_and_submit', time.time() - _t_rank)
                        self._check_first_submit_latency()
                self._preplace_submitted_today = True
        except Exception as e:
            logger.error(f"[ORB PREPLACE] submit-at-close failed: {e}")

    def _log_final_rank_drop(self, sym: str, reason: str, preplaced: bool) -> None:
        """Log why `_rank_production_final` dropped a ranged candidate (2026-11-24 SKDD: a preplaced
        order was cancelled by the reconcile with no log line). WARNING when the name holds a
        provisional order (the reconcile will cancel it), INFO otherwise. Logging only."""
        if preplaced:
            logger.warning(f"[ORB] FINAL RANK: {sym} dropped \u2014 {reason} \u2014 PREPLACED, "
                           f"the reconcile will cancel its provisional order")
        else:
            logger.info(f"[ORB] FINAL RANK: {sym} dropped \u2014 {reason}")

    def _rank_production_final(self) -> List[CandidateState]:
        """Final-range ranking of ALL production candidates, the production
        branch of `_run_pool_selection` function by function: features ->
        phantom-gap floor -> composite -> filter threshold -> quintile ->
        skip_q1 -> (quintile order, composite DESC). Candidates without a
        final `range_data` are not ranked. Side effects: the same
        `features` / `composite` / `quintile` fields the selection pass sets
        (it recomputes them), nothing day-level."""
        scored: List[CandidateState] = []
        # Rangeless vetoed / spread-gated names keep their slot via their
        # provisional stand-in (see `_provisional_standins`).
        field = list(self.candidates.items()) + [
            (t.symbol, t) for t in self._provisional_standins()]
        for sym, cand in field:
            if self._symbol_pool.get(sym, 'production') != 'production':
                continue
            if cand.range_data is None:
                continue
            providers = self._get_feature_context(sym)
            feats = self._compute_features(
                cand, prev_day_bar=providers.get('prev_day_bar'),
                daily_stats_20d=providers.get('daily_stats_20d'))
            cand.features = feats
            cand.rel_volume_0935 = resolve_rel_volume_0935(
                feats.get('range_total_volume'),
                (providers.get('daily_stats_20d') or {}).get('volume_20d'))
            real_gap_pct = feats.get('gap_pct', None)
            if real_gap_pct is not None and not self._recheck_gap_admission(
                    feats, cand, self.universe_min_gap_pct).ok:
                self._log_final_rank_drop(
                    sym, f"gap {real_gap_pct:.2f}% < floor "
                         f"{self.universe_min_gap_pct:.2f}% (phantom gap)", sym in self._preplace_state)
                continue  # phantom gap (same floor as the production pass)
            score = composite_score(feats, self.z_params)
            if score is None:
                missing = [k for k in self.z_params
                           if feats.get(k) is None or (isinstance(feats.get(k), float) and math.isnan(feats[k]))]
                self._log_final_rank_drop(
                    sym, f"composite None, missing features: {missing}", sym in self._preplace_state)
                continue
            if score < self.filter_threshold:
                self._log_final_rank_drop(
                    sym, f"comp {score:.4f} < threshold {self.filter_threshold:.6f}",
                    sym in self._preplace_state)
                continue
            cand.composite = score
            cand.quintile = assign_quintile(score, self.quintile_cutoffs)
            if self.skip_q1 and cand.quintile == 'Q1':
                self._log_final_rank_drop(
                    sym, f"Q1 (comp {score:.4f})", sym in self._preplace_state)
                continue
            scored.append(cand)
        q_rank = {q: i for i, q in enumerate(self.ranking_order)}
        scored.sort(key=lambda c: (q_rank.get(c.quintile, 99), -c.composite))
        return scored

    def _reconcile_preplaced(self) -> Dict[str, int]:
        """Reconciliation at the normal 09:35 tick (design item 3). Caller
        holds `_lock` (called from `_check_entries_locked`, an RLock, right
        after the post-open sweep — same thread, so re-entering is safe).

        Ranks ALL production candidates on their FINAL ranges (2026-10-06,
        FIX_engine_preplace_budget_spec: the BT rule — ONE top-N at 09:35,
        the same comp / threshold / skip_q1 / dedup as `_run_pool_selection`)
        and takes the final top-N (`max_concurrent`). The old form ranked only
        the preplaced names among themselves, so a provisional name far outside
        the real top-N was kept and the real top-N names never got a slot.
        Then per preplaced symbol:
          - already FILLED at a different trigger than provisional  -> WARNING,
            counted (n_filled_before_reconcile); fill stands, no unwind.
          - final range_high unchanged (< 0.5c) and still in the final
            top-K -> kept (n_kept).
          - final range_high differs and still in the final top-K -> cancel
            + resubmit at the final trigger (n_replaced).
          - OUTSIDE the final top-N -> cancel, no refill — tracked via
            `_pdr_vetoed_today` (never re-entered) and `_preplace_dropped_today`
            (holds no budget slot: it was never in the BT's top-N) (n_cancelled).
          - submit FAILED (nothing resting) -> untouched: it is simply
            re-evaluated by the normal `_run_pool_selection` pass.
        `n_added` (new entrants) is left to the caller: preplaced symbols
        are excluded from the normal `_run_pool_selection` pass below via
        `plan_submitted`/`open_positions`, so whatever that pass submits
        this tick already IS exactly the added set.
        """
        _burst_idx = len(self._submit_spans)   # SUBMIT BURST (log-only) covers this reconcile's resubmits
        counters = dict(n_preplaced=0, n_kept=0, n_replaced=0, n_cancelled=0,
                         n_added=0, n_filled_before_reconcile=0)
        if not self._preplace_state:
            self._preplace_reconciled_today = True
            return counters
        preplaced_syms = list(self._preplace_state.keys())
        counters['n_preplaced'] = len(preplaced_syms)

        scored = self._rank_production_final()
        # Slot holders outside the ranked field (entered / open / vetoed today) seed the dedup; names
        # inside the field (the preplaced ones) are ranked, never their own holder.
        recon_ranked = [c.symbol for c in scored]
        recon_taken = self._slot_holders_today(self._symbols_entered_today_db()) - set(recon_ranked)
        self._ensure_asset_names(recon_ranked)
        final_top_list = dedup_candidates(
            recon_ranked, max_keep=self.max_concurrent,
            by_family=self.dedup_by_family, by_super_group=self.dedup_by_super_group,
            taken=recon_taken)
        self._log_dedup_drops(recon_ranked, final_top_list, recon_taken)
        final_top_syms = set(final_top_list)
        final_by_sym = {c.symbol: c for c in scored}
        logger.info(
            "[ORB PREPLACE] reconcile final top-%d of %d ranked: %s | preplaced: %s",
            self.max_concurrent, len(scored),
            [c.symbol for c in scored if c.symbol in final_top_syms], preplaced_syms)
        # 2026-11-24 SKDD: a preplaced Q4 name re-ranked Q3 on its final range and fell to 9th behind a
        # rangeless stand-in; the line above hides everything past the top-K, so the cancel looked unexplained.
        logger.info(
            "[ORB PREPLACE] reconcile ranking (Q, comp): %s | beyond top-%d: %s",
            [f"{c.symbol}({c.quintile},{c.composite:.4f})" for c in scored if c.symbol in final_top_syms],
            self.max_concurrent,
            [f"{c.symbol}({c.quintile},{c.composite:.4f})" for c in scored if c.symbol not in final_top_syms])

        # Pre-pass: cancel every REPLACE candidate, then wait for all of them together (one bounded
        # 15 s loop) so the paper OMS cancel queue is not serialised (2026-10-27 CRDU late fill).
        late_results: Dict[str, Tuple[str, int]] = {}
        _to_wait = []
        for sym in preplaced_syms:
            _st = self._preplace_state[sym]
            _pos = self.open_positions.get(sym)
            _fc = final_by_sym.get(sym)
            if (_pos is None or not _pos.order_id or not _st.get('submitted') or sym not in final_top_syms
                    or _fc is None or _fc.range_data is None):
                continue
            if abs(_fc.range_data.range_high - _st['provisional_range_high']) >= 0.005:
                self._cancel_symbol_open_orders(sym)
                _to_wait.append((sym, _pos.order_id))
        # 2026-11-23: every not-in-final name joins the SAME cancel pass (5 serial 15 s waits stalled
        # the 09:35 tick 92 s). Same predicate as the not-in-final branch below.
        for sym in preplaced_syms:
            _st = self._preplace_state[sym]
            _pos = self.open_positions.get(sym)
            if not _st.get('submitted') or _pos is None or not _pos.order_id:
                continue
            _fc = final_by_sym.get(sym)
            _final_rh = _fc.range_data.range_high if _fc is not None and _fc.range_data else None
            if sym not in final_top_syms or _final_rh is None:
                self._cancel_symbol_open_orders(sym)
                _to_wait.append((sym, _pos.order_id))
        _t0 = time.monotonic()
        for sym, oid in _to_wait:
            late_results[sym] = self._await_terminal(
                oid, max_wait_s=max(0.0, self._RECONCILE_WAIT_S - (time.monotonic() - _t0)))
        if _to_wait:
            _n_term = sum(1 for sym, _ in _to_wait
                          if late_results[sym][0] in self._TERMINAL_ORDER_STATUSES)
            _n_pend = len(_to_wait) - _n_term
            _msg = (f"[ORB PREPLACE] cancel pass: {len(_to_wait)} orders, {_n_term} terminal within "
                    f"{time.monotonic() - _t0:.1f}s, {_n_pend} still pending")
            if _n_pend:
                logger.warning(_msg)
            else:
                logger.info(_msg)

        for sym in preplaced_syms:
            st = self._preplace_state[sym]
            pos = self.open_positions.get(sym)
            is_filled = pos is not None and pos.order_id == ''
            prov_rh = st['provisional_range_high']
            final_cand = final_by_sym.get(sym)
            final_rh = (final_cand.range_data.range_high
                        if final_cand is not None and final_cand.range_data else None)

            if is_filled:
                if sym not in final_top_syms:
                    logger.warning(
                        f"[ORB PREPLACE] {sym} FILLED at provisional trigger "
                        f"${prov_rh:.2f} but OUTSIDE the final top-"
                        f"{self.max_concurrent} — parity deviation (fill stands, no unwind)")
                    counters['n_filled_before_reconcile'] += 1
                elif final_rh is not None and abs(final_rh - prov_rh) >= 0.005:
                    logger.warning(
                        f"[ORB PREPLACE] {sym} FILLED at provisional trigger "
                        f"${prov_rh:.2f}, final range_high=${final_rh:.2f} — "
                        f"parity deviation (fill stands, no unwind)")
                    counters['n_filled_before_reconcile'] += 1
                else:
                    counters['n_kept'] += 1
                continue

            if not st.get('submitted'):
                continue  # preplace submit itself failed -- nothing resting

            if sym not in final_top_syms or final_rh is None:
                if pos is not None:
                    if not self._cancel_preplaced_order(sym, pos, awaited=late_results.get(sym)):
                        continue  # partially filled: the fill path owns it (WARNING logged)
                    del self.open_positions[sym]
                self._pdr_vetoed_today.add(sym)  # no-refill: never re-entered today
                self._preplace_dropped_today.add(sym)  # ...but not a BT slot holder (see __init__)
                self.candidates[sym].rejected_reason = 'preplace_dropped_final_topk'
                counters['n_cancelled'] += 1
                continue

            if abs(final_rh - prov_rh) >= 0.005:
                if pos is not None and pos.order_id:
                    # Act on the cancel's RESULT (2026-10-27 CRDU): a late fill of the
                    # provisional order is the entry; a second order against an unknown first is the hole.
                    _status, _late_qty = late_results.get(sym, ('unknown', 0))
                    if _late_qty > 0:
                        logger.warning(
                            f"[ORB PREPLACE] {sym}: provisional order filled {_late_qty} sh before the "
                            f"cancel landed — kept as the entry, no replacement")
                        self._confirm_late_provisional_fill(sym, pos, _late_qty)
                        counters['n_filled_before_reconcile'] += 1
                        continue
                    if _status not in self._TERMINAL_ORDER_STATUSES:
                        logger.error(
                            f"[ORB PREPLACE] {sym}: provisional order {pos.order_id} still '{_status}' "
                            f"after the cancel wait — NO replacement submitted today (unknown first order)")
                        continue
                if pos is not None and pos.trade_id:
                    # provisional order is confirmed terminal with nothing filled: its row is dead
                    # whatever the replacement does next (2026-11-20 SNK/SSPC/SPCQ stayed pending_new)
                    self._mark_preplace_row_canceled(pos, 'preplace_replaced')
                if sym in self.open_positions:
                    del self.open_positions[sym]
                rvol_tilt_mult, rvol_tercile = self._get_rvol_tilt_mult(final_cand)
                plan = self.planner.build(
                    symbol=sym, range_high=final_cand.range_data.range_high,
                    range_low=final_cand.range_data.range_low,
                    range_open=final_cand.range_data.range_open,
                    composite_score=final_cand.composite, quintile=final_cand.quintile,
                    adaptive_mult=apply_adaptive_mult(final_cand.quintile, self.adaptive_mults),
                    spread_bps=self._get_spread_bps(sym), pm_mult=self._get_pm_mult(sym),
                    rvol_tilt_mult=rvol_tilt_mult)
                if isinstance(plan, PlannerReject) or not self._has_buying_power(
                        getattr(plan, 'position_dollars', 0.0)):
                    self._pdr_vetoed_today.add(sym)
                    self.candidates[sym].plan_submitted = False
                    counters['n_cancelled'] += 1
                    continue
                self._log_rvol_tilt(sym, final_cand.rel_volume_0935, rvol_tercile, plan)
                plan.pool = 'production'
                plan.timing_path = 'reconcile_resubmit'   # log-only SUBMIT TIMING tag
                plan.timing_decision_ts = time.time()
                order_id = self._submit_entry(plan)
                if order_id:
                    self.candidates[sym].plan_submitted = True
                    logger.warning(
                        f"[ORB PREPLACE] {sym} REPLACED — provisional trigger "
                        f"${prov_rh:.2f} -> final ${final_rh:.2f}")
                    counters['n_replaced'] += 1
                else:
                    self._pdr_vetoed_today.add(sym)
                    self.candidates[sym].plan_submitted = False
                    counters['n_cancelled'] += 1
            else:
                counters['n_kept'] += 1

        self._preplace_reconciled_today = True
        self._flush_submit_burst(_burst_idx)
        return counters

    _TERMINAL_ORDER_STATUSES = frozenset(
        {'canceled', 'cancelled', 'filled', 'expired', 'rejected', 'done_for_day', 'replaced'})
    _RECONCILE_WAIT_S = 15.0

    @staticmethod
    def _order_field(order, name):
        """Read `name` from a dict-or-object broker order (None when absent)."""
        return order.get(name) if isinstance(order, dict) else getattr(order, name, None)

    def _await_terminal(self, order_id: str, max_wait_s: float = 15.0,
                        step_s: float = 0.5) -> Tuple[str, int]:
        """Poll `alpaca.get_order` until the order is terminal (canceled/filled/expired/rejected/
        done_for_day/replaced) or `max_wait_s` is exhausted; return (status, filled_qty).

        The broker queues a cancel (~9 s on the paper OMS), so reading filled_qty right after the
        cancel request misses a fill that lands in between (2026-10-27 CRDU: 861 sh unledgered).
        On exhaustion logs WARNING and returns the last seen status/qty ('unknown', 0 if never read).
        Used by BOTH the reconcile REPLACED path and `_cancel_preplaced_order`."""
        status, filled_qty = 'unknown', 0
        n_polls = int(max(0.0, max_wait_s) / step_s) + 1
        for i in range(n_polls):
            try:
                order = self.alpaca.get_order(order_id)
                raw_status = self._order_field(order, 'status')
                status = str(getattr(raw_status, 'value', raw_status) or '').lower().rsplit('.', 1)[-1]
                raw = self._order_field(order, 'filled_qty')
                if raw is not None and not isinstance(raw, (int, float, str)):
                    logger.warning(f"[ORB PREPLACE] unreadable filled_qty {type(raw).__name__} "
                                   f"on order {order_id} — assuming nothing filled")
                    raw = 0
                filled_qty = int(float(raw or 0))
            except Exception as e:
                logger.warning(f"[ORB PREPLACE] post-cancel get_order({order_id}) failed ({e}) "
                               f"— assuming nothing filled")
            if status in self._TERMINAL_ORDER_STATUSES:
                return status, filled_qty
            if i < n_polls - 1:
                time.sleep(step_s)
        logger.warning(f"[ORB PREPLACE] order {order_id} not terminal after {max_wait_s:.1f}s "
                       f"(status='{status}', filled_qty={filled_qty})")
        return status, filled_qty

    def _confirm_late_provisional_fill(self, sym: str, pos, filled_qty: int = 0) -> None:
        """A provisional order filled before its cancel landed: run it through `_confirm_fill`
        with the broker's final order so the row, watch and stop legs carry the filled qty."""
        try:
            final = self.alpaca.get_order(pos.order_id)
        except Exception as e:
            logger.error(f"[ORB PREPLACE] {sym}: final get_order({pos.order_id}) failed ({e}) — "
                         f"confirming the late fill from the polled filled_qty only")
            final = {'filled_qty': filled_qty}
        self._confirm_fill(pos, final)

    def _cancel_preplaced_order(self, sym: str, pos,
                                awaited: Optional[Tuple[str, int]] = None) -> bool:
        """Cancel the resting entry of a preplaced name that fell outside the final top-N and
        mark its trades row `order_status='preplace_canceled'`, `exit_reason='preplace_reconcile'`
        (2026-10-20: the broker showed IREX `canceled` while the row stayed `pending_new`).

        `awaited=(status, filled_qty)` is the result of the reconcile's shared cancel pass
        (2026-11-23): the cancel was already sent and awaited, so neither is repeated here. With
        None (any other caller) it cancels and awaits itself exactly as before.

        Returns True when the order is gone and the row is marked. Returns False — row NOT marked,
        WARNING logged — when the broker reports filled_qty > 0 after the cancel: the existing fill
        path (`_confirm_fill`) owns a (partially) filled order."""
        filled_qty = 0
        if awaited is not None:
            filled_qty = awaited[1]
        else:
            self._cancel_symbol_open_orders(sym)
            if pos.order_id:
                _status, filled_qty = self._await_terminal(pos.order_id)
        if filled_qty > 0:
            logger.warning(f"[ORB PREPLACE] {sym}: cancel at reconcile but {filled_qty} sh already "
                           f"filled — row NOT marked canceled, fill path owns it")
            return False
        self._mark_preplace_row_canceled(pos, 'preplace_reconcile')
        return True

    def _mark_preplace_row_canceled(self, pos, reason: str) -> None:
        """Write the terminal status of a provisional preplace order's trades row:
        `order_status='preplace_canceled'`, `exit_reason=reason` (`preplace_reconcile` = dropped from
        the final set, `preplace_replaced` = range high moved). One write site; a DB failure logs
        ERROR and never raises into the reconcile."""
        try:
            self.db.update_trade(pos.trade_id, {'order_status': 'preplace_canceled',
                                                'exit_reason': reason})
        except Exception as exc:
            logger.error(f"[ORB PREPLACE] {pos.symbol}: could not mark trades row {pos.trade_id} "
                         f"preplace_canceled/{reason}: {exc}")

    def _log_submit_timing(self, plan, result, decision_ts: float, http_start: float, http_end: float,
                           path: Optional[str], quote_ms: Optional[float], size_ms: Optional[float]) -> None:
        """ONE `[ORB] SUBMIT TIMING` INFO line per accepted order (logging only, no extra API call) and records
        the broker `submitted_at` + HTTP span for the tripwire / burst line. Never raises into a live submit."""
        try:
            if path is None:
                _pid = getattr(plan, 'pool_id', 'production')
                path = 'addon' if _pid and _pid != 'production' else 'production'
            broker_dt = _submit_timing.broker_ts_from_response(result)
            line, _ = _submit_timing.build_timing_line(
                plan.symbol, decision_ts, http_start, http_end, broker_dt, path,
                quote_ms=quote_ms, size_ms=size_ms)
            logger.info(line)
            with self._submit_timing_lock:
                self._submit_spans.append((http_start, http_end))
                if broker_dt is not None:
                    self._broker_submit_ts.append(broker_dt)
        except Exception as e:
            logger.warning(f"[ORB] SUBMIT TIMING instrumentation failed for {getattr(plan, 'symbol', '?')} ({e})")

    def _flush_submit_burst(self, start_idx: int) -> None:
        """One `[ORB] SUBMIT BURST` line for the submits recorded since `start_idx` (logging only)."""
        try:
            with self._submit_timing_lock:
                spans = list(self._submit_spans[start_idx:])
            line = _submit_timing.build_burst_line(spans)
            if line:
                logger.info(line)
        except Exception as e:
            logger.warning(f"[ORB] SUBMIT BURST instrumentation failed ({e})")

    def _check_first_submit_latency(self) -> None:
        """Latency tripwire (B+ 2026-08-15, design precondition #1 / item H).

        WARNING + Telegram once/day if the FIRST ORB order submit lands more
        than `latency_warn_secs` after 09:35:00 ET.

        2026-09-18: the message used to GUESS the blocker ("news prefetch
        should be OFF in B+") and was wrong — the 48.9s that day was the
        first-rank grace plus the scanner cycle plus the universe query, and
        news prefetch was not in it. It now reports the MEASURED seconds per
        phase (`_record_latency_phase`) and labels whatever is left over as
        time spent outside ORB code — the scanner cycle / engine-pool wait.
        """
        if self._first_submit_latency_logged:
            return
        try:
            et = self._et_now()
            target = et.replace(hour=9, minute=35, second=0, microsecond=0)
            delay = (et - target).total_seconds()
            # Clock (2026-10-17): the BROKER's submitted_at of the earliest order decides ONLY on the live endpoint
            # (live created_at->submitted_at gap 0.01 s median; the PAPER simulator queues orders ~7 s, an artefact
            # that would trip every day: docs/orb_live_endpoint_gap.md). Paper decides on the engine clock.
            # Both numbers are always logged. Threshold and tripwire action are unchanged.
            clock = 'engine'
            engine_delay = delay
            with self._submit_timing_lock:
                _broker_first = min(self._broker_submit_ts) if self._broker_submit_ts else None
            broker_delay = None
            if _broker_first is not None:
                broker_delay = (_broker_first.astimezone(et.tzinfo) - target).total_seconds() if et.tzinfo \
                    else (_broker_first - target).total_seconds()
                if not getattr(self.alpaca, 'is_paper', True):
                    et = _broker_first.astimezone(et.tzinfo) if et.tzinfo else et
                    delay = broker_delay
                    clock = 'broker'
            both = (f"engine={engine_delay:.1f}s broker="
                    f"{'NA' if broker_delay is None else format(broker_delay, '.1f') + 's'} "
                    f"(decides on {clock}: paper endpoint queues orders ~7 s)")
            phases = dict(self._latency_phases)
            measured = sum(phases.values())
            # Anything unaccounted for is wall time ORB did not spend in its
            # own code: the scanner's cycle holding the thread, or the
            # engine-pool queue. Never negative in a report.
            outside = max(0.0, delay - measured)
            waited = ','.join(self._first_rank_grace_waited_on)
            breakdown = ', '.join(
                f"{k} {v:.1f}s"
                + (f" waited on [{waited}]"
                   if k == 'first_rank_grace' and waited else '')
                for k, v in sorted(phases.items(), key=lambda kv: -kv[1]))
            breakdown = (breakdown + ', ' if breakdown else '') + \
                f"blocked_outside_orb {outside:.1f}s"
            if delay > self.latency_warn_secs:
                logger.warning(
                    f"[ORB] LATENCY TRIPWIRE: first order submit at "
                    f"{et.strftime('%H:%M:%S')} ET = {delay:.1f}s after "
                    f"09:35:00 clock={clock} (> {self.latency_warn_secs:.0f}s) {both} — measured: "
                    f"{breakdown}")
                self._notify(
                    f"{self.tg_prefix} ⚠ LATENCY: first submit {delay:.0f}s "
                    f"after 09:35 ET clock={clock} (> {self.latency_warn_secs:.0f}s threshold) "
                    f"— {breakdown}")
                if self.tripwire_action == 'dry' and not self.strategy_dry_run:
                    # G2 (docs/live_guardrails_spec_20260925.md): the same
                    # code path as strategy.dry_run (_rank_and_submit reads
                    # self.strategy_dry_run fresh every tick), so every
                    # submit for the REST OF TODAY takes the
                    # `[ORB DRY] WOULD BUY` branch instead of a real order.
                    self.strategy_dry_run = True
                    self._tripwire_forced_dry_today = True
                    logger.error(
                        f"[ORB] LATENCY TRIPWIRE: tripwire_action=dry — "
                        f"forcing DRY mode for the rest of "
                        f"{et.strftime('%Y-%m-%d')} ET (first submit "
                        f"{delay:.1f}s late)")
                    self._notify(
                        f"{self.tg_prefix} TRIPWIRE → DRY for today: "
                        f"first submit {delay:.0f}s late")
            else:
                logger.info(
                    f"[ORB] first order submit {delay:.1f}s after 09:35 ET "
                    f"clock={clock} (within {self.latency_warn_secs:.0f}s tripwire) {both} — "
                    f"{breakdown}")
        except Exception as e:
            logger.warning(f"[ORB] latency tripwire check failed ({e})")
        finally:
            # Set LAST so a raise above doesn't silently suppress the report
            # on a later submit, and so phase accumulation stops here.
            self._first_submit_latency_logged = True

    def _append_dry_ledger_row(
            self, sym: str, ts_et: datetime, trigger: float, limit: float,
            shares: int, risk_usd: float, bid: float, ask: float,
            composite: float, quintile: str, pool: str,
            preplaced: int = 0,
            pool_gates: Optional[Dict[str, object]] = None,
            pool_id: str = 'production') -> None:
        """Append one row to logs/orb_dry_ledger.csv (docs/orb_dry_run_spec_20260925.md).

        `preplaced` (docs/orb_preplace_spec_20260928.md): 1 when this row
        came from the 09:35:00.0 preplace-at-close submit path, 0 for the
        normal post-09:35 path — added as a trailing column so the dry
        week can measure the two paths' latency separately without
        changing the meaning of any existing column. Never raises — a
        ledger-write failure must not block the (already logged) WOULD BUY
        decision. Header written once if the file is new.

        `pool_gates` (gate extension, 2026-10-01): the add-on-pool gate
        values that admitted this symbol (PREREG_LIVE_UNION.md) —
        JSON-serialized into a trailing column, same additive-column
        pattern as `preplaced`. '{}' for production rows and for pools
        with no gates configured — telemetry for the forward read.

        `pool_id` (owner 2026-10-01, "be clear on its trades"): the SAME
        short identifier tagging this pick's client_order_id and
        [ORB <pool_id>] log/Telegram lines (trading.orb_addon_gates.pool_id_for)
        — another trailing, additive column, 'production' for the
        production book.
        """
        try:
            import csv as _csv
            import json as _json
            path = _resolve_orb_path(DEFAULT_DRY_LEDGER_PATH)
            path.parent.mkdir(parents=True, exist_ok=True)
            is_new = not path.exists()
            with open(path, 'a', newline='', encoding='utf-8') as fh:
                w = _csv.writer(fh)
                if is_new:
                    w.writerow(['date', 'symbol', 'would_submit_ts_et', 'trigger',
                                'limit', 'shares', 'risk_usd', 'bid', 'ask',
                                'composite', 'quintile', 'pool', 'preplaced',
                                'pool_gates', 'pool_id'])
                w.writerow([
                    ts_et.strftime('%Y-%m-%d'), sym, ts_et.strftime('%H:%M:%S.%f')[:-3],
                    f"{trigger:.4f}", f"{limit:.4f}", shares, f"{risk_usd:.2f}",
                    f"{bid:.4f}", f"{ask:.4f}", f"{composite:.4f}", quintile, pool,
                    int(preplaced), _json.dumps(pool_gates or {}), pool_id,
                ])
        except Exception as e:
            logger.warning(f"[ORB DRY] ledger write failed for {sym} ({e})")

    def _record_orb_dry_entry(self, sym: str, ts_et: datetime, plan) -> None:
        """Persist one ORB production dry-run WOULD BUY to `dry_trades` (owner 9/28: "hod dry-run is not in
        the DB???" applies equally to ORB). The ORB dry path has no exit simulation yet (unlike HOD-break's
        CFWatch) — exit_ts/exit_px/exit_reason/r_multiple/pnl_usd are left NULL, on purpose: this row records
        only that the engine would have bought. Never raises — a DB hiccup must never affect trading."""
        if self.db is None or not hasattr(self.db, 'insert_dry_entry'):
            return
        try:
            self.db.insert_dry_entry({
                'strategy': self.STRATEGY_NAME,
                'trade_date': ts_et.strftime('%Y-%m-%d'),
                'symbol': sym,
                'entry_ts': ts_et.isoformat(),
                'entry_px': plan.entry_price,
                'shares': plan.shares,
                'stop_px': plan.stop_price,
                'target_px': None,  # ORB has no fixed target (trailing/lock stop) — no exit simulation on the dry path yet
                'risk_usd': plan.total_risk,
                'source': 'live_dry',
                'extra': getattr(self, '_gap_gate_inputs', {}).get(sym),
            })
        except Exception as e:
            logger.warning(f"[ORB DRY] {sym}: failed to persist dry fill to dry_trades: {e}")

    def _news_fetch_needed(self) -> bool:
        """Single source of truth for whether to fetch premarket news flags.

        News flags feed TWO independent consumers:
          * the PM news-gate sizing mult (only when pm sizing is enabled), and
          * the catalyst-required veto (default ON, independent of PM sizing).

        Fetch whenever EITHER is active. This is the fix for the B+ config
        interaction bug (2026-08-15): B+ turns the PM/news mult OFF but keeps
        the catalyst veto ON — if the news fetch were gated on the PM path
        alone, `_get_has_news` would return None for everything and the veto
        would silently fail-open into complex-confirmation-only, diverging
        from the B+ book (which simulated the veto WITH news). The fetch stays
        OFF the 9:35 critical path: it is driven by `_maybe_prefetch_pm` at
        >=9:31 ET, never the submit burst.
        """
        return ((self.pm_mult_enabled and self.pm_news_gate)
                or self.catalyst_veto_enabled)

    def _get_pm_mult(self, symbol: str) -> float:
        """Premarket dollar-volume sizing mult for a pick (2026-07-04).

        Lazily batch-fetches premarket 1-min bars (4:00-9:29 ET) for ALL
        current candidates once per day on first use — one API call.
        Fail-open: fetch failure or no premarket prints → 1.0 + WARNING
        (never blocks or blindly boosts a trade).
        """
        if not self.pm_mult_enabled:
            return 1.0
        today = datetime.now(timezone.utc).date()
        if self._pm_fetch_done_day != today:
            self._fetch_pm_dollar_vols()
        # SIZING's own news need is the news-gate only (this method is reached
        # only when pm sizing is enabled). The catalyst veto's independent news
        # need is served by _maybe_prefetch_pm via _news_fetch_needed() — NOT
        # here — so news sizing with the gate off never triggers a fetch.
        if self.pm_news_gate and self._news_fetch_done_day != today:
            self._fetch_news_flags()
        pm = self._pm_dollar_vols.get(symbol)
        has_news_raw = self._get_has_news(symbol) if self.pm_news_gate else None
        # Deliberate class rule (2026-07-11): news counts only for
        # identified common stocks — wrappers have no company events and
        # their newsy days are the crowding cell (negative all 3 eras).
        cls = self._classify_symbol(symbol) if has_news_raw else CLASS_UNKNOWN
        has_news = effective_has_news(has_news_raw, cls) \
            if self.pm_news_gate else None
        mult = pm_size_multiplier(
            pm, self.pm_mult_high_cut, self.pm_mult_high,
            has_news=has_news, high_mult_news=self.pm_mult_high_news,
            news_gate=self.pm_news_gate)
        if mult != 1.0:
            logger.info(
                f"[ORB] PM MULT: {symbol} premarket ${pm:,.0f} > "
                f"${self.pm_mult_high_cut:,.0f}, news={has_news} "
                f"class={cls} — sizing x{mult}")
        elif has_news_raw and has_news is False:
            logger.info(
                f"[ORB] PM MULT: {symbol} newsy but class={cls} — news "
                f"boost structurally out of scope (deliberate wrapper rule)")
        elif pm is None:
            logger.warning(
                f"[ORB] PM MULT: {symbol} premarket volume unavailable — "
                f"fail-open x1.0")
        elif (self.pm_news_gate and has_news is None
              and pm > self.pm_mult_high_cut):
            logger.warning(
                f"[ORB] PM MULT: {symbol} above PM$ cut but news "
                f"UNAVAILABLE — fail-open, no news boost (x{mult})")
        return mult

    def _get_rvol_tilt_mult(self, cand: CandidateState, pool: str = 'production'):
        """Resolve the sizing.rvol_tilt RAW (pre-cap) multiplier + tercile.

        Disabled (default), or `pool` absent from `applies_to`, returns
        (1.0, None) — byte-identical no-op, same fail-open convention as
        _get_pm_mult. The cap clamp against adaptive_mult/pm_mult happens
        inside OrbTradePlanner.build(), not here (this method does not know
        the other multipliers yet).
        """
        if not self.rvol_tilt_enabled or pool not in self.rvol_tilt_applies_to:
            return 1.0, None
        try:
            return resolve_rvol_tilt_mult(
                cand.rel_volume_0935, self.rvol_tilt_edges, self.rvol_tilt_mults)
        except Exception as e:
            # Fail-open (mult 1.0 = BT default) but never silent (A4): one
            # WARNING per day with the reason.
            _day = datetime.now(timezone.utc).date().isoformat()
            if getattr(self, '_rvol_tilt_warn_day', None) != _day:
                self._rvol_tilt_warn_day = _day
                logger.warning(f"ORB RVOL tilt: resolve failed for "
                               f"{getattr(cand, 'symbol', '?')} — fail-open x1.0 "
                               f"(further failures today not logged): {e!r}")
            return 1.0, None

    @staticmethod
    def _log_rvol_tilt(symbol: str, rvol: Optional[float], tercile: Optional[str],
                        plan: 'OrbTradePlan') -> None:
        """Post-hoc-attribute rvol/tercile onto `plan` (pool/pool_gates
        convention — recorded == applied, _save_pending_trade reads via
        getattr) and log the resolved tilt. No-op (no attrs, no log) when
        the hook was inactive/unresolved for this fill (tercile is None).
        """
        plan.rvol_tilt_rvol = rvol
        plan.rvol_tilt_tercile = tercile
        if tercile is None:
            return
        clamp_note = ' (clamped)' if plan.rvol_tilt_clamped else ''
        logger.info(
            f"[ORB] RVOL_TILT {symbol} rvol={rvol:.3f} tercile={tercile} "
            f"mult={plan.rvol_tilt_mult:.2f}{clamp_note}")

    def _classify_symbol(self, symbol: str) -> str:
        """Asset class for the news-gate rule: 'stock' | 'wrapper' |
        'unknown'. Resolution order: cache → lev-family sets / offline
        class map (no I/O) → asset-name API fetch (8s bounded, only for
        symbols the 14K map doesn't know — new listings). Failure →
        'unknown' (not news-boost eligible — never boost blind)."""
        cached = self._asset_class.get(symbol)
        if cached is not None:
            return cached
        # lev-family fast path first (curated sets, zero I/O)
        if classify_asset(symbol, None) == 'wrapper':
            self._asset_class[symbol] = 'wrapper'
            return 'wrapper'
        if self._class_map is None:
            self._class_map = load_class_map()
        cls = self._class_map.get(symbol)
        if cls is None:
            name = None
            if hasattr(self.alpaca, 'get_asset_name'):
                name = self.alpaca.get_asset_name(symbol)
            cls = classify_asset(symbol, name)
            if cls == CLASS_UNKNOWN:
                logger.warning(
                    f"[ORB] CLASS: {symbol} unresolvable (no name) — "
                    f"'unknown', news boost ineligible")
        self._asset_class[symbol] = cls
        return cls

    def _get_has_news(self, symbol: str) -> Optional[bool]:
        """Tri-state news presence for a symbol: True/False, or None when
        the news fetch failed for it (fail-open — no boost)."""
        flags = self._news_flags.get(symbol)
        if flags is None:
            return None
        try:
            return int(flags.get('n_articles') or 0) > 0
        except (TypeError, ValueError, AttributeError) as e:
            logger.warning(
                f"[ORB] NEWS: malformed flags for {symbol} ({e}) — "
                f"treating as unknown (no boost)")
            return None

    def _fetch_news_flags(self) -> None:
        """Batch-fetch premarket news flags for all candidates (2026-07-10).

        Mirrors _fetch_pm_dollar_vols exactly: per-batch merge for late
        universe batches, empty-pool no-stamp, and failure poisoning with
        None (fail-open = no news boost) so a persistent API failure never
        re-blocks the 9:35 submit burst.
        """
        today = datetime.now(timezone.utc).date()
        if self._news_fetch_done_day != today:
            self._news_flags = {}
        syms = [s for s in self.candidates.keys()
                if s not in self._news_flags]
        if not syms:
            if self._news_flags:
                self._news_fetch_done_day = today
            return
        self._news_fetch_done_day = today
        try:
            if hasattr(self.alpaca, 'get_premarket_news_multi'):
                news_map = self.alpaca.get_premarket_news_multi(syms) or {}
                for sym in syms:
                    self._news_flags[sym] = news_map.get(
                        sym, {'n_articles': 0, 'headline': ''})
                n_newsy = sum(
                    1 for s2 in syms
                    if (self._news_flags.get(s2) or {}).get('n_articles', 0))
                logger.info(
                    f"[ORB] NEWS prefetch: batch {n_newsy}/{len(syms)} with "
                    f"premarket news (total covered "
                    f"{sum(1 for v in self._news_flags.values() if v is not None)}"
                    f"/{len(self._news_flags)})")
                # Pre-warm the class rule for newsy symbols (9:31, off the
                # 9:35 hot path) — only they need classification
                for s2 in syms:
                    if (self._news_flags.get(s2) or {}).get('n_articles', 0):
                        self._classify_symbol(s2)
            else:
                logger.warning(
                    "ORB: alpaca client lacks get_premarket_news_multi — "
                    "news gate fail-open (no boost) for today")
                for sym in syms:
                    self._news_flags.setdefault(sym, None)
        except Exception as e:
            logger.warning(
                f"ORB: premarket news fetch failed ({e}) — news gate "
                f"fail-open (no boost) for today")
            for sym in syms:
                self._news_flags.setdefault(sym, None)

    def _fetch_pm_dollar_vols(self) -> None:
        """Batch-fetch premarket dollar volumes for all candidates (once/day).

        2026-07-06 fixes:
        - Uses get_premarket_1min_bars_multi (get_1min_bars_multi clamps to
          the 9:30 session open BY DESIGN for range math, which silently
          starved the PM mult — pm_dollar_vol was None on every symbol).
        - Called EARLY via _maybe_prefetch_pm (any tick >= 9:31 ET) so the
          latency-critical 9:35 submit burst never blocks on this fetch;
          the lazy call inside _get_pm_mult remains as a fallback.
        """
        # 2026-07-07 fix (BEZ/IREZ fail-opens): the universe builds in
        # BATCHES (31 at 9:30:36, +21 at 9:31:43 today) and the old
        # once-per-day fetch missed every late-batch symbol. Fetch only
        # the MISSING symbols and merge, so each batch gets covered.
        today = datetime.now(timezone.utc).date()
        if self._pm_fetch_done_day != today:
            self._pm_dollar_vols = {}
        syms = [s for s in self.candidates.keys()
                if s not in self._pm_dollar_vols]
        if not syms:
            # Do NOT stamp the day on an empty pool: a pre-universe tick
            # would kill PM mult for the whole day (review 2026-07-06).
            if self._pm_dollar_vols:
                self._pm_fetch_done_day = today
            return
        self._pm_fetch_done_day = today
        try:
            if hasattr(self.alpaca, 'get_premarket_1min_bars_multi'):
                bars_map = self.alpaca.get_premarket_1min_bars_multi(syms) or {}
                for sym, b in bars_map.items():
                    self._pm_dollar_vols[sym] = compute_pm_dollar_vol(b)
                for sym in syms:
                    self._pm_dollar_vols.setdefault(sym, None)
                n_batch = sum(1 for s2 in syms if self._pm_dollar_vols.get(s2))
                logger.info(
                    f"[ORB] PM MULT prefetch: batch {n_batch}/{len(syms)} "
                    f"with premarket data (total covered "
                    f"{sum(1 for v in self._pm_dollar_vols.values() if v)}"
                    f"/{len(self._pm_dollar_vols)})")
            else:
                logger.warning(
                    "ORB: alpaca client lacks get_premarket_1min_bars_multi "
                    "— PM mult fail-open at 1.0 for today")
                for sym in syms:
                    self._pm_dollar_vols.setdefault(sym, None)
        except Exception as e:
            logger.warning(
                f"ORB: premarket bars fetch failed ({e}) — PM mult "
                f"fail-open at 1.0 for today")
            # Poison the attempted symbols with None (fail-open) so a
            # persistent API failure doesn't re-trigger this BLOCKING call
            # on every tick in the entry hot path (review 2026-07-07).
            for sym in syms:
                self._pm_dollar_vols.setdefault(sym, None)

    def _maybe_prefetch_pm(self) -> None:
        """Prefetch PM dollar volumes on any tick at/after 9:31 ET so the
        9:35 burst doesn't pay the fetch latency. No-op when disabled,
        already fetched today, or before 9:31.

        The NEWS side also feeds the catalyst veto (2026-07-19 review):
        news_needed below keeps the fetch + 9:33 lag pass alive when the
        veto is on even with pm sizing (or its news gate) disabled —
        otherwise _news_flags would stay empty, _get_has_news would
        return None for everything, and the veto would silently fail
        open into a no-op (accidental behavior; forbidden)."""
        news_needed = self._news_fetch_needed()
        if not self.pm_mult_enabled and not news_needed:
            return
        today = datetime.now(timezone.utc).date()
        cands = set(self.candidates.keys())
        pm_done = ((not self.pm_mult_enabled)
                   or (self._pm_fetch_done_day == today
                       and not (cands - set(self._pm_dollar_vols.keys()))))
        news_done = ((not news_needed)
                     or (self._news_fetch_done_day == today
                         and not (cands - set(self._news_flags.keys()))))
        # 9:33 lag pass still owed? (must not be short-circuited by the
        # fetched-everything early return — review bug 2026-07-10)
        refresh_pending = (news_needed
                           and self._news_fetch_done_day == today
                           and self._news_refresh_done_day != today)
        if pm_done and news_done and not refresh_pending:
            return  # fetched today, no late-batch symbols, refresh done
        now_utc = datetime.now(timezone.utc)
        try:
            from zoneinfo import ZoneInfo
            et = now_utc.astimezone(ZoneInfo('America/New_York'))
        except Exception:
            et = now_utc - timedelta(hours=_et_offset_hours(now_utc))
        if et.time() >= dtime(9, 31):
            if not pm_done:
                self._fetch_pm_dollar_vols()
            if not news_done:
                self._fetch_news_flags()
        # Indexing-lag second pass (2026-07-10 review): Benzinga articles can
        # index minutes after publication; a symbol wrongly flagged no-news at
        # 9:31 would trade UNboosted (worst grid row: -$62K/18mo vs baseline
        # if systematic). One bounded re-fetch at >=9:33 for no-news/failed
        # symbols, UPGRADE-ONLY (an article cannot be untagged), still ahead
        # of the 9:35 submit burst and off its latency-critical path.
        if (news_needed and et.time() >= dtime(9, 33)
                and self._news_fetch_done_day == today
                and self._news_refresh_done_day != today):
            self._news_refresh_done_day = today
            stale = [s for s, f in self._news_flags.items()
                     if f is None or not (f or {}).get('n_articles')]
            if stale:
                try:
                    news_map = self.alpaca.get_premarket_news_multi(stale) or {}
                    n_new = 0
                    for sym in stale:
                        nf = news_map.get(sym)
                        if nf and nf.get('n_articles'):
                            self._news_flags[sym] = nf
                            n_new += 1
                    logger.info(
                        f"[ORB] NEWS refresh (9:33 lag pass): {n_new}/"
                        f"{len(stale)} no-news symbols flipped to newsy")
                except Exception as e:
                    logger.warning(
                        f"ORB: news refresh failed ({e}) — keeping 9:31 flags")
            self._dump_news_snapshot()

    def _dump_news_snapshot(self) -> None:
        """Persist the live news/PM view for the EoD indexing-lag audit
        (2026-07-10). The audit re-queries the news API hours later (fully
        indexed) and diffs against THIS file: any article with a premarket
        created_at that live never saw = a lag event — the failure mode
        that would silently ship the worst sizing row. Fail-soft: a write
        failure only degrades the audit, never trading."""
        try:
            import json as _json
            day = datetime.now(timezone.utc).date().isoformat()
            path = os.path.join(self._news_snapshot_dir,
                                f'orb_news_flags_{day}.json')
            snap = {
                'day': day,
                'written_at_utc': datetime.now(timezone.utc).isoformat(),
                'flags': {s: (None if f is None else int(f.get('n_articles')
                                                         or 0))
                          for s, f in self._news_flags.items()},
                'pm_dollar_vols': {s: v for s, v
                                   in self._pm_dollar_vols.items()},
            }
            with open(path, 'w') as fh:
                _json.dump(snap, fh)
        except Exception as e:
            logger.warning(
                f"ORB: news snapshot write failed ({e}) — EoD lag audit "
                f"will be unavailable for today")

    def _prewarm_anchors(self) -> None:
        """Warm underlying anchors for every candidate ahead of the 9:35
        submit burst so the catalyst veto's cohort computation is pure
        cache lookups (allow_api=False there). 20s budget per tick;
        unwarmed symbols retry next tick — each symbol costs at most ONE
        bounded API name lookup ever (results, including failures, are
        memoized in _anchor_cache / _class_names)."""
        if not self.catalyst_veto_enabled:
            return
        todo = [s for s in self.candidates.keys()
                if s not in self._anchor_cache]
        if not todo:
            return
        import time as _t
        _t0 = _t.monotonic()
        warmed = 0
        for s2 in todo:
            if _t.monotonic() - _t0 > 20.0:
                logger.warning(
                    f"[ORB] anchor pre-warm budget hit "
                    f"({warmed}/{len(todo)} this tick) — rest next tick")
                break
            try:
                self._anchor_for(s2)
            except Exception as e:
                logger.warning(f"[ORB] anchor pre-warm {s2} failed ({e}) "
                               f"— treated as no-anchor")
                self._anchor_cache[s2] = None
            warmed += 1

    def _anchor_for(self, symbol: str,
                    allow_api: bool = True) -> Optional[str]:
        """Underlying-complex anchor for the catalyst veto. Cached per
        symbol; resolves via the class map name (offline) or the asset-
        name API fallback. None = no anchor (index/commodity wrapper or
        unresolvable) -> can never be complex-confirmed.

        allow_api=False (submit-loop path): NEVER hits the network — an
        unwarmed unmapped symbol resolves to None with a WARNING. The
        prefetch pre-warms all candidates so this is a rare fallback."""
        if symbol in self._anchor_cache:
            return self._anchor_cache[symbol]
        if self._class_map is None:
            self._class_map = load_class_map()
        name = self._class_names.get(symbol)
        if name is None:
            if allow_api:
                name = self._load_class_name(symbol)
            else:
                if not self._class_names:
                    self._load_class_names_offline()
                name = self._class_names.get(symbol)
                if name is None:
                    logger.warning(
                        f"[ORB] anchor: {symbol} unwarmed in submit loop "
                        f"— treated as no-anchor (no API in hot path)")
                    self._anchor_cache[symbol] = None
                    return None
        a = underlying_anchor(symbol, name, self._class_map)
        self._anchor_cache[symbol] = a
        return a

    def _load_class_names_offline(self) -> None:
        """One-time load of the class-map CSV's names column (no API)."""
        try:
            import csv as _csv
            from trading.orb_asset_class import DEFAULT_CLASS_MAP
            with open(DEFAULT_CLASS_MAP, newline='') as fh:
                for row in _csv.DictReader(fh):
                    self._class_names[row['symbol']] = row.get('name', '')
        except Exception as e:
            logger.warning(f"[ORB] anchor: class-map names unavailable "
                           f"({e}) — API fallback per symbol")
            self._class_names['__load_failed__'] = ''

    def _load_class_name(self, symbol: str) -> Optional[str]:
        """Asset name for anchor parsing: class-map CSV names first (no
        I/O beyond first load), then the get_asset_name API fallback."""
        if not self._class_names:
            self._load_class_names_offline()
        nm = self._class_names.get(symbol)
        if nm:
            return nm
        if hasattr(self.alpaca, 'get_asset_name'):
            nm = self.alpaca.get_asset_name(symbol)
            self._class_names[symbol] = nm or ''
            return nm
        return None

    @staticmethod
    def _veto_log_tag(record: bool) -> str:
        """Log prefix of a veto line: `[ORB]` for the real (recorded) veto,
        `[ORB PREPLACE] provisional` for the provisional preplace pass."""
        return "[ORB]" if record else "[ORB PREPLACE] provisional"

    @staticmethod
    def _veto_log_tail(record: bool) -> str:
        """Log suffix: only a recorded veto actually consumes the slot."""
        return ", slot left empty (no backfill)" if record else " (provisional, no slot recorded)"

    def _catalyst_veto_reject(
            self, cand: CandidateState,
            cohort_symbols: Optional[Iterable[str]] = None,
            record: bool = True) -> bool:
        """Catalyst-required veto (2026-07-18, owner-approved −$36K):
        newsless-and-alone picks are vetoed; slot consumed, no refill.
        Fail-open on UNKNOWN news (None). Evidence + semantics:
        trading/orb_catalyst_veto.py.

        `cohort_symbols` (PREREG_LIVE_UNION.md): the "alone" cohort count is
        DAY-LEVEL state over `self.candidates` — pooled across production
        AND every add-on pool by default. Per-pool selection must NOT let
        an add-on pool's cohort borrow confirmation from production names
        (or vice versa), so the per-pool chain passes its OWN symbol subset
        here. None (production's call site) preserves prior behaviour
        byte-identically.

        `record=False` (the preplace PROVISIONAL pass): a pure decision — no
        day-level slot/state mutation (`_pdr_vetoed_today`, `plan_submitted`,
        `rejected_reason`); logged under `[ORB PREPLACE]` instead of `[ORB]`.
        """
        if not self.catalyst_veto_enabled:
            return False
        has_news = self._get_has_news(cand.symbol)
        anchor = self._anchor_for(cand.symbol, allow_api=False)
        cohort = anchor_cohort_counts(
            self._anchor_for(s, allow_api=False)
            for s in (cohort_symbols if cohort_symbols is not None
                      else self.candidates.keys()))
        if catalyst_veto_applies(has_news, anchor, cohort,
                                 self.catalyst_min_cohort):
            logger.info(
                f"{self._veto_log_tag(record)} CATALYST VETO: {cand.symbol} "
                f"newsless and alone (anchor={anchor}, cohort="
                f"{cohort.get(anchor, 0) if anchor else 0}) — no catalyst"
                f"{self._veto_log_tail(record)}")
            if record:
                cand.rejected_reason = 'catalyst_veto'
                self._pdr_vetoed_today.add(cand.symbol)   # same slot accounting
                cand.plan_submitted = True
            return True
        return False

    def _pdr_veto_reject(self, cand: CandidateState, record: bool = True) -> bool:
        """PDR veto decision for one SELECTED pick (2026-07-04 ship).

        True -> skip submission; the slot stays EMPTY (no backfill — the
        refill form is toxic, see trading/orb_pdr_veto.py). Fail-open with
        a WARNING when the feature is unavailable: missing prev-day data
        drops the candidate at BT's feature stage, so fail-open cannot
        diverge from BT on any candidate BT actually traded.

        `record=False`: provisional preplace pass, pure decision (see
        `_catalyst_veto_reject`).
        """
        if not self.pdr_veto_enabled:
            return False
        pdr = (cand.features or {}).get('prev_day_range_pct')
        if pdr is None:
            logger.warning(
                f"[ORB] PDR VETO: {cand.symbol} prev_day_range_pct "
                f"unavailable — fail-open (no veto)")
            return False
        if pdr_veto_applies(pdr, self.pdr_veto_min_pct):
            logger.info(
                f"{self._veto_log_tag(record)} PDR VETO: {cand.symbol} prev-day "
                f"range {pdr:.2f}% <= {self.pdr_veto_min_pct:.1f}% — quiet prev day"
                f"{self._veto_log_tail(record)}")
            if not record:
                return True
            # 2026-07-07 fix (IREZ incident): a vetoed pick must CONSUME its
            # daily slot like BT's one-shot top-K. Pre-fix, the slot math
            # (max_keep = cap - open_positions) recounted after an exit and
            # backfilled the NEXT-ranked name across ticks (IREZ entered 94s
            # after BEZ stopped) — the refill form the veto study proved
            # toxic. plan_submitted also stops per-tick rescoring spam.
            cand.rejected_reason = 'pdr_veto'
            self._pdr_vetoed_today.add(cand.symbol)
            cand.plan_submitted = True
            return True
        return False

    def _g1_veto_reject(self, cand: CandidateState, record: bool = True) -> bool:
        """G1 volatility-fingerprint veto for one SELECTED pick (B+ 2026-08-15).

        True -> skip submission; the slot stays EMPTY (no backfill — same
        no-refill invariant as PDR). KEEP iff BOTH return_volatility_20d and
        prev_day_range_pct clear their frozen minimums. Fail-open (keep) when
        rv20 is None/NaN/0.0 (history-too-short marker) or pdr is None/NaN.
        Shared decision math: trading/orb_g1_veto.py (BT parity).
        `record=False`: provisional preplace pass, pure decision.
        """
        if not self.g1_veto_enabled:
            return False
        feats = cand.features or {}
        rv20 = feats.get('return_volatility_20d')
        pdr = feats.get('prev_day_range_pct')
        reason = g1_reject(rv20, pdr, self.g1_rv20_min, self.g1_pdr_min,
                           short_history_veto=self.g1_short_history_veto)
        if reason is None:
            return False
        logger.info(
            f"{self._veto_log_tag(record)} G1 VETO {cand.symbol}: rv={rv20} "
            f"pdr={pdr} — {reason}{self._veto_log_tail(record)}")
        if not record:
            return True
        cand.rejected_reason = 'g1_veto'
        # Consume the daily slot exactly like PDR/catalyst (BT one-shot top-K;
        # the refill form is toxic). plan_submitted stops per-tick rescoring.
        self._pdr_vetoed_today.add(cand.symbol)
        cand.plan_submitted = True
        return True

    def _range_size_veto_reject(self, cand: CandidateState, record: bool = True) -> bool:
        """Opening-range-size veto for one SELECTED pick (2026-09-08).

        True -> skip submission; the slot stays EMPTY (no backfill — the
        refill form is toxic). Fail-open with a WARNING when range_size_pct
        is unavailable. Shared decision: trading/orb_range_size_veto.py.
        `record=False`: provisional preplace pass, pure decision.
        """
        if not self.range_size_veto_enabled:
            return False
        rs = (cand.features or {}).get('range_size_pct')
        if rs is None:
            logger.warning(
                f"[ORB] RANGE-SIZE VETO: {cand.symbol} range_size_pct "
                f"unavailable — fail-open (no veto)")
            return False
        if range_size_veto_applies(rs, self.range_size_veto_min_pct):
            logger.info(
                f"{self._veto_log_tag(record)} RANGE-SIZE VETO: {cand.symbol} "
                f"opening range {float(rs):.3f}% <= "
                f"{self.range_size_veto_min_pct:.3f}% of price — noise trigger"
                f"{self._veto_log_tail(record)}")
            if record:
                cand.rejected_reason = 'range_size_veto'
                self._pdr_vetoed_today.add(cand.symbol)   # consume the slot like PDR/G1
                cand.plan_submitted = True
            return True
        return False

    # Provisional vetoes that depend ONLY on prior-day data (prev_day_range_pct,
    # return_volatility_20d via cand.features). They cannot flip when the
    # opening range arrives, so waiting for the range is pure latency.
    # `range_size_veto` needs the range and `catalyst_veto` depends on the
    # provisional top-K cohort (range-ranked) -> neither is range-independent.
    GRACE_RANGE_INDEPENDENT_VETOES = frozenset({'pdr_veto', 'g1_veto'})

    def _candidate_session_volume(self, symbol: str) -> Optional[int]:
        """Best known lower bound of today's session volume, or None.

        max(cached snapshot daily-bar volume, sum of streamed 1-min bars).
        Both are lower bounds, so the max is the safest figure to exclude on:
        a stale low snapshot cannot hide volume the bar stream already saw.
        None = no volume field available for the symbol (never excluded).
        """
        vols: List[int] = []
        snap = self._snapshot_cache.get(symbol)
        if isinstance(snap, dict) and snap.get('volume') is not None:
            try:
                vols.append(int(snap['volume']))
            except (TypeError, ValueError):
                pass
        bars = self._bar_windows.get(symbol)
        if bars:
            vols.append(sum(int(b.get('volume', 0) or 0) for b in bars))
        return max(vols) if vols else None

    def _grace_skip(self, symbol: str) -> Optional[tuple]:
        """(kind, reason) why the first-rank grace must NOT wait for this
        rangeless name, or None when it is waitable.

        kind 'phantom': session volume below `grace_min_session_volume` (a
        print the BT's adjusted daily bars never see). kind 'veto': a
        range-independent provisional veto from the 09:34:57 pass. kind
        'spread': a fresh cached quote wider than `max_spread_bps` (the
        planner's spread gate would reject the placement). Missing data (no
        volume field / no cached quote) never excludes. Phantom is checked
        first: a phantom stays out of the field entirely, the other two
        keep a provisional stand-in in the final ranking (see
        `_provisional_standins`). Pure: no I/O, no fetch.
        """
        vol = self._candidate_session_volume(symbol)
        if vol is not None and vol < self.grace_min_session_volume:
            return ('phantom',
                    f"session volume {vol} sh < {self.grace_min_session_volume} "
                    f"(phantom print, no bar will consolidate)")
        veto = self._provisional_veto_reason.get(symbol)
        if veto in self.GRACE_RANGE_INDEPENDENT_VETOES:
            return ('veto',
                    f"provisional {veto} (prior-day inputs only; cannot flip "
                    f"when the range arrives)")
        cached = self._spread_quote_cache.get(symbol)
        if cached is not None:
            age = time.time() - cached[0]
            if age <= self.grace_quote_max_age_s and cached[1] > self.max_spread_bps:
                return ('spread',
                        f"cached spread {cached[1]:.0f}bps > {self.max_spread_bps:.0f}bps "
                        f"({age:.0f}s old; placement gate would reject)")
        return None

    def _grace_skip_reason(self, symbol: str) -> Optional[str]:
        """Reason text of `_grace_skip`, or None when the name is waitable."""
        skip = self._grace_skip(symbol)
        return skip[1] if skip else None

    def _provisional_standins(self, symbols_entered_today: Optional[Set[str]] = None,
                              log: bool = False) -> List[CandidateState]:
        """Provisional-state stand-ins for rangeless names that must still
        occupy their slot in the FINAL ranking (2026-10-08, parity fix).

        The BT ranks the full field, and a post-ranking veto / spread reject
        BURNS its top-K slot (no refill, orb_machine_rules.md). A name we no
        longer wait for (range-independent provisional veto or wide cached
        spread) is therefore ranked from the throwaway CandidateState the
        09:34:57 pass built (provisional range, features) while it is STILL
        rangeless; the normal post-ranking vetoes / planner gate then burn the
        slot. Never used for a phantom (BT never sees it), once the real range
        exists (the real candidate wins), after the name was planned/entered,
        or for an order: callers never place a stand-in.

        2026-12-04: also never for a name whose sweep class is
        'short_window_interior_gap' / 'no_open_bar' (the BT drops it, so it burns
        no BT slot); 'short_window_trailing' or an unknown class keeps the stand-in.
        """
        out: List[CandidateState] = []
        entered = symbols_entered_today or set()
        for sym, temp in self._provisional_state.items():
            cand = self.candidates.get(sym)
            if (cand is None or cand.range_data is not None or cand.plan_submitted
                    or temp.range_data is None or sym in self.open_positions
                    or sym in entered
                    or self._symbol_pool.get(sym, 'production') != 'production'):
                continue
            klass = self._sweep_classes_today.get(sym)
            if klass in ('short_window_interior_gap', 'no_open_bar'):
                # The BT has no row for a name without five opening bars: no slot.
                if log:
                    # INFO once per symbol per day (12/07: 42 repeats, one per grace tick); later ticks DEBUG.
                    lvl = logging.DEBUG if sym in self._standin_skip_logged else logging.INFO
                    self._standin_skip_logged.add(sym)
                    logger.log(
                        lvl,
                        f"ORB: GRACE stand-in {sym} not ranked — {klass}: the BT has "
                        f"no row for a name without five opening bars")
                continue
            skip = self._grace_skip(sym)
            if skip is None or skip[0] not in ('veto', 'spread'):
                continue
            if klass is None and log:
                logger.warning(
                    f"ORB: GRACE stand-in {sym} has no sweep class (sweep never ran "
                    f"or its fetch failed) — keeping the stand-in as before")
            if log:
                logger.info(
                    f"ORB: GRACE stand-in {sym} ranks from its 09:34:57 provisional "
                    f"state ({skip[1]}); burns its slot if it lands in the top-K")
            out.append(temp)
        return out

    def _production_rangeless(self, log_skips: bool = False) -> List[str]:
        """WAITABLE symbols in the PRODUCTION pool that have no opening range yet.

        2026-09-28 grace-scope fix: add-on pool candidates (`_symbol_pool`
        tag != 'production', dry-only per PREREG_LIVE_UNION.md) must never
        extend the first-rank grace or block it from clearing — pool field
        completion is irrelevant to whether production picks can be ranked.
        A symbol with no pool tag defaults to 'production' (same default
        `_run_pool_selection` uses), so untagged unit-test candidates are
        unaffected.

        2026-10-08 grace-waitlist fix: names that can never be ranked or
        placed (`_grace_skip_reason`) are not waited on. `log_skips=True`
        emits one INFO line per excluded symbol per day.
        """
        waitable: List[str] = []
        for s, cand in self.candidates.items():
            if cand.range_data is not None \
                    or self._symbol_pool.get(s, 'production') != 'production':
                continue
            reason = self._grace_skip_reason(s)
            if reason is None:
                waitable.append(s)
            elif log_skips and s not in self._grace_skip_logged:
                self._grace_skip_logged.add(s)
                logger.info(f"ORB: GRACE skip {s} — {reason}")
        return waitable

    def _should_defer_first_rank(self) -> bool:
        """First-rank grace gate (2026-07-03 selection-race fix).

        True iff the day's FIRST placement burst should be deferred because
        candidates in the PRODUCTION pool are still rangeless (their
        9:34 bar hadn't consolidated when the sweep ran) AND we are within
        `entry.first_rank_grace_s` seconds after the range end. Callers only
        invoke this when nothing has been placed today — once the first
        burst happens the day's selection is committed.

        2026-07-04 review fix: the rangeless check runs over
        `self.candidates` (the full pool), NEVER a caller-supplied subset.
        The racing path is the WS drain calling
        check_entries(symbols=<ready subset>) — every member of that subset
        has a range by construction, so a subset-scoped check was always
        empty and the gate never fired where it mattered.

        2026-09-28 grace-scope fix: "full pool" means the PRODUCTION pool
        only. Add-on pool candidates (dry-only) are excluded from the
        rangeless count via `_production_rangeless()` — they must never
        defer a live production placement (cell/incident 2026-09-28: an
        8-name add-on-pool rangeless field held the first production
        ranking to the full 25s grace window every day).

        Pre-fix, the 9:35:01 ranking burned all max_concurrent daily slots
        on the ready subset; late-consolidating BT-winners (CRCD +$15.8K
        model 6/30, RGNX 6/22, FABC 6/11, AVEX 6/30) were locked out for
        the day. BT ranks the full field, so this was pure live drift.
        """
        if self.first_rank_grace_s <= 0:
            return False
        if not self._production_rangeless():
            return False
        now_utc = datetime.now(timezone.utc)
        try:
            from zoneinfo import ZoneInfo
            et_now = now_utc.astimezone(ZoneInfo('America/New_York'))
        except Exception:
            et_now = now_utc - timedelta(hours=_et_offset_hours(now_utc))
        range_end_et = (
            datetime.combine(et_now.date(), dtime(9, 30))
            .replace(tzinfo=et_now.tzinfo)
            + timedelta(minutes=int(self.range_minutes))
        )
        grace_end = range_end_et + timedelta(seconds=self.first_rank_grace_s)
        if range_end_et <= et_now < grace_end:
            # Inside the window: re-evaluate with logging so each excluded
            # symbol is reported once (the cheap pre-check above is silent).
            rangeless = self._production_rangeless(log_skips=True)
            if not rangeless:
                return False
            for _s in rangeless:
                if _s not in self._first_rank_grace_waited_on:
                    self._first_rank_grace_waited_on.append(_s)
            # Arm the deferral so the entry drain thread re-evaluates the
            # moment the window ends (or the field completes). Without this
            # the only re-trigger was a fresh bar event — already consumed.
            if self._first_rank_defer_started is None:
                # First deferral of the day — start the measured clock. Kept
                # across re-arms so the tripwire reports the WHOLE wait.
                self._first_rank_defer_started = time.time()
            self._first_rank_defer_active = True
            self._first_rank_grace_end_utc = grace_end.astimezone(timezone.utc)
            logger.info(
                f"ORB: first-rank GRACE — {len(rangeless)} production candidate(s) "
                f"still rangeless ({','.join(rangeless[:6])}"
                f"{'...' if len(rangeless) > 6 else ''}); deferring ranking "
                f"until field completes or {grace_end.strftime('%H:%M:%S')} ET"
            )
            return True
        return False

    def _audit_selection(self, ranked_symbols, top_syms, scored) -> None:
        """Append one JSON line describing this placement-burst's full field.

        Written to logs/orb_selection_audit.jsonl (gitignored runtime data).
        Captures: every scored candidate (composite/quintile/range), the
        post-dedup picks, and which pool candidates were still rangeless —
        the exact evidence that was unrecoverable for the 6/11, 6/22 and
        6/30 missed-winner incidents. Best-effort: never raises.
        """
        try:
            import json as _json
            rangeless = sorted(
                s for s, c in self.candidates.items()
                if c is not None and c.range_data is None
            )
            rec = {
                'ts_utc': datetime.now(timezone.utc).isoformat(),
                'ranked': [
                    {'sym': c.symbol, 'comp': round(float(c.composite), 4),
                     'q': c.quintile}
                    for c in scored
                ],
                'picks': list(top_syms),
                'rangeless_pool': rangeless,
                'open_positions': sorted(self.open_positions.keys()),
                'universe_n': len(self.universe),
            }
            p = _resolve_orb_path(DEFAULT_SELECTION_AUDIT_PATH)
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, 'a', encoding='utf-8') as fh:
                fh.write(_json.dumps(rec, separators=(',', ':')) + '\n')
        except Exception as e:
            logger.debug(f"ORB: selection audit write failed: {e}")

    def _submit_entry(self, plan: OrbTradePlan, path: Optional[str] = None,
                      decision_ts: Optional[float] = None) -> Optional[str]:
        """Submit stop-limit buy bracket for a plan.

        `path` / `decision_ts` are LOG-ONLY (SUBMIT TIMING line): path in production|addon|preplace|
        reconcile_resubmit; decision_ts = epoch of the rank-pass stamp (default: entry of this call).

        On success:
          - Persists pending_new DB trade record
          - Adds OpenPosition with order_id (indicates still pending)
          - Stores order_id on CandidateState for time-stop cancel
          - _process_pending_fills (next tick) transitions to filled state +
            calls stop_monitor.add_watch with lock_arm_at_r / lock_stop_r.

        Returns order_id on success, None on failure.
        """
        if self.dry_run:
            logger.info(
                f"ORB DRY-RUN: would submit {plan.symbol} "
                f"qty={plan.shares} @ stop-limit ${plan.entry_price:.2f} "
                f"(stop={plan.stop_price:.2f}, R=${plan.range_size:.2f})"
            )
            return 'dry-run-' + plan.symbol
        # Account-level halt check (set by the scanner's account-state monitor
        # on margin call / blocked / status-leaves-ACTIVE). Existing positions
        # keep being managed; only NEW entries are refused.
        from trading import system_state as _system_state
        if _system_state.is_account_halted():
            _det = _system_state.get_halt_details()
            logger.warning(
                f"ORB: {plan.symbol} entry refused — account halt active "
                f"(event={_det.get('event_type')}, since {_det.get('halted_at')})"
            )
            return None
        # Safety-net bracket legs (REAL exit is monitored client-side by StopMonitor):
        #   SL: 10% below entry (wide — belt-and-suspenders if StopMonitor WS dies)
        #   TP: 300% of entry (unreachable — ORB has no fixed target; legally must set)
        safety_sl = round(plan.entry_price * (1.0 - self.safety_sl_pct), 2)
        safety_tp = round(plan.entry_price * 3.0, 2)  # unreachable safety-net
        # BT parity: stop triggers at range_high (BT: `if row['high'] > range_high`),
        # limit at range_high × (1 + entry_slip_bps/10000) = plan.entry_price
        # (30bps slippage budget baked in the planner — DO NOT double-apply here).
        stop_trigger = round(plan.range_high, 2)
        limit_price = round(plan.entry_price, 2)

        # Fetch the NBBO at submit BEFORE we decide how to submit. Used for
        # both the buy-stop rejection guard AND entry-slippage telemetry —
        # one quote, two purposes. Done early so the guard can pick the
        # right submission path (marketable / rebump / skip / as-is). Quote
        # fields persist to DB via _save_pending_trade so they survive a
        # restart (previously lost — reconstructed OpenPosition had
        # entry_quote_ask=None after sync_positions).
        _t_enter = time.time()
        path = path or getattr(plan, 'timing_path', None)
        _decision_ts = decision_ts if decision_ts is not None else (
            getattr(plan, 'timing_decision_ts', None) or _t_enter)
        _size_ms = getattr(plan, 'timing_size_ms', None)
        entry_quote_ask: Optional[float] = None
        submit_bid, submit_ask = 0.0, 0.0
        submit_bid_size, submit_ask_size = 0, 0
        _t_quote0 = time.time()
        try:
            quote = self.alpaca.get_latest_quote(plan.symbol) if hasattr(self.alpaca, 'get_latest_quote') else None
            if quote:
                submit_bid = float(quote.get('bid_price', 0.0) or 0.0)
                submit_ask = float(quote.get('ask_price', 0.0) or 0.0)
                submit_bid_size = int(quote.get('bid_size', 0) or 0)
                submit_ask_size = int(quote.get('ask_size', 0) or 0)
                if submit_ask > 0:
                    entry_quote_ask = submit_ask
        except Exception as e:
            logger.debug(f"ORB: get_latest_quote({plan.symbol}) failed at submit: {e}")
        _quote_ms = (time.time() - _t_quote0) * 1000.0

        # Pre-flight buy-stop rejection guard (shared with bull flag via
        # trading/buy_stop_guard.py — parity by construction). Alpaca LIVE
        # rejects buy stop-limit with stop_price <= ask. The guard returns
        # one of: SUBMIT_AS_IS, MARKETABLE_LIMIT, REBUMP_STOP, SKIP.
        # 2026-05-18 ORB rejections (BTCZ/YSS/BMNZ) all match this pattern.
        _guard_cfg = self._buy_stop_guard_cfg or {}
        _guard_enabled = _guard_cfg.get('enabled', True)
        _rebump_buffer = _guard_cfg.get('rebump_buffer', 0.02)
        if _guard_enabled:
            decision = evaluate_buy_stop(
                bid=submit_bid, ask=submit_ask,
                stop_price=stop_trigger, limit_price=limit_price,
                rebump_buffer=_rebump_buffer,
            )
        else:
            decision = BuyStopDecision(
                action=BuyStopAction.SUBMIT_AS_IS,
                reason="guard disabled by config",
            )

        # client_order_id (owner 2026-10-01, "be clear on its trades"): add-on
        # pool entries carry the orb-<pool_id>- prefix so every pool fill is
        # traceable back to its pool from the order itself. Production stays
        # on its CURRENT behaviour — unchanged on purpose: plan.pool_id is
        # 'production' for production plans, so coid is None and every
        # submit_*order call below only sends client_order_id when truthy.
        _pool_id_tag = getattr(plan, 'pool_id', 'production')
        coid = (f"orb-{_pool_id_tag}-{plan.symbol}-{int(time.time() * 1000)}"[:48]
                if _pool_id_tag and _pool_id_tag != 'production' else None)

        _http_start = time.time()
        _http_end = _http_start
        try:
            if decision.action == BuyStopAction.MARKETABLE_LIMIT:
                logger.info(
                    f"ORB: {plan.symbol} STOP ALREADY TRIGGERED "
                    f"({decision.reason}) — submitting as marketable "
                    f"LIMIT-BRACKET @ ${limit_price:.2f} (SL ${safety_sl:.2f}, "
                    f"TP ${safety_tp:.2f}) to avoid Alpaca live rejection"
                )
                result = self.alpaca.submit_bracket_order(
                    symbol=plan.symbol,
                    qty=plan.shares,
                    side='buy',
                    limit_price=limit_price,
                    tp_price=safety_tp,
                    sl_price=safety_sl,
                    client_order_id=coid,
                )
            elif decision.action == BuyStopAction.SKIP:
                logger.warning(
                    f"ORB: {plan.symbol} ENTRY SKIPPED — {decision.reason}. "
                    f"Not chasing."
                )
                return None
            elif decision.action == BuyStopAction.REBUMP_STOP:
                _new_stop = decision.new_stop_price
                logger.info(
                    f"ORB: {plan.symbol} STOP STRADDLED BY SPREAD "
                    f"({decision.reason}) — limit ${limit_price:.2f} unchanged"
                )
                result = self.alpaca.submit_stop_bracket_order(
                    symbol=plan.symbol,
                    qty=plan.shares,
                    side='buy',
                    stop_price=_new_stop,
                    limit_price=limit_price,
                    tp_price=safety_tp,
                    sl_price=safety_sl,
                    client_order_id=coid,
                )
            else:  # SUBMIT_AS_IS
                result = self.alpaca.submit_stop_bracket_order(
                    symbol=plan.symbol,
                    qty=plan.shares,
                    side='buy',
                    stop_price=stop_trigger,
                    limit_price=limit_price,
                    tp_price=safety_tp,
                    sl_price=safety_sl,
                    client_order_id=coid,
                )
            _http_end = time.time()
            if not result:
                logger.error(f"ORB: {plan.symbol} alpaca submit returned empty")
                return None
            order_id = result.get('id') or ''
            self._log_submit_timing(plan, result, _decision_ts, _http_start, _http_end,
                                    path, _quote_ms, _size_ms)
            # 2026-06-09 (FABC fix): extract bracket leg IDs so StopMonitor's
            # BRANCH_SL_LEG_RACE recovery path can query the SL leg fill.
            # alpaca_client.submit_bracket_order now returns 'legs' list
            # (mirroring get_order's leg shape). Pick TP by limit_price,
            # SL by stop_price.
            _legs = result.get('legs') or []
            tp_leg_id = next(
                (str(leg.get('id', '')) for leg in _legs
                 if leg.get('limit_price') is not None and leg.get('side') == 'sell'),
                '',
            )
            sl_leg_id = next(
                (str(leg.get('id', '')) for leg in _legs
                 if leg.get('stop_price') is not None and leg.get('side') == 'sell'),
                '',
            )
            if _legs and not (tp_leg_id and sl_leg_id):
                logger.warning(
                    f"ORB: {plan.symbol} bracket leg extraction incomplete "
                    f"(tp={bool(tp_leg_id)}, sl={bool(sl_leg_id)}, "
                    f"n_legs={len(_legs)}) — SL race recovery degraded"
                )
        except Exception as e:
            logger.error(f"ORB: {plan.symbol} submit_entry failed: {e}")
            return None

        # Winner stack: ATR14 is T-1 data — computable at submit time. The
        # floored stop itself anchors on the ACTUAL fill in _confirm_fill
        # (P1-3); we compute + persist the ATR input here so the EoD drift
        # check can recompute the floor from recorded inputs.
        _atr14 = (self._atr14_for(plan.symbol)
                  if getattr(self, 'atr_floor_enabled', False) else None)

        # Single submit_time used for both DB persistence AND the in-memory position.
        # This ensures sync_positions on restart can recover the exact original
        # submit time from DB (vs the prior bug where rehydration used now()).
        submit_time = datetime.now(timezone.utc)
        trade_id = self._save_pending_trade(
            plan, order_id,
            submit_time=submit_time,
            submit_bid=submit_bid, submit_ask=submit_ask,
            submit_bid_size=submit_bid_size, submit_ask_size=submit_ask_size,
            atr14=_atr14,
        )
        if trade_id is None:
            # Order was accepted by Alpaca but we failed to persist tracking.
            # Operator must decide: cancel the orphan order or manually record.
            self._notify_error(
                f"{plan.symbol}: DB save failed AFTER Alpaca accepted order "
                f"{order_id}. Order is LIVE on Alpaca but ORB engine will not "
                f"track it. CANCEL MANUALLY or insert DB row before next fill."
            )
            return None

        # Fill-rate telemetry
        self.daily_n_placed += 1

        # Track pending position (cleared once fill confirmed in _process_pending_fills)

        # Range end for breakout-bar keying (2026-07-03 fix): derived from the
        # candidate's range_data, which was computed at range-completion time
        # from a df that HAD the 9:30 anchor (WS-early or backfill). Entries
        # gate at 10:00 ET, so any entered position's range is true-anchored.
        _range_end_ts = None
        _cand = self.candidates.get(plan.symbol)
        if _cand is not None and _cand.range_data is not None:
            try:
                _rst = _cand.range_data.range_start_ts
                if _rst is not None:
                    _range_end_ts = (pd.Timestamp(_rst).tz_localize('UTC')
                                     if pd.Timestamp(_rst).tzinfo is None
                                     else pd.Timestamp(_rst)) \
                        + timedelta(minutes=self.range_minutes)
            except Exception as e:
                logger.warning(
                    f"ORB: {plan.symbol} range_end_ts derivation failed ({e}) — "
                    f"breakout-bar keying will use window-anchor fallback"
                )

        self.open_positions[plan.symbol] = OpenPosition(
            symbol=plan.symbol,
            entry_price=plan.entry_price,  # placeholder — overwritten on fill
            stop_price=plan.stop_price,
            shares=plan.shares,
            trade_id=trade_id,
            order_id=order_id,
            entry_time=submit_time,
            range_high=plan.range_high,
            range_low=plan.range_low,
            lock_arm_at_r=plan.lock_arm_at_r,
            lock_stop_r=plan.lock_stop_r,
            composite_score=plan.composite_score,
            quintile=plan.quintile,
            bar_close_price=plan.range_high,
            order_submitted_at=submit_time,
            entry_quote_ask=entry_quote_ask,
            range_end_ts=_range_end_ts,
            tp_leg_id=tp_leg_id,
            sl_leg_id=sl_leg_id,
            atr14=_atr14,
            pool_id=getattr(plan, 'pool_id', 'production'),
            pool_exit=getattr(plan, 'pool_exit', {}) or {},
            add_on_cfg=getattr(plan, 'add_on_cfg', {}) or {},
        )
        # Track on CandidateState too for clean time-stop cancellation
        cand = _cand
        if cand is not None:
            cand.order_id = order_id
            cand.order_submitted_at = submit_time

        # Start passive quote watch for entry microstructure (bid/ask/depth/OFI).
        # Harmless if already watched; safe no-op if StopMonitor is None.
        if self.stop_monitor is not None:
            try:
                self.stop_monitor.add_quote_watch(
                    plan.symbol,
                    submit_bid=submit_bid, submit_ask=submit_ask,
                    submit_bid_size=submit_bid_size, submit_ask_size=submit_ask_size,
                )
            except Exception as e:
                logger.debug(f"ORB: add_quote_watch({plan.symbol}) failed: {e}")

        if self.notify_on_entry and self.notifier:
            # Add-on picks (owner 2026-10-01, "be clear on its trades") carry
            # the pool id itself, not a generic '+' marker, so every pool's
            # Telegram line is unmistakable from the first fill. Production
            # plans never set a non-'production' .pool -> unchanged prefix.
            _pool_tag = getattr(plan, 'pool', 'production')
            _prefix = (f"[ORB {getattr(plan, 'pool_id', _pool_tag)}]"
                       if _pool_tag != 'production' else self.tg_prefix)
            self._notify(
                f"{_prefix} ENTRY SUBMITTED {plan.symbol} x{plan.shares} "
                f"@ stop-limit ${plan.entry_price:.2f} (stop ${plan.stop_price:.2f}, "
                f"{plan.quintile} mult={plan.adaptive_mult:.2f}x, "
                f"composite={plan.composite_score:+.2f})"
            )
        logger.info(
            f"ORB ENTRY SUBMITTED: {plan.symbol} order={order_id} "
            f"qty={plan.shares} entry=${plan.entry_price:.2f} "
            f"stop=${plan.stop_price:.2f} trade_id={trade_id}"
        )
        return order_id

    def _process_pending_fills(self) -> None:
        """For each open position with non-empty order_id (pending), poll order
        status; on fill, update DB + add StopMonitor watch.

        Matches MACD wave pattern (trading/macd_wave_engine.py:1400+). Uses
        OrderStreamWatcher fast path when available, falls back to REST.
        """
        for sym, pos in list(self.open_positions.items()):
            if not pos.order_id:
                continue  # already filled
            try:
                order_status = None
                if self.order_stream is not None:
                    order_status = self.order_stream.get_status(pos.order_id)
                if order_status is None:
                    # First few seconds post-submit: OrderStream may be empty.
                    # After 5s, always fall back to REST.
                    age_s = (datetime.now(timezone.utc) - pos.entry_time).total_seconds()
                    if age_s >= 5.0 or self.order_stream is None:
                        try:
                            order_status = self.alpaca.get_order(pos.order_id)
                        except Exception as e:
                            logger.debug(f"ORB: get_order({pos.order_id}) failed: {e}")
                            continue
                    else:
                        continue
                if order_status is None:
                    continue
                status = order_status.get('status', '') if isinstance(order_status, dict) \
                         else getattr(order_status, 'status', '')
                status = str(status).lower()

                if status == 'filled':
                    self._confirm_fill(pos, order_status)
                elif status == 'partially_filled':
                    # FABC 2026-06-09 fix: previously this branch accepted
                    # the FIRST observed partial as terminal and called
                    # _confirm_fill, which clears pos.order_id → polling
                    # stops → subsequent partials (and the final 'filled'
                    # transition) were never recorded. FABC ordered 3,188 sh
                    # in a multi-fill sequence (~1438 → 3188 within seconds);
                    # pre-fix engine recorded shares=1438 and reported a
                    # $561 loss while the broker filled all 3,188 and the
                    # real account loss was $1,243.
                    #
                    # New behavior (mirrors bull-flag's _manage_pending_orders
                    # at trading/trading_engine.py): on partial, just log and
                    # keep polling. Terminal 'filled' status drives the
                    # _confirm_fill below. The stall-timeout branch above
                    # is a safety net for orders the broker never marks
                    # 'filled' (rare; we still capture the observed qty).
                    # AAOZ 2026-10-07: the requested size is the engine's own
                    # record (pos.shares), NEVER the payload - the order-stream
                    # payload has no 'qty' key, which made this branch compute
                    # "remaining 0 sh" and skip the cancel.
                    _filled_int = self._payload_filled_int(order_status)
                    _req_int = int(pos.shares)
                    now_utc = datetime.now(timezone.utc)
                    if pos.first_partial_at is None:
                        pos.first_partial_at = now_utc
                        self._warn_payload_qty_mismatch(sym, pos, order_status)
                        logger.info(
                            f"ORB: {sym} partial — filled {_filled_int}/"
                            f"{_req_int} sh, continuing to poll (stall-"
                            f"timeout={self.partial_fill_stall_seconds_max}s)"
                        )
                    elif _filled_int > pos.last_observed_filled_qty:
                        # Progress — re-log so we have telemetry on multi-bar
                        # fills without spamming on flat polls.
                        logger.info(
                            f"ORB: {sym} partial fill progress — "
                            f"{pos.last_observed_filled_qty} → {_filled_int}"
                            f"/{_req_int} sh"
                        )
                    pos.last_observed_filled_qty = max(
                        pos.last_observed_filled_qty, _filled_int
                    )
                    # Stall timeout: broker reported partials but never
                    # transitioned to terminal 'filled'. Cancel remainder +
                    # accept observed qty. _confirm_fill writes the actual
                    # filled qty (the order_status payload at this point
                    # carries the latest broker-reported fill).
                    elapsed = (now_utc - pos.first_partial_at).total_seconds()
                    if elapsed > self.partial_fill_stall_seconds_max:
                        self._handle_partial_fill_stall(
                            sym, pos, order_status, _filled_int, elapsed
                        )
                elif status in ('canceled', 'cancelled', 'expired', 'rejected',
                                 'done_for_day', 'suspended'):
                    # 2026-07-04 review fix: since the FABC partial-fill fix,
                    # order_id stays set during partials — so a broker-side
                    # cancel/expiry CAN now carry filled_qty > 0. Those shares
                    # are held; dropping tracking would leave them unmanaged
                    # (no watch, no open DB row). Route through _confirm_fill.
                    try:
                        _fq = int(order_status.get('filled_qty', 0) or 0)                             if isinstance(order_status, dict)                             else int(getattr(order_status, 'filled_qty', 0) or 0)
                    except (TypeError, ValueError):
                        _fq = 0
                    if _fq > 0:
                        logger.warning(
                            f"ORB: {sym} order {pos.order_id} terminal "
                            f"'{status}' WITH {_fq} sh filled — confirming "
                            f"partial as final position (not dropping)"
                        )
                        self._confirm_fill(pos, order_status)
                        continue
                    logger.warning(
                        f"ORB: {sym} order {pos.order_id} terminal status '{status}' — "
                        f"clearing tracking"
                    )
                    self.open_positions.pop(sym, None)
                    cand = self.candidates.get(sym)
                    if cand:
                        cand.rejected_reason = f'order_{status}'
                        cand.order_id = None
                    try:
                        self.db.update_trade(pos.trade_id, {'order_status': status})
                    except Exception:
                        pass
                elif pos.stall_cancel_sent_at is not None:
                    # AAOZ 2026-10-07: a stall-cancel is outstanding and the
                    # order is neither partially_filled nor terminal
                    # (pending_cancel / accepted): keep waiting for the cancel
                    # ack, escalate to ERROR once the stall timeout is spent.
                    self._handle_partial_fill_stall(
                        sym, pos, order_status,
                        self._payload_filled_int(order_status),
                        (datetime.now(timezone.utc) - pos.first_partial_at)
                        .total_seconds() if pos.first_partial_at else 0.0,
                    )
                # else: pending_new / accepted / new / pending_cancel → keep polling
            except Exception as e:
                logger.error(f"ORB: _process_pending_fills({sym}) error: {e}")

    @staticmethod
    def _payload_filled_int(order_status) -> int:
        """Filled share count from an order-status payload (dict or object);
        0 when absent or unparseable."""
        raw = order_status.get('filled_qty', 0) if isinstance(order_status, dict) \
            else getattr(order_status, 'filled_qty', 0)
        try:
            return int(raw) if raw else 0
        except (ValueError, TypeError):
            return 0

    def _warn_payload_qty_mismatch(self, sym: str, pos: OpenPosition,
                                   order_status) -> None:
        """WARNING when the payload carries a requested qty that differs from
        the engine's own record (pos.shares). The order-stream payload has no
        'qty' key (nothing to compare); the REST payload does. pos.shares
        always wins - the payload is only a cross-check."""
        raw = order_status.get('qty') if isinstance(order_status, dict) \
            else getattr(order_status, 'qty', None)
        if not raw:
            return
        try:
            payload_qty = int(float(raw))
        except (ValueError, TypeError):
            return
        if payload_qty != int(pos.shares):
            logger.warning(
                f"ORB: {sym} qty mismatch — engine submitted {pos.shares} sh "
                f"but the order payload reports qty={payload_qty}; using the "
                f"engine record for the stall remainder"
            )

    def _handle_partial_fill_stall(self, sym: str, pos: OpenPosition,
                                   order_status, filled_int: int,
                                   elapsed: float) -> None:
        """Partial-fill stall (AAOZ 2026-10-07): cancel the REAL remainder
        (pos.shares - filled), CONFIRM the cancel by re-fetching the parent
        order, and only then confirm the fill qty from that freshest payload.

        Confirm statuses: canceled / expired / filled / done_for_day. While the
        re-fetch still shows the order live the position is NOT confirmed (it
        could keep growing outside the StopMonitor watch) - the next tick polls
        again. If no confirmation arrives within partial_fill_stall_seconds_max
        of the first cancel attempt: ERROR, then confirm the observed qty from
        the freshest payload so the shares already held get a stop (the
        sync_positions orphan-detect sweep is the backstop for any growth).
        A raised cancel is retried on the next tick; remainder == 0 sends no
        cancel and confirms straight from the re-fetch.
        """
        now_utc = datetime.now(timezone.utc)
        first_attempt = pos.stall_cancel_sent_at is None
        remaining = max(int(pos.shares) - filled_int, 0)
        if first_attempt:
            self._warn_payload_qty_mismatch(sym, pos, order_status)
            logger.warning(
                f"ORB: {sym} partial-fill stall — "
                f"{filled_int}/{pos.shares} sh after {elapsed:.0f}s; "
                f"cancelling remaining {remaining} sh + "
                f"accepting observed qty as final"
            )
        if remaining > 0 and (pos.sl_leg_id or pos.tp_leg_id):
            pos.legs_replace_pending = True
        if remaining > 0 and pos.order_id:
            if first_attempt:
                pos.stall_cancel_sent_at = now_utc
            if not pos.stall_cancel_acked:
                try:
                    self.alpaca.cancel_order(pos.order_id)
                    pos.stall_cancel_acked = True
                except Exception as e:
                    logger.error(
                        f"ORB: {sym} stall-cancel FAILED: {e} — "
                        f"position may continue growing; retrying next tick, "
                        f"sync_positions orphan-detect is the only backstop"
                    )
        # 2026-07-04 review fix: shares can fill between the poll and the
        # cancel-ack. Confirming from the stale snapshot would leave those
        # shares outside the StopMonitor watch (naked overnight on a gap).
        # Re-fetch and confirm from the freshest payload.
        final_status = order_status
        try:
            refetched = self.alpaca.get_order(pos.order_id)
            if refetched:
                final_status = refetched
        except Exception as e:
            logger.warning(
                f"ORB: {sym} post-cancel re-fetch failed: {e} "
                f"— no cancel confirmation this tick"
            )
            refetched = None
        if remaining == 0:
            self._confirm_fill(pos, final_status)
            return
        fstatus = str(final_status.get('status', '') if isinstance(final_status, dict)
                      else getattr(final_status, 'status', '')).lower()
        if refetched and fstatus in ('canceled', 'cancelled', 'expired',
                                     'filled', 'done_for_day'):
            self._confirm_fill(pos, final_status)
            return
        since_cancel = (now_utc - pos.stall_cancel_sent_at).total_seconds()
        if since_cancel > self.partial_fill_stall_seconds_max:
            logger.error(
                f"ORB: {sym} stall cancel NOT confirmed after "
                f"{since_cancel:.0f}s (order {pos.order_id} status "
                f"'{fstatus or 'unknown'}', {self._payload_filled_int(final_status)}"
                f"/{pos.shares} sh filled) — confirming the observed qty so it "
                f"gets a stop; the live remainder may still fill, "
                f"sync_positions orphan-detect is the backstop"
            )
            self._confirm_fill(pos, final_status)

    _DEAD_LEG_STATUSES = ('canceled', 'cancelled', 'expired', 'rejected', 'replaced')

    def _replace_dead_bracket_legs(self, pos: 'OpenPosition', order_status) -> None:
        """2026-10-27 (LABX): a partial-fill stall cancels the PARENT and Alpaca
        cancels the whole bracket with it, leaving the filled shares with no
        broker-side exit. Read both legs via REST; when any is dead, rest ONE
        fresh OCO (SL at `pos.stop_price`, i.e. the ATR-floored stop; TP at the
        bracket's TP price) for the FILLED qty, repoint pos.sl_leg_id /
        pos.tp_leg_id and persist them (pattern_data.replacement_oco). Surviving
        legs are cancelled first (a live leg would reserve the shares and make
        the OCO reject). OCO failure = ERROR once and EMPTY leg ids, so
        StopMonitor uses its cancel-and-place path instead of a dead id."""
        pos.legs_replace_pending = False
        sym = pos.symbol
        old = {'sl_leg_id': pos.sl_leg_id, 'tp_leg_id': pos.tp_leg_id}
        status = {}
        for attr, leg_id in old.items():
            if not leg_id:
                continue
            try:
                got = self.alpaca.get_order(leg_id) or {}
                status[attr] = str(got.get('status', '')).lower()
            except Exception as e:
                logger.warning(f"ORB: {sym} {attr} {leg_id[:8]} status read failed: {e} — treated as unknown (not dead)")
                status[attr] = 'unknown'
        dead = [a for a, st in status.items() if st in self._DEAD_LEG_STATUSES]
        if not dead:
            return
        tp_price = None
        legs = (order_status.get('legs') if isinstance(order_status, dict)
                else getattr(order_status, 'legs', None)) or []
        for leg in legs:
            lp = leg.get('limit_price') if isinstance(leg, dict) else getattr(leg, 'limit_price', None)
            if lp and float(lp) > 0:
                tp_price = round(float(lp), 2)
                break
        if tp_price is None:
            tp_price = round(pos.entry_price * 3.0, 2)
            logger.warning(f"ORB: {sym} bracket TP price not in the parent payload — using entry x3 = ${tp_price:.2f}")
        for attr, st in status.items():
            if st not in self._DEAD_LEG_STATUSES and st != 'unknown':
                try:
                    self.alpaca.cancel_order(old[attr])
                except Exception as e:
                    logger.warning(f"ORB: {sym} could not cancel surviving {attr} {old[attr][:8]} before the OCO: {e}")
        try:
            oco = self.alpaca.submit_oco_sell_order(
                symbol=sym, qty=int(pos.shares), limit_price=tp_price,
                stop_price=round(pos.stop_price, 2))
            tp_id = str((oco or {}).get('id') or '')
            stops = [l for l in ((oco or {}).get('legs') or []) if l.get('type') == 'stop']
            sl_id = str(stops[0]['id']) if len(stops) == 1 else ''
            if not tp_id or not sl_id:
                raise RuntimeError(f"OCO response without usable leg ids (parent={tp_id or 'none'}, stop legs={len(stops)})")
        except Exception as e:
            pos.sl_leg_id = ''
            pos.tp_leg_id = ''
            logger.error(f"ORB: {sym} NAKED POSITION — bracket legs cancelled with the parent and the replacement OCO "
                         f"for {pos.shares} sh FAILED: {e} — watch registered with empty leg ids (StopMonitor cancel-and-place path)")
            return
        pos.sl_leg_id, pos.tp_leg_id = sl_id, tp_id
        logger.info(f"ORB: {sym} bracket legs cancelled with the parent — replaced with OCO "
                    f"sl={sl_id[:8]} tp={tp_id[:8]} for {pos.shares} sh")
        try:
            import json as _json
            existing = self.db.get_trade_by_id(pos.trade_id)
            pdata = {}
            if existing and existing.get('pattern_data'):
                raw = existing['pattern_data']
                pdata = _json.loads(raw) if isinstance(raw, str) else (raw or {})
            pdata['replacement_oco'] = {'sl_leg_id': sl_id, 'tp_leg_id': tp_id, 'qty': int(pos.shares)}
            self.db.update_trade(pos.trade_id, {'pattern_data': _json.dumps(pdata)})
        except Exception as e:
            logger.warning(f"ORB: {sym} replacement-OCO leg ids not persisted ({e}) — live OCO unaffected")

    def _confirm_fill(self, pos: OpenPosition, order_status) -> None:
        """Transition a pending OpenPosition to filled + arm StopMonitor watch."""
        if isinstance(order_status, dict):
            fill_price = order_status.get('filled_avg_price') or order_status.get('fill_price')
            filled_qty = order_status.get('filled_qty', pos.shares)
        else:
            fill_price = getattr(order_status, 'filled_avg_price', None)
            filled_qty = getattr(order_status, 'filled_qty', pos.shares)

        fill_price = float(fill_price) if fill_price else pos.entry_price
        try:
            shares = int(filled_qty) if filled_qty else pos.shares
        except (TypeError, ValueError):
            shares = pos.shares
        # 2026-05-08 fix: prefer Alpaca's actual filled_at timestamp instead
        # of NOW(). Pre-fix, polling-based fill confirmation (after restart)
        # wrote sync-time as filled_at, clobbering real fill times by minutes
        # to hours (ASTX 5/6 was -5h50m off; OKLS 5/7 was -13min off).
        if isinstance(order_status, dict):
            alp_fill_at = order_status.get('filled_at')
        else:
            alp_fill_at = getattr(order_status, 'filled_at', None)
        if alp_fill_at is not None:
            try:
                if isinstance(alp_fill_at, str):
                    from dateutil.parser import isoparse as _iso
                    alp_fill_at = _iso(alp_fill_at)
                if alp_fill_at.tzinfo is None:
                    alp_fill_at = alp_fill_at.replace(tzinfo=timezone.utc)
                fill_at = alp_fill_at
            except Exception:
                fill_at = datetime.now(timezone.utc)
        else:
            fill_at = datetime.now(timezone.utc)

        pos.entry_price = fill_price
        pos.shares = shares
        pos.entry_time = fill_at
        pos.order_id = ''  # cleared = filled
        # Touchgo breakout bar (Rule M / Rule D reference). See _evaluate_touchgo.
        if self.touchgo_cfg.breakout_bar_source == 'fill':
            # Legacy rollback path: minute-floor of the fill time (pre-2026-06).
            pos.breakout_bar_ts = fill_at.replace(second=0, microsecond=0)
        elif pos.breakout_bar_ts is None:
            # Market mode (BT-parity, default): the breakout bar is normally
            # captured during the pending phase by _ensure_breakout_bar_ts. If a
            # very fast fill beat the first post-fill bar event, best-effort from
            # the rolling window now; _ingest_bars sets it on the next event
            # otherwise. If neither resolves it, touchgo stays inert for this
            # position (logged in _ensure path) — acceptable for a stale entry.
            window = self._bar_windows.get(pos.symbol)
            if window:
                try:
                    bb = self._market_breakout_bar_ts(
                        pd.DataFrame(window), pos.range_high
                    )
                    if bb is not None:
                        pos.breakout_bar_ts = bb
                except Exception as e:
                    logger.warning(
                        f"ORB: breakout-bar capture at fill failed for {pos.symbol}: {e}"
                    )
        pos.rule_m_evaluated = False
        pos.rule_d_evaluated = False
        # Fill-rate telemetry
        self.daily_n_filled += 1

        # Winner stack — SZ1 ATR stop-floor (2026-08-22). Anchored on the
        # ACTUAL FILL price (deliberate BT deviation, review P1-3 — BT
        # anchors on its modeled entry). The floored stop becomes THE stop:
        # written to pos.stop_price, the StopMonitor watch below, and BOTH
        # stop_loss_price + real_stop_loss_price in the DB (P0-4 — restart
        # rehydration reads stop_loss_price, so a restart can never silently
        # revert the stop to range_low). Flag off => untouched legacy path.
        floor_status = None
        if getattr(self, 'atr_floor_enabled', False):
            _atr = pos.atr14 if pos.atr14 is not None \
                else self._atr14_for(pos.symbol)
            _base_stop = pos.stop_price   # plan stop = range_low
            _new_stop, floor_status = floored_stop(
                _base_stop, fill_price, _atr, self.atr_floor_k)
            _new_stop = round(_new_stop, 4)
            _log = (logger.warning
                    if floor_status in ('no_atr', 'degenerate') else logger.info)
            _log(
                f"[ORB] ATR FLOOR {pos.symbol}: range_low={_base_stop:.4f} "
                f"atr14={_atr if _atr is None else round(_atr, 4)} "
                f"k={self.atr_floor_k} entry={fill_price:.4f} "
                f"floored_stop={_new_stop:.4f} ({floor_status})"
            )
            pos.stop_price = _new_stop

        # Risk-per-share recomputed from ACTUAL fill
        risk_per_share = max(pos.entry_price - pos.stop_price, 0.0)

        # DB update — include entry slippage attribution (parity with bull flag + MACD wave).
        # 2026-06-05 fix: also persist the ACTUAL filled qty. Without this,
        # `shares` in the DB stays as the original order qty (e.g., RPGL 6-04
        # showed shares=3596 in the DB but only 1 share actually filled), and
        # any downstream notional/exposure query computed off `shares` is wrong.
        # Both `shares` and `filled_qty` get the actual filled count — the
        # original order qty is recoverable from Alpaca order history if needed.
        fill_update: Dict[str, object] = {
            'order_status': 'filled',
            'fill_price': fill_price,
            'filled_at': fill_at,
            'order_filled_at': fill_at,
            'shares': shares,
            'filled_qty': shares,
        }
        if getattr(self, 'atr_floor_enabled', False):
            # P0-4: BOTH columns get the (possibly floored) stop so restart
            # rehydration (reads stop_loss_price) and the EoD drift check
            # (reads real_stop_loss_price) see the stop actually monitored.
            fill_update['stop_loss_price'] = pos.stop_price
            fill_update['real_stop_loss_price'] = pos.stop_price
        if pos.order_submitted_at is not None:
            fill_update['order_submitted_at'] = pos.order_submitted_at
            try:
                fill_update['submit_to_fill_ms'] = int(
                    (fill_at - pos.order_submitted_at).total_seconds() * 1000
                )
            except (TypeError, ValueError) as e:
                logger.debug(f"ORB: submit_to_fill_ms skip ({e})")
        if pos.bar_close_price and pos.bar_close_price > 0:
            fill_update['bar_close_price'] = pos.bar_close_price
            fill_update['drift_bar_to_fill_bps'] = (
                (fill_price - pos.bar_close_price) / pos.bar_close_price * 10000.0
            )
        if pos.entry_quote_ask and pos.entry_quote_ask > 0:
            fill_update['drift_ask_to_fill_bps'] = (
                (fill_price - pos.entry_quote_ask) / pos.entry_quote_ask * 10000.0
            )
        # 2026-09-30 fix (ported from HOD's 1b3584f): a restart-triggered
        # reconciliation re-running _confirm_fill on a rehydrated position
        # must never re-stamp an ALREADY-FILLED row's fill_price/filled_at/
        # order_filled_at/filled_qty. Pre-fix, each of AXTL's 7 restarts on
        # 9/29 re-polled Alpaca, got back the (correct) terminal fill, and
        # blindly rewrote these columns — the LAST restart's re-registration
        # (18:09:21) clobbered the true fill time (13:35:07) in trades.db id
        # 382. Guard on the in-memory flag (set True below on first confirm,
        # and at boot rehydration of an already-filled DB row) rather than a
        # DB read, so this never depends on mocking a raw SQL round-trip.
        if pos.already_confirmed:
            logger.error(
                f"ORB: {pos.symbol} trade_id={pos.trade_id} _confirm_fill "
                f"re-entered on an ALREADY-CONFIRMED position — likely a "
                f"post-restart reconciliation re-registering the same fill; "
                f"DROPPING fill_price/filled_at/order_filled_at/filled_qty "
                f"from this write so the original fill facts survive the "
                f"restart."
            )
            for _k in ('fill_price', 'filled_at', 'order_filled_at', 'filled_qty'):
                fill_update.pop(_k, None)
        pos.already_confirmed = True
        try:
            self.db.update_trade(pos.trade_id, fill_update)
        except Exception as e:
            # DB missed the fill transition. Alpaca says filled but our DB
            # still shows pending_new. Next sync will re-try; meanwhile exit
            # paths that query DB may misbehave. Operator should verify.
            self._notify_error(
                f"{pos.symbol}: DB update failed on fill confirm "
                f"(fill=${fill_price:.2f} x{shares}). Row {pos.trade_id} may "
                f"show wrong state until next sync.",
                exc=e,
            )

        # Entry microstructure from quote watch (bid/ask/depth/OFI at submit + fill).
        if self.stop_monitor is not None and hasattr(self.stop_monitor, 'get_quote_watch_snapshot'):
            try:
                qsnap = self.stop_monitor.get_quote_watch_snapshot(pos.symbol)
                if qsnap:
                    entry_micro = {
                        'entry_quote_bid': qsnap.get('submit_bid'),
                        'entry_quote_ask': qsnap.get('submit_ask'),
                        'entry_quote_bid_size': qsnap.get('submit_bid_size'),
                        'entry_quote_ask_size': qsnap.get('submit_ask_size'),
                        'entry_quote_spread': (
                            qsnap['submit_ask'] - qsnap['submit_bid']
                            if qsnap.get('submit_ask', 0) > 0 else None
                        ),
                        'entry_quote_ofi': qsnap.get('ofi_cumulative'),
                        'entry_fill_quote_bid': qsnap.get('latest_bid'),
                        'entry_fill_quote_ask': qsnap.get('latest_ask'),
                    }
                    self.db.update_trade(pos.trade_id, entry_micro)
                    logger.info(
                        f"ORB: {pos.symbol} entry microstructure — "
                        f"submit bid=${qsnap.get('submit_bid', 0):.2f} "
                        f"ask=${qsnap.get('submit_ask', 0):.2f}, "
                        f"fill bid=${qsnap.get('latest_bid', 0):.2f} "
                        f"ask=${qsnap.get('latest_ask', 0):.2f}"
                    )
            except Exception as e:
                logger.debug(f"ORB: entry quote-watch snapshot failed: {e}")
            try:
                self.stop_monitor.remove_quote_watch(pos.symbol)
            except Exception as e:
                logger.debug(f"ORB: remove_quote_watch({pos.symbol}) failed: {e}")

        # Register StopMonitor watch with static lock.
        # BT parity: lock math uses range_size (range_high - range_low) as 1R.
        # This is distinct from risk_per_share (entry_price - range_low), which
        # differs by the slippage buffer baked into entry_price.
        range_size = max(pos.range_high - pos.range_low, 0.0)
        # BT parity: skip exits during the entry bar (BT's sim_bars.iloc[1:]
        # skips the entry bar entirely). Compute end-of-current-minute as the
        # skip boundary — all ticks before that timestamp are ignored for
        # stop/lock checks (but peak tracking continues so arming fires
        # correctly as soon as the skip window closes).
        next_bar_start = fill_at.replace(second=0, microsecond=0) + timedelta(minutes=1)
        skip_until_ts = next_bar_start.timestamp()
        if pos.legs_replace_pending:
            self._replace_dead_bracket_legs(pos, order_status)
        if self.stop_monitor is not None:
            try:
                self.stop_monitor.add_watch(
                    symbol=pos.symbol,
                    stop_price=pos.stop_price,
                    shares=pos.shares,
                    tp_leg_id=pos.tp_leg_id,
                    sl_leg_id=pos.sl_leg_id,
                    trade_db_id=pos.trade_id,
                    entry_price=pos.entry_price,
                    risk_per_share=risk_per_share,
                    strategy=STRATEGY_NAME,
                    lock_arm_at_r=pos.lock_arm_at_r,
                    lock_stop_r=pos.lock_stop_r,
                    lock_r_unit=range_size,  # BT-parity: 1R = range_size, not risk_per_share
                    skip_exits_until_ts=skip_until_ts,  # BT-parity: skip entry bar
                )
                # 1R for the displayed lock levels is range_size (matches the
                # lock_r_unit passed to StopMonitor), not risk_per_share.
                # risk_per_share differs by the slippage buffer baked into
                # entry_price — using it here misreports the actual lock levels
                # by a couple cents on wide-range setups.
                lock_arm_px = pos.entry_price + pos.lock_arm_at_r * range_size
                lock_stop_px = pos.entry_price + pos.lock_stop_r * range_size
                logger.info(
                    f"ORB FILL: {pos.symbol} @ ${fill_price:.2f} x{shares} — "
                    f"StopMonitor watching (stop=${pos.stop_price:.2f}, "
                    f"lock arms at ${lock_arm_px:.2f}, lock stop ${lock_stop_px:.2f})"
                )
            except Exception as e:
                # CRITICAL: position filled but StopMonitor isn't watching it.
                # Only the safety-net bracket SL (10% below entry) will exit
                # this trade. Operator must manually add a tighter stop or
                # rebuild the watch.
                self._notify_error(
                    f"{pos.symbol}: filled @ ${fill_price:.2f} x{shares} but "
                    f"StopMonitor.add_watch FAILED. Safety-net SL at "
                    f"${pos.entry_price * (1 - self.safety_sl_pct):.2f} is the "
                    f"ONLY active stop. Rebuild watch or cancel position.",
                    exc=e,
                )

        # Clear candidate order tracking (position is now live)
        cand = self.candidates.get(pos.symbol)
        if cand:
            cand.order_id = None

        # Winner stack: scale-out arming is gated on the touchgo window
        # (P1-1) — this call arms immediately only when touchgo is disabled
        # for this position; otherwise _ingest_bars re-tries as bars 0/1
        # resolve.
        self._maybe_arm_scale(pos)

    @staticmethod
    def _adopted_order_submit_ts(broker_order, db_ts: datetime) -> datetime:
        """Submit clock for an order adopted after a restart: the broker's
        ``submitted_at`` (else ``created_at``) when present and parseable,
        otherwise the DB-derived ``db_ts``. Always tz-aware UTC. When both
        exist the EARLIER wins (the conservative side of a time stop)."""
        raw = None
        for key in ('submitted_at', 'created_at'):
            raw = (broker_order.get(key) if isinstance(broker_order, dict)
                   else getattr(broker_order, key, None))
            if raw:
                break
        if isinstance(raw, str):
            try:
                from dateutil.parser import isoparse as _iso
                raw = _iso(raw)
            except Exception:
                raw = None
        from datetime import datetime as _real_datetime  # module-level `datetime` may be patched in tests
        if not isinstance(raw, _real_datetime):
            # None, an unparseable string or a foreign object (a Mock, a pandas NaT): the DB clock decides
            return db_ts
        if raw.tzinfo is None:
            raw = raw.replace(tzinfo=timezone.utc)
        return min(raw, db_ts)

    def _cancel_stale_pending_orders(self) -> None:
        """Cancel any stop-buy orders still pending past the 10:35 ET time stop
        (range_end + time_stop_minutes). Matches BT behavior — BT's simulator
        skips entries that don't trigger within time_stop_minutes.
        """
        now_utc = datetime.now(timezone.utc)
        for sym, cand in list(self.candidates.items()):
            if not cand.order_id or not cand.order_submitted_at:
                continue
            pos = self.open_positions.get(sym)
            if pos is None or not pos.order_id:
                continue  # already filled (pos.order_id cleared in _confirm_fill)
            age_min = (now_utc - cand.order_submitted_at).total_seconds() / 60.0
            if age_min >= self.time_stop_minutes:
                try:
                    self.alpaca.cancel_order(pos.order_id)
                    logger.info(
                        f"ORB TIME-STOP CANCEL: {sym} unfilled after "
                        f"{age_min:.0f}min — cancelling order {pos.order_id}"
                    )
                    # 2026-07-04 review fix: since the FABC partial-fill fix
                    # order_id stays set during partials, so a time-stopped
                    # order can carry filled shares. Check once post-cancel;
                    # if any filled, keep the position (confirm at final qty)
                    # instead of dropping held shares from management.
                    try:
                        final = self.alpaca.get_order(pos.order_id)
                        _fq = int((final or {}).get('filled_qty', 0) or 0)                             if isinstance(final, dict)                             else int(getattr(final, 'filled_qty', 0) or 0)
                    except Exception:
                        _fq = 0
                    if _fq > 0:
                        logger.warning(
                            f"ORB TIME-STOP CANCEL: {sym} had {_fq} sh "
                            f"already filled — confirming partial as final "
                            f"position (not dropping)"
                        )
                        self._confirm_fill(pos, final)
                        cand.order_id = None
                        self.daily_n_time_stop_canceled += 1
                        continue
                    self.db.update_trade(pos.trade_id, {'order_status': 'time_stop_canceled'})
                    self.open_positions.pop(sym, None)
                    cand.rejected_reason = 'time_stop'
                    cand.order_id = None
                    self.daily_n_time_stop_canceled += 1
                    # Free the quote-watch subscription — we're no longer
                    # chasing a fill for this symbol.
                    if self.stop_monitor is not None:
                        try:
                            self.stop_monitor.remove_quote_watch(sym)
                        except Exception:
                            pass
                except Exception as e:
                    logger.error(f"ORB: time-stop cancel({sym}) failed: {e}")

    # =====================================================================
    # Exit flow
    # =====================================================================

    def check_exits(self) -> List[str]:
        """Drain StopMonitor exit events tagged strategy='orb' (lock-guarded).

        Serialised with check_entries and the entry drain thread on `_lock`
        so position bookkeeping is never interleaved between the two threads.
        """
        with self._lock:
            return self._check_exits_locked()

    def _check_exits_locked(self) -> List[str]:
        """check_exits body — caller holds `_lock`.

        Updates DB + in-memory state for each exit. Orphan reconciliation
        is NOT triggered here — the L7 periodic intraday hook
        (2026-06-05) introduced race A with the sync_positions recovery
        loop and was bypassed in practice. Reconciler is startup-only:
        cross-day orphans get caught at the next reset_daily.

        Returns:
            list of symbols that exited on this tick.
        """
        if self.stop_monitor is None:
            return []
        exited: List[str] = []
        # Poll BEFORE draining: a fill detected this tick must queue and
        # drain in the SAME call, not wait a full tick for the next pass.
        if getattr(self, 'target_resting_limit_enabled', False):
            self._poll_target_fills()
        try:
            events = self.stop_monitor.drain_exit_events(strategy=STRATEGY_NAME)
        except TypeError:
            # Back-compat: older drain_exit_events doesn't accept strategy filter
            events = [e for e in self.stop_monitor.drain_exit_events()
                      if getattr(e, 'strategy', 'bull_flag') == STRATEGY_NAME]
        for ev in events:
            self._handle_exit_event(ev)
            exited.append(ev.symbol)
        return exited

    def _poll_target_fills(self) -> None:
        """Rule 3 (non-race path) + rule 6 (partial quantities, 2026-09-29
        follow-up fix): the resting touchgo target can fill — fully or
        partially — on its own, no stop involved, so StopMonitor's
        price-driven logic never sees it. Poll the order stream for
        target_resting positions and book whatever is NEW since the last
        poll (`pos.target_last_booked_qty` delta-tracks this, mirroring
        `last_observed_filled_qty` on the entry side) through the SAME
        StopMonitor event pipeline every other ORB exit uses, so DB write +
        Telegram + pnl accounting never diverge by a second path:
          - order status 'filled'           -> book_target_rested_fill
            (closes the row; qty = pos.shares, i.e. whatever remains after
            any earlier partials already reduced it — never the broker's
            raw, possibly stale filled_qty).
          - order status 'partially_filled' -> book_target_partial_fill
            (books ONLY the new delta; row stays open; safe to see this
            status repeatedly as more partials accumulate).

        Best-effort: a poll failure or a missing order_stream/stop_monitor
        just retries next tick — the position stays open and watched either
        way, nothing is silently lost.
        """
        if self.order_stream is None or self.stop_monitor is None:
            return
        for symbol, pos in list(self.open_positions.items()):
            if not pos.target_resting or not pos.tp_leg_id:
                continue
            try:
                status = self.order_stream.get_status(pos.tp_leg_id)
            except Exception as e:
                logger.debug(f"ORB: {symbol} target fill poll failed: {e}")
                continue
            order_status = (status or {}).get('status')
            if order_status not in ('filled', 'partially_filled'):
                continue
            filled_qty = int((status or {}).get('filled_qty') or 0)
            fill_price = float((status or {}).get('filled_avg_price') or 0.0)
            new_qty = filled_qty - pos.target_last_booked_qty
            if new_qty <= 0 or fill_price <= 0:
                continue  # nothing new to book this tick (or price missing — retry)
            if order_status == 'filled':
                booked = self.stop_monitor.book_target_rested_fill(
                    symbol, pos.shares, fill_price, pos.target_price,
                    pos.target_rested_at,
                )
                if booked:
                    pos.target_last_booked_qty = filled_qty
                else:
                    logger.error(
                        f"ORB: {symbol} book_target_rested_fill failed for "
                        f"an order-stream-confirmed FULL fill ({pos.shares}sh "
                        f"@ ${fill_price:.2f}) — row NOT booked by this path — check "
                        f"the row by hand (sync_positions runs at boot only)"
                    )
            else:  # 'partially_filled' — book only the NEW shares, keep watching
                booked = self.stop_monitor.book_target_partial_fill(
                    symbol, new_qty, fill_price, pos.target_price,
                )
                if booked:
                    pos.target_last_booked_qty = filled_qty
                else:
                    logger.error(
                        f"ORB: {symbol} book_target_partial_fill failed for "
                        f"an order-stream-confirmed PARTIAL fill ({new_qty}sh "
                        f"@ ${fill_price:.2f}) — will retry next tick "
                        f"(target_last_booked_qty not advanced)"
                    )

    def _handle_exit_event(self, ev) -> None:
        """Update DB + open_positions from a StopMonitor exit event.

        Winner stack (P0-2/P0-3): a SCALE_OUT event is a PARTIAL — it routes
        to _handle_scale_fill_event, which updates the scale_* columns and
        pos.shares but must NOT pop the position, close the row, or touch
        daily_pnl. Every FINAL exit below writes `pnl` exactly once as
        stored scale_pnl + runner leg ((exit − entry) × remaining shares).
        """
        symbol = ev.symbol
        if getattr(ev, 'exit_reason', '') == ExitReason.SCALE_OUT.value:
            self._handle_scale_fill_event(ev)
            return
        if getattr(ev, 'exit_reason', '') == ExitReason.TARGET_RESTED_PARTIAL.value:
            self._handle_target_partial_fill_event(ev)
            return
        pos = self.open_positions.pop(symbol, None)
        if pos is None:
            logger.warning(f"ORB: exit event for {symbol} but no tracked position — orphan?")
            return
        confirmed = getattr(ev, 'confirmed', True)
        exit_price = float(ev.exit_price)
        # pos.shares is the RUNNER qty when a scale leg booked earlier
        # (reduced in _handle_scale_fill_event); scale_pnl is 0.0 otherwise.
        # getattr defaults: position doubles in older tests predate the
        # winner-stack fields — an unscaled position composes identically.
        _scale_pnl = float(getattr(pos, 'scale_pnl', 0.0) or 0.0)
        _scale_qty = int(getattr(pos, 'scale_qty', 0) or 0)
        # ORB ADD-ON (owner 2026-10-01): once an add has booked, the cost
        # basis for the WHOLE combined qty is the blended average, not the
        # base-only entry_price. combined_avg_price is None until the
        # first add books, so an unadded position is byte-identical.
        _cost_basis = getattr(pos, 'combined_avg_price', None) if getattr(pos, 'combined_avg_price', None) is not None else pos.entry_price
        _add_be_pnl = float(getattr(pos, 'add_be_pnl', 0.0) or 0.0)
        pnl = (exit_price - _cost_basis) * pos.shares + _scale_pnl + _add_be_pnl
        entry_qty = pos.shares + _scale_qty
        entry_notional = _cost_basis * entry_qty
        pnl_pct = (pnl / entry_notional * 100.0) if entry_notional > 0 else 0.0

        def _numf(v):
            """Coerce to float if real numeric (not MagicMock), else None."""
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return None
            f = float(v)
            return f if f > 0 else None

        # Shared build_exit_update gives us the confirmed/unconfirmed-correct
        # base payload; ORB adds its own exit_slippage + qty fields on top.
        exit_update = build_exit_update(ev)
        exit_limit_price = exit_update.get('exit_limit_price')
        # ORB target-resting-limit exec-quality telemetry (2026-09-29): how
        # long the resting limit sat live before it filled. Mirrors the HOD
        # resting-entry telemetry added 9/28 (exit_fill_latency_ms is an
        # existing, shared column — trading/hod_break_engine.py, persistence/
        # database.py — repurposed here for the EXIT side's resting time).
        # bps-vs-limit is not stored separately; it's exit_price vs
        # exit_limit_price, both already on the row.
        if ev.exit_reason == ExitReason.TARGET_RESTED.value:
            rested_at = getattr(pos, 'target_rested_at', None)
            if rested_at is not None:
                rested_s = (datetime.now(timezone.utc) - rested_at).total_seconds()
                exit_update['exit_fill_latency_ms'] = max(0.0, rested_s * 1000.0)
            else:
                logger.warning(
                    f"ORB: {symbol} target_rested exit with no "
                    f"target_rested_at on the position — resting-seconds "
                    f"telemetry will be missing for this row"
                )
        if confirmed:
            self.daily_pnl += pnl
            exit_update['pnl'] = pnl
            exit_update['pnl_pct'] = pnl_pct
            exit_update['exit_slippage'] = (
                exit_limit_price - exit_price if exit_limit_price is not None else None
            )
        else:
            # Unconfirmed: no daily_pnl mutation, no exit_price/pnl write.
            # The orphan reconciler will retry. Keep the position visible to
            # ORB's per-day caps (exit_pending_verification stays "open").
            logger.error(
                f"ORB: {symbol} UNCONFIRMED EXIT (BRANCH_LAST_RESORT) — "
                f"order_status=exit_pending_verification, "
                f"exit_reason={ev.exit_reason}. Reconciler will retry."
            )
        try:
            self.db.update_trade(pos.trade_id, exit_update)
        except Exception as e:
            logger.error(f"ORB: {symbol} DB update failed: {e}")

        if self.notify_on_exit and self.notifier:
            self._notify(
                f"{self.tg_prefix} EXIT {symbol} @ ${exit_price:.2f} "
                f"({ev.exit_reason}) — PnL ${pnl:+,.2f} ({pnl_pct:+.2f}%)"
            )
        logger.info(
            f"ORB EXIT: {symbol} {ev.exit_reason} @ ${exit_price:.2f} "
            f"pnl=${pnl:+,.2f} daily_pnl=${self.daily_pnl:+,.2f}"
            + (f" (incl. scale leg ${_scale_pnl:+,.2f} on "
               f"{_scale_qty}sh)"
               if getattr(pos, 'scaled_at', None) is not None else "")
        )

    def _handle_scale_fill_event(self, ev) -> None:
        """Book a scale-out partial fill (P0-2): update scale_* columns +
        in-memory shares, leave the row OPEN.

        Explicitly does NOT: pop the position, write exit_price /
        order_status / pnl, or touch daily_pnl (realized-at-close
        convention — kill rails see the scale leg only when the final exit
        writes the combined pnl, P0-3).
        """
        symbol = ev.symbol
        qty = int(getattr(ev, 'filled_qty', 0) or ev.shares or 0)
        price = float(ev.exit_price)
        pos = self.open_positions.get(symbol)
        if pos is None:
            # Orphan scale event (restart race). Best-effort: write the
            # scale columns straight to the row so the reconciler's final
            # write can compose the combined pnl.
            logger.error(
                f"ORB: SCALE OUT fill event for {symbol} but no tracked "
                f"position — writing scale columns by trade_db_id only"
            )
            if getattr(ev, 'trade_db_id', None):
                try:
                    self.db.update_trade(ev.trade_db_id, {
                        'scale_qty': qty,
                        'scale_price': price,
                        'scale_pnl': None,   # entry unknown here — reconciler
                        'scaled_at': datetime.now(timezone.utc),
                    })
                except Exception as e:
                    logger.error(f"ORB: {symbol} orphan scale DB write "
                                 f"failed: {e}")
            return
        # ORB ADD-ON (owner 2026-10-01): a partial leg booked after an add
        # must use the blended average too — see _handle_exit_event.
        _leg_cost_basis = getattr(pos, 'combined_avg_price', None) if getattr(pos, 'combined_avg_price', None) is not None else pos.entry_price
        leg_pnl = (price - _leg_cost_basis) * qty
        pos.scale_qty += qty
        pos.scale_price = price
        pos.scale_pnl += leg_pnl
        pos.scaled_at = datetime.now(timezone.utc)
        pos.shares = max(0, pos.shares - qty)
        try:
            self.db.update_trade(pos.trade_id, {
                'scale_qty': pos.scale_qty,
                'scale_price': pos.scale_price,
                'scale_pnl': pos.scale_pnl,
                'scaled_at': pos.scaled_at,
            })
        except Exception as e:
            logger.error(f"ORB: {symbol} scale DB update failed: {e} — "
                         f"in-memory state holds; final exit rewrites "
                         f"nothing scale-side (columns lag until reconcile)")
        # P1 half-out at +1R (owner 2026-10-01, "be clear on its trades"):
        # pool-tagged fill line + the existing per-trade ORB Telegram
        # notifier, mirroring the [ORB <pool_id>] convention used at entry
        # (_submit_entry) -- production (.pool_id == 'production') keeps
        # the plain tg_prefix, unchanged.
        _frac = float((getattr(pos, 'pool_exit', None) or {}).get(
            'scale_out_pct', self.scale_frac))
        _level_r = float((getattr(pos, 'pool_exit', None) or {}).get(
            'scale_out_at_r', self.scale_level_r))
        _pool_id = getattr(pos, 'pool_id', 'production')
        _prefix = f"[ORB {_pool_id}]" if _pool_id != 'production' else self.tg_prefix
        _scale_msg = (
            f"{_prefix} SCALE_OUT {symbol} {_frac:.0%} @ +{_level_r:.1f}R "
            f"px=${price:.2f} qty={qty} pnl=${leg_pnl:+,.2f}"
        )
        logger.info(_scale_msg)
        if self.notify_on_exit and self.notifier:
            self._notify(_scale_msg)

    def _handle_target_partial_fill_event(self, ev) -> None:
        """Book a PARTIAL resting-target fill (rule 6, 2026-09-29 follow-up
        fix): some shares sold at the touchgo target, the remainder is
        STILL OPEN and still protected by its stop. Update scale_* columns +
        in-memory shares, leave the row OPEN — the SAME representation and
        the SAME non-closing contract as `_handle_scale_fill_event` (money
        defect fixed: this must NEVER pop open_positions, write exit_price/
        order_status/pnl, or touch daily_pnl; the eventual stop/EOD/second
        fill on the remainder writes the combined pnl exactly once).

        Kept as its own handler (not literally reusing
        `_handle_scale_fill_event`) so a target partial's mechanism stays
        attributable in logs even though it lands in the same DB columns as
        the deliberate 3R scale-out.
        """
        symbol = ev.symbol
        qty = int(getattr(ev, 'filled_qty', 0) or ev.shares or 0)
        price = float(ev.exit_price)
        pos = self.open_positions.get(symbol)
        if pos is None:
            logger.error(
                f"ORB: TARGET PARTIAL fill event for {symbol} but no "
                f"tracked position — writing scale columns by trade_db_id "
                f"only; sync_positions must reconcile the broker qty"
            )
            if getattr(ev, 'trade_db_id', None):
                try:
                    self.db.update_trade(ev.trade_db_id, {
                        'scale_qty': qty,
                        'scale_price': price,
                        'scale_pnl': None,   # entry unknown here — reconciler
                        'scaled_at': datetime.now(timezone.utc),
                    })
                except Exception as e:
                    logger.error(f"ORB: {symbol} orphan target-partial DB "
                                 f"write failed: {e}")
            return
        # ORB ADD-ON (owner 2026-10-01): a partial leg booked after an add
        # must use the blended average too — see _handle_exit_event.
        _leg_cost_basis = getattr(pos, 'combined_avg_price', None) if getattr(pos, 'combined_avg_price', None) is not None else pos.entry_price
        leg_pnl = (price - _leg_cost_basis) * qty
        pos.scale_qty += qty
        pos.scale_price = price
        pos.scale_pnl += leg_pnl
        pos.scaled_at = datetime.now(timezone.utc)
        pos.shares = max(0, pos.shares - qty)
        pos.target_last_booked_qty += qty
        logger.warning(
            f"ORB: {symbol} TARGET PARTIAL {qty}sh @ ${price:.2f} — "
            f"{pos.shares}sh remain under the stop (cum. leg_pnl "
            f"${pos.scale_pnl:+,.2f})"
        )
        try:
            self.db.update_trade(pos.trade_id, {
                'scale_qty': pos.scale_qty,
                'scale_price': pos.scale_price,
                'scale_pnl': pos.scale_pnl,
                'scaled_at': pos.scaled_at,
            })
        except Exception as e:
            logger.error(f"ORB: {symbol} target-partial DB update failed: "
                         f"{e} — in-memory state holds; final exit rewrites "
                         f"nothing scale-side (columns lag until reconcile)")
        if self.notify_on_exit and self.notifier:
            self._notify(
                f"{self.tg_prefix} SCALE OUT {symbol}: {qty}sh @ "
                f"${price:.2f} banked ${leg_pnl:+,.0f} — runner "
                f"{pos.shares}sh keeps stop ${pos.stop_price:.2f} "
                f"(realized at final close)"
            )
        logger.info(
            f"ORB SCALE OUT: {symbol} {qty}sh @ ${price:.2f} "
            f"leg_pnl=${leg_pnl:+,.2f} runner={pos.shares}sh (row stays OPEN; "
            f"pnl written once at final close)"
        )

    # GLWG 2026-05-11 FC: bracket cancel ACK can take 1-5s+ on busy Alpaca
    # paper accounts. Hardcoded sleep(0.8) before close was insufficient —
    # close_position fired with held_for_orders=1431, triggering false-alarm
    # CRITICAL leaks. Backoff schedule mirrors StopMonitor's
    # _HELD_QTY_RETRY_BACKOFFS_S but with longer values (FC has more time
    # headroom than a stop exit). Cumulative ~6.5s.
    _FC_HELD_QTY_BACKOFFS_S = (0.5, 1.0, 2.0, 3.0)
    # Phase-1b pre-close sleep — gives Alpaca a head-start on cancel-ACK
    # propagation so attempt 0 of the retry helper doesn't always hit
    # held_for_orders (Bug 6: pre-fix code-review found every FC produced
    # at least one "race attempt 1/5" warning even on the happy path).
    # 200ms covers the vast majority of cancel-ACK latencies.
    _FC_PHASE1B_PRE_CLOSE_SLEEP_S = 0.2

    @staticmethod
    def _is_retryable_close_error(e: Exception) -> bool:
        """Identify transient errors worth retrying on close_position.

        - 40310000 / 'insufficient qty available' — bracket-cancel race
          (Alpaca's specific code surfaced in GLWG/APT/MLTX 2026-05-11)
        - 'rate limit' / 'too many requests' — 429 throttling
        - 5xx phrasing — server-side hiccups (avoid raw '500' substring
          which false-positives on prices like 5153)
        """
        s = str(e)
        sl = s.lower()
        if '40310000' in s or 'insufficient qty available' in sl:
            return True
        if 'rate limit' in sl or 'too many requests' in sl:
            return True
        if any(p in sl for p in (
            'internal server error', 'bad gateway',
            'service unavailable', 'gateway timeout',
        )):
            return True
        return False

    def _close_position_with_held_qty_retry(self, sym: str):
        """close_position with backoff retry on transient errors.

        Retries on: 40310000 / insufficient-qty-available (bracket-cancel
        race), 429 rate-limit, and 5xx server errors. Re-raises any other
        exception immediately so the caller's existing error paths still
        trigger.

        Bracket-cancel ACK propagation on Alpaca is async — the qty stays
        `held_for_orders` for hundreds of ms to several seconds after the
        cancel ACK lands. Bug-9 fix (post-code-review): broadened from the
        pre-fix narrow '40310000-only' check.

        Returns the order submission dict on success (NOT a fill confirmation
        — caller must verify fill separately).

        eod_exit_mode (trading/eod_exit.py): 'market' (default) is this
        unchanged close_position retry loop, byte-identical to before this
        flag existed. 'limit_then_market' / 'moc' delegate entirely to
        `_submit_eod_exit_priced`, which has its own submission + telemetry
        path and does not touch this retry ladder.
        """
        import time as _time
        if self.eod_exit_mode != 'market':
            return self._submit_eod_exit_priced(sym)
        attempts = 1 + len(self._FC_HELD_QTY_BACKOFFS_S)
        last_err = None
        for attempt in range(attempts):
            if attempt > 0:
                _time.sleep(self._FC_HELD_QTY_BACKOFFS_S[attempt - 1])
            try:
                return self.alpaca.close_position(sym)
            except Exception as e:
                last_err = e
                if not self._is_retryable_close_error(e):
                    raise
                logger.warning(
                    f"ORB FC: {sym} close_position retryable error "
                    f"(attempt {attempt + 1}/{attempts}): {e} — "
                    f"{'retrying' if attempt + 1 < attempts else 'giving up'}"
                )
        if last_err is not None:
            raise last_err
        return None

    def _submit_eod_exit_priced(self, sym: str) -> Optional[Dict]:
        """Non-market eod_exit_mode submission (limit_then_market / moc) —
        trading/eod_exit.py is the shared spec with the HOD engine's own
        force_close_all. Writes exit_pricing_method/exit_quote_bid/
        exit_quote_ask to the trades row immediately (available at submit
        time); exit_price/exit_fill_latency_ms/exit_slippage are written once
        a fill is observed, here for limit_then_market's poll window, or by
        the ordinary FC fill-reconciliation pass that already runs after this
        returns (moc, or a limit still resting when this returns).

        Returns a close_position()-shaped dict ({'id','status','symbol'}) so
        the existing FC reconciliation (`_is_close_order_still_pending`,
        `get_order`) works unmodified regardless of which order type was
        actually submitted — same drop-in contract as close_position().
        """
        import time as _time
        from trading import eod_exit as _eod

        pos = self.open_positions.get(sym)
        qty = int(pos.shares) if pos is not None else 0
        if qty <= 0:
            logger.warning(f"ORB FC: {sym} _submit_eod_exit_priced — no tracked qty, falling back to close_position")
            return self.alpaca.close_position(sym)

        from zoneinfo import ZoneInfo
        now_et = datetime.now(ZoneInfo('America/New_York'))
        resolved = _eod.resolve_mode(self.eod_exit_mode, now_et)
        if resolved.warning:
            logger.warning(f"ORB FC: {sym} {resolved.warning}")

        quote = {}
        try:
            quote = self.alpaca.get_latest_quote(sym) or {}
        except Exception as e:
            logger.warning(f"ORB FC: {sym} quote fetch failed for eod_exit_mode={resolved.mode}: {e}")
        bid, ask = float(quote.get('bid_price', 0.0) or 0.0), float(quote.get('ask_price', 0.0) or 0.0)

        def _record_telemetry(method: str, extra: Optional[Dict] = None) -> None:
            if pos.trade_id is None:
                return
            payload = _eod.build_eod_exit_telemetry(method=method, quote_bid=bid, quote_ask=ask)
            if extra:
                payload.update(extra)
            try:
                self.db.update_trade(pos.trade_id, payload)
            except Exception as e:
                logger.error(f"ORB FC: {sym} eod_exit telemetry DB write failed: {e}")

        if resolved.mode == _eod.MOC:
            method = _eod.pricing_method(resolved, 'primary')
            _record_telemetry(method)
            result = self.alpaca.submit_moc_sell_order(sym, qty)
            logger.info(f"ORB FC: {sym} MOC sell x{qty} submitted ({result.get('id')}) — pricing_method={method}")
            return result

        # limit_then_market (direct, or a moc cutoff downgrade into it)
        mid = _eod.quote_mid(bid, ask)
        primary_method = _eod.pricing_method(resolved, 'primary')
        if mid is None:
            logger.warning(f"ORB FC: {sym} no usable NBBO mid (bid={bid} ask={ask}) — falling back to close_position")
            _record_telemetry(_eod.PM_EOD_MARKET)
            return self.alpaca.close_position(sym)

        _record_telemetry(primary_method)
        submit_ts = _time.time()
        limit_order = self.alpaca.submit_limit_sell_order(sym, qty, mid)
        order_id = limit_order.get('id')
        logger.info(f"ORB FC: {sym} limit sell x{qty} @ {mid:.2f} submitted ({order_id}) — pricing_method={primary_method}")

        deadline = submit_ts + self.eod_limit_timeout_s
        while _time.time() < deadline:
            _time.sleep(0.5)
            try:
                st = self.alpaca.get_order(order_id)
            except Exception as e:
                logger.warning(f"ORB FC: {sym} limit order poll failed: {e}")
                continue
            status = str((st.get('status') if isinstance(st, dict) else getattr(st, 'status', '')) or '').lower()
            if status == 'filled':
                fill_px = float(st.get('filled_avg_price') or mid) if isinstance(st, dict) else mid
                _record_telemetry(primary_method, {
                    'exit_price': fill_px,
                    'exit_fill_latency_ms': max(0.0, (_time.time() - submit_ts) * 1000.0),
                    'exit_slippage': round(mid - fill_px, 4),
                })
                logger.info(f"ORB FC: {sym} eod limit filled @ {fill_px:.2f} ({(_time.time() - submit_ts):.1f}s)")
                return limit_order

        # Timed out unfilled — cancel and escalate to a plain market sell.
        fb_method = _eod.pricing_method(resolved, 'fallback')
        logger.warning(f"ORB FC: {sym} eod limit unfilled after {self.eod_limit_timeout_s:.0f}s — cancelling, escalating to market")
        try:
            self.alpaca.cancel_order(order_id)
        except Exception as e:
            logger.warning(f"ORB FC: {sym} eod limit cancel failed (may have just filled): {e}")
        _record_telemetry(fb_method)
        result = self.alpaca.submit_market_sell_order(sym, qty)
        logger.info(f"ORB FC: {sym} market fallback sell x{qty} submitted ({result.get('id')}) — pricing_method={fb_method}")
        return result

    def _is_close_order_still_pending(self, order_id: str) -> bool:
        """True if a specific close order is still working (not terminal).

        Bug-2 fix (post-code-review): replaces the pre-fix
        `_has_pending_sell(symbol)` which conflated Phase-1's full-qty
        close with partial-qty bracket legs that survived a failed cancel.
        Order-specific lookup is precise — we only wait on OUR pending
        close, not on a stranded TP/SL leg that won't close the position.

        Returns False on API error (fail-open: FC VERIFY then proceeds
        with its cancel+re-close, which is the safer side of the race).
        """
        try:
            o = self.alpaca.get_order(order_id)
        except Exception as e:
            logger.warning(
                f"ORB FC: get_order({order_id[:8]}) check failed "
                f"(assume not pending): {e}"
            )
            return False
        if o is None:
            return False
        status = (
            o.get('status') if isinstance(o, dict)
            else getattr(o, 'status', '')
        )
        status_val = getattr(status, 'value', status)
        status_str = str(status_val).lower()
        return status_str not in (
            'filled', 'canceled', 'cancelled', 'rejected',
            'expired', 'done_for_day', 'suspended', 'replaced',
        )

    def _cancel_symbol_open_orders(self, sym: str) -> int:
        """Cancel ALL open Alpaca orders for a symbol (SL/TP bracket legs, etc).

        Required before `close_position` — if any sell order is live for the
        symbol, Alpaca reports available=0 / held_for_orders=N and rejects
        the close with "insufficient qty available". On 2026-04-20 this
        caused ANNA to leak overnight (-$2.5K) because the unreachable TP
        leg held all 11,682 shares.

        Returns:
            Number of orders canceled.
        """
        canceled = 0
        try:
            from alpaca.trading.requests import GetOrdersRequest
            from alpaca.trading.enums import QueryOrderStatus
            open_orders = self.alpaca.trading_client.get_orders(
                GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[sym])
            ) or []
        except Exception as e:
            logger.warning(f"ORB: get_orders({sym}) failed pre-close: {e}")
            return 0
        for o in open_orders:
            oid = str(getattr(o, 'id', '') or '')
            if not oid:
                continue
            try:
                # Prefer direct trading_client call — cancel_order_by_id is the
                # canonical path. Our AlpacaClient.cancel_order wrapper also works.
                self.alpaca.trading_client.cancel_order_by_id(oid)
                canceled += 1
            except Exception as e:
                logger.warning(f"ORB: cancel_order_by_id({oid}/{sym}) failed: {e}")
        return canceled

    def force_close_all(self) -> int:
        """15:45 ET: cancel pending ORB orders + market-close all ORB positions.

        Lock-guarded (2026-09-18): the entry drain thread runs all session, so
        the EOD flat must not interleave with a check_entries/check_exits pass
        mutating the same open_positions.
        """
        self._mark_closing_for_coverage()
        with self._lock:
            return self._force_close_all_locked()

    def _mark_closing_for_coverage(self) -> None:
        """Tell the StopMonitor exit-coverage thread every ORB position is being closed (2026-11-11 AXSM race:
        coverage re-placed a stop-sell while the engine's close needed the shares). Expires on its own / on remove_watch."""
        sm = getattr(self, 'stop_monitor', None)
        if sm is None or not hasattr(sm, 'mark_closing'):
            return
        for sym in list(getattr(self, 'open_positions', {}) or {}):
            try: sm.mark_closing('orb', sym)
            except Exception as e: logger.warning(f"[ORB] mark_closing {sym} failed: {e}")

    def _force_close_all_locked(self) -> int:
        """force_close_all body — caller holds `_lock`.

        Bracket legs (OCO SL + safety-net TP) hold shares as 'held_for_orders'
        on Alpaca. They MUST be canceled before close_position or Alpaca
        refuses the close. See _cancel_symbol_open_orders for the history.

        Returns:
            Number of positions closed.
        """
        logger.info(
            f"[ORB] FORCE_CLOSE trigger open_positions={len(self.open_positions)} "
            f"reason=eod_{self.force_close_hour_et:02d}{self.force_close_minute_et:02d}et"
        )
        # Rule 6 (2026-09-29 follow-up fix): catch a last-second partial (or
        # full) resting-target fill BEFORE computing what to force-close —
        # otherwise pos.shares could still show the pre-fill qty and EOD
        # would oversell against what the broker actually holds. Cancelling
        # the resting order later in this same pass (_cancel_symbol_open_
        # orders, generic, unchanged) is still required for whatever qty is
        # LEFT resting; this just makes sure anything that already filled is
        # booked first.
        if getattr(self, 'target_resting_limit_enabled', False):
            self._poll_target_fills()
        closed = 0
        failed = []
        # Track which symbols got close orders submitted, for the post-FC
        # DB sync pass (recovers exit_price from Alpaca order history when
        # the async TradingStream watcher misses the sell-fill event).
        closed_symbols: List[str] = []
        # Bug-2 fix (post-code-review): track Phase-1/SWEEP close order_ids
        # by symbol so FC VERIFY can wait on OUR specific close rather than
        # any pending sell (which previously conflated with a partial-cancel
        # bracket leg). Maps sym → most-recent close order_id.
        phase1_close_orders: Dict[str, str] = {}
        # Bug-3 fix (post-code-review): defer per-phase alerts. Pre-fix,
        # each phase fired its own CRITICAL telegram on transient errors,
        # producing 2-3 alerts per FC even when VERIFY recovered cleanly.
        # Now: log warnings per phase, fire ONE summary alert at end iff
        # positions are STILL open after Phase1+SWEEP+VERIFY.
        helper_exhausted: List[str] = []
        sweep_close_failed: List[str] = []
        import time as _time

        # Phase 1a: cancel any unfilled pending buy-stop entry orders.
        # GLWG 2026-05-11 fix (Bug 5): query DB pending list ONCE and filter,
        # don't iterate-then-query-per-candidate. Pre-fix, every candidate
        # with `cand.plan_submitted=True` triggered a "cancelling unfilled
        # pending order for X" log line even when X had filled+exited hours
        # ago (plan_submitted stays True for the session). SONY/APT/MLTX
        # spammed the log at 19:45:01 on 2026-05-11 even though all three
        # had already exited via stop_loss / lock_stop.
        #
        # Bug-1 fix (post-code-review): on batch DB query failure, fall back
        # to per-candidate cancel using cand.order_id (the in-memory pending
        # order id). Pre-fix, a single DB hiccup at FC start would silently
        # skip cancelling ALL unfilled orders — they'd carry over to the
        # next day. SQLite contention can happen mid-day (CLAUDE.md).
        db_pending_now: Dict[str, List[Dict]] = {}
        batch_db_ok = False
        try:
            pending_today = self.db.get_open_trades(
                datetime.now(timezone.utc).date(), strategy=STRATEGY_NAME
            ) if hasattr(self.db, 'get_open_trades') else []
            for t in pending_today:
                if t.get('order_status') == 'pending_new':
                    db_pending_now.setdefault(t.get('symbol'), []).append(t)
            batch_db_ok = True
        except Exception as e:
            logger.error(
                f"ORB FC: batch pending-orders DB query failed: {e} — "
                f"falling back to per-candidate in-memory cancel "
                f"(cand.order_id is the source of truth in this path)"
            )
        for sym, cand in self.candidates.items():
            if not cand.plan_submitted or sym in self.open_positions:
                continue
            if batch_db_ok:
                # Normal path: trust the DB query
                actual_pending = db_pending_now.get(sym, [])
                if not actual_pending:
                    # plan_submitted sticks after fill+exit — suppress noise
                    continue
                logger.info(
                    f"ORB FORCE-CLOSE: cancelling {len(actual_pending)} "
                    f"unfilled pending order(s) for {sym}"
                )
                for t in actual_pending:
                    try:
                        self.alpaca.cancel_order(t['order_id'])
                    except Exception as e:
                        logger.warning(
                            f"ORB: cancel pending for {sym} failed: {e}"
                        )
            else:
                # Fallback: DB unavailable, use cand.order_id directly.
                # Cancelling a non-existent/already-terminal order is a
                # cheap no-op on Alpaca, so over-cancelling is safe.
                if not cand.order_id:
                    continue
                logger.info(
                    f"ORB FORCE-CLOSE (DB-fallback): cancelling order "
                    f"{cand.order_id[:8]} for {sym}"
                )
                try:
                    self.alpaca.cancel_order(cand.order_id)
                except Exception as e:
                    logger.warning(
                        f"ORB: cancel pending {sym} (DB-fallback) failed: {e}"
                    )

        # Phase 1b: market-close all ORB open positions. Cancel bracket legs
        # FIRST so close_position doesn't fail with held_for_orders. Use the
        # retry helper (Bug 1 fix) — pre-fix code used a hardcoded 0.8s sleep
        # then ONE retry at 2.0s; insufficient on busy paper accounts (GLWG
        # 2026-05-11: held_for_orders=1431 fired after 0.8s wait). Bug 3
        # fix: log "submitted" not "closed" — close_position returns the
        # order submission, NOT a fill confirmation.
        for sym, pos in list(self.open_positions.items()):
            try:
                # Winner stack P0-5.4: cancel-confirm-or-adopt any RESTING
                # scale limit BEFORE the bulk cancel, so a just-filled scale
                # leg books its columns and the close covers the true runner.
                if self.stop_monitor is not None and hasattr(
                        self.stop_monitor, 'adopt_resting_scale'):
                    try:
                        self.stop_monitor.adopt_resting_scale(sym)
                    except Exception as e:
                        logger.warning(
                            f"ORB FC: {sym} resting-scale adoption failed: "
                            f"{e} — close proceeds on broker qty")
                n_legs = self._cancel_symbol_open_orders(sym)
                if n_legs > 0:
                    logger.info(
                        f"ORB FORCE-CLOSE: {sym} canceled {n_legs} bracket/safety legs"
                    )
                    # Bug-6 fix (post-code-review): brief pre-sleep gives
                    # Alpaca a head-start propagating the cancel-ACK so the
                    # retry helper's attempt 0 doesn't always burn on
                    # held_for_orders. Without this every FC produced at
                    # least one "race attempt 1/5" warning.
                    _time.sleep(self._FC_PHASE1B_PRE_CLOSE_SLEEP_S)
                result = self._close_position_with_held_qty_retry(sym)
                close_oid = (result or {}).get('id', '?')
                if result and result.get('id'):
                    phase1_close_orders[sym] = result['id']
                # Bug-8 fix (post-code-review): clearer log phrasing —
                # "fill confirmation deferred to post-Phase-1 verify"
                # accurately conveys that VERIFY runs LATER, not now.
                logger.info(
                    f"ORB FORCE-CLOSE: {sym} submitted close order="
                    f"{close_oid} — fill confirmation deferred to "
                    f"post-Phase-1 verify"
                )
                closed += 1
                closed_symbols.append(sym)
            except Exception as e:
                _msg = str(e)
                if '40410000' in _msg or 'position not found' in _msg.lower():
                    # Broker already shows this symbol flat — expected
                    # when a later force-close pass (e.g. the 16:00 ET /
                    # 20:00 UTC market-close safety net) re-attempts a
                    # symbol an earlier pass already closed. If our own
                    # registry agrees, this is a benign no-op: INFO, no
                    # alert. If the registry still thinks it's open,
                    # that's a real state mismatch — WARNING, and
                    # self-heal by clearing the stale entry so later
                    # passes don't keep re-attempting it.
                    if sym in self.open_positions:
                        logger.warning(
                            f"ORB FC Phase 1b: {sym} broker reports no "
                            f"open position but engine registry still "
                            f"tracked it as open — state mismatch, "
                            f"clearing: {e}"
                        )
                        self.open_positions.pop(sym, None)
                    else:
                        logger.info(
                            f"ORB FC Phase 1b: {sym} already flat "
                            f"(broker + registry agree) — skipping"
                        )
                    closed += 1
                    closed_symbols.append(sym)
                    continue
                # Helper exhausted retries OR a non-retryable exception.
                # FC VERIFY gets the next bite — defer the alert to the
                # consolidated end-of-FC summary (Bug-3 fix). Log warning
                # so it's observable in journalctl.
                failed.append(sym)
                helper_exhausted.append(sym)
                logger.warning(
                    f"ORB FC Phase 1b: {sym} close_position helper "
                    f"exhausted retries (qty={pos.shares}, "
                    f"entry=${pos.entry_price:.2f}): {e} — "
                    f"will retry in SWEEP/VERIFY"
                )

        # 2026-04-29: Alpaca-driven orphan sweep. Engine state can drift from
        # Alpaca via crashes / cross-day persistence gaps (4/28 OPRA: BUY
        # filled during the 13:34/13:37 UTC crash window, fill never reached
        # DB, sync_positions classified as orphan, FC ignored it because the
        # iterator above is engine-state-driven). Belt-and-suspenders: after
        # the engine-state pass, query Alpaca for ORB's remaining positions
        # and close them.
        #
        # 2026-05-22: STRATEGY-SCOPED. ORB shares its Alpaca account with
        # bull flag (and other projects on some nodes). The sweep MUST only
        # close positions ORB owns (`orb_owned`) or it flattens another
        # strategy's position — a divergence CLF short was one force-close
        # away from being covered here.
        orb_owned = self._orb_owned_symbols()
        try:
            alp_positions = self.alpaca.get_open_positions() or []
        except Exception as e:
            if self._shutdown_in_progress() or self._is_interpreter_shutdown_error(e):
                self.shutdown_requested = True
                logger.warning(
                    f"ORB FC SWEEP: stopping — engine shutdown in progress, "
                    f"cannot verify flat ({e})"
                )
            else:
                self._notify_error(
                    f"FC SWEEP: Alpaca query failed — cannot verify flat: {e}"
                )
            alp_positions = []
        for p in alp_positions:
            sym = (
                getattr(p, 'symbol', None)
                or (p.get('symbol') if isinstance(p, dict) else None)
            )
            if not sym:
                continue
            # Bug 2 fix (GLWG 2026-05-11): Phase 1 may have already submitted
            # a close order for this symbol that's still PENDING fill on
            # Alpaca. Pre-fix, SWEEP saw the pending position, declared it
            # "orphan from prior crash/drift", tried to close again, FAILED
            # with held_for_orders (held by Phase 1's pending close), and
            # fired CRITICAL "WILL leak overnight" alert — all false alarms.
            # FC VERIFY (next phase) is the right place to wait + retry.
            if sym in closed_symbols:
                logger.info(
                    f"ORB FC SWEEP: {sym} close submitted in Phase 1 — "
                    f"awaiting fill via VERIFY (not a SWEEP orphan)"
                )
                continue
            if sym not in orb_owned:
                logger.warning(
                    f"ORB FC SWEEP: {sym} is on the account but is NOT an "
                    f"ORB position (no open ORB trade row) — leaving it "
                    f"untouched. Shared account: {sym} belongs to another "
                    f"strategy/project."
                )
                continue
            logger.warning(
                f"ORB FC SWEEP: Alpaca position {sym} survived engine-state "
                f"close pass — orphan from prior crash/drift, closing now"
            )
            try:
                self._cancel_symbol_open_orders(sym)
                _time.sleep(self._FC_PHASE1B_PRE_CLOSE_SLEEP_S)
                result = self._close_position_with_held_qty_retry(sym)
                close_oid = (result or {}).get('id', '?')
                if result and result.get('id'):
                    phase1_close_orders[sym] = result['id']
                logger.warning(
                    f"ORB FC SWEEP: closed orphan {sym} (order={close_oid})"
                )
                self._notify(
                    f"{self.tg_prefix} ⚠️ FC SWEEP: closed orphan {sym} "
                    f"(not tracked in engine state)"
                )
                closed += 1
                closed_symbols.append(sym)
            except Exception as e:
                # Bug-3 fix (post-code-review): defer alert to end-of-FC
                # summary. VERIFY may still recover this orphan.
                failed.append(sym)
                sweep_close_failed.append(sym)
                logger.warning(
                    f"ORB FC SWEEP: {sym} orphan close failed: {e} — "
                    f"will retry in VERIFY"
                )

        # Post-FC verification: confirm Alpaca shows zero positions.
        # 2026-05-07 hardening (ASTX 5/6 post-mortem):
        #   - Verify with grace: poll Alpaca up to 10s, succeed as soon as
        #     position is gone. The previous 1s sleep was below typical
        #     Alpaca ACK latency and false-positive'd FC failures.
        #   - Retry on failure: re-close + re-verify up to 3 times with
        #     5s/10s/15s backoff. Total max ~45s, well within the 15-min
        #     FC window. Loud CRITICAL alert only if all 3 retries fail.
        #   - DB sync: on success, fetch each closed symbol's actual sell
        #     order from Alpaca and write exit_price/pnl to DB. Closes the
        #     async-watcher gap that left phantom-open rows for ASTX 5/6,
        #     NVOX 5/1, CRML 5/4.
        max_retries = self.fc_retry_count
        backoffs_s = self.fc_retry_backoffs_s
        verify_passed = False
        last_still_open: List = []
        for attempt in range(max_retries):
            if self._shutdown_in_progress():
                logger.warning(
                    f"FC VERIFY: engine shutdown in progress — stopping "
                    f"before attempt {attempt+1}/{max_retries}, not "
                    f"submitting further close orders"
                )
                break
            still_open = self._verify_flat_with_grace(
                max_wait_s=self.fc_verify_max_wait_s,
                poll_interval_s=self.fc_verify_poll_interval_s,
                orb_owned=orb_owned,
            )
            last_still_open = still_open
            if not still_open:
                verify_passed = True
                if attempt > 0:
                    logger.info(
                        f"FC VERIFY: passed on retry {attempt+1}/{max_retries}"
                    )
                break
            if self._shutdown_in_progress():
                logger.warning(
                    f"FC VERIFY: engine shutdown in progress — stopping "
                    f"after attempt {attempt+1}/{max_retries}, not "
                    f"submitting further close orders "
                    f"({len(still_open)} position(s) unresolved)"
                )
                break
            still_syms = [
                getattr(p, 'symbol', None)
                or (p.get('symbol') if isinstance(p, dict) else '?')
                for p in still_open
            ]
            still_syms = [s for s in still_syms if s]
            logger.warning(
                f"FC VERIFY attempt {attempt+1}/{max_retries}: "
                f"{len(still_open)} position(s) STILL open: "
                f"{','.join(still_syms)} — re-closing"
            )
            # Bug 4 fix (GLWG 2026-05-11): on non-final attempts, check if
            # a Phase-1/SWEEP close order is still in flight. If yes, let
            # it work — don't cancel + duplicate. Pre-fix, FC VERIFY blindly
            # cancelled any open order and submitted a fresh close, which
            # killed Phase-1's d086167a 12s after submission (it may have
            # been seconds from filling) and submitted duplicate d315539c.
            # Final attempt (attempt == max_retries - 1): force cancel +
            # close to break a wedged state (prevents leaking past FC).
            #
            # Bug-2 fix (post-code-review): check OUR specific close
            # order_id, not "any pending sell". Prevents waiting on a
            # stranded bracket leg (e.g., partial cancel failure left
            # the SL leg alive — that's NOT a close-in-progress).
            is_final_attempt = (attempt == max_retries - 1)
            for sym in still_syms:
                try:
                    prior_close_id = phase1_close_orders.get(sym)
                    if (
                        not is_final_attempt
                        and prior_close_id
                        and self._is_close_order_still_pending(prior_close_id)
                    ):
                        logger.info(
                            f"FC VERIFY attempt {attempt+1}/{max_retries}: "
                            f"{sym} close {prior_close_id[:8]} still "
                            f"pending — letting it work; recheck after backoff"
                        )
                        continue
                    self._cancel_symbol_open_orders(sym)
                    _time.sleep(self._FC_PHASE1B_PRE_CLOSE_SLEEP_S)
                    result = self._close_position_with_held_qty_retry(sym)
                    if result and result.get('id'):
                        phase1_close_orders[sym] = result['id']
                    if sym not in closed_symbols:
                        closed_symbols.append(sym)
                except Exception as e:
                    logger.warning(
                        f"FC VERIFY retry {attempt+1}: close {sym} failed: {e}"
                    )
            # Backoff before next verify (except after the last attempt)
            if attempt < max_retries - 1:
                backoff = (backoffs_s[attempt] if attempt < len(backoffs_s)
                           else (backoffs_s[-1] if backoffs_s else 5))
                _time.sleep(backoff)

        # Bug-3 fix (post-code-review): consolidated end-of-FC alert.
        # Pre-fix each phase fired its own CRITICAL on transient errors,
        # producing 2-3 alerts per FC even when VERIFY recovered cleanly
        # (GLWG 2026-05-11: false-alarm "WILL leak overnight" fired while
        # the close was 30s from filling). Now: phases log warnings, this
        # is the ONE alert iff positions truly remain open after all
        # phases. Diagnostic context (helper_exhausted / sweep_close_failed)
        # is included so the operator can see which phase each failure
        # came from.
        if self._shutdown_in_progress():
            # Already warned once (SWEEP and/or VERIFY, above) — the
            # engine is shutting down, not failing to flatten. A CRITICAL
            # "MANUAL ACTION REQUIRED" alert here would be the exact noise
            # this fix exists to remove (2026-10-01 20:04-20:10 UTC
            # incident, docs/orb_shutdown_hygiene_20261001.md).
            pass
        elif not verify_passed:
            still_syms = [
                getattr(p, 'symbol', None)
                or (p.get('symbol') if isinstance(p, dict) else '?')
                for p in last_still_open
            ]
            still_syms = [s for s in still_syms if s]
            self._notify_error(
                f"ORB FC FINAL FAILURE: {len(still_syms)} position(s) STILL "
                f"open after Phase1+SWEEP+VERIFY({max_retries} retries): "
                f"{','.join(still_syms)}. "
                f"helper_exhausted={helper_exhausted or 'none'}, "
                f"sweep_close_failed={sweep_close_failed or 'none'}. "
                f"MANUAL ACTION REQUIRED before market close."
            )
        elif helper_exhausted or sweep_close_failed:
            # Transient phase failures, all resolved by later phases —
            # log for observability but no operator alert needed.
            logger.info(
                f"ORB FC: VERIFY recovered transient failures — "
                f"helper_exhausted={helper_exhausted}, "
                f"sweep_close_failed={sweep_close_failed}"
            )

        # DB sync: even on partial success, sync the symbols we know we closed.
        # This is the path that recovers exit_price for the trades whose
        # async sell-fill events were missed by the TradingStream watcher.
        if closed_symbols:
            try:
                self._sync_db_after_fc(closed_symbols)
            except Exception as e:
                logger.warning(f"FC DB SYNC: failed (non-fatal): {e}")

        if self.notify_on_force_close and self.notifier and closed > 0:
            self._notify(
                f"{self.tg_prefix} FORCE-CLOSE at "
                f"{self.force_close_hour_et:02d}:{self.force_close_minute_et:02d} — "
                f"{closed} positions closed"
                + (f" / {len(failed)} FAILED ({','.join(failed)})" if failed else "")
            )

        # Daily summary — fires once per day at force-close. Telegram + log.
        if not self.daily_summary_sent:
            self.send_daily_report()
            self.daily_summary_sent = True

        return closed

    def send_daily_report(self) -> None:
        """Log + (optionally) telegram-send today's ORB telemetry.

        Key metrics:
          - Fill rate (filled / placed). BT expected ~73% overall, 75% median/day.
            Paper-phase divergence from this range is an early-warning signal.
          - Daily P&L
          - Time-stop cancellations (target ~27% of placements)
        """
        placed = self.daily_n_placed
        filled = self.daily_n_filled
        canceled = self.daily_n_time_stop_canceled
        fill_rate = (filled / placed) if placed else 0.0

        # 2026-10-30: the headline P&L is the LEDGER's (closed ORB rows for
        # today), not the in-memory counter — on 10/29 the Telegram said -$228
        # while the ledger closed at -$163 (force-close exit never reached
        # self.daily_pnl). In-memory is appended only when it drifts.
        pnl_text = f"${self.daily_pnl:+,.0f}"
        try:
            today_et = self._et_now().strftime('%Y-%m-%d')
            rows = self.db.get_trades_by_date(today_et) or []
            closed = [r for r in rows
                      if r.get('strategy') == STRATEGY_NAME
                      and str(r.get('trade_date'))[:10] == today_et  # DB hands back a date
                      and r.get('pnl') is not None]
            ledger_pnl = sum(float(r['pnl']) for r in closed)
            ledger_exits = len(closed)
            pnl_text = f"${ledger_pnl:+,.0f} ({ledger_exits} exits)"
            if abs(ledger_pnl - self.daily_pnl) > 1.0:
                pnl_text += f" | in-memory ${self.daily_pnl:+,.0f}"
                logger.warning(
                    f"ORB DAILY: ledger/in-memory P&L drift — ledger "
                    f"${ledger_pnl:+,.2f} ({ledger_exits} exits) vs in-memory "
                    f"${self.daily_pnl:+,.2f}"
                )
        except Exception as e:
            logger.warning(
                f"ORB DAILY: ledger P&L read failed ({e}) — falling back to "
                f"in-memory daily_pnl ${self.daily_pnl:+,.2f}"
            )

        summary = (
            f"{self.tg_prefix} DAILY: "
            f"placed={placed} filled={filled} canceled={canceled} "
            f"fill_rate={fill_rate:.0%} P&L={pnl_text}"
        )
        logger.info(f"ORB DAILY REPORT: {summary}")

        if self.notifier and placed > 0:
            # Only Telegram if we actually placed orders — skip quiet days
            extra = ""
            if fill_rate < 0.50 and placed >= 3:
                extra = " ⚠️ LOW FILL RATE"
            elif fill_rate == 1.0 and placed >= 3:
                extra = " ✅ all filled"
            self._notify(summary + extra)

    # =====================================================================
    # Startup recovery
    # =====================================================================

    def sync_positions(self) -> None:
        """On startup: reconcile Alpaca state with DB for strategy='orb'.

        Restart-safe. Handles three states per DB trade:
          A. FILLED on Alpaca + in DB → rehydrate as open, call add_watch
          B. PENDING on Alpaca (stop-buy not yet triggered) + in DB as pending_new
             → rehydrate with order_id set → _process_pending_fills polls it
          C. DB open but Alpaca has no position + no pending order → stale; mark closed
        Does NOT touch bull flag / MACD wave positions (different AlpacaClient).
        """
        try:
            alpaca_positions = self.alpaca.get_open_positions()
        except Exception as e:
            logger.error(f"ORB.sync_positions: alpaca fetch failed: {e}")
            return

        # Fetch Alpaca pending orders (state B)
        alp_pending_orders = []
        try:
            from alpaca.trading.requests import GetOrdersRequest
            from alpaca.trading.enums import QueryOrderStatus
            alp_pending_orders = self.alpaca.trading_client.get_orders(
                GetOrdersRequest(status=QueryOrderStatus.OPEN)
            ) or []
        except Exception as e:
            logger.warning(f"ORB.sync_positions: get_orders(OPEN) failed: {e}")

        try:
            today_trades = self.db.get_open_trades(
                datetime.now(timezone.utc).date(), strategy=STRATEGY_NAME
            ) if hasattr(self.db, 'get_open_trades') else []
        except Exception as e:
            logger.error(f"ORB.sync_positions: db query failed: {e}")
            today_trades = []

        # Build lookups
        alp_pos_by_sym: Dict[str, dict] = {}
        for p in alpaca_positions:
            sym = getattr(p, 'symbol', None) or (p.get('symbol') if isinstance(p, dict) else None)
            if sym:
                alp_pos_by_sym[sym] = p
        alp_pending_by_id: Dict[str, object] = {}
        for o in alp_pending_orders:
            oid = str(getattr(o, 'id', '') or (o.get('id', '') if isinstance(o, dict) else ''))
            if oid:
                alp_pending_by_id[oid] = o

        # Match DB open trades against Alpaca state
        recovered = 0
        recovered_pending = 0
        for t in today_trades:
            sym = t.get('symbol')
            order_id = str(t.get('order_id') or '')
            db_status = t.get('order_status') or ''
            alp_pos = alp_pos_by_sym.get(sym)

            # Race-A fix (2026-06-06): an exit_pending_verification row was
            # emitted by StopMonitor.BRANCH_LAST_RESORT — the orphan_reconciler
            # owns it from this point. Skip the State A/B/C rehydrate paths;
            # re-creating a StopMonitor watch with a stale hard_stop would
            # bypass the reconciler (which would then skip the symbol because
            # it's back in open_positions).
            if db_status == 'exit_pending_verification':
                continue

            # State B: order still pending on Alpaca + DB shows pending
            if alp_pos is None and order_id and order_id in alp_pending_by_id:
                # Parse pattern_data for lock params
                import json as _json
                pdata = t.get('pattern_data') or {}
                if isinstance(pdata, str):
                    try:
                        pdata = _json.loads(pdata)
                    except (ValueError, TypeError):
                        pdata = {}
                # Recover ORIGINAL submit time from DB so the time-stop cancel
                # clock doesn't get reset by restart. Prefer the explicit
                # order_submitted_at column (written at submit); fall back to
                # created_at (always present) for legacy trades that predate
                # the explicit column.
                submit_ts = (
                    t.get('order_submitted_at')
                    or t.get('created_at')
                    or datetime.now(timezone.utc)
                )
                # DB may return naive strings — normalize to tz-aware UTC
                if isinstance(submit_ts, str):
                    try:
                        from dateutil.parser import isoparse as _iso
                        submit_ts = _iso(submit_ts)
                    except Exception:
                        submit_ts = datetime.now(timezone.utc)
                if submit_ts.tzinfo is None:
                    submit_ts = submit_ts.replace(tzinfo=timezone.utc)
                # 2026-11-11: the broker's own submit timestamp is the clock
                # authority after a restart (DB column may be missing/stale);
                # an order already past the time stop is flagged here and is
                # cancelled by the first check_entries tick (line ~3603).
                submit_ts = self._adopted_order_submit_ts(
                    alp_pending_by_id.get(order_id), submit_ts)
                _adopt_age = (datetime.now(timezone.utc) - submit_ts).total_seconds() / 60.0
                if _adopt_age >= self.time_stop_minutes:
                    logger.warning(
                        f"ORB.sync: {sym} order {order_id} adopted PAST its time stop "
                        f"(age {_adopt_age:.0f}min >= {self.time_stop_minutes}min) — "
                        f"will be cancelled on the first check_entries tick")
                # Recover slippage-attribution fields persisted at submit
                bar_close = t.get('bar_close_price')
                entry_ask = t.get('entry_quote_ask')
                pos = OpenPosition(
                    symbol=sym,
                    entry_price=float(t.get('entry_price') or 0.0),
                    stop_price=float(t.get('stop_loss_price') or 0.0),
                    shares=int(t.get('shares') or 0),
                    trade_id=int(t['id']),
                    order_id=order_id,  # CRITICAL: populated = pending; _process_pending_fills will poll
                    entry_time=submit_ts,
                    range_high=float(pdata.get('range_high', 0.0)),
                    range_low=float(pdata.get('range_low', 0.0)),
                    lock_arm_at_r=float(pdata.get('lock_arm_at_r', 1.5)),
                    lock_stop_r=float(pdata.get('lock_stop_r', 1.0)),
                    composite_score=float(pdata.get('composite_score', 0.0)),
                    quintile=str(pdata.get('quintile', 'Q3')),
                    bar_close_price=(float(bar_close) if bar_close else float(pdata.get('range_high', 0.0)) or None),
                    order_submitted_at=submit_ts,
                    entry_quote_ask=(float(entry_ask) if entry_ask else None),
                    pool_id=str(pdata.get('pool_id') or 'production'),
                    pool_exit=dict(pdata.get('pool_exit') or {}),
                )
                self.open_positions[sym] = pos
                # 2026-05-08 fix: ALWAYS register the recovered pending order
                # on self.candidates, creating a stub CandidateState if needed.
                # Pre-fix, the conditional `if sym in self.candidates` made
                # restart-recovered pending orders invisible to
                # _cancel_stale_pending_orders (which iterates self.candidates),
                # so the 60-min time_stop never fired post-restart.
                # CORD 5/7 was the symptom: my 13:53 ET restart killed the
                # old process before time_stop's 10:35 deadline; the new
                # process recovered CORD into open_positions but NOT into
                # candidates → CORD's buy-stop stayed live until 11:22 ET,
                # 47 min past the cancel deadline.
                if sym not in self.candidates:
                    self.candidates[sym] = CandidateState(symbol=sym)
                    self.candidates[sym].plan_submitted = True
                self.candidates[sym].order_id = order_id
                self.candidates[sym].order_submitted_at = submit_ts
                recovered_pending += 1
                logger.info(
                    f"ORB.sync: {sym} rehydrated as PENDING "
                    f"(order {order_id}, submitted {submit_ts.isoformat()}, "
                    f"age {(datetime.now(timezone.utc) - submit_ts).total_seconds()/60:.1f}min, "
                    f"will poll for fill)"
                )
                continue

            # State C: DB open but nothing on Alpaca
            if alp_pos is None:
                logger.warning(f"ORB.sync: {sym} DB open but not on Alpaca — marking stale")
                try:
                    self.db.update_trade(t['id'], {'order_status': 'stale_closed'})
                except Exception:
                    pass
                continue
            # Parse pattern_data (stored as JSON string in DB)
            import json as _json
            pdata = t.get('pattern_data') or {}
            if isinstance(pdata, str):
                try:
                    pdata = _json.loads(pdata)
                except (ValueError, TypeError):
                    pdata = {}
            if not isinstance(pdata, dict):
                pdata = {}
            # Rehydrate. Winner stack (P0-4 + review P1-7):
            #   * stop comes from stop_loss_price, which _confirm_fill now
            #     writes as the FLOORED stop when the ATR floor is on — a
            #     restart can no longer silently revert to range_low.
            #   * scale state is DATA-driven (scaled_at IS NOT NULL), never
            #     flag-gated: shares -= scale_qty, scale_pnl/scaled_at
            #     restored, watch re-added with scale_done=True. Rollback
            #     (flag off + restart) with an open scaled position stays
            #     correct because none of this consults the flags.
            #   * lock param defaults come from config (planner), not the
            #     stale 1.5/1.0 literals (P0-4 note: don't add state to a
            #     path that forgets state — pdata carries the real values
            #     for all post-2026-04 trades; the default is a last resort).
            #     Known pre-existing limitation (unchanged): lock_armed is
            #     not persisted, so an armed lock re-arms on the next touch.
            db_scale_qty = int(t.get('scale_qty') or 0)
            db_scaled_at = t.get('scaled_at')
            db_shares = int(t.get('shares') or 0)
            runner_shares = db_shares - (db_scale_qty if db_scaled_at else 0)
            if runner_shares < 0:
                logger.error(
                    f"ORB.sync: {sym} scale_qty {db_scale_qty} > shares "
                    f"{db_shares} — clamping runner to 0 (row needs manual "
                    f"review)")
                runner_shares = 0
            pos = OpenPosition(
                symbol=sym,
                entry_price=float(t.get('fill_price') or t.get('entry_price') or 0.0),
                stop_price=float(t.get('stop_loss_price') or 0.0),
                shares=runner_shares,
                trade_id=int(t['id']),
                order_id=str(t.get('order_id') or ''),
                entry_time=t.get('filled_at') or datetime.now(timezone.utc),
                range_high=float(pdata.get('range_high', 0.0)),
                range_low=float(pdata.get('range_low', 0.0)),
                lock_arm_at_r=float(pdata.get(
                    'lock_arm_at_r',
                    getattr(getattr(self, 'planner', None),
                            'lock_arm_at_r', 1.75))),
                lock_stop_r=float(pdata.get(
                    'lock_stop_r',
                    getattr(getattr(self, 'planner', None),
                            'lock_stop_r', 0.5))),
                composite_score=float(pdata.get('composite_score', 0.0)),
                quintile=str(pdata.get('quintile', 'Q3')),
                atr14=pdata.get('atr14'),
                # 2026-09-30 fix: this row is being rehydrated FROM an
                # already-filled DB record — a later _confirm_fill
                # re-entry (restart reconciliation) must not re-stamp it.
                already_confirmed=bool(t.get('fill_price') or t.get('filled_at')),
                pool_id=str(pdata.get('pool_id') or 'production'),
                pool_exit=dict(pdata.get('pool_exit') or {}),
                # ORB ADD-ON restart rehydration (owner 2026-10-01): runtime
                # state only (adds/combined price) -- shares already carries
                # the combined qty via db_shares above. The per-pool
                # add_on_cfg OVERRIDE itself is not persisted (known scoped
                # limitation): a pool position falls back to production's
                # ORBEngine.add_on_cfg after a restart rather than reverting
                # to disabled, so a live add-on pool never silently goes
                # inert across a restart.
                add_count=len(dict(pdata.get('add_on') or {}).get('adds') or []),
                adds=list(dict(pdata.get('add_on') or {}).get('adds') or []),
                combined_avg_price=(dict(pdata.get('add_on') or {}).get('add_avg_px')),
                add_be_leg=(dict(pdata.get('add_on') or {}).get('add_be_leg')),
                add_be_pnl=float(dict(pdata.get('add_on') or {}).get('add_be_pnl') or 0.0),
                add_stop_leg_ids=_add_stop_ids_from_pdata(pdata),
            )
            if db_scaled_at:
                pos.scale_qty = db_scale_qty
                pos.scale_price = (float(t['scale_price'])
                                   if t.get('scale_price') else None)
                pos.scale_pnl = float(t.get('scale_pnl') or 0.0)
                pos.scaled_at = db_scaled_at
                pos.scale_armed = True
                logger.info(
                    f"ORB.sync: {sym} rehydrated MID-SCALE — runner "
                    f"{runner_shares}sh (scale leg {db_scale_qty}sh @ "
                    f"{t.get('scale_price')}, banked "
                    f"${pos.scale_pnl:+,.2f}), stop ${pos.stop_price:.2f}"
                )
            self.open_positions[sym] = pos
            # Re-register StopMonitor watch
            if self.stop_monitor is not None:
                try:
                    risk_per_share = max(pos.entry_price - pos.stop_price, 0.0)
                    self.stop_monitor.add_watch(
                        symbol=sym,
                        stop_price=pos.stop_price,
                        shares=pos.shares,
                        tp_leg_id='',
                        sl_leg_id='',
                        trade_db_id=pos.trade_id,
                        entry_price=pos.entry_price,
                        risk_per_share=risk_per_share,
                        strategy=STRATEGY_NAME,
                        lock_arm_at_r=pos.lock_arm_at_r,
                        lock_stop_r=pos.lock_stop_r,
                        lock_r_unit=max(pos.range_high - pos.range_low, 0.0),
                        scale_done=bool(db_scaled_at),
                    )
                    # Un-scaled position + flag on: arm the scale trigger now
                    # (touchgo is inert for rehydrated positions — resolved
                    # by definition; _maybe_arm_scale handles tiny-qty).
                    self._maybe_arm_scale(pos)
                except Exception as e:
                    logger.error(f"ORB.sync: re-watch {sym} failed: {e}")
            recovered += 1

        # Orphan detection: Alpaca has positions we don't track.
        # Cause (seen 2026-04-20→21): force-close failed → position carried
        # overnight → today's sync_positions queries get_open_trades(today)
        # which returns 0 rows → ORB engine has no tracker for a live
        # Alpaca position. Without this alert the position drifts unmanaged.
        orphans = [
            sym for sym in alp_pos_by_sym
            if sym not in self.open_positions
        ]
        if orphans:
            # Summary log (no Telegram) — the reconciler's per-orphan
            # alerts below ARE rate-limited (alert_cooldown_minutes).
            # Pre-2026-06-05 we Telegram'd this summary unconditionally,
            # which produced a duplicate alert per sync cycle for any
            # long-lived orphan (e.g., 10 days × 1 alert/min = ~14k spam).
            details = []
            for sym in orphans:
                p = alp_pos_by_sym[sym]
                try:
                    qty = int(getattr(p, 'qty', 0) or (p.get('qty', 0) if isinstance(p, dict) else 0))
                    avg = float(getattr(p, 'avg_entry_price', 0) or
                                (p.get('avg_entry_price', 0) if isinstance(p, dict) else 0))
                    upl = float(getattr(p, 'unrealized_pl', 0) or
                                (p.get('unrealized_pl', 0) if isinstance(p, dict) else 0))
                    details.append(f"{sym} qty={qty} avg=${avg:.2f} upl=${upl:+.0f}")
                except Exception:
                    details.append(f"{sym} (parse-failed)")
            # WARNING not ERROR (2026-09-27): at this point ownership is
            # NOT yet known — the reconciler below classifies owned vs.
            # foreign. Most orphans on this shared account are the owner's
            # own manual trades (routine, not anomalies — 8/17 directive).
            # A genuinely unexplained orphan (e.g., reconciler DB lookup
            # failure) still logs ERROR from within the reconciler itself.
            logger.warning(
                f"ORB: orphan(s) detected — {'; '.join(details)} — "
                f"deferring to reconciler for classification + action"
            )

            # 2026-06-05: orphan reconciler replaces the old in-engine
            # ownership check (_orb_owned_symbols → get_open_trades), which
            # excluded the exact rows we need to reconcile (rows where
            # exit_reason='stop_loss_unconfirmed' had a fake exit_price
            # written). That deadlock hid QBTZ for 4 days. The hardened
            # multi-signal predicate (strategy + stale + avg-entry + qty)
            # is safe to run any time of day — same-day fresh entries are
            # excluded by the cross-day stale-signal check.
            try:
                cfg = getattr(self, 'orphan_reconciler_cfg', None) or ReconcilerConfig()
                # alp_pos_by_sym was built at the top of sync_positions —
                # pass it in instead of re-hitting Alpaca.
                broker_snapshot = []
                for p in alp_pos_by_sym.values():
                    try:
                        broker_snapshot.append({
                            'symbol': getattr(p, 'symbol', None) or p.get('symbol'),
                            'qty': int(getattr(p, 'qty', 0) or
                                       (p.get('qty', 0) if isinstance(p, dict) else 0)),
                            'avg_entry_price': float(
                                getattr(p, 'avg_entry_price', 0) or
                                (p.get('avg_entry_price', 0) if isinstance(p, dict) else 0)
                            ),
                            'unrealized_pl': float(
                                getattr(p, 'unrealized_pl', 0) or
                                (p.get('unrealized_pl', 0) if isinstance(p, dict) else 0)
                            ),
                        })
                    except Exception:
                        continue
                reconcile_strategy_orphans(
                    strategy=STRATEGY_NAME, alpaca=self.alpaca, db=self.db,
                    notifier=self.notifier,
                    tracked_symbols=set(self.open_positions.keys()),
                    cfg=cfg,
                    broker_positions=broker_snapshot,
                    peer_strategies=peer_strategies_for(
                        STRATEGY_NAME, getattr(self, 'peer_clients_by_strategy', None)),
                )
            except Exception as e:
                logger.error(
                    f"ORB: orphan reconciler raised: {e} — sync continues"
                )

        # ORB target-resting-limit boot/sync reconciliation (rule 7,
        # docs/orb_target_limit_spec_20260929.md): any `orb-tp-*` order with
        # no matching open (target_resting) position is an orphan — cancel
        # it and WARN. Best-effort and non-fatal to sync_positions by
        # construction (own try/except) — a failure here just means an
        # orphan survives to the NEXT sync pass, not a crash.
        if getattr(self, 'target_resting_limit_enabled', False):
            try:
                from alpaca.trading.requests import GetOrdersRequest
                from alpaca.trading.enums import QueryOrderStatus
                open_orders_raw = self.alpaca.trading_client.get_orders(
                    GetOrdersRequest(status=QueryOrderStatus.OPEN)
                ) or []
                open_orders = [
                    {
                        'id': str(getattr(o, 'id', '') or ''),
                        'symbol': str(getattr(o, 'symbol', '') or ''),
                        'client_order_id': str(getattr(o, 'client_order_id', '') or ''),
                    }
                    for o in open_orders_raw
                ]
                targeted_symbols = {
                    sym for sym, p in self.open_positions.items()
                    if getattr(p, 'target_resting', False)
                }
                orphan_result = reconcile_orphan_targets(
                    self.alpaca, targeted_symbols, open_orders,
                )
                if orphan_result['orphans_cancelled'] or orphan_result['orphans_cancel_failed']:
                    logger.warning(
                        f"ORB: target-resting-limit orphan reconciliation — "
                        f"cancelled {orphan_result['orphans_cancelled']}, "
                        f"failed to cancel {orphan_result['orphans_cancel_failed']}"
                    )
            except Exception as e:
                logger.error(
                    f"ORB: target-resting-limit orphan reconciliation "
                    f"raised: {e} — sync continues; a stray orb-tp-* order "
                    f"may survive until the next sync pass"
                )

            # Rule 7, explicit-fallback half (2026-09-29 follow-up): scope
            # gap — target_resting/target_price live only on the in-memory
            # OpenPosition (not persisted), so they never survive a restart.
            # This is NOT silent: exactly one WARNING per affected symbol,
            # naming it, so the daily log makes the fallback visible instead
            # of a reader having to infer it. The position itself needs no
            # other handling here — _fire_touchgo_exit already falls back to
            # today's chase-and-sell path whenever pos.target_resting is
            # False (the dataclass default), which is unconditionally true
            # for every rehydrated position.
            try:
                no_target_syms = [
                    sym for sym, p in self.open_positions.items()
                    if not getattr(p, 'target_resting', False)
                ]
                for sym in no_target_syms:
                    logger.warning(
                        f"ORB: {sym} has no resting TP tracked after "
                        f"sync_positions (target_resting_limit is ON) — "
                        f"falling back to today's tag-and-sell touchgo path "
                        f"for this position for the rest of the day"
                    )
            except Exception as e:
                logger.error(
                    f"ORB: target-resting-limit no-TP fallback scan raised: "
                    f"{e} — sync continues"
                )

        logger.info(
            f"ORB.sync_positions: {recovered} filled + {recovered_pending} pending rehydrated; "
            f"{len(self.open_positions)} tracked; "
            f"{len(alp_pos_by_sym)} Alpaca positions, "
            f"{len(alp_pending_by_id)} Alpaca pending orders"
            + (f"; {len(orphans)} ORPHAN(s): {','.join(orphans)}" if orphans else "")
        )

    def reset_daily(self) -> None:
        """Clear day-scoped state. Called at day boundary BEFORE building the
        next day's universe. DOES NOT touch open_positions — those persist
        across day boundary if somehow not closed at 15:45.

        Lock-guarded: the entry drain thread reads `candidates` continuously.
        """
        with self._lock:
            self._reset_daily_locked()

    def _reset_daily_locked(self) -> None:
        """reset_daily body — caller holds `_lock`."""
        self._open_tick_exhausted_streak = 0
        self._first_rank_defer_active = False
        self._first_rank_defer_started = None
        self._first_rank_grace_end_utc = None
        self._first_burst_done = False
        self._provisional_veto_reason.clear()
        self._provisional_state.clear()
        self._spread_quote_cache.clear()
        self._grace_skip_logged.clear()
        self._first_rank_grace_waited_on = []
        self._latency_phases = {}
        self.candidates.clear()
        self.universe.clear()
        self._symbol_pool.clear()
        self.universe_date = None
        self._bar_windows.clear()
        self._feature_context_cache = {}  # re-fetched next day with T-1 = today
        self._snapshot_cache = {}  # WARM-phase cache (prewarm_seed) — re-warmed next day
        self._snapshot_cache_date = None
        self.daily_pnl = 0.0
        self.daily_loss_limit_logged = False
        self.daily_n_placed = 0
        self.daily_n_filled = 0
        self.daily_n_time_stop_canceled = 0
        self.daily_summary_sent = False
        self._late_entry_cutoff_logged = False
        self._post_open_range_sweep_done = False
        self._daily_epoch += 1
        self._sweep_retry_used_today = False
        self._sweep_retry_count_today = 0          # retry passes run today (11/10 hardening)
        self._sweep_pass_count_today = 0           # fetch passes run today
        self._sweep_last_pass_mono = 0.0           # monotonic time of the last pass end
        self._sweep_initial_missing: List[str] = []  # rangeless at the first pass today
        self._sweep_classes_today: Dict[str, str] = {}  # sym -> no_bars/short_window_interior_gap/short_window_trailing/no_open_bar
        self._standin_skip_logged = set()
        self._sweep_degraded_alarmed_today = False  # the ERROR fires once per day
        self._pdr_vetoed_today = set()
        self._first_submit_latency_logged = False
        self._broker_submit_ts = []
        self._submit_spans = []
        self._preplace_armed_today = False
        self._preplace_ranked_today = False
        self._preplace_submitted_today = False
        self._preplace_reconciled_today = False
        self._preplace_state = {}
        self._preplace_vetoed = {}
        self._preplace_dropped_today = set()
        # A prior day's tripwire-forced dry mode must not carry over
        # (docs/live_guardrails_spec_20260925.md G2) — revert to the config
        # baseline every reset_daily; re-evaluated fresh if the tripwire
        # fires again today.
        self.strategy_dry_run = self._strategy_dry_run_cfg
        self._tripwire_forced_dry_today = False
        # Roll kill-rail notify latches: daily every day; weekly on ISO-week
        # change; month on month change. P&L itself is DB-derived, so the
        # latches only gate re-notification (breach persists across the roll
        # until P&L recovers). PDT block re-notifies once per day.
        et = self._et_now()
        self._kill_daily_notified = False
        self._kill_query_fail_notified = False
        self._pdt_block_notified = False
        wk = (et - timedelta(days=et.weekday())).strftime('%Y-%m-%d')
        mo = et.strftime('%Y-%m')
        if wk != self._kill_week_key:
            self._kill_week_key = wk
            self._kill_weekly_notified = False
            self._kill_weekly_flattened = False
        if mo != self._kill_month_key:
            self._kill_month_key = mo
            self._kill_month_notified = False
        # Drain any leftover bar events from yesterday
        try:
            while True:
                self._bar_event_queue.get_nowait()
        except queue.Empty:
            pass
        logger.info("ORBEngine.reset_daily: day state cleared")

    # =====================================================================
    # Helpers
    # =====================================================================

    def _daily_loss_limit_hit(self) -> bool:
        if self.daily_pnl <= self.daily_loss_limit_usd:
            if not self.daily_loss_limit_logged:
                logger.warning(
                    f"ORB: daily loss limit hit (pnl=${self.daily_pnl:+,.2f} "
                    f"<= limit=${self.daily_loss_limit_usd:+,.0f}) — blocking new entries"
                )
                if self.notify_on_daily_loss_limit and self.notifier:
                    self._notify(
                        f"{self.tg_prefix} DAILY LOSS LIMIT HIT "
                        f"(${self.daily_pnl:+,.2f}) — no new entries today"
                    )
                self.daily_loss_limit_logged = True
            return True
        return False

    # =====================================================================
    # Kill rails (B+ 2026-08-15, design §5) — DB-derived, ET-dated
    # =====================================================================

    def _et_now(self) -> datetime:
        """Market-clock now (ET). Kill windows + trade_date roll key on the ET
        session date, not the box's UTC wall clock."""
        now_utc = datetime.now(timezone.utc)
        try:
            from zoneinfo import ZoneInfo
            return now_utc.astimezone(ZoneInfo('America/New_York'))
        except Exception:
            return now_utc - timedelta(hours=_et_offset_hours(now_utc))

    def _realized_orb_pnl(self, since_date: str) -> float:
        """Realized ORB P&L (closed rows) with trade_date >= since_date.

        DB-derived so it survives restarts (zero extra state). FAIL-CLOSED:
        any query error returns the -1e9 sentinel so the caller blocks new
        entries rather than trading blind (ignition lesson). Mirrors
        ignition_engine._realized_pnl."""
        path = getattr(self.db, '_trades_path', None)
        if path is None:
            # No real trades DB configured (e.g. a mock) — nothing to check;
            # stay INERT rather than read some default file (fail-open, logged).
            logger.warning("[ORB] realized-pnl: db has no _trades_path — "
                           "kill rail inert (no block)")
            return 0.0
        try:
            import sqlite3
            conn = sqlite3.connect(str(path), timeout=10)
            cur = conn.execute(
                "SELECT COALESCE(SUM(pnl),0) FROM trades WHERE "
                "strategy=? AND trade_date>=? AND pnl IS NOT NULL",
                (STRATEGY_NAME, since_date))
            v = float(cur.fetchone()[0] or 0.0)
            conn.close()
            return v
        except Exception as e:
            logger.error(f"[ORB] realized-pnl query failed ({e}) — "
                         f"FAIL-SAFE: treating as kill-breached")
            return -1e9

    def _kill_rails_blocked(self) -> Optional[str]:
        """Return a kill-rail reason blocking NEW entries, or None.

        Order of severity: month abandon > weekly > daily. Each rail
        Telegram-notifies once per still-breached period. Weekly additionally
        FLATTENS open ORB positions once. A pnl-query failure fails CLOSED
        (blocks) WITHOUT escalating to the abandon/flat actions (a transient
        DB error must not fire a MONTH ABANDON ping)."""
        if not self.kill_rails_enabled:
            return None
        et = self._et_now()
        today = et.strftime('%Y-%m-%d')
        week_start = (et - timedelta(days=et.weekday())).strftime('%Y-%m-%d')
        month_start = et.strftime('%Y-%m-01')
        dy = self._realized_orb_pnl(today)
        wk = self._realized_orb_pnl(week_start)
        mo = self._realized_orb_pnl(month_start)
        _SENTINEL = -1e8   # -1e9 fail-closed marker (well below any real loss)
        if min(dy, wk, mo) <= _SENTINEL:
            if not self._kill_query_fail_notified:
                self._kill_query_fail_notified = True
                logger.error("[ORB] kill-rail P&L query failed — FAIL-SAFE "
                             "blocking new entries until it recovers")
            return 'pnl_query_failed'
        if mo <= self.kill_month_abandon_usd:
            if not self._kill_month_notified:
                self._kill_month_notified = True
                logger.error(
                    f"[ORB] MONTH ABANDON — realized ${mo:+,.0f} <= "
                    f"${self.kill_month_abandon_usd:,.0f}; no new entries")
                self._notify(
                    f"{self.tg_prefix} MONTH ABANDON — realized ${mo:+,.0f} "
                    f"<= ${self.kill_month_abandon_usd:,.0f}. ORB back to zero; "
                    f"owner action required (restart needs approval, stopping "
                    f"does not). No new entries.")
            return 'month_abandon'
        if wk <= self.kill_weekly_usd:
            if not self._kill_weekly_notified:
                self._kill_weekly_notified = True
                logger.warning(
                    f"[ORB] WEEKLY KILL — realized ${wk:+,.0f} <= "
                    f"${self.kill_weekly_usd:,.0f}; flat + no new entries")
                self._notify(
                    f"{self.tg_prefix} WEEKLY KILL — realized ${wk:+,.0f} <= "
                    f"${self.kill_weekly_usd:,.0f}. Flattening + no new entries "
                    f"this week.")
            if not self._kill_weekly_flattened:
                self._kill_weekly_flattened = True
                try:
                    n = self.force_close_all()
                    logger.warning(f"[ORB] WEEKLY KILL flat: closed {n} "
                                   f"open ORB position(s)")
                except Exception as e:
                    logger.error(f"[ORB] WEEKLY KILL flat failed ({e}) — "
                                 f"positions keep their stops")
            return 'weekly_kill'
        if dy <= self.kill_daily_usd:
            if not self._kill_daily_notified:
                self._kill_daily_notified = True
                logger.warning(
                    f"[ORB] DAILY KILL — realized ${dy:+,.0f} <= "
                    f"${self.kill_daily_usd:,.0f}; no new entries today")
                self._notify(
                    f"{self.tg_prefix} DAILY KILL — realized ${dy:+,.0f} <= "
                    f"${self.kill_daily_usd:,.0f}. No new entries today "
                    f"(open positions keep their stops).")
            return 'daily_kill'
        return None

    # =====================================================================
    # PDT guard (B+ 2026-08-15, design §P1-10)
    # =====================================================================

    def init_account_guards(self) -> None:
        """Read the ORB account's type once (multiplier + equity) to decide
        whether the PDT day-trade counter is active this session. Called at
        boot (main.py) and lazily on the first entry check. Never raises —
        an account-read failure logs and leaves PDT DORMANT (fail-open: the
        broker still enforces PDT server-side; we lose only the pre-block)."""
        if self._pdt_active is not None:
            return
        if not self.pdt_guard_enabled:
            self._pdt_active = False
            self._pdt_account_type = 'guard_disabled'
            logger.info("[ORB] PDT guard disabled (config/env)")
            return
        try:
            info = self.alpaca.get_account_info()
            mult = float(info.get('multiplier', 1.0) or 1.0)
            equity = float(info.get('equity', 0.0) or 0.0)
            dtc = info.get('daytrade_count')
            # multiplier 1 == cash / no Reg-T margin; >1 == margin account.
            is_margin = mult > 1.0
            self._pdt_account_type = 'margin' if is_margin else 'cash'
            self._pdt_active = bool(
                is_margin and equity < self.pdt_equity_threshold_usd)
            logger.info(
                f"[ORB] PDT guard: account={self._pdt_account_type} "
                f"(multiplier={mult}, equity=${equity:,.0f}), "
                f"broker daytrade_count={dtc}, "
                f"counter_active={self._pdt_active} "
                f"(threshold ${self.pdt_equity_threshold_usd:,.0f}, "
                f"max {self.pdt_max_daytrades_5d}/5bd)")
            if self._pdt_account_type == 'cash':
                logger.info(
                    "[ORB] PDT: cash account — PDT does not apply, but T+1 "
                    "settlement does; $ deployed today is not reusable "
                    "tomorrow (monitor for good-faith violations)")
        except Exception as e:
            self._pdt_active = False
            self._pdt_account_type = 'unknown'
            logger.error(
                f"[ORB] PDT guard: account read failed ({e}) — counter "
                f"DORMANT this session (broker still enforces PDT server-side)")

    def _count_orb_daytrades_5d(self) -> int:
        """DB-derived count of ORB day-trades in the rolling 5-business-day
        window ending today (ET). Every filled ORB entry is a same-day round
        trip = 1 day trade, so we count filled ORB entries by trade_date over
        the last 5 business days. Restart-safe (no in-memory state)."""
        try:
            import sqlite3
            et = self._et_now()
            # 5 business days back inclusive of today: walk back over weekdays.
            days = []
            d = et.date()
            while len(days) < self.pdt_max_daytrades_5d + 2:
                if d.weekday() < 5:
                    days.append(d.isoformat())
                d -= timedelta(days=1)
            window_start = days[-1]   # oldest business day in the window
            path = getattr(self.db, '_trades_path', None)
            if path is None:
                logger.warning("[ORB] PDT count: db has no _trades_path — "
                               "counter inert (0 day-trades)")
                return 0
            conn = sqlite3.connect(str(path), timeout=10)
            cur = conn.execute(
                "SELECT COUNT(*) FROM trades WHERE strategy=? "
                "AND trade_date>=? AND fill_price IS NOT NULL",
                (STRATEGY_NAME, window_start))
            n = int(cur.fetchone()[0] or 0)
            conn.close()
            return n
        except Exception as e:
            # Fail-CLOSED for PDT: if we can't count, assume the cap is hit so
            # we never accidentally flag the account (a 90-day restriction is
            # far costlier than a skipped entry).
            logger.error(f"[ORB] PDT day-trade count failed ({e}) — "
                         f"FAIL-SAFE: treating cap as reached")
            return self.pdt_max_daytrades_5d

    def _pdt_would_block(self) -> bool:
        """True iff submitting a NEW ORB entry now would be the (max+1)th
        day-trade in the rolling 5-business-day window on a PDT-restricted
        account. No-op on cash accounts / equity >= threshold / guard off."""
        if self._pdt_active is None:
            self.init_account_guards()
        if not self._pdt_active:
            return False
        n = self._count_orb_daytrades_5d()
        if n >= self.pdt_max_daytrades_5d:
            if not self._pdt_block_notified:
                self._pdt_block_notified = True
                logger.warning(
                    f"[ORB] PDT BLOCK — {n} day-trade(s) in the rolling "
                    f"5-business-day window >= cap {self.pdt_max_daytrades_5d}; "
                    f"blocking new entries to avoid the 4th (PDT flag)")
                self._notify(
                    f"{self.tg_prefix} PDT BLOCK — {n} day-trades in 5bd "
                    f">= {self.pdt_max_daytrades_5d}; skipping new entries "
                    f"to keep the account off the PDT list.")
            return True
        return False

    def _slot_holders_today(self, entered: Set[str]) -> Set[str]:
        """Symbols that hold a slot today: entered, PDR/range vetoed or open, minus preplace-dropped.

        The one expression behind both the slot budget (`max_concurrent - len(...)`) and the dedup
        memory (`taken=`), so a later ranking burst remembers the family / super-group of every name
        that already holds a slot (2026-11-24 CRCD).
        """
        return (set(entered) | self._pdr_vetoed_today
                | set(self.open_positions)) - self._preplace_dropped_today

    def _ensure_asset_names(self, symbols: List[str]) -> None:
        """Register fund names for ranked symbols the dedup cannot group (2026-12-04 spec): for each symbol with no
        static family/super-group and no name in the shared map, fetch the name and register it. Never raises."""
        for sym in symbols:
            try:
                if symbol_family(sym) or symbol_super_group(sym) or asset_name(sym):
                    continue
                name = self.alpaca.get_asset_name(sym) if hasattr(self.alpaca, 'get_asset_name') else None
                if not isinstance(name, str) or not name.strip():
                    logger.warning(f"[ORB] FAMILY {sym}: no asset name — dedup cannot group it")
                    continue
                register_asset_name(sym, name)
                fam, grp = wrapper_family_from_name(sym, name)
                if fam or grp:
                    logger.info(f"[ORB] FAMILY {sym} -> {fam}/{grp} (name-derived)")
            except Exception as e:
                logger.warning(f"[ORB] FAMILY {sym}: asset-name lookup failed: {e}")

    def _log_dedup_drops(self, ranked: List[str], kept: List[str], taken: Set[str]) -> None:
        """INFO one line per name dropped by a family / super-group hold (not 'beyond max_keep')."""
        for sym, reason in dedup_dropped(
                ranked, kept, taken=taken, by_family=self.dedup_by_family,
                by_super_group=self.dedup_by_super_group).items():
            if reason != "beyond max_keep":
                logger.info("[ORB] DEDUP %s dropped — %s", sym, reason)

    def _symbols_entered_today_db(self) -> Set[str]:
        """Return the set of symbols that have ANY ORB trade today in DB —
        regardless of current status (pending, filled, closed, canceled, etc).

        Used by check_entries to enforce BT-parity daily caps:
          * max_concurrent entries total per day
          * 1 entry per symbol per day (no re-entry after stop-out)

        DB-backed so it survives restarts (in-memory CandidateState.plan_submitted
        and daily_n_placed counter are lost on every service restart — the
        source of the 2026-04-20 re-entry + new-entry-late bugs).
        """
        try:
            today = datetime.now(timezone.utc).date().isoformat()
            if hasattr(self.db, 'get_trades_by_date'):
                rows = self.db.get_trades_by_date(today) or []
                return {
                    t.get('symbol') for t in rows
                    if t.get('strategy') == STRATEGY_NAME and t.get('symbol')
                }
            return set()
        except Exception as e:
            logger.warning(f"ORB: _symbols_entered_today_db failed: {e}")
            return set()

    def _symbol_has_any_open_trade(self, symbol: str) -> bool:
        """FCFS cross-strategy check — if any strategy has symbol open today, skip."""
        try:
            today = datetime.now(timezone.utc).date()
            if not hasattr(self.db, 'get_open_trades'):
                return False
            # Check across all strategies (no strategy filter)
            all_open = self.db.get_open_trades(today)
            return any(t.get('symbol') == symbol for t in all_open)
        except Exception as e:
            logger.warning(f"ORB: FCFS check for {symbol} failed: {e}")
            return False

    @staticmethod
    def _position_symbol(p) -> Optional[str]:
        """Extract the ticker from an Alpaca position object or dict."""
        return (
            getattr(p, 'symbol', None)
            or (p.get('symbol') if isinstance(p, dict) else None)
        )

    def _orb_owned_symbols(self, lookback_days: int = 0) -> Set[str]:
        """Symbols ORB currently has an OPEN trade row for (strategy='orb').

        The authoritative "positions ORB owns" set. ORB shares its Alpaca
        account with bull flag (and, on some nodes, other projects), so
        every position-closing action — the force-close sweep, post-FC
        verify, and orphan auto-close — MUST scope to this set or it will
        flatten another strategy's position (2026-05-22: a divergence CLF
        short was one force-close away from being covered by ORB's sweep).

        Only OPEN ORB rows count (exit_price NULL, active order_status) —
        a closed row does NOT, because the symbol may since have been
        re-opened by another strategy on the shared account.

        Args:
            lookback_days: also scan open ORB rows from this many prior
                calendar days (0 = today only). Covers a position carried
                past a day boundary by a failed force-close.

        Returns:
            Set of symbols. Empty on DB error — the safe default: every
            caller treats "not ORB-owned" as "do not close".
        """
        if not hasattr(self.db, 'get_open_trades'):
            return set()
        owned: Set[str] = set()
        try:
            today = datetime.now(timezone.utc).date()
            for d in range(lookback_days + 1):
                day = (today - timedelta(days=d)).isoformat()
                for t in (self.db.get_open_trades(day, strategy=STRATEGY_NAME) or []):
                    sym = t.get('symbol')
                    if sym:
                        owned.add(sym)
        except Exception as e:
            logger.error(
                f"ORB: _orb_owned_symbols DB query failed: {e} — treating "
                f"ALL Alpaca positions as non-ORB (close nothing). Manual "
                f"review needed."
            )
            return set()
        return owned

    def _has_buying_power(self, required_usd: float) -> bool:
        try:
            info = self.alpaca.get_account_info() if hasattr(self.alpaca, 'get_account_info') else None
            if not info:
                return True  # optimistic if can't query
            bp = float(info.get('buying_power', 0.0))
            return bp >= required_usd
        except Exception as e:
            logger.warning(f"ORB: buying power check failed: {e}")
            return True

    def _get_spread_bps(self, symbol: str) -> Optional[float]:
        """Fetch current spread in bps via latest quote. None if unavailable."""
        try:
            if not hasattr(self.alpaca, 'get_latest_quote'):
                return None
            q = self.alpaca.get_latest_quote(symbol)
            bid = float(q.get('bid_price', 0.0))
            ask = float(q.get('ask_price', 0.0))
            if bid <= 0 or ask <= 0 or ask < bid:
                return None
            mid = (bid + ask) / 2.0
            spread = (ask - bid) / mid * 10000.0
            # Remember the live measurement (no extra fetch) so the first-rank
            # grace can skip a name whose placement the spread gate would reject.
            self._spread_quote_cache[symbol] = (time.time(), spread)
            return spread
        except Exception:
            return None

    def _save_pending_trade(
        self,
        plan: OrbTradePlan,
        order_id: str,
        submit_time: Optional[datetime] = None,
        submit_bid: float = 0.0,
        submit_ask: float = 0.0,
        submit_bid_size: int = 0,
        submit_ask_size: int = 0,
        atr14: Optional[float] = None,
    ) -> Optional[int]:
        """Insert pending_new trade record with strategy='orb'.

        Persists slippage-attribution fields at submit time so that:
          1. `_confirm_fill` can compute drift_bar_to_fill_bps + submit_to_fill_ms
             correctly even after a restart wipes the in-memory OpenPosition.
          2. `sync_positions` rehydration can restore the submit-time reference
             fields onto the OpenPosition (previously lost on restart).
          3. Time-stop cancel uses the ORIGINAL submit_time from DB, not the
             post-restart rehydration time.
        """
        import json as _json
        try:
            # Sizing attribution (2026-07-10): persist the PM$/news inputs
            # + final pm_mult so the EoD green-check can recompute the
            # expected mult and flag drift (scripts/daily_green_check.py).
            _pm_dv = self._pm_dollar_vols.get(plan.symbol)
            _news = self._news_flags.get(plan.symbol)
            pattern_data = _json.dumps({
                'range_high': plan.range_high,
                'range_low': plan.range_low,
                'range_size': plan.range_size,
                'composite_score': plan.composite_score,
                'quintile': plan.quintile,
                'adaptive_mult': plan.adaptive_mult,
                'lock_arm_at_r': plan.lock_arm_at_r,
                'lock_stop_r': plan.lock_stop_r,
                'pm_dollar_vol': _pm_dv,
                'has_news': (None if _news is None
                             else _news.get('n_articles', 0) > 0),
                'n_articles': (None if _news is None
                               else _news.get('n_articles', 0)),
                'news_headline': ('' if _news is None
                                  else _news.get('headline', '')),
                'asset_class': self._asset_class.get(plan.symbol),
                'anchor': self._anchor_for(plan.symbol, allow_api=False),
                'anchor_cohort': (anchor_cohort_counts(
                    self._anchor_for(s, allow_api=False)
                    for s in self.candidates.keys())
                    .get(self._anchor_cache.get(plan.symbol) or '', 0)),
                # the mult that ACTUALLY sized this plan (carried on the
                # plan — never recomputed here, so recorded == applied)
                'pm_mult': plan.pm_mult,
                # Winner stack (2026-08-22): recorded ATR-floor inputs so the
                # EoD drift check recomputes floored_stop from what live SAW
                # (research/orb rule: recorded == applied, pm_mult pattern).
                'atr14': atr14,
                'atr_floor_k': (self.atr_floor_k
                                if getattr(self, 'atr_floor_enabled', False)
                                else None),
                # PREREG_LIVE_UNION.md: 'production' or the add-on pool name
                # that selected this pick (set post-hoc on the plan by
                # _run_pool_selection — not a planner-native field).
                'pool': getattr(plan, 'pool', 'production'),
                # Gate extension (2026-10-01): the gate values that admitted
                # this pick into its pool — {} for production / ungated
                # pools (same post-hoc-attribute convention as 'pool').
                'pool_gates': getattr(plan, 'pool_gates', {}),
                # Owner 2026-10-01 ("be clear on its trades"): the SAME short
                # id tagging this pick's client_order_id and [ORB <pool_id>]
                # log/Telegram lines (trading.orb_addon_gates.pool_id_for) —
                # post-hoc attribute, same convention as 'pool'/'pool_gates'.
                'pool_id': getattr(plan, 'pool_id', 'production'),
                # P1 half-out at +1R (owner 2026-10-01): the resolved
                # exit-override dict (trading.orb_addon_gates.
                # resolve_pool_exit_params) -- {} for production / pools
                # that set none of EXIT_OVERRIDE_KEYS. Rehydrated onto the
                # OpenPosition on restart (ORBEngine.sync_positions) so a
                # pool's exit behaviour survives a restart instead of
                # reverting to production.
                'pool_exit': getattr(plan, 'pool_exit', {}) or {},
                # RVOL-at-09:35 risk tilt (sizing.rvol_tilt, owner
                # 2026-10-01, cell 1,694 Part B) — recorded even when the
                # hook is disabled (rvol/tercile None, mult 1.0, clamped
                # False) so the ledger always carries this column
                # (recorded == applied, same convention as pm_mult).
                'rvol_tilt': {
                    'rvol': getattr(plan, 'rvol_tilt_rvol', None),
                    'tercile': getattr(plan, 'rvol_tilt_tercile', None),
                    'mult': plan.rvol_tilt_mult,
                    'clamped': plan.rvol_tilt_clamped,
                },
            })
            now_utc = submit_time or datetime.now(timezone.utc)
            record = {
                'trade_date': now_utc.date().isoformat(),
                'symbol': plan.symbol,
                'side': 'buy',
                'entry_price': plan.entry_price,
                'stop_loss_price': plan.stop_price,
                'take_profit_price': 0,  # ORB has no fixed target
                'shares': plan.shares,
                'risk_per_share': plan.risk_per_share,
                'total_risk': plan.total_risk,
                'risk_reward_ratio': 0,
                'order_id': order_id,
                'order_status': 'pending_new',
                'fill_price': None,
                'filled_at': None,
                'exit_price': None,
                'exit_reason': None,
                'exited_at': None,
                'pnl': None,
                'pnl_pct': None,
                'pattern_data': pattern_data,
                'strategy': STRATEGY_NAME,
                'account': 'paper' if getattr(self.alpaca, 'is_paper', True) else 'live',
                # Slippage attribution baseline (set ONCE at submit; consumed at fill)
                'order_submitted_at': now_utc,
                'bar_close_price': plan.range_high,  # BT reference = range_high
                'entry_quote_bid': submit_bid if submit_bid > 0 else None,
                'entry_quote_ask': submit_ask if submit_ask > 0 else None,
                'entry_quote_bid_size': submit_bid_size if submit_bid_size > 0 else None,
                'entry_quote_ask_size': submit_ask_size if submit_ask_size > 0 else None,
                'entry_quote_spread': (
                    (submit_ask - submit_bid)
                    if submit_bid > 0 and submit_ask > 0 else None
                ),
            }
            trade_id = self._save_trade_recovering(record, plan.symbol, order_id)
            return int(trade_id) if trade_id else None
        except Exception as e:
            logger.error(f"ORB: save_trade failed for {plan.symbol}: {e}")
            return None

    def _save_trade_recovering(self, record: Dict[str, object], symbol: str, order_id: str):
        """save_trade, never orphaning a row that actually landed.

        2026-11-19: a shared-connection commit race made save_trade raise although the row was
        committed (by the other thread), so two live orders were dropped from tracking. On an
        exception: if the row exists by order_id adopt its id (WARNING); else retry once
        (WARNING on success); a second failure propagates to the caller's ERROR path.
        """
        try:
            return self.db.save_trade(record)
        except Exception as e:
            logger.warning(f"ORB: save_trade raised for {symbol} ({e}) — checking whether the row landed")
        row = self.db.get_trade_by_order_id(order_id)
        if row:
            logger.warning(f"ORB: {symbol} row for order {order_id} exists (id {row['id']}) although "
                           f"save_trade raised — commit raced another thread; adopting it")
            return int(row['id'])
        trade_id = self.db.save_trade(record)
        logger.warning(f"ORB: {symbol} save_trade retry succeeded for order {order_id} (id {trade_id})")
        return trade_id

    def _handle_reject(self, symbol: str, reject: PlannerReject) -> None:
        if reject.reason == 'spread_gate' and self.notify_on_spread_skip and self.notifier:
            self._notify(
                f"{self.tg_prefix} {symbol} spread skip — "
                f"{reject.details.get('spread_bps', 0):.0f}bps > {self.max_spread_bps:.0f}bps"
            )
        logger.info(f"ORB: {symbol} rejected ({reject.reason}) — {reject.details}")

    def _shutdown_in_progress(self) -> bool:
        """True once this engine is shutting down. A `getattr` default
        keeps this safe on lightweight test doubles that don't set
        `shutdown_requested`; every real ORBEngine instance initializes it
        to False (see __init__)."""
        return bool(getattr(self, 'shutdown_requested', False))

    @staticmethod
    def _is_interpreter_shutdown_error(exc: BaseException) -> bool:
        """True for CPython's "cannot schedule new futures after interpreter
        shutdown" RuntimeError (concurrent.futures.thread's atexit guard,
        raised when the process's main thread has already returned and
        some other call tries to use a thread-pool executor to reach
        Alpaca/Telegram). This is a process-exit condition, never a
        retryable network fault — callers must log ONE WARNING and stop,
        never ERROR, never a Telegram send (2026-10-01 20:04-20:10 UTC
        incident: 24 ERRORs + a Telegram rate-cap hit chasing 4 HOD
        positions that could never fill after the regular close —
        docs/orb_shutdown_hygiene_20261001.md)."""
        # Matched on the MESSAGE, not the type: AlpacaClient wraps the RuntimeError in
        # AlpacaAPIError("Failed to get open positions: cannot schedule new futures
        # after interpreter shutdown"), which the isinstance check missed (10/2 close:
        # the verify poll logged it every second until exit).
        return 'interpreter shutdown' in str(exc)

    def _verify_flat_with_grace(
        self, max_wait_s: int = 10, poll_interval_s: float = 1.0,
        orb_owned: Optional[Set[str]] = None,
    ) -> List:
        """Poll Alpaca for open positions until flat or timeout.

        Replaces the previous single-shot post-close check that ran 1s after
        submission — too fast for typical Alpaca ACK latency, generating
        false-positive FC failures (ASTX 5/6 post-mortem).

        Returns the list of remaining positions (empty list = flat). Polling
        stops as soon as Alpaca reports zero. Returns empty on transient
        query errors so the caller can decide whether to retry.

        Args:
            orb_owned: when provided, positions whose symbol is NOT in this
                set are ignored — they belong to another strategy on a
                shared account, are not ORB's to close, and must not trip
                an FC-failure alert or a VERIFY re-close.
        """
        import time as _time
        deadline = _time.time() + max_wait_s
        last = []
        while _time.time() < deadline:
            try:
                last = self.alpaca.get_open_positions() or []
            except Exception as e:
                if self._shutdown_in_progress() or self._is_interpreter_shutdown_error(e):
                    self.shutdown_requested = True
                    logger.warning(
                        f"FC VERIFY poll: stopping — engine shutdown in "
                        f"progress, cannot verify flat ({e})"
                    )
                    break
                logger.warning(f"FC VERIFY poll: Alpaca query failed: {e}")
                _time.sleep(poll_interval_s)
                continue
            if orb_owned is not None:
                last = [
                    p for p in last
                    if self._position_symbol(p) in orb_owned
                ]
            if not last:
                return []
            _time.sleep(poll_interval_s)
        return last

    def _sync_db_after_fc(self, symbols: List[str]) -> None:
        """For each symbol whose FC close order was submitted, fetch the
        actual sell-fill from Alpaca and update DB exit_price/pnl.

        Closes the gap where the async TradingStream watcher misses sell-fill
        events, leaving phantom-open DB rows (ASTX 5/6, NVOX 5/1, CRML 5/4).
        Idempotent: rows that already have exit_price are skipped.
        A verified, booked close also pops the symbol from self.open_positions.
        """
        if not symbols:
            return
        # Winner stack: drain any queued SCALE_OUT events FIRST so the
        # scale_* columns are on the rows before the final pnl composes
        # them (the FC adoption in force_close_all queues the event; the
        # main loop's next drain would be too late for this pass).
        try:
            self.check_exits()
        except Exception as e:
            logger.warning(f"FC DB SYNC: pre-drain of exit events failed: {e}")
        try:
            from alpaca.trading.requests import GetOrdersRequest
            from alpaca.trading.enums import QueryOrderStatus
        except Exception as e:
            logger.warning(f"FC DB SYNC: alpaca import failed: {e}")
            return

        today = datetime.now(timezone.utc).date()
        try:
            db_open = self.db.get_open_trades(today, strategy=STRATEGY_NAME) or []
        except Exception as e:
            logger.warning(f"FC DB SYNC: db query failed: {e}")
            return
        # Index by symbol — one open trade per symbol per day in normal flow.
        db_by_sym: Dict[str, Dict] = {}
        for t in db_open:
            sym = t.get('symbol')
            if not sym:
                continue
            if t.get('fill_price') in (None, 0, 0.0):
                continue  # not actually filled
            if t.get('exit_price') is not None:
                continue  # already updated by stream watcher
            if t.get('pnl') is not None:
                continue  # pnl already booked (never double-count daily_pnl)
            db_by_sym[sym] = t

        for sym in symbols:
            t = db_by_sym.get(sym)
            if t is None:
                continue
            try:
                orders = self.alpaca.trading_client.get_orders(
                    GetOrdersRequest(
                        status=QueryOrderStatus.CLOSED,
                        symbols=[sym], limit=10,
                    )
                ) or []
            except Exception as e:
                logger.warning(f"FC DB SYNC {sym}: get_orders failed: {e}")
                continue
            sell = None
            for o in orders:
                if o.side.value != 'sell':
                    continue
                if o.status.value != 'filled':
                    continue
                if not o.filled_avg_price:
                    continue
                # Most recent first
                if sell is None or (o.filled_at and sell.filled_at
                                     and o.filled_at > sell.filled_at):
                    sell = o
            if sell is None:
                logger.warning(
                    f"FC DB SYNC {sym}: no FILLED sell order found at Alpaca"
                )
                continue
            # 2026-11-24 (RAMZ/NVDQ/MUD/MUZ): after an add-on the row's fill_price is the BASE fill only;
            # the blended cost basis and the add-be leg's booked P&L live in pattern_data.add_on (D3, 11/13).
            # Pricing the combined qty off the base fill overstated the day's P&L by $687 on four rows.
            _addon = _add_on_pdata(t)
            entry_price = float(_addon.get('add_avg_px') or 0) or float(t.get('fill_price') or 0)
            _add_be_pnl = float(_addon.get('add_be_pnl') or 0.0)
            entry_qty = int(t.get('filled_qty') or t.get('shares') or 0)
            if entry_price <= 0 or entry_qty <= 0:
                continue
            # Winner stack (P0-3.2): a scaled row's FC close order covers
            # only the RUNNER qty — prefer the sell's own filled qty, else
            # entry qty minus the recorded scale leg. `pnl` composes the
            # stored scale_pnl exactly once, here at final close.
            # Data-driven (scaled_at), never flag-gated (review P1-7).
            scale_qty = int(t.get('scale_qty') or 0)
            scale_pnl = float(t.get('scale_pnl') or 0.0)
            try:
                sell_qty = int(float(getattr(sell, 'filled_qty', 0) or 0))
            except (TypeError, ValueError):
                sell_qty = 0
            shares = sell_qty if sell_qty > 0 else max(0, entry_qty - scale_qty)
            if t.get('scaled_at') and sell_qty > 0 \
                    and sell_qty != entry_qty - scale_qty:
                logger.warning(
                    f"FC DB SYNC {sym}: runner qty mismatch — close filled "
                    f"{sell_qty}sh vs entry {entry_qty} - scale {scale_qty}; "
                    f"using the close order's qty")
            exit_price = float(sell.filled_avg_price)
            pnl = (exit_price - entry_price) * shares + scale_pnl + _add_be_pnl
            entry_notional = entry_price * entry_qty
            pnl_pct = (pnl / entry_notional * 100) if entry_notional > 0 else 0.0
            try:
                self.db.update_trade(t['id'], {
                    'exit_price': exit_price,
                    'exit_reason': ExitReason.FORCE_CLOSE.value,
                    'order_status': 'closed',
                    'exited_at': sell.filled_at or datetime.now(timezone.utc),
                    'pnl': pnl,
                    'pnl_pct': pnl_pct,
                })
                logger.info(
                    f"FC DB SYNC: {sym} updated exit=${exit_price:.2f} "
                    f"pnl=${pnl:+,.0f} (order={str(sell.id)[:8]})"
                )
                # 2026-10-30: the StopMonitor exit path adds to daily_pnl;
                # this path did not (10/29 AXTQ +$65 missing from the report
                # and from the day-kill tripwire). Booked once: rows with a
                # pnl already set are skipped above.
                self.daily_pnl += pnl
                logger.info(
                    f"ORB FC SYNC: {sym} pnl=${pnl:+,.2f} booked → "
                    f"daily_pnl=${self.daily_pnl:+,.2f}"
                )
                # 2026-09-30 fix: dedicated greppable tag (the 9/29 AXTL
                # force-close trigger had NO tag any "force"-grep could find,
                # per docs/orb_parity_20260930.md). Archive-cron pattern must
                # add this alongside "[ORB PREPLACE]" — see that report.
                logger.info(
                    f"[ORB] FORCE_CLOSE {sym} "
                    f"reason={ExitReason.FORCE_CLOSE.value} px={exit_price:.4f}"
                )
                # 2026-12-10 (RAMZ): the close is verified and booked, so the registry must
                # forget the symbol (every other booking path does) — else Phase 1b logs a
                # false 'state mismatch' WARNING on the next pass.
                self.open_positions.pop(sym, None)
                logger.info(
                    f"ORB FC SYNC: {sym} removed from the engine registry (close verified)")
            except Exception as e:
                logger.warning(f"FC DB SYNC {sym}: db update failed: {e}")

    def _notify(self, msg: str) -> None:
        """Send Telegram message (never raises — notifier failure shouldn't break trading)."""
        if not self.notifier:
            return
        try:
            # Support both sync and async notifiers
            send = getattr(self.notifier, 'send_message', None)
            if send is None:
                return
            import asyncio as _asyncio
            result = send(msg)
            if _asyncio.iscoroutine(result):
                # Fire and forget
                try:
                    loop = _asyncio.get_event_loop()
                    loop.run_until_complete(result)
                except RuntimeError:
                    _asyncio.run(result)
        except Exception as e:
            logger.debug(f"ORB: notifier failed (non-critical): {e}")

    def _notify_error(self, msg: str, exc: Optional[Exception] = None) -> None:
        """Log + Telegram critical error.

        Use for state-drift / unrecoverable-position / failed-exit scenarios
        where a human may need to intervene manually. Lower-stakes errors
        should use `logger.error` or `logger.warning` directly without
        telegram noise.

        Policy (from 2026-04-21 post-mortem on the ANNA force-close failure
        that leaked overnight): anything that could leave Alpaca and DB in
        an inconsistent state, or leave a position unmanaged, MUST alert
        via telegram so we catch it before market close.
        """
        full = f"{self.tg_prefix} ❌ {msg}"
        if exc is not None:
            full += f" — {type(exc).__name__}: {exc}"
        logger.error(f"ORB CRITICAL: {msg}" + (f" ({exc})" if exc else ""))
        self._notify(full)

    def is_force_close_time(self, now_utc: Optional[datetime] = None) -> bool:
        """True if current ET time is past the force-close threshold (15:45 ET default).

        Uses zoneinfo for proper DST (Mar 2nd-Sunday / Nov 1st-Sunday transitions).
        Falls back to month-based approximation on systems without zoneinfo data.
        """
        now_utc = now_utc or datetime.now(timezone.utc)
        fc = dtime(hour=self.force_close_hour_et, minute=self.force_close_minute_et)
        try:
            from zoneinfo import ZoneInfo
            et = now_utc.astimezone(ZoneInfo('America/New_York'))
            return et.time() >= fc
        except Exception:
            # Fallback: month-based offset (close enough on non-transition weeks)
            et_offset_hours = _et_offset_hours(now_utc)
            et_naive = now_utc - timedelta(hours=et_offset_hours)
            return et_naive.time() >= fc

    def _past_last_entry_time(self, now_utc: Optional[datetime] = None) -> bool:
        """True if current ET time is >= last_entry_submit_time_et.

        BT parity hard-cutoff for NEW order submissions. Paired with
        time_stop_minutes for existing-order cancellation. See check_entries.
        """
        now_utc = now_utc or datetime.now(timezone.utc)
        le = dtime(hour=self.last_entry_hour_et, minute=self.last_entry_minute_et)
        try:
            from zoneinfo import ZoneInfo
            et = now_utc.astimezone(ZoneInfo('America/New_York'))
            return et.time() >= le
        except Exception:
            et_offset_hours = _et_offset_hours(now_utc)
            et_naive = now_utc - timedelta(hours=et_offset_hours)
            return et_naive.time() >= le


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

# Alpaca consolidated minute bars publish within a few seconds of the minute close;
# 60 s is ~10x the observed lag and still leaves the 09:34 bar "trailing" at the
# 09:35:05 preplace and the 09:35:25 final (docs/orb_standin_overdue_minutes_20261211.md).
OPENING_BAR_OVERDUE_S = 60


def _interior_missing_minutes(bars_df: pd.DataFrame, range_minutes: int = 5,
                              now: Optional[datetime] = None) -> List[pd.Timestamp]:
    """Opening-window minutes (UTC stamps) provably missing: never printed although
    EITHER a LATER bar was fetched OR (when `now` is given) the minute's bar closed
    at least OPENING_BAR_OVERDUE_S seconds ago and is still absent. Empty when there
    is no open bar or only recent trailing minutes are missing. Such a minute can
    never be filled: the BT (`len(range_bars) < RANGE_MINUTES` -> no row) drops the
    name (2026-12-04, NSLR 11/24, LINC 12/01; clock bound 12/11 YHGJ). `now=None`
    keeps the bars-only rule."""
    open_ts = _first_session_open_ts_utc(bars_df)
    if open_ts is None:
        return []
    ts = pd.to_datetime(bars_df['timestamp'], utc=True, errors='coerce').dropna()
    latest = ts.max()
    have = set(ts)
    now_ts = None
    if now is not None:
        now_ts = pd.Timestamp(now)
        now_ts = now_ts.tz_localize('UTC') if now_ts.tzinfo is None else now_ts.tz_convert('UTC')
    return [t for t in (open_ts + timedelta(minutes=i) for i in range(range_minutes))
            if t not in have and (
                t < latest or (now_ts is not None
                               and (now_ts - (t + timedelta(minutes=1))).total_seconds()
                               >= OPENING_BAR_OVERDUE_S))]


def _classify_rangeless(bars_df: pd.DataFrame, now: Optional[datetime] = None) -> str:
    """Why did non-empty sweep bars not complete a range? Returns
    'no_open_bar' (no 09:30 session-open bar found),
    'short_window_interior_gap' (a minute strictly before the latest fetched bar
    is missing inside [open, +5 min): can never close, the BT has no row) or
    'short_window_trailing' (bars contiguous from the open, only the last
    minute(s) missing: bar-consolidation lag, may still complete). A minute also
    counts as provably missing when `now` is given and its bar closed >=
    OPENING_BAR_OVERDUE_S ago (see `_interior_missing_minutes`)."""
    open_ts = _first_session_open_ts_utc(bars_df)
    if open_ts is None:
        return 'no_open_bar'
    if _interior_missing_minutes(bars_df, now=now):
        return 'short_window_interior_gap'
    return 'short_window_trailing'


def _first_session_open_ts_utc(bars_df: pd.DataFrame) -> Optional[pd.Timestamp]:
    """Return the timestamp of the first regular-session bar (9:30 ET).

    Resilient to DataFrames where the 'timestamp' column is object-dtype
    (e.g. when bars arrive from the StopMonitor WebSocket with raw python
    datetime objects, which happens in the scanner's drain_bar_events path).
    Coerce via pd.to_datetime before using the .dt accessor.

    2026-07-03 fix: the 9:30 ET bar is 13:30Z during EDT and 14:30Z during
    EST — ONE of those per date, never both. The previous
    `hour.isin([13, 14])` tolerance accepted a 14:30Z bar (10:30 ET!) as the
    session open during EDT whenever the window was missing the true 13:30Z
    bar (Alpaca WS delivers from subscribe-time forward, so post-9:31
    subscriptions never see it). That false anchor shifted the breakout-bar
    search one hour late and mis-keyed touchgo (KOLD/PLTU/TSDD tag_bb at
    14:36:2xZ). Derive the single correct hour from the bars' own date via
    _et_offset_hours.
    """
    if bars_df is None or len(bars_df) == 0:
        return None
    if 'timestamp' not in bars_df.columns:
        return None
    ts_col = bars_df['timestamp']
    try:
        if not pd.api.types.is_datetime64_any_dtype(ts_col):
            ts_col = pd.to_datetime(ts_col, utc=True, errors='coerce')
        first_valid = ts_col.dropna()
        if len(first_valid) == 0:
            return None
        # 9:30 ET in UTC for THIS date: 13:30Z (EDT) / 14:30Z (EST).
        open_hour_utc = 9 + _et_offset_hours(first_valid.iloc[0].to_pydatetime())
        mask = (ts_col.dt.minute == 30) & (ts_col.dt.hour == open_hour_utc)
    except (AttributeError, TypeError, ValueError) as e:
        logger.debug(f"ORB: _first_session_open_ts_utc timestamp parse failed: {e}")
        return None
    if not mask.any():
        return None
    return ts_col.loc[mask].iloc[0]


def _et_offset_hours(now_utc: datetime) -> int:
    """ET offset from UTC for the GIVEN instant — DST-transition-accurate.

    2026-07-04 review fix: the previous month-granularity approximation
    (Mar-Oct = EDT) was wrong for ~2 weeks/year — Mar 1 to the 2nd Sunday
    (still EST) and Nov 1 to the 1st Sunday (still EDT). Callers use this
    to locate the 9:30 ET session-open bar; a wrong offset made the mask
    match NOTHING, so ranges never completed and ORB silently placed zero
    entries on those days. ZoneInfo is authoritative; the month heuristic
    survives only as the fallback if tzdata is unavailable.
    """
    try:
        from zoneinfo import ZoneInfo
        if now_utc.tzinfo is None:
            now_utc = now_utc.replace(tzinfo=timezone.utc)
        off = now_utc.astimezone(ZoneInfo('America/New_York')).utcoffset()
        return int(-off.total_seconds() // 3600)
    except Exception as e:
        logger.warning(
            f"ORB: _et_offset_hours ZoneInfo failed ({e}) — falling back to "
            f"month-granularity DST approximation (wrong near transitions)")
        m = now_utc.month
        if 3 <= m <= 10:
            return ET_OFFSET_EDT_HOURS
        return ET_OFFSET_EST_HOURS
