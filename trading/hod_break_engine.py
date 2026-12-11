"""HOD-break live engine (2026-09-13) — the executable side of `trading/hod_break.py`.

The scanner feeds it two things: (1) `on_mover(...)` for every symbol the per-minute broad scan
finds >= min_dist_open_pct above its 09:30 open (enqueue-only, never blocks the scan), and
(2) closed 1-minute bars from the StopMonitor websocket stream (`register_on_stop_monitor`,
handler id 'hod_break'). Every closed bar is run through `hod_break.detect` on the day's bars;
a break on the LAST closed bar is actionable and becomes a capped limit BUY with a broker
bracket: stop-loss at the consolidation low, take-profit at limit + target_r × R. The bracket
legs ARE the exits — the engine polls them, records fills, and flattens at flat_minute. Nothing
here depends on a StopMonitor watch (which rejects symbols another strategy already holds).

Gates, in order, at signal time: enabled → kill rails (DB realized P&L, fail-closed) → per-day
cap (DB-derived + pending) → concurrency → once per symbol per day → quote (spread, ask at or
under the cap = no chase) → size. dry_run runs the whole pipeline and logs `[HOD DRY] WOULD BUY`.

Every fallback logs WARNING/ERROR. Restart-safe: `sync_positions()` rebuilds open/pending
state from the trades DB (leg ids live in pattern_data).

Forward-instrument counterfactuals (`hod_break.log_counterfactuals`, default OFF, docs/hod_resting_entry_spec_20260925.md
'forward instruments'): three point-in-time columns collected on the dry run, never affecting a gate, a size or an
order. (1) `scanner_qualified_at_arm` — was the symbol already in the live scanner's qualified set when this book
armed it (wired via the `is_qualified` constructor callable); (2) `cf_floor_stop_px` — min(consolidation-low stop,
fill x 0.975), computed at every fill (dry and live); (3) `cf_floor_stop_hit` / `cf_stoplimit_exit_px` — from a
`CFWatch` that rides the same print-watch used to arm/resolve a resting order, kept open past a DRY fill until this
fill's own recorded exit (its actual target or actual stop) is known. Written to a separate file,
`hod_break.cf_ledger_path` (default `logs/hod_dry_counterfactuals.csv`); items 1-2 are also appended to the dry
entry ledger and the live parity ledger. All three columns are blank when the flag is off. An existing ledger file
whose header predates these columns is NEVER rewritten — rows keep the old shape and one WARNING fires per path.
"""
from __future__ import annotations

import json
import logging
import queue
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional

from trading import exit_qty_guard as _exit_qty_guard
from zoneinfo import ZoneInfo

import numpy as np

from trading.hod_break import (ARM_FEATURE_COLUMNS, HodBreakParams, arm_features, arm_gate_reject, arm_state, detect,
                                resting_entry_fill, resting_order_qty, shares_for, OPEN_MINUTE)
from trading.red_to_green import RedToGreenParams, detect as r2g_detect, prior_day_range_pct
from trading.hod_failure_short import (FailureShortConfig, ledger_row as fs_ledger_row,
                                        protective_stop_price as fs_protective_stop_price,
                                        rails_reason as fs_rails_reason,
                                        resulting_short_qty as fs_resulting_short_qty,
                                        reversal_sell_qty as fs_reversal_sell_qty,
                                        short_pattern_data as fs_short_pattern_data,
                                        should_evaluate_signal as fs_should_evaluate_signal,
                                        should_submit as fs_should_submit,
                                        target_buy_price as fs_target_buy_price)

logger = logging.getLogger(__name__)

# Production state files (overridable per book via cfg keys of the same name). Module-level so the test suite can
# redirect ALL of them into tmp_path in one autouse fixture (tests/conftest.py::_isolated_hod_state) — on 9/25 the
# engine tests appended fixture rows (symbol ZZZ, order o9) to the LIVE parity ledger through this default.
DEFAULT_DRY_LEDGER_PATH = 'logs/hod_dry_entry_ledger.csv'
DEFAULT_LIVE_PARITY_LEDGER_PATH = 'logs/hod_live_parity_ledger.csv'
DEFAULT_LIVE_ORDERS_STATE_PATH = 'logs/hod_live_resting_orders_state.json'
DEFAULT_CF_LEDGER_PATH = 'logs/hod_dry_counterfactuals.csv'   # forward-instrument counterfactuals (log_counterfactuals), docs/hod_resting_entry_spec_20260925.md
# The two columns appended to BOTH the dry entry ledger and the live parity ledger when log_counterfactuals is
# wired (blank when it isn't): scanner_qualified_at_arm (item 1) and cf_floor_stop_px (item 2). Kept as a module
# constant so both ledger writers and the backward-compatibility check share ONE definition.
CF_ROW_COLUMNS = ('scanner_qualified_at_arm', 'cf_floor_stop_px')
STRATEGY_NAME = 'hod_break'
ET = ZoneInfo('America/New_York')
_TERMINAL = ('canceled', 'cancelled', 'expired', 'rejected', 'done_for_day', 'suspended')
_OPEN_STATUSES = ('filled', 'partially_filled', 'exit_pending_verification')
# 2026-12-11 IREZ (docs/hod_cancel_confirm_terminal_20261211.md): a cancel is confirmed ONLY by a terminal broker
# status. The Alpaca paper endpoint lands a cancel 0.2-3.0 s after the call (23 of 31 cancels measured on 12/11), and
# the order can still fill while it is pending_cancel; poll every STEP for at most MAX before holding tracking.
CANCEL_CONFIRM_MAX_S = 3.0
CANCEL_CONFIRM_STEP_S = 0.25
_CANCEL_TERMINAL = ('canceled', 'cancelled', 'expired', 'rejected', 'filled', 'done_for_day')


STALE_DAYS = 7               # a symbol whose last daily bar is older than this is dead/halted/delisted: not streamed, not admitted


def load_adv20_from_daily_bars(cache_path, min_rows: int = 5, stale_days: int = STALE_DAYS):
    """ADV20 = mean volume of the latest 20 daily_bars rows within 45 days (>= min_rows rows), plus each symbol's last
    close. Symbols whose LAST bar is older than `stale_days` (no trades for a week: acquired, delisted, halted) are
    dropped from both maps — they would only produce empty backfills. ONE definition for the engine's universe/ADV gate
    and the miss audit (the spec's ADV20 is the same rolling mean)."""
    adv: Dict[str, float] = {}; last: Dict[str, float] = {}
    conn = sqlite3.connect(f'file:{cache_path}?mode=ro', uri=True, timeout=30)
    try:
        q = ("with d as (select symbol, bar_date, volume, close, row_number() over (partition by symbol order by bar_date desc) rn "
             "from daily_bars where bar_date >= date('now', '-45 days') and bar_date < ?) "        # T-1..T-20 only: never today's (provisional) row
             "select symbol, avg(volume), count(*), max(case when rn = 1 then close end), max(bar_date) from d where rn <= 20 group by symbol")
        today = datetime.now(timezone.utc).astimezone(ET).strftime('%Y-%m-%d')
        for sym, a, cnt, lc, last_date in conn.execute(q, (today,)):
            if not last_date or (datetime.now(timezone.utc).date() - datetime.strptime(str(last_date)[:10], '%Y-%m-%d').date()).days > stale_days:
                continue
            if cnt and cnt >= min_rows and a: adv[sym] = float(a)
            if lc: last[sym] = float(lc)
    finally:
        conn.close()
    return adv, last


def load_prev_day_from_daily_bars(cache_path, stale_days: int = STALE_DAYS) -> Dict[str, tuple]:
    """Each symbol's PRIOR session (close, high, low) from daily_bars — the red-to-green book's prior close and prior-day
    range (ORB's PDR helper computes the same (high-low)/low). Never today's provisional row; stale names dropped."""
    out: Dict[str, tuple] = {}
    conn = sqlite3.connect(f'file:{cache_path}?mode=ro', uri=True, timeout=30)
    try:
        today = datetime.now(timezone.utc).astimezone(ET).strftime('%Y-%m-%d')
        q = ("with d as (select symbol, bar_date, close, high, low, row_number() over (partition by symbol order by bar_date desc) rn "
             "from daily_bars where bar_date >= date('now', '-20 days') and bar_date < ?) select symbol, close, high, low, bar_date from d where rn = 1")
        for sym, c, h, l, last_date in conn.execute(q, (today,)):
            if not last_date or (datetime.now(timezone.utc).date() - datetime.strptime(str(last_date)[:10], '%Y-%m-%d').date()).days > stale_days:
                continue
            if c and h and l: out[sym] = (float(c), float(h), float(l))
    finally:
        conn.close()
    return out


RTH_MINUTES = 960 - OPEN_MINUTE      # 390 one-minute slots, 09:30 .. 15:59 ET


@dataclass
class Candidate:
    """One symbol-day. Bars live in a fixed (390 × 5) array indexed by minute-of-session — O(1) merge per bar, no
    per-bar dict/DataFrame churn (3,500 streamed names × 390 minutes must fit in ~70 MB, not a gigabyte)."""
    symbol: str
    day_open: float
    adv20: float
    subscribed: bool = False
    prior_close: float = 0.0                              # red-to-green book: the prior session close (level base)
    pdr_pct: Optional[float] = None                       # red-to-green book: prior-day (high-low)/low in %
    backfill_ok: bool = False                             # True once the bar set starts at the 09:30 bar
    needs_refill: bool = False                            # set by an outage / a dropped bar; cleared ONLY by a non-empty REST backfill
    reconciled: bool = False                              # the day's streamed bars were merged with REST once (review A: a silently dropped early bar)
    backfill_tries: int = 0
    next_idx: int = 0                                     # first bar index detect() has not scanned yet
    rejected_reason: Optional[str] = None
    dry_logged: bool = False
    ohlcv: np.ndarray = field(default_factory=lambda: np.full((RTH_MINUTES, 5), np.nan))
    have: np.ndarray = field(default_factory=lambda: np.zeros(RTH_MINUTES, dtype=bool))
    resting_arm: Optional[dict] = None                     # current arm dict(level, trigger, limit, stop, idx) or None
    resting_scanned_idx: int = -1                          # last bar index whose cross was already judged (no double fill/log)
    resting_filled: bool = False                            # one fill per symbol-day (entry_mode='resting_stop_limit') — TAPE side only, never set by a broker fill
    resting_tape_cross_idx: Optional[int] = None            # arm['idx'] already resolved via a live trade print — skip the bar-level fallback for it
    live_order: Optional[dict] = None                       # the REAL resting order at the broker (dry_run=false only): order_id, coid, level/trigger/limit/stop/qty/booked_qty/tp_leg_id/sl_leg_id/trade_id
    live_filled: bool = False                                # broker CONFIRMED fill (distinct from resting_filled, the tape's prediction) — stops further arming for the day
    tape_cross: Optional[dict] = None                         # the CURRENT arm's print-watch cross resolution: {ts, print, ask, nbbo_ok} — set only by _on_trade_print (a real
                                                               # tape print), None for a bar-level fallback cross or no cross yet; read by _append_live_parity_row (item 9)
    scanner_qualified_at_arm: Optional[bool] = None            # counterfactual instrument (log_counterfactuals): live scanner's _qualified_symbols membership at arm time
    cf_floor_stop_px: Optional[float] = None                   # counterfactual instrument: min(consolidation stop, fill x 0.975), set at fill (dry and live)
    dry_trade_id: Optional[int] = None                          # persistence.database dry_trades row id for this fill (9/28 "hod dry-run is not in the DB")

    def set_bar(self, minute: int, o: float, h: float, l: float, c: float, v: float) -> bool:
        i = minute - OPEN_MINUTE
        if not (0 <= i < RTH_MINUTES):
            return False
        changed = (not self.have[i]) or bool(np.any(self.ohlcv[i, :4] != (o, h, l, c))) or self.ohlcv[i, 4] != v
        self.ohlcv[i, 0] = o; self.ohlcv[i, 1] = h; self.ohlcv[i, 2] = l; self.ohlcv[i, 3] = c; self.ohlcv[i, 4] = v
        if changed:
            # a bar that lands BEFORE bars already scanned (late/out-of-order delivery) or an UPDATED bar (a late print that
            # moved a high or the volume — the cache's final bar) changes the HOD, the cumulative volume and the consolidation
            # of everything after it: detect must rescan from its compacted index
            self.have[i] = True
            self.next_idx = min(self.next_idx, int(self.have[:i].sum()))
        return True

    flags: set = field(default_factory=set)

    def pattern_flag(self, name: str) -> bool:
        """True if the flag was already set; sets it (once-only logging)."""
        if name in self.flags: return True
        self.flags.add(name); return False

    @property
    def n_bars(self) -> int:
        return int(self.have.sum())

    @property
    def bars(self) -> List[dict]:
        """The closed RTH bars as dicts (diagnostics/tests; the hot path never builds this)."""
        return [{'minute': int(i) + OPEN_MINUTE, 'open': float(r[0]), 'high': float(r[1]), 'low': float(r[2]), 'close': float(r[3]), 'volume': float(r[4])}
                for i, r in zip(np.flatnonzero(self.have), self.ohlcv[self.have])]


@dataclass
class Position:
    symbol: str
    trade_id: Optional[int]
    order_id: str
    shares: int
    limit_price: float
    stop: float
    target: float
    level: float
    submitted_at: datetime
    tp_leg_id: Optional[str] = None
    sl_leg_id: Optional[str] = None
    fill_price: Optional[float] = None
    filled_at: Optional[datetime] = None
    status: str = 'pending'                               # pending | open
    close_order_id: Optional[str] = None
    close_submitted_at: Optional[datetime] = None
    client_order_id: Optional[str] = None                 # our own id: the ONLY key an order is ever re-identified by
    pattern_data: dict = field(default_factory=dict)      # the DB pattern_data JSON (leg ids live here)
    fill_at_estimate_r: Optional[float] = None
    leg_booked: Dict[str, int] = field(default_factory=dict)   # order id -> shares already booked as sold from it
    closed_qty: int = 0                                   # shares sold so far (TP / SL / close order, partials included)
    closed_notional: float = 0.0
    last_close_reason: Optional[str] = None
    fc_attempts: int = 0
    overnight_from: Optional[str] = None                  # trade_date of a carried-over row adopted at boot: closed at the open, not 15:55
    # eod_exit_mode telemetry (trading/eod_exit.py) — set at EOD submit time by force_close_all,
    # read back by _book_leg_fill/_record_exit once the 'eod' leg is booked.
    eod_pricing_method: Optional[str] = None
    eod_quote_bid: float = 0.0
    eod_quote_ask: float = 0.0

    @property
    def open_qty(self) -> int:
        return max(0, self.shares - self.closed_qty)


@dataclass
class CFWatch:
    """Counterfactual instrument for one DRY fill (`log_counterfactuals` only, module docstring 'forward
    instruments'). Rides the same print-watch used to arm/resolve a resting order, kept subscribed past the fill —
    never places or simulates any order. Resolves, and is written + dropped, once this fill's own recorded exit
    (its ACTUAL target or ACTUAL stop, the same levels the dry ledger already writes) is known, and — only when
    that exit was the actual stop — once the stop-limit counterfactual leg has also resolved (filled or timed out
    60s after the actual stop was first touched), OR at session flat if neither the target nor the actual stop
    was ever touched (`exit_reason='eod'`) — EVERY DRY fill gets exactly one row here regardless of how its day
    ends, so this file joins to the dry ledger without needing the (possibly old-shape) ledger files at all."""
    symbol: str
    date: str
    fill_ts: str
    fill_px: float
    arm_level: float
    arm_trigger: float
    actual_stop: float
    actual_target: float
    floor_stop_px: float
    scanner_qualified_at_arm: Optional[bool] = None       # item 1, carried onto the row so this file is self-sufficient
    floor_hit: bool = False
    stoplimit_px: Optional[float] = None                 # armed the instant a print first touches actual_stop: actual_stop * (1 - 0.0020)
    stoplimit_deadline: Optional[datetime] = None         # 60s after stoplimit_px armed; past this, the no-fill tail resolves it
    stoplimit_exit_px: Optional[float] = None
    last_print_px: Optional[float] = None
    exit_px: Optional[float] = None                       # this fill's own recorded exit (target, actual stop, or EOD/flat), first print to reach either
    exit_reason: Optional[str] = None                     # 'target' | 'stop' | 'eod'
    exit_ts: Optional[str] = None
    db_trade_id: Optional[int] = None                     # persistence.database dry_trades row id (Candidate.dry_trade_id copied at open)
    shares: Optional[int] = None                          # hypothetical size (shares_for(risk_usd, ...)) — for r_multiple/pnl_usd at close


class HodBreakEngine:
    """See module docstring. Construct with `Config().hod_break_cfg`."""
    STRATEGY_NAME = STRATEGY_NAME

    def __init__(self, alpaca_client, db, stop_monitor=None, notifier=None, cfg: Optional[dict] = None, order_stream=None,
                 is_qualified: Optional[Callable[[str], bool]] = None,
                 fs_signal_fn: Optional[Callable[[str, dict, dict], Optional[float]]] = None):
        cfg = cfg or {}
        self.alpaca = alpaca_client; self.db = db; self.stop_monitor = stop_monitor; self.notifier = notifier; self.order_stream = order_stream
        self.enabled = bool(cfg.get('enabled', False)); self.dry_run = bool(cfg.get('dry_run', True))
        # 2026-10-01 (owner ask): Telegram per routine trade event (arm/fill/partial/exit/adoption/reconcile)
        # is OFF by default -- EOD summary only. See _notify_trade. Never gates ERROR/kill-rail/UNMANAGED.
        self.telegram_per_trade = bool(cfg.get('telegram_per_trade', False))
        # 2026-10-17 (docs/hod_oco_persistence_fix_20261017.md): safety-net OCO replacement timing. After cancelling the
        # previous OCO we poll its legs to a terminal state (<= settle_timeout) BEFORE submitting the replacement, and
        # retry a rejected replacement once after retry_delay.
        self.oco_settle_timeout_s = float(cfg.get('oco_settle_timeout_s', 5.0))
        self.oco_settle_poll_s = float(cfg.get('oco_settle_poll_s', 0.25))
        self.oco_retry_delay_s = float(cfg.get('oco_retry_delay_s', 2.0))
        self.fc_leg_poll_s = float(cfg.get('fc_leg_poll_s', self.FC_LEG_POLL_S))   # force-close leg-settle poll bound (tests pass 0)
        self.risk_usd = float(cfg.get('risk_usd', 100.0)); self.daily_kill_usd = float(cfg.get('daily_kill_usd', -600.0))
        self.weekly_kill_usd = float(cfg.get('weekly_kill_usd', -1500.0)); self.max_notional_usd = float(cfg.get('max_notional_usd', 5000.0))
        self.min_price = float(cfg.get('min_price', 1.0)); self.min_adv20 = float(cfg.get('min_adv20', 100_000.0))
        self.max_spread_bps = float(cfg.get('max_spread_bps', 100.0))
        # The spec fills at the NEXT bar's open or never (no chase). A resting limit that fills a minute later on a
        # pullback is a trade the backtest never took — so the order lives only long enough to cover submit latency.
        self.order_timeout_s = float(cfg.get('order_timeout_s', 10.0))
        self.max_quote_age_s = float(cfg.get('max_quote_age_s', 5.0))       # a quote older than this (halt, stale feed) = no order
        # 2026-10-31 paper-exec instruments (docs/hod_paper_exec_instruments_spec_20261031.md): passive 14:00 squeeze of
        # the take-profit leg of positions below squeeze_max_r (cells 1,725/1,726). OFF unless config turns it on.
        self.squeeze_enabled = bool(cfg.get('squeeze_enabled', False))
        # 2026-11-13: L2 depth at the entry fill (data_sources.l2_depth.log_l2_async, the bull-flag path's helper — a
        # Databento MBP-10 snapshot, PAID per request) -> entry_l2_depth. OFF unless config sets l2_at_fill: the owner
        # decides the spend; the free NBBO sizes above are captured regardless.
        self.l2_at_fill = bool(cfg.get('l2_at_fill', False))
        self._l2_warned: set = set()
        self.squeeze_minute = int(cfg.get('squeeze_minute', 840))            # ET minutes from midnight, like flat_minute
        self.squeeze_max_r = float(cfg.get('squeeze_max_r', 0.5))            # strict '<': a runner at >= this is untouched
        self.squeeze_placed = 0; self.squeeze_filled = 0                     # per-session counters (reset in _roll_session)
        self._squeeze_tried: set = set(); self._squeeze_warned: set = set(); self._squeeze_filled_syms: set = set()
        self._entry_quote_warned: set = set()                                # symbols already warned 'entry quote missing' today
        self._last_pending_check = 0.0
        self.max_spread_frac_r = float(cfg.get('max_spread_frac_r', 0.0))   # 0 = off; e.g. 0.15 = skip when the spread is > 15% of R (9/14: 57% of signals)
        # EOD exit pricing mode (trading/eod_exit.py, shared spec with ORB's force_close_all) — default
        # 'market' is TODAY's marketable-limit-at-ref ladder below, unchanged; absent from hod_break cfg,
        # so this key defaults byte-identical. 'limit_then_market' / 'moc' are flag-gated OFF by default.
        self.eod_exit_mode = str(cfg.get('eod_exit_mode', 'market'))
        self.eod_limit_timeout_s = float(cfg.get('eod_limit_timeout_s', 20.0))
        # ADMISSION threshold (9/15 CRWL miss): the scanner must start streaming a stock's bars BEFORE its break, so
        # candidates are admitted at a lower distance from the open than the spec's floor; the floor itself is
        # enforced at the break inside hod_break.detect (min_dist_open_pct). Default 1.5 pct-points below the floor.
        # THE BOOK: 'hod_break' (the HOD consolidation break, trading/hod_break.py) or 'red_to_green' (F6-PDR,
        # trading/red_to_green.py). Same engine, same fill/bracket/flat machinery; the signal function, the universe
        # screen, the DB strategy tag, the handler id and the log tag differ. (research/fuckup_audit/H/F6/ENGINE_SPEC.md)
        self.book = str(cfg.get('book', 'hod_break'))
        if self.book == 'red_to_green':
            self.params = RedToGreenParams(**(cfg.get('params') or {}))
            self.STRATEGY_NAME = 'red_to_green'; self.tag = '[R2G]'; self.dry_tag = '[R2G DRY]'; self.coid_prefix = 'r2g'
        elif self.book == 'hod_break':
            self.params = HodBreakParams(**(cfg.get('params') or {}))
            self.tag = '[HOD]'; self.dry_tag = '[HOD DRY]'; self.coid_prefix = 'hod'
        else:
            raise ValueError(f"unknown book {self.book!r} — expected 'hod_break' or 'red_to_green'")
        # entry_mode (docs/hod_resting_entry_spec_20260925.md, cell 1,438): 'next_open' (default) is today's
        # behaviour, byte-identical. 'resting_stop_limit' arms a buy-stop-limit at the close of every bar; the tape
        # side (_evaluate_resting/_on_trade_print) always runs and never submits an order. When dry_run is ALSO
        # False, a REAL stop-limit order is placed/cancelled/replaced alongside the tape
        # (docs/hod_live_resting_orders_spec_20260925.md) — see _arm_live_order/_poll_live_fills.
        self.entry_mode = str(cfg.get('entry_mode', 'next_open'))
        if self.entry_mode not in ('next_open', 'resting_stop_limit'):
            logger.warning(f"{self.tag} unknown entry_mode {self.entry_mode!r} — falling back to next_open")
            self.entry_mode = 'next_open'
        logger.info(f"{self.tag} entry_mode={self.entry_mode} (resting stop-limit: trigger level+0.01, "
                    f"limit {float(getattr(self.params, 'entry_limit_pct', 0.0015)):.4%})")
        self.dry_ledger_path = str(cfg.get('dry_ledger_path', DEFAULT_DRY_LEDGER_PATH))
        # Forward-instrument counterfactuals (module docstring): default OFF, pure research logging.
        self.log_counterfactuals = bool(cfg.get('log_counterfactuals', False))
        self.cf_ledger_path = str(cfg.get('cf_ledger_path', DEFAULT_CF_LEDGER_PATH))
        self.is_qualified = is_qualified                # Callable[[str], bool] or None — item 1, wired by main.py (late-binding closure)
        self._cf_watches: Dict[str, CFWatch] = {}        # symbol -> open CFWatch (log_counterfactuals only)
        self._cf_header_warned: set = set()               # ledger paths already warned about a pre-existing (old-shape) header
        if self.log_counterfactuals and self.is_qualified is None:
            logger.warning(f"{self.tag} log_counterfactuals=True but no is_qualified callable was wired — "
                            f"scanner_qualified_at_arm will be blank for every row")
        # LIVE resting-order state (docs/hod_live_resting_orders_spec_20260925.md): _live_cap_slots counts a
        # RESTING order as a slot (never just a fill) so a burst of fills can never exceed max_per_day/max_concurrent.
        # live_orders_state_path persists {symbol: live_order dict} so a crash/restart reconciles by TRACKED ORDER
        # ID (never a client_order_id-prefix guess — replace_order_by_id returns a NEW id/coid, so this engine never
        # calls it; a level change is always cancel + a brand-new order, keeping our prefix on every live order).
        self.live_parity_ledger_path = str(cfg.get('live_parity_ledger_path', DEFAULT_LIVE_PARITY_LEDGER_PATH))
        self.live_orders_state_path = str(cfg.get('live_orders_state_path', DEFAULT_LIVE_ORDERS_STATE_PATH))
        self._live_cap_slots: set = set()
        self._arm_skip_logged: set = set()  # (sym, reason) already logged/counted at 'ARM SKIP' this session — one line per symbol and reason per day
        self.arm_gate_skips: dict = {'price': 0, 'r_pct': 0}   # daily arm-gate stats (docs/hod_arm_gate_parity_spec_20261030.md), reset in _roll_session
        self._cap_logged: set = set()      # symbols already logged at 'LIVE cap reached' this session — dedup (9/25: was a WARNING every bar)
        self._sizing_logged: set = set()   # symbols already logged for which resting_order_qty cap bound, this session (9/25)
        self._bp_cache_value: Optional[float] = None   # cached account buying power for the resting-notional guard (_buying_power_cached)
        self._bp_cache_ts: float = 0.0                 # refreshed at most once/minute — read once per minute via the alpaca client
        self._live_cancel_swept_entry = False
        self._live_cancel_swept_flat = False
        self._live_reconciled = False
        self._last_rest_fallback_ts: float = 0.0       # _poll_live_fills_rest_fallback: at most once/REST_FALLBACK_INTERVAL_S
        self._account_number_value: Optional[str] = None      # _account_number_cached: fetched once, process lifetime
        self._order_404_counts: dict = {}                     # order_id -> consecutive 404 count, _poll_live_fills_rest_fallback
        self._positions_adopted_on_boot = False                # _adopt_unregistered_positions_on_boot: runs once per process
        self._live_armed_stops: dict = {}                      # sym -> stop of the last REAL entry order this book armed/adopted today (ownership evidence + stop for a late fill)
        self._rail_cancel_done: set = set()                    # kill-rail names whose resting-entry cancel sweep already ran this session
        self._last_rail_check = 0.0; self._last_broker_reconcile = 0.0
        self._rail_fail_counts: Dict[str, int] = {}           # kill rail -> passes that left a resting entry order uncancelled (B3)
        self._adopt_deferred_since: Dict[str, float] = {}      # sym -> first time periodic adoption deferred to a still-tracked resting order (2026-11-20 NBIZ)
        self._warn_ts: Dict[str, float] = {}                  # throttle key -> last WARNING time (one per symbol per minute, B1/B2)
        self._fc_unknown: set = set()                         # symbols the flatten could not verify (positions API error), still registered (B1)
        self._recent_close_ts: Dict[str, float] = {}          # sym -> time.time() of our own exit (F4: adoption must not re-adopt a lagging list)
        self._our_fills_cache: Dict[str, tuple] = {}          # sym -> (time.time(), qty) short TTL cache for the per-tick flatten
        self.live_since: Optional[datetime] = None            # ET timestamp of the FIRST bar this engine received live over the websocket
                                                                # (never a backfill/catch-up bar); reset each session in _roll_session
        self._prev_day: Dict[str, tuple] = {}
        self.admit_above_open_pct = float(cfg.get('admit_above_open_pct', max(0.0, getattr(self.params, 'min_dist_open_pct', 5.0) - 1.5)))
        # STREAM THE UNIVERSE (9/15 core fix for the CRWL class): every tradable name's bars flow from 09:30 through the
        # websocket, exactly the spec's world — no snapshot admission, no threshold to cross, no backfill on a normal day.
        self.stream_universe = bool(cfg.get('stream_universe', True))
        self.universe_min_prev_close = float(cfg.get('universe_min_prev_close', self.min_price * 0.85))
        self._last_close: Dict[str, float] = {}
        self.stream_list_dir = str(cfg.get('stream_list_dir', 'logs'))    # where the day's streamed-symbol list is written (tests point it elsewhere)
        self.candidates: Dict[str, Candidate] = {}; self.positions: Dict[str, Position] = {}
        self.entered_today: set = set(); self.daily_pnl = 0.0; self.session_date: Optional[str] = None
        self._mover_queue: queue.Queue = queue.Queue(maxsize=5000); self._queued_movers: set = set(); self._queued_lock = threading.Lock(); self._bar_queue: queue.Queue = queue.Queue(maxsize=100_000)   # ~300 B per bar; 3,600 names × a few minutes must never drop
        self._last_bar_ingest = 0.0; self._silence_alerted = False; self.calendar_ok = True
        self._adv_map: Dict[str, float] = {}; self._kill_notified: set = set(); self._flattened = False
        self._post_close_fc_warned = False  # one WARNING per session once force_close_all runs past the regular close
        self._last_notify_warn = 0.0
        self.shutdown_requested = False; self._lock = threading.RLock()   # tick (engine pool) and drains (main thread) must not interleave
        self.seen_today: set = set()                                      # once-per-symbol (orders incl. no-fills); entered_today = the day-cap set (fills/working orders)
        self._ws_gen: Optional[int] = None                                # StopMonitor connect generation last seen (outage → re-backfill)
        self._drain_thread: Optional[threading.Thread] = None
        logger.info(f"{self.tag} engine gates: book={self.book} enabled={self.enabled} dry_run={self.dry_run} risk=${self.risk_usd:.0f} "
                    f"kills={self.daily_kill_usd}/{self.weekly_kill_usd} cap={self.params.cap:.2%} target={self.params.target_r}R "
                    f"per_day={self.params.max_per_day} concurrent={self.params.max_concurrent} flat={self.params.flat_minute} admit>={self.admit_above_open_pct:.1f}% stream_universe={self.stream_universe} "
                    f"entry_mode={self.entry_mode} squeeze={'on' if self.squeeze_enabled else 'off'}@{self.squeeze_minute}/<{self.squeeze_max_r}R")
        # ---------------------------------------------------------------- failure-short overlay (2026-09-30)
        # ORDER MECHANICS only (docs/hod_failure_short_spec_20260930.md); trading/hod_failure_short.py owns every
        # rail/sizing/price rule. `failure_short` is an explicit whitelist sub-dict of hod_break_cfg (config.py) —
        # same 9/25 lesson as entry_mode above: a key absent from that dict is silently dropped, never an error.
        fs_raw = cfg.get('failure_short') or {}
        self.fs_cfg = FailureShortConfig(
            enabled=bool(fs_raw.get('enabled', False)), telemetry_only=bool(fs_raw.get('telemetry_only', True)),
            tau=float(fs_raw.get('tau', 0.6)), risk_usd=float(fs_raw.get('risk_usd', 150.0)),
            max_concurrent=int(fs_raw.get('max_concurrent', 3)), max_per_day=int(fs_raw.get('max_per_day', 8)),
            day_kill_r=float(fs_raw.get('day_kill_r', -5.0)), require_etb=bool(fs_raw.get('require_etb', True)),
            entry_bar_offset=int(fs_raw.get('entry_bar_offset', 2)), allow_fresh_short=bool(fs_raw.get('allow_fresh_short', False)),
            ledger_path=str(fs_raw.get('ledger_path', 'logs/hod_failure_short_ledger.csv')),
        )
        self.fs_signal_fn = fs_signal_fn          # Callable[[symbol, bars_through_fill_plus_1, arm_context], float | None] — pluggable, wired by main.py
        self._fs_tracked: Dict[str, dict] = {}    # symbol -> {'state': 'awaiting_signal'|'awaiting_submit', fill_minute, long_trade_id, long_shares, long_fill_px, long_stop, ...}
        self._fs_shorts: Dict[str, dict] = {}     # symbol -> open failure-short bookkeeping (order ids, qty, trade_id) for EOD cover
        self._fs_submitted_today: int = 0
        self._fs_day_realized_r: float = 0.0
        self._fs_disabled_for_day: bool = False   # any exception in the overlay disables it for the rest of the session day (log + one Telegram line)
        self._fs_disabled_notified: bool = False
        self._fs_asset_cache: Dict[str, tuple] = {}   # symbol -> (shortable, easy_to_borrow) — Alpaca get_asset, cached per day
        if self.fs_cfg.enabled:
            logger.info(f"{self.tag} FAILURE-SHORT overlay ENABLED telemetry_only={self.fs_cfg.telemetry_only} tau={self.fs_cfg.tau} "
                        f"risk=${self.fs_cfg.risk_usd:.0f} caps={self.fs_cfg.max_per_day}/day {self.fs_cfg.max_concurrent}concurrent "
                        f"day_kill={self.fs_cfg.day_kill_r}R entry_bar_offset={self.fs_cfg.entry_bar_offset}")

    # ------------------------------------------------------------------ clock / session
    def _et_now(self) -> datetime:
        return datetime.now(timezone.utc).astimezone(ET)

    def _minute_of_day(self) -> int:
        n = self._et_now(); return n.hour * 60 + n.minute

    def _bar_close_et(self, minute: int) -> datetime:
        """Wall-clock ET close time of the bar that STARTS at `minute` (minutes since midnight) in the
        current session — a bar labeled minute m covers [m, m+1) and closes at m+1."""
        midnight = datetime.strptime(self.session_date, '%Y-%m-%d').replace(tzinfo=ET)
        return midnight + timedelta(minutes=int(minute) + 1)

    def _roll_session(self) -> None:
        today = self._et_now().strftime('%Y-%m-%d')
        if self.session_date != today:
            self.session_date = today; self.candidates.clear(); self.entered_today.clear(); self.daily_pnl = 0.0
            self.live_since = None
            self._kill_notified.clear(); self._flattened = False; self._post_close_fc_warned = False
            self._live_cap_slots.clear(); self._cap_logged.clear(); self._arm_skip_logged.clear(); self.arm_gate_skips = {'price': 0, 'r_pct': 0}; self._sizing_logged.clear(); self.squeeze_placed = 0; self.squeeze_filled = 0; self._squeeze_tried.clear(); self._squeeze_warned.clear(); self._squeeze_filled_syms.clear(); self._entry_quote_warned.clear(); self._l2_warned.clear(); self._bp_cache_value = None; self._bp_cache_ts = 0.0
            self._live_cancel_swept_entry = False; self._live_cancel_swept_flat = False
            self._live_armed_stops.clear(); self._rail_cancel_done.clear(); self._rail_fail_counts.clear()
            self._warn_ts.clear(); self._fc_unknown.clear()
            self._adopt_deferred_since.clear()
            self._recent_close_ts.clear(); self._our_fills_cache.clear()
            self._fs_tracked.clear(); self._fs_shorts.clear(); self._fs_submitted_today = 0
            self._fs_day_realized_r = 0.0; self._fs_disabled_for_day = False; self._fs_disabled_notified = False
            self._fs_asset_cache.clear()
            self._apply_session_calendar()
            self._adv_map = self._load_adv_map()
            logger.info(f"{self.tag} session {today}: adv map {len(self._adv_map)} symbols")
            if self.stream_universe:
                self._stream_the_universe()

    def _apply_session_calendar(self) -> None:
        """Early closes (13:00 ET: the day after Thanksgiving, Christmas Eve): the spec's day ends at the last bar, live
        must be flat 5 minutes before the close and stop entering an hour before. DAY bracket legs die at the close —
        a flat at 15:55 on a 13:00 day would be an overnight position. Failure → the regular 15:55/14:00 with a WARNING."""
        self.flat_minute = int(self.params.flat_minute); self.last_entry_minute = int(self.params.last_entry_minute); self.close_minute = 960
        try:
            d = self._et_now().date()
            cal = self.alpaca.get_market_calendar(d, d) or []
            row = next((c for c in cal if str(c.get('date'))[:10] == d.isoformat()), None)
            if row is None:
                logger.warning(f"{self.tag} no market-calendar row for {d} (holiday?) — regular session assumed"); self.calendar_ok = True; return
            close = row.get('close'); ct = close if isinstance(close, datetime) else None
            if ct is None:
                hh, mm = str(close)[:5].split(':'); cm = int(hh) * 60 + int(mm)
            else:
                cm = ct.hour * 60 + ct.minute
            if 0 < cm < 960:
                self.close_minute = cm; self.flat_minute = cm - 5; self.last_entry_minute = min(self.last_entry_minute, cm - 65)
                logger.warning(f"{self.tag} EARLY CLOSE {d}: close {cm // 60:02d}:{cm % 60:02d} ET — flat at {self.flat_minute // 60:02d}:{self.flat_minute % 60:02d}, last entry {self.last_entry_minute // 60:02d}:{self.last_entry_minute % 60:02d}")
                self._notify(f"{self.tag} early close today: flat {self.flat_minute // 60:02d}:{self.flat_minute % 60:02d} ET")
            self.calendar_ok = True
            logger.info(f"{self.tag} session calendar {d}: close {self.close_minute // 60:02d}:{self.close_minute % 60:02d} ET, flat {self.flat_minute // 60:02d}:{self.flat_minute % 60:02d}, last entry {self.last_entry_minute // 60:02d}:{self.last_entry_minute % 60:02d}")
        except Exception as e:
            self.calendar_ok = False
            logger.error(f"{self.tag} market calendar unavailable ({e}) — NO ENTRIES until it answers (the session close is unknown); retried every tick")
            self._notify_once('calendar', f"{self.tag} ERROR: market calendar unavailable — no entries until it answers")

    def _load_adv_map(self) -> Dict[str, float]:
        """True 20-session ADV from daily_bars (the study's definition), universe field as the fallback.
        Also records each symbol's last close for the streamed-universe screen."""
        adv: Dict[str, float] = {}
        path = getattr(self.db, '_cache_path', None)
        if path:
            try:
                adv20, last = load_adv20_from_daily_bars(path)
                adv.update(adv20); self._last_close.update(last)
                if self.book == 'red_to_green':
                    self._prev_day = load_prev_day_from_daily_bars(path)
                    logger.info(f"{self.tag} prior-day close/high/low from daily_bars for {len(self._prev_day)} symbols")
                logger.info(f"{self.tag} ADV20 from daily_bars for {len(adv20)} symbols")
                return adv
            except Exception as e:
                logger.error(f"{self.tag} daily_bars ADV20 unavailable ({e}) — falling back to the universe field (a single day's volume, NOT the spec's ADV20)")
        else:
            logger.warning(f"{self.tag} db has no _cache_path — daily_bars ADV20 unavailable, using the universe field (tests only)")
        try:
            rows = self.db.get_active_universe()
            adv = {r['symbol']: float(r.get('avg_volume_daily') or 0.0) for r in rows}
        except Exception as e:
            logger.error(f"{self.tag} universe ADV map unavailable ({e}) — every mover will fail the ADV gate today")
        return adv

    def _stream_the_universe(self) -> None:
        """Subscribe every tradable name at session start; each becomes a candidate whose bars stream from 09:30."""
        syms = sorted(s for s, a in self._adv_map.items() if a >= self.min_adv20 and self._last_close.get(s, 0.0) >= self.universe_min_prev_close)
        if self.book == 'red_to_green':                        # the F6-PDR precondition known at 09:30: prior-day range >= pdr_min_pct
            keep = []
            for s in syms:
                pc, ph, pl = self._prev_day.get(s, (0.0, None, None))
                pdr = prior_day_range_pct(ph, pl)
                if pc > 0 and pdr is not None and pdr >= self.params.pdr_min_pct: keep.append(s)
            logger.info(f"{self.tag} universe screen: {len(keep)} of {len(syms)} names have prior-day range >= {self.params.pdr_min_pct:.0f}% (the gap-down test is per bar at 09:30)")
            syms = keep
        if not syms:
            logger.error(f"{self.tag} streamed universe is EMPTY (no last closes / ADV) — falling back to scan admission only"); return
        late = self._minute_of_day() >= OPEN_MINUTE             # any roll at/after 09:30 may have missed the opening bar (emitted ~09:31:00.2): backfill
        for s in syms:
            if s in self.candidates: continue
            pc, ph, pl = self._prev_day.get(s, (0.0, None, None))
            self.candidates[s] = Candidate(symbol=s, day_open=0.0, adv20=self._adv_map[s], subscribed=True, backfill_ok=not late,
                                           prior_close=float(pc or 0.0), pdr_pct=prior_day_range_pct(ph, pl))
        try:
            if self.stop_monitor is not None and hasattr(self.stop_monitor, 'subscribe_bars_many'):
                self.stop_monitor.subscribe_bars_many(syms)
            elif self.stop_monitor is not None and hasattr(self.stop_monitor, 'subscribe_bars'):
                for s in syms: self.stop_monitor.subscribe_bars(s)
        except Exception as e:
            logger.error(f"{self.tag} universe bar subscription failed ({e}) — scan admission remains as the fallback")
        logger.info(f"{self.tag} streaming {len(syms)} universe symbols (prev close >= {self.universe_min_prev_close:.2f}, ADV20 >= {self.min_adv20:,.0f}){' — restart after the open: backfilling' if late else ''}")
        try:                                                   # the miss audit reads this to tell a streamed symbol from a scan-admitted one
            if not self.session_date: raise ValueError('no session date')
            import os; os.makedirs(self.stream_list_dir, exist_ok=True)
            with open(os.path.join(self.stream_list_dir, f'hod_stream_universe_{self.session_date}.txt'), 'w') as f: f.write('\n'.join(syms) + '\n')
        except Exception as e:
            logger.warning(f"{self.tag} could not write the streamed-universe list ({e}) — the miss audit will treat every symbol as scan-admitted")
        if late:
            self._backfill([self.candidates[s] for s in syms])

    # ------------------------------------------------------------------ scanner hooks (enqueue-only)
    def on_mover(self, symbol: str, *, price: float, day_open: float, cum_volume: float, above_open_pct: float, ts=None) -> None:
        """Called from the per-minute broad scan for symbols >= min_dist_open_pct above the open. Never blocks.
        10/15 triage: the scanner calls this for EVERY symbol above the open on EVERY scan, so a bounded queue filled
        with duplicates (32,677 drops in a day). A symbol already admitted (candidates / seen_today / positions) or
        already waiting in the queue is skipped here, so the queue holds at most one entry per not-yet-admitted name."""
        if not self.enabled:
            return
        if symbol in self.candidates or symbol in self.seen_today or symbol in self.positions:
            return
        with self._queued_lock:
            if symbol in self._queued_movers:
                return
            self._queued_movers.add(symbol)
        try:
            self._mover_queue.put_nowait((symbol, float(price), float(day_open), float(cum_volume), float(above_open_pct)))
        except queue.Full:
            with self._queued_lock: self._queued_movers.discard(symbol)
            logger.warning(f"{self.tag} mover queue full ({self._mover_queue.maxsize} unique names waiting) — dropped {symbol}")

    def register_on_stop_monitor(self) -> bool:
        if self.stop_monitor is None or getattr(self.stop_monitor, 'polling_mode', False):
            logger.warning(f"{self.tag} no websocket StopMonitor — bar stream unavailable, engine cannot detect breaks")
            return False
        try:
            self.stop_monitor.register_bar_handler(self.STRATEGY_NAME, self._on_bar_close, window=False)   # ONE bar dict per event, no DataFrame
        except TypeError:
            logger.warning(f"{self.tag} StopMonitor has no light bar handlers — receiving full windows (slower)")
            self.stop_monitor.register_bar_handler(self.STRATEGY_NAME, self._on_bar_close)
        if hasattr(self.stop_monitor, 'register_trade_print_handler'):
            self.stop_monitor.register_trade_print_handler(self.STRATEGY_NAME, self._on_trade_print)   # tape-accurate resting fills, entry_mode='resting_stop_limit' only
        return True

    def _on_bar_close(self, symbol: str, bar) -> None:
        """WS thread: zero work, enqueue only. `bar` is one bar dict (light handler) or a DataFrame/list of bars."""
        if not self.enabled or symbol not in self.candidates:
            return
        if self.live_since is None:
            self.live_since = self._et_now()                  # first bar this engine ever saw over the websocket this session
            logger.info(f"{self.tag} live_since={self.live_since.isoformat()} (first streamed bar) — earlier/backfilled bars will not arm")
        try:
            self._bar_queue.put_nowait((symbol, bar))
        except queue.Full:
            logger.error(f"{self.tag} bar queue full — dropped a bar for {symbol}; the day must be re-backfilled before any evaluation")
            self.candidates[symbol].needs_refill = True

    # ------------------------------------------------------------------ main-thread work
    def process_tick(self) -> None:
        """Called every scanner cycle (unconditionally — the shared force-close latch must not stop us)."""
        if not self.enabled:
            return
        with self._lock:
            try:
                self._roll_session()
                # MUST run after _roll_session: on the first tick of a session, _roll_session clears
                # self.candidates (new-day reset) — reconciling before it wiped every adopted attachment the
                # instant it was made (HUM/LABX, 2026-09-25 17:53 boot: adopted then silently orphaned).
                if not self._live_reconciled and self.book == 'hod_break' and self.entry_mode == 'resting_stop_limit' and not self.dry_run:
                    self._reconcile_live_orders_on_boot()
                    self._adopt_unregistered_positions_on_boot()
                if not self.calendar_ok: self._apply_session_calendar()
                self._check_stream_outage()
                self._check_stream_silence()
                if self._drain_thread is not None and not self._drain_thread.is_alive() and not self.shutdown_requested:
                    logger.error(f"{self.tag} bar drain thread is DEAD — restarting it"); self._drain_thread = None; self.start_drain_thread()
                self._admit_movers()
                self.drain_bar_events()
                self._process_pending_fills()
                self.check_exits()
                self._run_squeeze()
                self._process_failure_short()
                if self.book == 'hod_break' and self.entry_mode == 'resting_stop_limit' and not self.dry_run:
                    self._poll_live_fills()
                    self._sweep_live_cutoffs()
                    self._enforce_kill_rails_on_resting()
                    self._reconcile_positions_to_broker()
                    # 9/25 VECO/CDNA incident: neither a broker-side leg fill (caught above by check_exits, now
                    # that _on_live_fill registers a Position) nor StopMonitor's own price-triggered stop was
                    # ever drained into the DB — rows stayed open and StopMonitor kept a phantom watch.
                    self._drain_stop_monitor_exits()
                    self._sync_phantom_watches()
                if not self.is_force_close_time(): self._close_overnight_leftovers()
                if self.is_force_close_time() and (not self._flattened or any(p.status == 'open' for p in self.positions.values())):
                    if self.book == 'hod_break' and self.entry_mode == 'resting_stop_limit' and not self.dry_run:
                        self._reconcile_positions_to_broker(force=True)    # an unregistered late fill must be in the flatten
                    self.force_close_all()
            except Exception as e:
                logger.error(f"{self.tag} process_tick failed: {e}", exc_info=True)
        try:
            self._reconcile_stream_chunk()
        except Exception as e:
            logger.error(f"{self.tag} stream reconcile failed: {e}", exc_info=True)

    RECONCILE_FROM = OPEN_MINUTE + 6          # 09:36: the early bars are what a subscribe lag or a dropped frame would have cost
    RECONCILE_CHUNK = 200

    def _reconcile_stream_chunk(self) -> None:
        """Once per day per streamed symbol, MERGE the REST truth into the streamed day (review A: nothing verified that
        the 09:30 bar or any early bar actually arrived on the websocket — a dropped frame meant a silently wrong open,
        HOD and volume). One chunk of symbols per tick, the REST call OUTSIDE the engine lock so evaluation never
        waits; `set_bar` rewinds `next_idx` when a missing earlier bar is filled, so the merge is self-correcting."""
        if self._minute_of_day() < self.RECONCILE_FROM or self._minute_of_day() >= 960:
            return
        with self._lock:
            todo = [c for c in self.candidates.values() if c.subscribed and not c.reconciled][:self.RECONCILE_CHUNK]
        if not todo: return
        try:
            got = self.alpaca.get_1min_bars_multi([c.symbol for c in todo], lookback_minutes=max(30, self._minute_of_day() - OPEN_MINUTE + 5))
        except Exception as e:
            logger.warning(f"{self.tag} stream reconcile: REST failed for {len(todo)} symbols ({e}) — retried next tick"); return
        fixed = 0
        with self._lock:
            for c in todo:
                c.reconciled = True
                df = (got or {}).get(c.symbol)
                if df is None or not len(df): continue
                before = c.n_bars; nxt = c.next_idx
                cand = self._set_bars(c.symbol, df)
                if cand is not None and (cand.n_bars != before or cand.next_idx < nxt):
                    fixed += 1
                    if cand.rejected_reason:
                        logger.error(f"{self.tag} {c.symbol}: streamed day was missing {cand.n_bars - before} bar(s) and the symbol was already judged ({cand.rejected_reason}) — a decision on an incomplete day (parity incident)")
                    else:
                        logger.warning(f"{self.tag} {c.symbol}: streamed day was missing {cand.n_bars - before} bar(s) — merged from REST, rescanning from bar {cand.next_idx}")
                        if cand.backfill_ok and not cand.needs_refill: self._evaluate(cand)
        left = sum(1 for c in self.candidates.values() if c.subscribed and not c.reconciled)
        (logger.warning if fixed else logger.info)(f"{self.tag} stream reconcile: {len(todo)} symbols checked against REST, {fixed} had missing bars, {left} to go")

    def _check_stream_outage(self) -> None:
        """A WebSocket reconnect after the open means bars were missed: every live candidate's day (HOD, cumulative
        volume) is suspect until re-backfilled from REST. Pre-open reconnects lose nothing."""
        gen = getattr(self.stop_monitor, 'ws_generation', None)
        if gen is None or gen == self._ws_gen:
            return
        first = self._ws_gen is None; self._ws_gen = gen
        if first or self._minute_of_day() <= OPEN_MINUTE:
            return
        n = 0
        for c in self.candidates.values():
            if c.subscribed and c.rejected_reason is None:
                c.needs_refill = True; n += 1
        logger.warning(f"{self.tag} bar stream reconnected (generation {gen}) after the open — {n} candidates re-backfilled before any evaluation")
        self._notify(f"{self.tag} bar stream reconnected after the open — re-backfilling {n} names")

    def _check_stream_silence(self) -> None:
        """Liveness rail: during RTH a streamed universe of thousands of names produces bars every minute. Two minutes
        without a single ingested bar means the subscription is gone (silent reconnect, auth drop) — re-send it,
        re-backfill everything, and say so. Fail loud, never blind."""
        if not self.candidates or not (OPEN_MINUTE + 3 <= self._minute_of_day() < 960):
            return
        since = time.time() - (self._last_bar_ingest or 0)
        if self._last_bar_ingest and since < 120:
            self._silence_alerted = False; return
        if self._last_bar_ingest == 0 and self._minute_of_day() < OPEN_MINUTE + 5:
            return
        if not self._silence_alerted:
            self._silence_alerted = True
            logger.error(f"{self.tag} NO BARS INGESTED for {since:.0f}s during RTH — re-subscribing and re-backfilling the universe")
            self._notify(f"{self.tag} ERROR: no bars for {since:.0f}s during RTH — re-subscribing")
            try:
                sm = self.stop_monitor
                if sm is not None and hasattr(sm, 'subscribe_bars_many'):
                    syms = [c.symbol for c in self.candidates.values() if c.subscribed]
                    sm._bar_symbols.difference_update(syms) if hasattr(sm, '_bar_symbols') else None
                    sm.subscribe_bars_many(syms)
            except Exception as e:
                logger.error(f"{self.tag} re-subscribe failed: {e}")
            for c in self.candidates.values():
                if c.subscribed and c.rejected_reason is None: c.needs_refill = True

    def _admit_movers(self) -> None:
        new: List[Candidate] = []
        batch = []                                                     # drain the WHOLE queue (no per-tick cap), holding the dedup lock only for the pops
        with self._queued_lock:
            while True:
                try: batch.append(self._mover_queue.get_nowait())
                except queue.Empty: break
            self._queued_movers.difference_update(item[0] for item in batch)
        for symbol, price, day_open, cum_vol, above in batch:
            if symbol in self.candidates or symbol in self.seen_today or symbol in self.positions:
                continue
            if not self.seen_today:                                    # first admission of the session: pull the DB set once
                db_syms = self._db_symbols_today(); self.seen_today |= db_syms | self._db_symbols_today(include_dead=True); self.entered_today |= db_syms
                if symbol in self.seen_today: continue
            adv = self._adv_map.get(symbol, 0.0)
            if price < self.min_price or adv < self.min_adv20 or day_open <= 0:
                continue
            cand = Candidate(symbol=symbol, day_open=day_open, adv20=adv)
            self.candidates[symbol] = cand; new.append(cand)
            logger.info(f"{self.tag} candidate {symbol} admitted: {price:.2f} +{above:.1f}% from open {day_open:.2f}, adv20 {adv:,.0f} (#{len(self.candidates)} today)")
            self._subscribe(cand)
        retry = [c for c in self.candidates.values() if c.subscribed and (not c.backfill_ok or c.needs_refill) and c.rejected_reason is None]
        self._backfill([c for c in new if c.subscribed] + [c for c in retry if c not in new])

    def _subscribe(self, cand: Candidate) -> None:
        try:
            if self.stop_monitor is not None and hasattr(self.stop_monitor, 'subscribe_bars'):
                self.stop_monitor.subscribe_bars(cand.symbol); cand.subscribed = True
        except Exception as e:
            logger.error(f"{self.tag} {cand.symbol}: bar subscribe failed ({e}) — candidate dropped")
            self.candidates.pop(cand.symbol, None)

    BACKFILL_CHUNK = 200

    def _backfill(self, cands: List[Candidate]) -> None:
        """Batched REST calls (chunks of BACKFILL_CHUNK) for every candidate whose day is incomplete (scan-admitted after the
        open, a restart, a stream outage). The REST window starts at 09:30, so a non-empty result IS the complete day and
        marks the candidate evaluable; a symbol missing from the result is an ERROR and is retried next tick (never
        evaluated on stream-only bars — the DBI-09:50 class). Before the open there is nothing to fetch."""
        cands = [c for c in cands if not c.backfill_ok or c.needs_refill]
        if not cands or self._minute_of_day() <= OPEN_MINUTE: return
        lookback = max(30, self._minute_of_day() - OPEN_MINUTE + 5)
        for i in range(0, len(cands), self.BACKFILL_CHUNK):
            chunk = cands[i:i + self.BACKFILL_CHUNK]
            try:
                got = self.alpaca.get_1min_bars_multi([c.symbol for c in chunk], lookback_minutes=lookback)
            except Exception as e:
                logger.error(f"{self.tag} backfill call failed for {len(chunk)} candidates ({e}) — retry next tick"); continue
            empty = []
            for c in chunk:
                df = (got or {}).get(c.symbol)
                if df is None or not len(df):
                    c.backfill_tries += 1
                    if c.backfill_tries in (1, 5): empty.append(c.symbol)
                    continue
                c.backfill_ok = True; c.needs_refill = False; c.next_idx = 0   # a (re)filled day is re-scanned from its first bar
                self._ingest_bars(c.symbol, df)
            if empty:                                          # a halted/dead name returns nothing all day (WARNING); a whole empty chunk is a REST failure (ERROR → Telegram)
                logger.warning(  # never ERROR: data availability, not a failure (owner 9/25: no harmless errors on Telegram)
                    f"{self.tag} backfill returned no bars for {len(empty)} of {len(chunk)} symbols — not evaluated until the 09:30 open is present: {empty[:20]}{'…' if len(empty) > 20 else ''}")

    def start_drain_thread(self) -> None:
        """Evaluate bars the moment they close. The scanner's cycle can spend 10-30 s in its own work between drains;
        the spec acts at the bar close, so a dedicated thread blocks on the bar queue instead."""
        if self._drain_thread is not None and self._drain_thread.is_alive():
            return
        self._drain_thread = threading.Thread(target=self._drain_loop, name='hod-break-drain', daemon=True); self._drain_thread.start()
        logger.info(f"{self.tag} bar drain thread started")

    SETTLE_S = 0.4                                          # a minute's bars arrive within a few hundred ms; wait for the batch

    def _drain_loop(self) -> None:
        """Bars of one minute are processed as a BATCH: collect for SETTLE_S after the first arrival, store them all,
        resolve pending orders, then evaluate the touched candidates in SYMBOL order — the spec's tie-break
        (`run_book`), instead of websocket arrival order."""
        while not self.shutdown_requested:
            items = []
            try:
                items.append(self._bar_queue.get(timeout=1.0))
            except queue.Empty:
                pass
            if items:
                t0 = time.time()
                while time.time() - t0 < self.SETTLE_S:
                    try: items.append(self._bar_queue.get(timeout=0.05))
                    except queue.Empty: pass
            try:
                with self._lock:
                    if items: self._ingest_batch(items)
                    if any(p.status == 'pending' for p in self.positions.values()) and time.time() - self._last_pending_check >= 1.0:
                        self._process_pending_fills()
            except Exception as e:
                logger.error(f"{self.tag} drain loop failed: {e}", exc_info=True)

    def _ingest_batch(self, items) -> List[str]:
        """Store every bar of the batch, close the fill window of symbols whose next bar arrived, then evaluate the
        touched candidates in symbol order. Used by the drain thread and by `drain_bar_events`."""
        touched: Dict[str, Candidate] = {}
        self._last_bar_ingest = time.time()
        self._check_stream_outage()                                # the drain thread sees a reconnect before the next scanner tick
        for symbol, payload in items:
            cand = self._set_bars(symbol, payload)
            if cand is not None: touched[symbol] = cand
        for symbol in sorted(touched):
            pos = self.positions.get(symbol)
            if pos is not None and pos.status == 'pending':
                self._process_pending_fills(force_timeout=symbol)   # the next bar closed: the spec's fill window is over
        for symbol in sorted(touched):
            self._evaluate(touched[symbol])
        return sorted(touched)

    def drain_bar_events(self) -> List[str]:
        """Scanner-cycle drain — a no-op while the drain thread is alive (ONE consumer keeps bars in order; two
        consumers of the same FIFO could ingest a symbol's later bar before its earlier one)."""
        if self._drain_thread is not None and self._drain_thread.is_alive():
            return []
        with self._lock:
            items = []
            while not self._bar_queue.empty():
                items.append(self._bar_queue.get_nowait())
            return self._ingest_batch(items) if items else []

    @staticmethod
    def _rth_arrays(cand: Candidate):
        idx = np.flatnonzero(cand.have)
        if not len(idx):
            return None
        a = cand.ohlcv[idx]
        return a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4], (idx + OPEN_MINUTE).astype(int)

    @staticmethod
    def _bar_minute(b: dict) -> int:
        """ET minute-of-day of a bar's timestamp (aware/naive datetime or ISO string)."""
        ts = b.get('timestamp')
        t = ts if isinstance(ts, datetime) else datetime.fromisoformat(str(ts).replace('Z', '+00:00'))
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        et = t.astimezone(ET)
        return et.hour * 60 + et.minute

    def _set_bars(self, symbol: str, payload) -> Optional[Candidate]:
        """MERGE by minute into the candidate's fixed array — never replace. Found 2026-09-14 09:50 (DBI): the stream
        carries only bars since SUBSCRIPTION; replacing the backfilled day with it dropped the 09:30 open, the early
        high-of-day and the early volume. `payload` = one bar dict (light stream handler), a DataFrame (backfill) or a
        list of dicts. Bars outside 09:30-15:59 ET are ignored. Returns the candidate (or None)."""
        cand = self.candidates.get(symbol)
        if cand is None:
            return None
        try:
            if isinstance(payload, dict): recs = [payload]
            elif hasattr(payload, 'to_dict'): recs = payload.to_dict('records')
            else: recs = list(payload)
            for b in recs:
                cand.set_bar(self._bar_minute(b), float(b['open']), float(b['high']), float(b['low']), float(b['close']), float(b.get('volume') or 0))
        except Exception as e:
            logger.error(f"{self.tag} {symbol}: bad bar payload ({e})"); return None
        return cand

    def _ingest_bars(self, symbol: str, payload) -> None:
        """Store one symbol's bars and evaluate it (single-symbol path: backfill and tests)."""
        self._ingest_batch([(symbol, payload)])

    def _evaluate(self, cand: Candidate) -> None:
        if cand.rejected_reason or cand.symbol in self.positions or cand.symbol in self.entered_today:
            return
        arr = self._rth_arrays(cand)
        if arr is None:
            return
        o, h, l, c, v, m = arr; n = len(o)
        if cand.needs_refill:
            return                                         # a hole in the day (outage, dropped bar): nothing is judged until REST refilled it
        if not cand.backfill_ok:
            if int(m[0]) != OPEN_MINUTE:
                return                                     # stream-only bars (no 09:30 open yet): wrong open/HOD/rv — wait for the backfill
            cand.backfill_ok = True                        # the set starts at the opening bar: complete from the open whatever the source
        if cand.day_open > 0 and abs(float(o[0]) - cand.day_open) > 0.011 and not cand.pattern_flag('open_mismatch_logged'):
            logger.warning(f"{self.tag} {cand.symbol}: first 1-min bar open {float(o[0]):.2f} != snapshot day open {cand.day_open:.2f} — the spec's o0 is the first bar; using it")
        cand.day_open = float(o[0])                        # the spec's o0 = the first RTH bar's open, always
        if not self.calendar_ok:
            return                                         # no calendar = no session close known = no entries (fail closed)
        params = self.params if getattr(self, 'last_entry_minute', self.params.last_entry_minute) == self.params.last_entry_minute \
            else type(self.params)(**{**self.params.__dict__, 'last_entry_minute': self.last_entry_minute})
        if self.book == 'hod_break' and self.entry_mode == 'resting_stop_limit':
            self._evaluate_resting(cand, o, h, l, v, m, params)
            return
        if self.book == 'red_to_green':
            sig = r2g_detect(o, h, l, v, m, cand.adv20, cand.prior_close, cand.pdr_pct, params, start_idx=cand.next_idx)
        else:
            sig = detect(o, h, l, v, m, cand.adv20, params, start_idx=cand.next_idx)
        if sig is None:
            cand.next_idx = n; return
        cand.next_idx = n
        if sig.bar_idx < n - 1:
            # The spec trades a symbol's FIRST break only. This one already passed (late admission, restart, outage):
            # its next-open fill is gone and any later break is a trade the backtest never took — the symbol is done.
            cand.rejected_reason = 'stale_break'
            logger.warning(f"{self.tag} {cand.symbol}: MISSED the spec's break at bar {sig.bar_idx} (level {sig.level:.2f}, now {n - 1 - sig.bar_idx} bars old) — no later break is taken")
            return
        self._try_enter(cand, sig, o[0])

    # ------------------------------------------------------------------ resting entry (dry only, entry_mode='resting_stop_limit')
    def _on_trade_print(self, symbol: str, price: float, size: int, ts: float) -> None:
        """WS thread: resolve an armed resting order against a REAL trade print — the tape-accurate path
        (docs/hod_resting_entry_spec_20260925.md). Same fill rule as the bar-level fallback
        (`trading.hod_break.resting_entry_fill`), just fed a real print + the quote cached at that instant
        instead of a closed bar's high. Only the FIRST print >= trigger resolves the arm; on NO FILL the
        arm is left in place (`resting_tape_cross_idx` marks it resolved) so `_evaluate_resting` skips its
        own bar-level fallback for this cross and, at the bar's close, re-evaluates from scratch."""
        if not self.enabled or self.book != 'hod_break' or self.entry_mode != 'resting_stop_limit':
            return
        with self._lock:
            if self.log_counterfactuals and symbol in self._cf_watches:
                # Runs regardless of resting_filled/resting_arm below — a CFWatch is only opened AFTER a dry fill
                # and needs every subsequent print, exactly the ones the early-return below would otherwise skip.
                self._update_cf_watch(self._cf_watches[symbol], price, self._et_now())
            cand = self.candidates.get(symbol)
            if cand is None or cand.resting_filled or cand.live_filled or cand.resting_arm is None:
                return
            arm = cand.resting_arm
            if cand.resting_tape_cross_idx == arm['idx'] or price < arm['trigger'] - 1e-9:
                return                                       # already resolved this arm, or print below trigger — do nothing
            q = self.stop_monitor.get_print_quote(symbol) if self.stop_monitor is not None else None
            if q is None:
                return                                        # no quote cached yet — the bar-level fallback resolves it at the bar's close
            bid, ask, qts = q
            if cand.live_order is not None:
                self._snapshot_cross_quote(cand.live_order, symbol, bid, ask, qts)
            fill_px = resting_entry_fill(ask, arm)
            filled = fill_px is not None
            cross_ts = self._et_now()
            # A real print resolved this cross — the parity ledger's tape_* columns (item 9) are populated ONLY
            # here, never from the bar-level fallback (tape_accurate=False there): nbbo_ok=True because Alpaca's
            # own stop trigger is itself NBBO-filtered consolidated-tape, and we only reach this branch on a print.
            cand.tape_cross = {'ts': cross_ts, 'print': price, 'ask': ask, 'nbbo_ok': True}
            logger.info(f"{self.dry_tag} CROSS {symbol} (tape) at {cross_ts:%H:%M:%S}.{cross_ts.microsecond // 1000:03d} "
                        f"print {price:.2f} size {size} ask {ask:.2f} -> " + (f"FILL {fill_px:.2f}" if filled else "NO FILL (ask > limit)"))
            if filled:
                cand.resting_filled = True
                cand.resting_arm = None
                self._notify_trade(f"{self.dry_tag} FILL {symbol} {fill_px:.2f} (level {arm['level']:.2f} stop {arm['stop']:.2f})")
                self._record_dry_fill(cand, arm, fill_px, cross_ts)
                if self.log_counterfactuals:
                    self._start_cf_watch(cand, arm, fill_px, cross_ts)
            else:
                cand.resting_tape_cross_idx = arm['idx']       # arm stays in place — bar close re-evaluates it
            self._append_dry_ledger(cand, arm, cross_ts, ask=ask, filled=filled, fill_px=fill_px, tape_accurate=True)
        if filled and self.stop_monitor is not None and symbol not in self._cf_watches:
            try:
                self.stop_monitor.unsubscribe([symbol])
            except Exception as e:
                logger.error(f"{self.tag} {symbol}: failed to unsubscribe print-watch after fill: {e}")

    def _evaluate_resting(self, cand: Candidate, o, h, l, v, m, p: HodBreakParams) -> None:
        """docs/hod_resting_entry_spec_20260925.md, cell 1,438: at the close of every bar, arm/re-arm a resting
        buy-stop-limit for the NEXT bar via `trading.hod_break.arm_state` (the same rule research/hod_entry's
        causal_arming.py walks offline — PARITY enforced by tests/test_hod_resting_entry.py), and resolve any
        cross of a previously armed trigger. DRY ONLY: never submits an order regardless of `self.dry_run`. While
        armed, `_on_trade_print` (WS thread) resolves crosses tape-accurately against the live print stream
        (`StopMonitor.subscribe_trades_quotes`/`.unsubscribe`, capped and shared with the eventual live order
        path via `trading.hod_break.resting_entry_fill`). This walk only falls back to the bar's high + the
        current quote (logged WARNING, `tape_accurate=0`) when no print resolved the cross by the bar's close —
        i.e. no live print stream reached this symbol for that bar."""
        if self.log_counterfactuals:
            self._sweep_cf_watch_timeouts()      # bar cadence bounds the 60s stop-limit no-fill tail to +/-1 min
        n = len(o); sym = cand.symbol; skipped = 0
        # Bar-by-bar walk (not just the newest bar): a backfill/reconcile can hand several closed bars to one
        # _evaluate call, and each must arm/resolve in order — exactly the causal_arming.py walk offline.
        for j in range(cand.resting_scanned_idx + 1, n):
            if cand.resting_filled or cand.live_filled:
                break
            if self.live_since is None or self._bar_close_et(int(m[j])) < self.live_since:
                skipped += 1                                    # backfill/catch-up bar (or pre-live): never arms, never resolves, never ledgered
                continue
            if cand.resting_arm is not None and cand.resting_arm['idx'] + 1 == j:
                arm = cand.resting_arm
                if cand.resting_tape_cross_idx == arm['idx']:
                    cand.resting_tape_cross_idx = None            # already resolved tape-accurately — no fallback double-resolution
                elif h[j] >= arm['trigger'] - 1e-9:
                    logger.warning(f"{self.tag} {sym}: no live print stream — resolving the cross of {arm['trigger']:.2f} "
                                    f"with the bar high and the current quote (not tape-accurate)")
                    cross_ts = self._et_now()
                    q = self._quote(sym)                        # _quote() already refuses a quote older than max_quote_age_s (default 5 s) — fail closed
                    if q is None:
                        logger.warning(f"{self.tag} {sym}: CROSS {arm['trigger']:.2f} but no fresh quote — NO FILL (fail closed)")
                        self._append_dry_ledger(cand, arm, cross_ts, ask=float('nan'), filled=False, fill_px=None, tape_accurate=False)
                    else:
                        _, ask = q
                        eff_ask = max(ask, arm['trigger'])      # a triggered buy-stop-limit never fills BELOW its own trigger
                        fill_px = resting_entry_fill(eff_ask, arm)
                        filled = fill_px is not None
                        logger.info(f"{self.dry_tag} CROSS {sym} at {cross_ts:%H:%M:%S}.{cross_ts.microsecond // 1000:03d} "
                                    f"print {h[j]:.2f} ask {ask:.2f} -> " + (f"FILL {fill_px:.2f}" if filled else "NO FILL (ask > limit)"))
                        if filled:
                            cand.resting_filled = True
                            self._notify_trade(f"{self.dry_tag} FILL {sym} {fill_px:.2f} (level {arm['level']:.2f} stop {arm['stop']:.2f})")
                            self._record_dry_fill(cand, arm, fill_px, cross_ts)
                            if self.log_counterfactuals:
                                self._start_cf_watch(cand, arm, fill_px, cross_ts)
                        self._append_dry_ledger(cand, arm, cross_ts, ask=ask, filled=filled, fill_px=fill_px, tape_accurate=False)
                cand.resting_arm = None
            if cand.resting_filled or cand.live_filled:
                break
            new_arm = arm_state(o, h, l, v, m, j, cand.adv20, p)
            if new_arm is not None:
                new_arm = self._apply_arm_gate(sym, new_arm, p)
            if new_arm is not None:
                # bar_volume = the arming bar's own volume (v[j]) — resting_order_qty's 25%-of-prior-bar-volume
                # liquidity cap on the LIVE order size (docs/hod_live_resting_orders_spec_20260925.md item 1);
                # unused by the tape/dry path, only read by _arm_live_order via resting_order_qty.
                new_arm = dict(new_arm, idx=j, arm_ts=self._et_now().isoformat(), bar_volume=float(v[j]))
                if self.log_counterfactuals:      # item 1: evaluated at arm time, stored on the candidate, written with the row
                    cand.scanner_qualified_at_arm = bool(self.is_qualified(sym)) if self.is_qualified is not None else None
                cand.tape_cross = None   # a fresh arm — any print-watch cross belongs to the arm just resolved above
                logger.info(f"{self.dry_tag} ARMED {sym} level {new_arm['level']:.2f} trigger {new_arm['trigger']:.2f} "
                            f"limit {new_arm['limit']:.2f} stop {new_arm['stop']:.2f}")
            if not self.dry_run and self.entry_mode == 'resting_stop_limit':
                if new_arm is not None:
                    self._arm_live_order(cand, new_arm)
                elif cand.live_order is not None:
                    self._cancel_live_order(cand, 'arm_lost')
            cand.resting_arm = new_arm
        if skipped:
            logger.info(f"{self.tag} {sym}: skipped {skipped} backfill bars for arming")
        cand.resting_scanned_idx = max(cand.resting_scanned_idx, n - 1)
        if self.stop_monitor is not None:                          # tape subscription tracks the FINAL state: armed now = live edge, streamed
            try:
                if cand.resting_arm is not None and not cand.resting_filled:
                    self.stop_monitor.subscribe_trades_quotes([sym])
                elif sym not in self._cf_watches:                  # an open CFWatch (log_counterfactuals) still needs prints past the fill
                    self.stop_monitor.unsubscribe([sym])
            except Exception as e:
                logger.error(f"{self.tag} {sym}: print-watch subscribe/unsubscribe failed: {e}")

    def _apply_arm_gate(self, sym: str, arm: dict, p: HodBreakParams) -> Optional[dict]:
        """The arm admission gate (`trading.hod_break.arm_gate_reject`, shared with the research twin
        research/hod_entry/causal_arming.py — docs/hod_arm_gate_parity_spec_20261030.md, cell 1,729): trigger under
        `self.min_price`, or stop distance under `p.min_r_pct` of the trigger -> do NOT arm (no dry row, no live
        order). Returns the arm, or None when gated. One INFO line + one counter tick per (symbol, reason) per
        session: the pending arm is re-evaluated every bar and its trigger moves with the HOD, so keying on the
        trigger/stop printed ~4,400 lines on 2026-11-02 (same names every minute)."""
        why = arm_gate_reject(arm['trigger'], arm['stop'], self.min_price, p.min_r_pct)
        if why is None:
            return arm
        key = (sym, why)
        if key not in self._arm_skip_logged:
            self._arm_skip_logged.add(key)
            self.arm_gate_skips[why] += 1
            if why == 'price':
                logger.info(f"{self.tag} ARM SKIP {sym}: trigger {arm['trigger']:.2f} < min_price {self.min_price:.2f}")
            else:
                r_pct = (arm['trigger'] - arm['stop']) / arm['trigger'] * 100.0
                logger.info(f"{self.tag} ARM SKIP {sym}: r_pct={r_pct:.2f}% < {p.min_r_pct}%")
        return None

    def _append_dry_ledger(self, cand: Candidate, arm: dict, cross_ts, ask: float, filled: bool,
                            fill_px: Optional[float], tape_accurate: bool, live: bool = True,
                            account: str = 'dry') -> None:
        """Append one row to `self.dry_ledger_path` (docs/hod_resting_entry_spec_20260925.md); never raises —
        a logging failure must never affect trading. ERROR on write failure. `live` MUST be True: only bars
        that closed after this session's `live_since` ever reach an arm/resolve, so every row is a live row —
        the column exists so a stray backfill row is instantly visible as a defect, never silently trusted.
        `account` distinguishes the ROW's source, independent of `live`: 'dry' for the tape/bar-fallback
        simulation (_on_trade_print/_evaluate_resting — always runs, every session, regardless of self.dry_run)
        vs 'paper'/'live' for a REAL broker fill (_on_live_fill). Cell 1,661 (2026-09-25..29): once a candidate's
        REAL order filled, `cand.live_filled` short-circuited both the tape and bar-fallback resolvers before
        either reached this call (Candidate.resting_filled/live_filled guard above), so every symbol that
        actually filled live/paper was silently absent from this ledger — `_on_live_fill` now calls this
        directly with account='paper'/'live' so a filled arm is never dropped. `account` is a NEW trailing
        column: same backward-compat rule `_append_csv_row` applies to the counterfactual columns — included
        for a brand-new file or one whose header already carries it; an existing file whose header predates it
        is never rewritten and keeps appending rows in its exact old shape."""
        import os
        stop = arm['stop']
        target = fill_px + self.params.target_r * (fill_px - stop) if filled and fill_px is not None else None
        base_header = ['date', 'symbol', 'arm_ts', 'cross_ts', 'level', 'trigger', 'limit', 'ask',
                       'filled', 'fill_px', 'stop', 'target', 'tape_accurate', 'live']
        row = [self.session_date or '', cand.symbol, arm.get('arm_ts', ''), cross_ts.isoformat(),
               f"{arm['level']:.4f}", f"{arm['trigger']:.4f}", f"{arm['limit']:.4f}",
               '' if ask != ask else f"{ask:.4f}", int(bool(filled)), '' if fill_px is None else f"{fill_px:.4f}",
               f"{stop:.4f}", '' if target is None else f"{target:.4f}", int(bool(tape_accurate)), int(bool(live))]
        self._rotate_stale_ledger(self.dry_ledger_path, base_header + ['account'] + list(ARM_FEATURE_COLUMNS) + list(CF_ROW_COLUMNS), cand.symbol)
        include_account = True
        if os.path.exists(self.dry_ledger_path):
            try:
                with open(self.dry_ledger_path, 'r', newline='') as fh:
                    include_account = 'account' in fh.readline()
            except Exception as e:
                logger.error(f"{self.tag} {cand.symbol}: failed to read existing header of {self.dry_ledger_path}: {e}")
                include_account = False
        if include_account:
            base_header = base_header + ['account']; row = row + [str(account)]
        # Arm-time features (owner's ask 2026-09-29, 'why not test everything tomorrow': every paper arm
        # carries its arm-time features so one live session is a forward read of every future cut) — computed
        # from data the engine already holds on `cand` at the moment of THIS arm: its intraday bars through
        # arm['idx'], the level bar, adv20, the session open (trading.hod_break.arm_features, the ONE helper
        # so BT/live share the formula). ONE try/except for the whole block: a failure never blocks the arm
        # and never raises — every feature column is left empty and ONE warning fires per symbol-day
        # (Candidate.pattern_flag, the fallback rule). `arm['idx']` is absent for a REAL broker fill's `lo`
        # dict (_on_live_fill passes cand.live_order, which never copies 'idx' off the arm that placed it) —
        # that is the expected, harmless case: empty feature columns for a live/paper fill row, not a crash.
        feat_vals = arm.get('arm_features') or self._compute_arm_feature_vals(cand, arm, warn=True)
        include_arm_features = True
        if os.path.exists(self.dry_ledger_path):
            try:
                with open(self.dry_ledger_path, 'r', newline='') as fh:
                    first_line = fh.readline()
                include_arm_features = all(col in first_line for col in ARM_FEATURE_COLUMNS)
            except Exception as e:
                logger.error(f"{self.tag} {cand.symbol}: failed to read existing header of {self.dry_ledger_path}: {e}")
                include_arm_features = False
        if include_arm_features:
            base_header = base_header + list(ARM_FEATURE_COLUMNS)
            row = row + [feat_vals[col] for col in ARM_FEATURE_COLUMNS]
        self._append_csv_row(
            self.dry_ledger_path, base_header, row, cand.symbol, self._cf_row(cand),
            err_ctx=f"dry entry ledger row to {self.dry_ledger_path}")

    def _compute_arm_feature_vals(self, cand: Candidate, arm: dict, warn: bool = True) -> dict:
        """Arm-time feature columns (`ARM_FEATURE_COLUMNS`) for `arm` as ledger strings, via the ONE shared helper
        `trading.hod_break.arm_features` on the bars through `arm['idx']`. Any failure (no bars, no 'idx') leaves
        every column empty and, when `warn`, logs ONE WARNING per symbol-day. Never raises."""
        feat_vals = {col: '' for col in ARM_FEATURE_COLUMNS}
        try:
            arr = self._rth_arrays(cand)
            if arr is None:
                raise ValueError('no bars ingested yet')
            if 'idx' not in arm:
                raise KeyError("arm has no 'idx' (not a resting_stop_limit tape/bar arm)")
            o_arr, h_arr, l_arr, c_arr, v_arr, m_arr = arr
            computed = arm_features(o_arr, h_arr, l_arr, c_arr, v_arr, m_arr, int(arm['idx']), arm, cand.adv20, cand.day_open)
            feat_vals = {col: (f"{computed[col]:.6f}" if isinstance(computed[col], float) else str(computed[col]))
                         for col in ARM_FEATURE_COLUMNS}
        except Exception as e:
            if warn and not cand.pattern_flag('arm_features_failed'):
                logger.warning(f"{self.tag} {cand.symbol}: arm-time feature computation failed ({e}) — "
                                f"feature columns left empty for this symbol-day")
        return feat_vals

    def _cf_row(self, cand: Candidate) -> list:
        """The two counterfactual columns (item 1, item 2) shared by the dry entry ledger and the live parity
        ledger — blank whenever `log_counterfactuals` is off or the value isn't known yet."""
        return [
            '' if not self.log_counterfactuals or cand.scanner_qualified_at_arm is None else int(bool(cand.scanner_qualified_at_arm)),
            '' if not self.log_counterfactuals or cand.cf_floor_stop_px is None else f"{cand.cf_floor_stop_px:.4f}",
        ]

    def _rotate_stale_ledger(self, path: str, required_cols: list, symbol: str = '') -> bool:
        """If the CSV at `path` exists and its header lacks any of `required_cols` (a column the writer now knows),
        move it to `<name>.<YYYYMMDD>.csv` (`.N` appended if that exists) so the next write starts a fresh file with
        the FULL header. One WARNING per path per process. 2026-10-17: the parity ledger kept its 19-column header
        for weeks and every row silently lacked `scanner_qualified_at_arm` / `cf_floor_stop_px`. Never raises."""
        import os
        if not os.path.exists(path):
            return False
        try:
            with open(path, 'r', newline='') as fh:
                header = [c.strip() for c in fh.readline().strip().split(',')]
            missing = [c for c in required_cols if c not in header]
            if not missing:
                return False
            base, ext = os.path.splitext(path); stamp = datetime.now(timezone.utc).strftime('%Y%m%d'); dest = f"{base}.{stamp}{ext}"; i = 1
            while os.path.exists(dest):
                dest = f"{base}.{stamp}.{i}{ext}"; i += 1
            os.replace(path, dest)
            if path not in self._cf_header_warned:
                self._cf_header_warned.add(path)
                logger.warning(f"{self.tag} {path}: header lacks {missing} — rotated the old file to {dest}, a new file starts with the full header")
            return True
        except Exception as e:
            logger.error(f"{self.tag} {symbol}: could not check/rotate the ledger header of {path}: {e}")
            return False

    def _append_csv_row(self, path: str, base_header: list, base_row: list, symbol: str, cf_row: list,
                         err_ctx: str) -> None:
        """Shared ledger writer for `_append_dry_ledger`/`_append_live_parity_row`: appends `base_row` to `path`,
        adding the counterfactual columns (`CF_ROW_COLUMNS`) for a NEW file, or for an EXISTING file whose header
        already carries them. An EXISTING file whose header predates the counterfactual columns is NEVER
        rewritten — its rows keep the OLD shape (byte-identical to pre-9/26 behaviour) and one WARNING fires per
        path, not per row. Never raises — a logging failure must never affect trading."""
        import csv, os
        self._rotate_stale_ledger(path, list(base_header) + list(CF_ROW_COLUMNS), symbol)
        is_new = not os.path.exists(path)
        include_cf = True
        if not is_new:
            try:
                with open(path, 'r', newline='') as fh:
                    first_line = fh.readline()
                include_cf = all(col in first_line for col in CF_ROW_COLUMNS)
            except Exception as e:
                logger.error(f"{self.tag} {symbol}: failed to read existing header of {path}: {e}"); include_cf = False
            if not include_cf and path not in self._cf_header_warned:
                self._cf_header_warned.add(path)
                logger.warning(f"{self.tag} {path}: existing header predates the counterfactual columns {CF_ROW_COLUMNS} — "
                               f"appending rows in the OLD shape; rotate/delete the file to pick up the new schema")
        try:
            d = os.path.dirname(path)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(path, 'a', newline='') as fh:
                w = csv.writer(fh)
                if is_new:
                    w.writerow(base_header + list(CF_ROW_COLUMNS))
                w.writerow(base_row + (cf_row if include_cf else []))
        except Exception as e:
            logger.error(f"{self.tag} {symbol}: failed to append {err_ctx}: {e}")

    def _record_dry_fill(self, cand: Candidate, arm: dict, fill_px: float, cross_ts) -> None:
        """Persist one DRY fill to `dry_trades` (owner 9/28: "hod dry-run is not in the DB???") — runs on EVERY
        resting-entry dry fill regardless of `log_counterfactuals`, unlike the CFWatch counterfactual machinery
        below. Sets `cand.dry_trade_id` so `_start_cf_watch`/`_close_cf_watch` can later close this same row when
        counterfactual tracking is on; when it's off the row is left open (honest: this engine has no other exit
        simulation). Never raises — a DB hiccup must never affect trading (insert_dry_entry already wraps its own
        try/except and logs WARNING; the getattr guard below covers a db=None test double)."""
        if self.db is None or not hasattr(self.db, 'insert_dry_entry'):
            return
        try:
            shares = shares_for(self.risk_usd, arm['trigger'], arm['stop'])
            cand.dry_trade_id = self.db.insert_dry_entry({
                'strategy': self.STRATEGY_NAME,
                'trade_date': self.session_date or self._et_now().strftime('%Y-%m-%d'),
                'symbol': cand.symbol,
                'entry_ts': cross_ts.isoformat() if hasattr(cross_ts, 'isoformat') else cross_ts,
                'entry_px': fill_px,
                'shares': shares,
                'stop_px': arm['stop'],
                'target_px': fill_px + self.params.target_r * (fill_px - arm['stop']),
                'risk_usd': self.risk_usd,
                'source': 'live_dry',
            })
        except Exception as e:
            logger.warning(f"{self.tag} {cand.symbol}: failed to persist dry fill to dry_trades: {e}")

    def _close_dry_trade_db(self, dry_trade_id: Optional[int], exit_ts, exit_px: Optional[float],
                             exit_reason: Optional[str], entry_px: float, stop_px: float, shares: Optional[int]) -> None:
        """Close a dry_trades row with the ACTUAL fill's resolved exit (target/stop/eod) — the same values
        `_write_cf_row` writes to the CSV ledger. Never raises."""
        if dry_trade_id is None or self.db is None or not hasattr(self.db, 'close_dry_trade'):
            return
        try:
            risk_per_share = entry_px - stop_px
            r_multiple = (exit_px - entry_px) / risk_per_share if exit_px is not None and risk_per_share else None
            pnl_usd = (exit_px - entry_px) * shares if exit_px is not None and shares else None
            self.db.close_dry_trade(
                dry_trade_id,
                exit_ts=exit_ts.isoformat() if hasattr(exit_ts, 'isoformat') else exit_ts,
                exit_px=exit_px, exit_reason=exit_reason, r_multiple=r_multiple, pnl_usd=pnl_usd,
            )
        except Exception as e:
            logger.warning(f"{self.tag} dry_trade_id={dry_trade_id}: failed to close dry_trades row: {e}")

    # ------------------------------------------------------------------ counterfactual instruments (log_counterfactuals only)
    def _start_cf_watch(self, cand: Candidate, arm: dict, fill_px: float, cross_ts) -> None:
        """Open a CFWatch on a DRY fill (item 2 + item 3, module docstring). Computes `cf_floor_stop_px` (item 2,
        also read by `_cf_row` at fill time) and keeps the print-watch subscription alive past the fill via
        `self._cf_watches` (see the subscribe/unsubscribe guards in `_evaluate_resting`/`_on_trade_print`)."""
        stop = arm['stop']
        target = fill_px + self.params.target_r * (fill_px - stop)
        cand.cf_floor_stop_px = min(stop, fill_px * 0.975)
        self._cf_watches[cand.symbol] = CFWatch(
            symbol=cand.symbol, date=self.session_date or '', fill_ts=cross_ts.isoformat(), fill_px=fill_px,
            arm_level=arm['level'], arm_trigger=arm['trigger'], actual_stop=stop, actual_target=target,
            floor_stop_px=cand.cf_floor_stop_px, scanner_qualified_at_arm=cand.scanner_qualified_at_arm,
            db_trade_id=cand.dry_trade_id, shares=shares_for(self.risk_usd, arm['trigger'], stop))
        logger.info(f"{self.tag} {cand.symbol}: counterfactual watch armed (floor {cand.cf_floor_stop_px:.4f}, "
                    f"actual stop {stop:.4f} target {target:.4f})")

    def _update_cf_watch(self, w: CFWatch, price: float, now: datetime) -> None:
        """Advance one CFWatch on a live print (called from `_on_trade_print` on EVERY print of a watched symbol,
        including after the dry fill that opened it). Never places or simulates an order. A pre-existing
        stop-limit arm is resolved BEFORE a brand-new arm is considered, so the print that first touches the
        actual stop only arms the counterfactual limit — item 3(b)'s 'first SUBSEQUENT print' can never be the
        same print that armed it."""
        if not w.floor_hit and price <= w.floor_stop_px + 1e-9:
            w.floor_hit = True                                            # item 3(a)
        if w.stoplimit_px is not None and w.stoplimit_exit_px is None and price >= w.stoplimit_px - 1e-9:
            w.stoplimit_exit_px = price
        elif w.stoplimit_px is None and price <= w.actual_stop + 1e-9:
            w.stoplimit_px = round(w.actual_stop * (1.0 - 0.0020), 4)      # item 3(b): armed the instant the ACTUAL stop is first touched
            w.stoplimit_deadline = now + timedelta(seconds=60)
            logger.info(f"{self.tag} {w.symbol}: counterfactual stop-limit armed at {w.stoplimit_px:.4f} (actual stop {w.actual_stop:.4f} touched)")
        w.last_print_px = price
        if w.exit_px is None and (price >= w.actual_target - 1e-9 or price <= w.actual_stop + 1e-9):
            w.exit_px = price; w.exit_reason = 'target' if price >= w.actual_target - 1e-9 else 'stop'; w.exit_ts = now.isoformat()
        self._maybe_resolve_cf_watch(w, now)

    def _maybe_resolve_cf_watch(self, w: CFWatch, now: datetime) -> None:
        """Write + drop a CFWatch once this fill's own recorded exit is known AND (only when that exit was the
        actual stop) the stop-limit leg has also resolved — filled, or timed out 60s after the actual stop was
        first touched (the no-fill tail, last print seen at the deadline)."""
        if w.exit_px is None:
            return
        if w.stoplimit_px is not None and w.stoplimit_exit_px is None:
            if w.stoplimit_deadline is not None and now >= w.stoplimit_deadline:
                w.stoplimit_exit_px = w.last_print_px
            else:
                return                                                    # still inside the 60s window — keep watching
        self._close_cf_watch(w)

    def _close_cf_watch(self, w: CFWatch) -> None:
        """Write the resolved row and drop the watch — the ONE place every CFWatch exit path (target, stop,
        stop-limit no-fill tail, EOD/flat) funnels through, so every DRY fill gets EXACTLY one row here.
        Also the one place that closes this fill's `dry_trades` DB row (9/28), since this is the ONLY exit
        simulation this engine has — with `log_counterfactuals=False` a dry_trades row stays open forever,
        which is honest (no exit is ever known)."""
        self._write_cf_row(w)
        self._close_dry_trade_db(w.db_trade_id, w.exit_ts, w.exit_px, w.exit_reason,
                                  entry_px=w.fill_px, stop_px=w.actual_stop, shares=w.shares)
        self._cf_watches.pop(w.symbol, None)
        if self.stop_monitor is not None:
            try:
                self.stop_monitor.unsubscribe([w.symbol])
            except Exception as e:
                logger.error(f"{self.tag} {w.symbol}: print-watch unsubscribe failed after the counterfactual watch resolved: {e}")

    def _sweep_cf_watch_timeouts(self) -> None:
        """Called once per bar close (`_evaluate_resting`): (a) resolves any CFWatch whose exit is already known
        but whose 60s stop-limit deadline has passed with no further print (a quiet tape); (b) at session flat
        (`is_force_close_time`, item 3's EOD/flat path) force-closes EVERY remaining CFWatch, target or actual
        stop touched or not — a fill that never reaches either all day still gets exactly one row,
        `exit_reason='eod'`, using the last print seen (or the entry fill price if no print ever arrived) — so
        every DRY fill is guaranteed one row regardless of how its day ends. Bar cadence bounds both to roughly
        +/-1 minute of the true deadline. Never raises."""
        if not self._cf_watches:
            return
        now = self._et_now()
        eod = self.is_force_close_time()
        for w in list(self._cf_watches.values()):
            stoplimit_pending = w.stoplimit_px is not None and w.stoplimit_exit_px is None
            deadline_passed = stoplimit_pending and w.stoplimit_deadline is not None and now >= w.stoplimit_deadline
            if not eod and not deadline_passed:
                continue
            if w.exit_px is None:
                if not eod:
                    continue                                              # deadline passed but no exit yet and not EOD — nothing to force
                logger.warning(f"{self.tag} {w.symbol}: counterfactual watch never reached its target or actual stop by session flat — closing EOD")
                w.exit_px = w.last_print_px if w.last_print_px is not None else w.fill_px
                w.exit_reason = 'eod'; w.exit_ts = now.isoformat()
            if stoplimit_pending:
                w.stoplimit_exit_px = w.last_print_px                     # the no-fill tail: 60s elapsed, or the day simply ended first
            self._close_cf_watch(w)

    def _write_cf_row(self, w: CFWatch) -> None:
        """Append one resolved CFWatch to `self.cf_ledger_path` (item 3, module docstring); never raises — a
        logging failure must never affect trading."""
        import csv, os
        row = [w.date, w.symbol, w.fill_ts, f"{w.fill_px:.4f}",
               '' if w.scanner_qualified_at_arm is None else int(bool(w.scanner_qualified_at_arm)),
               f"{w.arm_level:.4f}", f"{w.arm_trigger:.4f}", f"{w.actual_stop:.4f}", f"{w.actual_target:.4f}",
               f"{w.floor_stop_px:.4f}", int(bool(w.floor_hit)),
               '' if w.stoplimit_px is None else f"{w.stoplimit_px:.4f}",
               '' if w.stoplimit_exit_px is None else f"{w.stoplimit_exit_px:.4f}",
               '' if w.exit_px is None else f"{w.exit_px:.4f}", w.exit_reason or '', w.exit_ts or '']
        try:
            path = self.cf_ledger_path
            is_new = not os.path.exists(path)
            d = os.path.dirname(path)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(path, 'a', newline='') as fh:
                wtr = csv.writer(fh)
                if is_new:
                    wtr.writerow(['date', 'symbol', 'fill_ts', 'fill_px', 'scanner_qualified_at_arm', 'arm_level',
                                  'arm_trigger', 'actual_stop', 'actual_target',
                                  'cf_floor_stop_px', 'cf_floor_stop_hit', 'cf_stoplimit_px', 'cf_stoplimit_exit_px',
                                  'exit_px', 'exit_reason', 'exit_ts'])
                wtr.writerow(row)
        except Exception as e:
            logger.error(f"{self.tag} {w.symbol}: failed to append counterfactual ledger row to {self.cf_ledger_path}: {e}")

    # ------------------------------------------------------------------ LIVE resting order (real orders; entry_mode='resting_stop_limit', dry_run=false)
    # docs/hod_live_resting_orders_spec_20260925.md. The tape above (_evaluate_resting/_on_trade_print) is
    # UNCHANGED and always runs — it is the parity ledger's "expected" side. This block is the "actual" side.
    # DECISION (docs/alpaca_stop_limit_probe_20260925.md): a level change is CANCEL + a brand-new order, never
    # replace_order_by_id — the probe found replace returns a NEW order id AND a new random client_order_id (our
    # prefix is lost), so every live order this engine ever places keeps its own client_order_id AND its id is
    # tracked in `cand.live_order` and persisted to `live_orders_state_path` — restart reconciliation adopts by
    # TRACKED ID, never by prefix-guessing, and never cancels an order that is not in that tracked set (the
    # owner's manual orders on the shared account are never touched).
    SAFETY_NET_PCT = 0.05   # broker stop-sell 5 % under the real stop (StopMonitor owns the real stop)
    LIVE_COID_PREFIX = 'hod-rest'
    REST_FALLBACK_INTERVAL_S = 5.0   # _poll_live_fills_rest_fallback: bounds fill-detection staleness through a total stream outage
    # every field _on_live_fill/_cancel_live_order/_arm_live_order read off an adopted record — 'stop' above all
    # (9/25 incident: an adopted order with no stop would KeyError inside _on_live_fill on its first fill, i.e.
    # the position becomes unmanaged at the worst possible moment). A record missing any of these cannot be
    # managed and must be cancelled at boot, never adopted blind.
    REQUIRED_LIVE_ORDER_FIELDS = ('coid', 'level', 'trigger', 'limit', 'stop', 'qty')

    def _persist_live_orders(self) -> None:
        """Write {symbol: live_order} for every currently-resting or partially-filled live order. Never raises —
        a logging/persist failure must never affect trading; restart reconciliation degrades to 'nothing adopted'
        (logged WARNING there), never to touching an unknown order."""
        import json, os
        try:
            path = self.live_orders_state_path
            d = os.path.dirname(path)
            if d: os.makedirs(d, exist_ok=True)
            snap = {sym: c.live_order for sym, c in self.candidates.items() if c.live_order}
            # 2026-09-29: a restart onto the WRONG account (paper vs main) adopted stale order ids from the other
            # account's state file, then 404-looped on every one of them (144 ERROR lines + a Telegram flood from
            # 4 stale main-account ids). Stamping the account number lets boot reconciliation refuse a mismatched
            # file outright instead of ever touching an id that cannot possibly exist on this account.
            snap['_account_number'] = self._account_number_cached()
            with open(path, 'w') as fh:
                json.dump(snap, fh, default=str)
        except Exception as e:
            logger.error(f"{self.tag} failed to persist live order state to {self.live_orders_state_path}: {e}")

    def _account_number_cached(self) -> str:
        """Broker account number, fetched once and cached for the process lifetime (never changes mid-process).
        Stamped into the resting-orders state file and checked at boot reconciliation — 2026-09-29: a restart
        onto the WRONG account adopted stale order ids from a different account's state file and 404-looped on
        each one. Empty string on a fetch failure (never blocks a write/read) — an empty stamp cannot match a
        real account number, so a mismatch check against it fails closed by simply not matching."""
        if self._account_number_value is not None:
            return self._account_number_value
        try:
            self._account_number_value = str(self.alpaca.get_account_info().get('account_number') or '')
        except Exception as e:
            logger.error(f"{self.tag} account-number fetch failed ({e}) — state file will carry an empty stamp")
            self._account_number_value = ''
        return self._account_number_value

    def _reconcile_live_orders_on_boot(self) -> None:
        """Runs ONCE per process start, and MUST run after `_roll_session()` has already populated
        `self.candidates` for the day (process_tick — `_roll_session` clears/rebuilds the candidate map on the
        first tick of a session; reconciling before that wipes every attachment this makes, 2026-09-25 17:53 boot:
        HUM/LABX were adopted then silently orphaned by the very next line). Adopts a persisted order iff its id
        is STILL OPEN at the broker AND carries every field `_on_live_fill`/`_cancel_live_order` need to manage a
        fill (REQUIRED_LIVE_ORDER_FIELDS) — creating a Candidate for the symbol if the day's universe build did
        not already make one, so adoption is never blocked by 'no candidate'. A persisted id no longer open
        (filled/expired/cancelled while the process was down) is dropped with a WARNING, never cancelled (we
        cannot know if it already became a real position). A record that IS still open but cannot be safely
        managed (missing fields) is CANCELLED at boot rather than left an orphan. An open order at the broker
        that is NOT in the persisted set is left completely alone (may be the owner's manual order): this
        reconciliation only ever adopts-or-cancels ITS OWN tracked ids, never touches an unknown one. Always logs
        one INFO summary line — including when the state file is empty or absent — so a boot with zero reconcile
        activity is still visible in the journal."""
        self._live_reconciled = True
        import json
        path = self.live_orders_state_path
        adopted = cancelled = 0
        try:
            with open(path) as fh:
                persisted = json.load(fh)
        except FileNotFoundError:
            persisted = {}
        except Exception as e:
            logger.error(f"{self.tag} live order state file unreadable ({e}) — starting with no adopted orders")
            persisted = {}
        file_account = str(persisted.pop('_account_number', '') or '')
        this_account = self._account_number_cached()
        if persisted and file_account and this_account and file_account != this_account:
            logger.warning(f"{self.tag} live-order state file account ({file_account}) does not match this boot's "
                            f"account ({this_account}) — discarding {len(persisted)} persisted order(s) untouched, adopting none")
            persisted = {}
        if persisted:
            try:
                open_orders = {str(o.get('id')): o for o in (self.alpaca.get_open_orders() or [])}
            except Exception as e:
                logger.error(f"{self.tag} could not list open orders for live-order reconciliation ({e}) — nothing adopted this boot")
                open_orders = None
            if open_orders is not None:
                for sym, lo in persisted.items():
                    oid = str((lo or {}).get('order_id') or '')
                    if not (oid and oid in open_orders):
                        logger.warning(f"{self.tag} {sym}: persisted order {oid or '(none)'} is no longer open — dropped untouched, not re-armed")
                        continue
                    missing = [f for f in self.REQUIRED_LIVE_ORDER_FIELDS if (lo or {}).get(f) is None]
                    if missing:
                        logger.warning(f"{self.tag} {sym}: persisted order {oid} is missing {missing} — cannot manage a fill "
                                        f"safely (no blind adopt), cancelling at boot instead")
                        try:
                            self.alpaca.cancel_order(oid); cancelled += 1
                        except Exception as e:
                            logger.error(f"{self.tag} {sym}: boot cancel of unmanageable order {oid} failed: {e}")
                        continue
                    lo.setdefault('booked_qty', 0); lo.setdefault('arm_ts', ''); lo.setdefault('tp_leg_id', '')
                    lo.setdefault('sl_leg_id', ''); lo.setdefault('trade_id', None)
                    cand = self.candidates.get(sym)
                    if cand is None:
                        cand = self.candidates[sym] = Candidate(symbol=sym, day_open=0.0, adv20=self._adv_map.get(sym, 0.0))
                    cand.live_order = lo; cand.live_filled = False; self._live_cap_slots.add(sym)
                    self._live_armed_stops[sym] = float(lo['stop'])
                    adopted += 1
                    logger.warning(f"{self.tag} {sym}: ADOPTED resting order {oid} on restart (tracked id, still open at the broker) "
                                   f"— re-attached to live_order, covered by the cutoff sweep, the fill-cap cancel-all and the fill poll")
        logger.info(f"{self.tag} reconcile: persisted {len(persisted)}, adopted {adopted}, cancelled {cancelled} (file {path})")
        self._persist_live_orders()

    def _todays_ledger_stops(self) -> dict:
        """Best-effort {symbol: stop} for today's session from the dry-entry ledger (`dry_ledger_path`, default
        logs/hod_dry_entry_ledger.csv) — used by boot position-adoption when a candidate's live_order was already
        lost (the exact 2026-09-29 PRIM/WRBY/ASTN gap) so there is no other record of the arm. Never raises; a
        missing/unreadable ledger just yields fewer known stops (caller falls back to min_r_pct)."""
        out = {}
        path = getattr(self, 'dry_ledger_path', None)
        if not path:
            return out
        today = self.session_date or self._et_now().strftime('%Y-%m-%d')
        try:
            import csv as _csv
            with open(path) as fh:
                for row in _csv.DictReader(fh):
                    if row.get('date') != today:
                        continue
                    sym = row.get('symbol'); stop = row.get('stop')
                    if sym and stop not in (None, ''):
                        try: out[sym] = float(stop)
                        except (TypeError, ValueError): pass
        except FileNotFoundError:
            pass
        except Exception as e:
            logger.error(f"{self.tag} could not read the dry-entry ledger for boot adoption stops ({e})")
        return out

    def _adopt_unregistered_positions_on_boot(self, periodic: bool = False) -> None:
        """Runs ONCE per process start, right after `_reconcile_live_orders_on_boot`. A broker LONG position in
        a symbol THIS BOOK traded today (a still-armed resting order, a live_filled candidate, `entered_today`,
        or a row in today's dry-entry ledger) that is absent from `self.positions` is ADOPTED — registry +
        StopMonitor watch — with ONE WARNING + Telegram, never labelled foreign. 2026-09-29 PRIM/WRBY/ASTN:
        exactly this gap (a broker fill the engine never registered), caused by the cancel/GET defect fixed
        above; this is the backstop for whatever future gap still slips past that fix. A position in a symbol
        with NO record of ours today is left completely alone — it is the owner's manual position, never touched
        (feedback_owner_manual_trades_untouchable). The stop is read from the candidate's own live_order when
        still available, else today's dry ledger, else entry_price * (1 - params.min_r_pct/100) — never
        invented from nothing.

        Adopted as a FILLED row (order_status 'filled'), never 'pending_new': a pending row is invisible to
        `sync_positions`'s open-status restore and got re-adopted as a SECOND row on the next boot (2026-09-29
        CONI: row 394 87sh pending_new never restored -> row 396 112sh re-adopted). `trade_id` is linked into
        the candidate's `live_order` when one exists so a later fill through `_on_live_fill` updates this row
        instead of inserting a third one (dedup at ~1693). Dedup is against the DB, not only `self.positions`:
        if today already has an open row for this symbol+strategy, only the unregistered DIFFERENCE (broker qty
        minus the row's shares) is merged into it (shares += diff, fill_price = weighted average) — a second row
        is never inserted. A non-positive difference means the DB is already caught up: adopt nothing."""
        if not periodic:
            if self._positions_adopted_on_boot:
                return
            self._positions_adopted_on_boot = True
        try:
            broker_positions = self.alpaca.get_open_positions() or []
        except Exception as e:
            logger.error(f"{self.tag} boot position-adoption: could not list broker positions ({e}) — skipped this boot")
            return
        ledger_stops = self._todays_ledger_stops()
        today = self.session_date or self._et_now().strftime('%Y-%m-%d')
        try:
            open_rows = {r['symbol']: r for r in self.db.get_open_trades(today, strategy=self.STRATEGY_NAME)}
        except Exception as e:
            logger.error(f"{self.tag} boot position-adoption: open-trades DB read failed ({e}) — dedup against "
                        f"self.positions only, a prior unrestored row could be double-adopted")
            open_rows = {}
        for bp in broker_positions:
            sym = str(bp.get('symbol') or '')
            qty = int(float(bp.get('qty') or 0))
            if not sym or qty <= 0:
                continue                                  # no symbol, short/flat (never ours to adopt)
            if sym in self.positions:
                self._sync_registry_qty_to_broker(sym, qty)   # tracked: its registry qty must equal the broker's (2026-10-02 NEBX/COHX)
                continue
            cand = self.candidates.get(sym)
            existing = open_rows.get(sym)
            # periodic mode (a late fill after a cancel/rail, 2026-10-02 VIRT): ownership = a REAL order this book armed today
            # or an open row of ours — never the dry-ledger alone, which also lists names we only paper-armed.
            ours_today = (cand is not None and (cand.live_order is not None or cand.live_filled)) or sym in self.entered_today or existing is not None \
                or sym in self._live_armed_stops or (not periodic and sym in ledger_stops)
            if not ours_today:
                continue                                   # no record of this symbol today — the owner's manual position, never touch
            if periodic and time.time() - self._recent_close_ts.get(sym, -1e9) < self.RECENT_CLOSE_S:
                logger.info(f"{self.tag} {sym}: closed by this book {time.time() - self._recent_close_ts[sym]:.0f}s ago — a lagging broker positions list is not re-adopted")
                continue                                   # F4: our own exit, broker list not yet updated
            pending_age = None
            if periodic and cand is not None and cand.live_order is not None and not cand.live_filled:
                if self._defer_to_tracked_resting_order(sym, qty, cand):
                    continue
                pending_age = time.time() - self._adopt_deferred_since.get(sym, time.time())
            # Review B2: adopt OUR quantity, never the symbol's total broker quantity (foreign shares are the owner's).
            bound = int(existing.get('shares') or 0) if existing is not None else \
                (int(cand.live_order['qty']) if cand is not None and cand.live_order is not None and cand.live_order.get('qty') else None)
            if bound is None and self._our_buy_fills_today(sym) == 0:
                self._warn_throttled(f'adopt-foreign-{sym}', f"{self.tag} {sym}: broker long {qty} sh but this book has NO buy fills in it today — "
                                                             f"treated as foreign (the owner's), not adopted")
                continue
            ours_qty = self._our_qty(sym, bound, max_age_s=5.0)
            if ours_qty is None:
                logger.error(f"{self.tag} {sym}: broker long {qty} sh of a symbol this book armed today but our own fills cannot be read "
                             f"and no registry quantity bounds them — adoption SKIPPED this pass (retried next reconcile); "
                             f"the position is UNMANAGED until then")
                continue
            if qty > ours_qty:
                self._warn_foreign(sym, qty, ours_qty)
                qty = ours_qty
            if qty <= 0:
                continue
            entry_px = float(bp.get('avg_entry_price') or 0.0)
            if cand is not None and cand.live_order is not None and cand.live_order.get('stop') is not None:
                stop = float(cand.live_order['stop'])
            elif sym in self._live_armed_stops:
                stop = self._live_armed_stops[sym]
            elif sym in ledger_stops:
                stop = ledger_stops[sym]
            else:
                stop = round(entry_px * (1.0 - self.params.min_r_pct / 100.0), 2)
                logger.warning(f"{self.tag} {sym}: boot-adopted position has no known arm stop — using the "
                                f"configured min_r_pct fallback ({self.params.min_r_pct}%): stop {stop:.2f}")
            target = round(entry_px + self.params.target_r * (entry_px - stop), 2)
            order_ref = str(bp.get('asset_id') or f'adopted-{sym}')
            pattern_data = {'book': self.book, 'entry_mode': 'resting_stop_limit', 'adopted_on_boot': True}
            now_ts = datetime.now(timezone.utc)
            if existing is not None:
                existing_shares = int(existing.get('shares') or 0)
                diff = qty - existing_shares
                if diff <= 0:
                    logger.info(f"{self.tag} {sym}: broker qty {qty} already accounted for by open DB row "
                                f"{existing.get('id')} ({existing_shares} sh) — adopting nothing")
                    continue
                existing_price = float(existing.get('fill_price') or existing.get('entry_price') or entry_px)
                shares_out = existing_shares + diff
                price_out = round((existing_price * existing_shares + entry_px * diff) / shares_out, 4)
                trade_id = int(existing.get('id'))
                try:
                    self.db.update_trade(trade_id, {'shares': shares_out, 'filled_qty': shares_out, 'fill_price': price_out, 'order_status': 'filled'})
                except Exception as e:
                    logger.error(f"{self.tag} {sym}: merging {diff} unregistered sh into open row {trade_id} failed: {e}")
                pd_existing = {}
                try: pd_existing = json.loads(existing.get('pattern_data') or '{}')
                except Exception: pass
                self.positions[sym] = Position(symbol=sym, trade_id=trade_id, order_id=order_ref, shares=shares_out,
                                                limit_price=price_out, stop=stop, target=target, level=price_out, submitted_at=now_ts,
                                                tp_leg_id=pd_existing.get('tp_leg_id') or '', sl_leg_id=pd_existing.get('sl_leg_id') or '',
                                                fill_price=price_out, filled_at=now_ts, status='open', client_order_id='', pattern_data=pattern_data)
                logger.warning(f"{self.tag} {sym}: ADOPTED {diff} additional sh unregistered at the broker (entry {entry_px:.2f}) — "
                                f"merged into open row {trade_id}, now {shares_out} sh @ {price_out:.2f}")
                self._notify_trade(f"{self.tag} ADOPTED {sym} +{diff}sh @ {entry_px:.2f} (merged into open row, now {shares_out}sh)")
                watch_qty, watch_price = shares_out, price_out
            else:
                trade_id = self._save_pending_trade(sym, qty, entry_px, stop, target, order_ref, pattern_data,
                                                    order_status='filled', fill_price=entry_px, filled_at=now_ts.isoformat())
                self.positions[sym] = Position(symbol=sym, trade_id=trade_id, order_id=order_ref, shares=qty,
                                                limit_price=entry_px, stop=stop, target=target, level=entry_px, submitted_at=now_ts,
                                                tp_leg_id='', sl_leg_id='', fill_price=entry_px, filled_at=now_ts, status='open',
                                                client_order_id='', pattern_data=pattern_data)
                if pending_age is not None:
                    oid = (cand.live_order or {}).get('order_id')
                    logger.warning(f"{self.tag} {sym}: ADOPTED {qty} sh unregistered broker position (entry {entry_px:.2f} stop {stop:.2f}) — "
                                    f"adopted after {pending_age:.0f}s with resting order {oid} still unresolved")
                    self._notify_trade(f"{self.tag} ADOPTED {sym} {qty}sh @ {entry_px:.2f} (resting order {oid} unresolved after {pending_age:.0f}s)")
                elif periodic:
                    logger.warning(f"{self.tag} {sym}: ADOPTED {qty} sh unregistered broker position on reconcile (entry {entry_px:.2f} "
                                    f"stop {stop:.2f}) — filled but never registered by this process")
                    self._notify_trade(f"{self.tag} ADOPTED {sym} {qty}sh @ {entry_px:.2f} (unregistered position found on reconcile)")
                else:
                    logger.warning(f"{self.tag} {sym}: ADOPTED {qty} sh unregistered broker position on boot (entry {entry_px:.2f} "
                                    f"stop {stop:.2f}) — filled but never registered by a prior process")
                    self._notify_trade(f"{self.tag} ADOPTED {sym} {qty}sh @ {entry_px:.2f} (unregistered position found on boot)")
                watch_qty, watch_price = qty, entry_px
            if cand is not None and cand.live_order is not None:
                cand.live_order['trade_id'] = trade_id
            if self.stop_monitor is not None:
                try:
                    self.stop_monitor.add_watch(symbol=sym, stop_price=stop, shares=watch_qty, tp_leg_id='', sl_leg_id='',
                                                trade_db_id=trade_id, entry_price=watch_price, risk_per_share=watch_price - stop,
                                                strategy=self.STRATEGY_NAME)
                except Exception as e:
                    logger.error(f"{self.tag} {sym}: StopMonitor.add_watch failed for a boot-adopted position — UNMANAGED: {e}")
                    self._notify(f"{self.tag} ERROR add_watch {sym} — UNMANAGED boot-adopted position: {e}")
            self._adopt_deferred_since.pop(sym, None)
            self.entered_today.add(sym); self.seen_today.add(sym)

    ADOPT_PENDING_ORDER_GRACE_S = 180.0      # three reconcile passes: after this a still-unresolved tracked order no longer blocks adoption

    def _defer_to_tracked_resting_order(self, sym: str, qty: int, cand: Candidate) -> bool:
        """Periodic reconcile saw a broker long in `sym` while `cand.live_order` (our resting entry) is still tracked and
        unfilled in the registry. That long is THAT order's fill: GET the order once; a new fill is registered through
        `_on_live_fill` (the ONE registration path, with safety-net leg ids) and True is returned; no new fill / GET
        failure defers adoption (True) until `ADOPT_PENDING_ORDER_GRACE_S` has elapsed since the first deferral, after
        which False is returned and the caller adopts as before. 2026-11-20 NBIZ: adopting here raced the fill poll."""
        lo = cand.live_order
        first = self._adopt_deferred_since.setdefault(sym, time.time())
        st = None; err = None
        try:
            st = self.alpaca.get_order(lo['order_id'])
        except Exception as e:
            err = e
        status = str((st or {}).get('status') or '').lower()
        fq = int((st or {}).get('filled_qty') or 0) if st else 0
        if err is None and fq > int(lo.get('booked_qty') or 0):
            logger.warning(f"{self.tag} {sym}: broker reconcile caught the fill of resting order {lo['order_id']} ({fq} sh) before the "
                            f"fill poll — registering through _on_live_fill, not adopting")
            self._adopt_deferred_since.pop(sym, None)
            self._on_live_fill(cand, lo, st, status)
            return True
        age = time.time() - first
        if age > self.ADOPT_PENDING_ORDER_GRACE_S:
            if err is not None:
                logger.warning(f"{self.tag} {sym}: GET of resting order {lo['order_id']} failed ({err}) — grace {age:.0f}s exhausted, adopting")
            return False
        why = f"GET failed: {err}" if err is not None else status or 'unknown'
        key = f'adopt-defer-{sym}'; now = time.time(); last = self._warn_ts.get(key)
        if last is None or now - last >= 60.0:
            self._warn_ts[key] = now
            logger.info(f"{self.tag} {sym}: broker long {qty} sh while resting order {lo['order_id']} is still tracked ({why}) — "
                        f"waiting for the fill poll ({age:.0f}s)")
        return True

    RECENT_CLOSE_S = 120.0

    def _warn_throttled(self, key: str, msg: str, every_s: float = 60.0) -> None:
        """One WARNING per `key` per `every_s` (B1/B2: a per-tick flatten and a 60 s reconcile must not flood the log)."""
        now = time.time(); last = self._warn_ts.get(key)
        if last is not None and now - last < every_s:
            return
        self._warn_ts[key] = now; logger.warning(msg)

    def _our_buy_fills_today(self, sym: str, max_age_s: float = 0.0) -> Optional[int]:
        """Shares this book BOUGHT in `sym` today (fills on client order ids with this book's prefix, orders API); None if
        unreadable. `max_age_s` > 0 allows a short TTL cache (the per-tick flatten); 0 always re-reads."""
        now = time.time(); hit = self._our_fills_cache.get(sym)
        if max_age_s > 0 and hit is not None and now - hit[0] < max_age_s:
            return hit[1]
        et0 = datetime.strptime(self.session_date, '%Y-%m-%d').replace(tzinfo=ZoneInfo('America/New_York')) if self.session_date \
            else self._et_now().replace(hour=0, minute=0, second=0, microsecond=0)
        qty = _exit_qty_guard.get_our_buy_fill_qty(self.alpaca, sym, f"{self.coid_prefix}-", et0.astimezone(timezone.utc))
        self._our_fills_cache[sym] = (now, qty)
        return qty

    def _our_qty(self, sym: str, registry_qty: Optional[int], closed_qty: int = 0, max_age_s: float = 0.0) -> Optional[int]:
        """OUR quantity in `sym` (review B2): today's buy fills on this book's client order ids minus what the registry
        already sold. Unreadable fills (or none found for a symbol the registry holds, e.g. a carried position) fall
        back to `registry_qty` -- NEVER to the broker's total -- with a WARNING; None when there is no registry bound
        either (the caller must then skip, loudly)."""
        fills = self._our_buy_fills_today(sym, max_age_s)
        if fills is None or fills <= 0:
            why = 'could not be read' if fills is None else 'show no buy of this book today'
            self._warn_throttled(f'ourqty-{sym}', f"{self.tag} {sym}: our fills {why} — falling back to the registry qty "
                                                  f"{registry_qty} (never the broker's total)")
            return registry_qty
        return max(0, fills - int(closed_qty or 0))

    def _warn_foreign(self, sym: str, broker_qty: int, ours: int) -> None:
        """Review B2: the broker holds more of `sym` than this book's own fills -- the extra is not ours."""
        self._warn_throttled(f'foreign-{sym}', f"{self.tag} {sym}: foreign shares present — broker holds {broker_qty} but our "
                                               f"fills account for {ours}; never selling/resizing beyond ours")

    def _sync_registry_qty_to_broker(self, sym: str, broker_qty: Optional[int]) -> None:
        """Make the registry quantity of an UNEXITED open position of this book equal the broker's long qty
        (2026-10-02 NEBX 21 vs 44, COHX 50 vs 120, SPCF 22 left behind: a fill registered on an adopted/restored
        position REPLACED the registry with that order's qty only). Raises only — a smaller broker qty is left to
        sync_positions / the exit guard (a lower broker qty may be a partial exit in flight). Updates the row, the
        StopMonitor watch and, if a safety-net OCO exists, re-places it at the broker qty. Only called for symbols
        already in this book's registry, never for a foreign position. Review B2: raises to min(OUR fills, broker) -- never
        to the account's total in the symbol (foreign shares are logged, not adopted). broker_qty None (positions
        lookup failed) = unknown: registry left as is. Never raises."""
        pos = self.positions.get(sym)
        if pos is None or pos.status != 'open' or pos.closed_qty > 0:
            return
        if broker_qty is None:
            self._warn_throttled(f'sync-unknown-{sym}', f"{self.tag} {sym}: broker qty unknown (positions lookup failed) — registry qty {pos.shares} left as is, retry next pass")
            return
        if broker_qty <= pos.shares:
            return
        ours = self._our_qty(sym, pos.shares, pos.closed_qty)
        if broker_qty > ours:
            self._warn_foreign(sym, broker_qty, ours)
        broker_qty = min(ours, broker_qty)
        if broker_qty <= pos.shares:
            return
        old = pos.shares
        logger.warning(f"{self.tag} {sym}: registry qty {old} < broker qty {broker_qty} — registry corrected to the broker's "
                       f"(row {pos.trade_id}, StopMonitor watch and safety-net legs resized)")
        pos.shares = broker_qty
        if pos.trade_id is not None:
            try: self.db.update_trade(pos.trade_id, {'shares': broker_qty, 'filled_qty': broker_qty})
            except Exception as e: logger.error(f"{self.tag} {sym}: DB qty correction {old}->{broker_qty} failed: {e}")
        if pos.tp_leg_id or pos.sl_leg_id:
            for leg in (pos.tp_leg_id, pos.sl_leg_id):
                if leg:
                    try: self.alpaca.cancel_order(leg)
                    except Exception as e: logger.error(f"{self.tag} {sym}: could not cancel undersized safety-net leg {leg}: {e}")
            tp_id = sl_id = ''
            try:
                oco = self.alpaca.submit_oco_sell_order(symbol=sym, qty=broker_qty, limit_price=pos.target,
                                                        stop_price=round(pos.stop * (1.0 - self.SAFETY_NET_PCT), 2))
                tp_id = str((oco or {}).get('id') or '')
                stops = [l for l in ((oco or {}).get('legs') or []) if l.get('type') == 'stop']
                sl_id = str(stops[0]['id']) if len(stops) == 1 else ''
            except Exception as e:
                logger.error(f"{self.tag} {sym}: safety-net OCO re-place at {broker_qty} sh failed: {e} — StopMonitor still holds the stop")
            pos.tp_leg_id = tp_id; pos.sl_leg_id = sl_id
            self._update_pattern_data(pos, tp_leg_id=tp_id, sl_leg_id=sl_id)
            self._write_legs_to_live_order(sym, pos, tp_id, sl_id)
        if self.stop_monitor is not None:
            try:
                self.stop_monitor.add_watch(symbol=sym, stop_price=pos.stop, shares=broker_qty, tp_leg_id=pos.tp_leg_id or '', sl_leg_id=pos.sl_leg_id or '',
                                            trade_db_id=pos.trade_id, entry_price=pos.fill_price or pos.limit_price,
                                            risk_per_share=(pos.fill_price or pos.limit_price) - pos.stop, strategy=self.STRATEGY_NAME)
            except Exception as e:
                logger.error(f"{self.tag} {sym}: StopMonitor watch resize to {broker_qty} failed — UNMANAGED remainder: {e}")
                self._notify(f"{self.tag} ERROR {sym} watch resize failed — UNMANAGED remainder: {e}")

    def _write_legs_to_live_order(self, sym: str, pos: 'Position', tp_id: str, sl_id: str) -> bool:
        """Write re-placed safety-net leg ids into the tracked resting order of `sym` when it belongs to `pos` (same
        trade_id or order_id), so the next fill cancels the LIVE legs, not the dead pre-resize ones (2026-11-30 FLY:
        the 48-sh OCO survived a 73-sh top-up). Persists the live-orders state. Returns whether a live order was
        updated; False when there is no candidate / no live order / it is another trade's. Never raises."""
        try:
            cand = self.candidates.get(sym)
            lo = cand.live_order if cand is not None else None
            if not lo:
                return False
            same_trade = pos.trade_id is not None and lo.get('trade_id') == pos.trade_id
            if not (same_trade or (pos.order_id and lo.get('order_id') == pos.order_id)):
                return False
            lo['tp_leg_id'] = tp_id; lo['sl_leg_id'] = sl_id
            logger.info(f"{self.tag} {sym}: resting order {lo.get('order_id')} now carries the resized safety-net legs "
                        f"(tp {(tp_id or '-')[:8]}, sl {(sl_id or '-')[:8]})")
            self._persist_live_orders()
            return True
        except Exception as e:
            logger.warning(f"{self.tag} {sym}: could not write the resized safety-net legs to the resting order ({e})")
            return False

    def _reconcile_positions_to_broker(self, force: bool = False) -> None:
        """Every BROKER_RECONCILE_S (and unthrottled before the 15:55 flatten): (1) registry qty == broker qty for
        open positions of this book, (2) a broker long in a symbol this book armed/filled today that is NOT in the
        registry (a fill that landed after a cancel/rail, 2026-10-02 VIRT) is adopted with its stop + watch so the
        flatten includes it. One REST positions call per interval. Never raises."""
        now = time.time()
        if not force and now - self._last_broker_reconcile < self.BROKER_RECONCILE_S:
            return
        self._last_broker_reconcile = now
        try:
            self._adopt_unregistered_positions_on_boot(periodic=True)
        except Exception as e:
            logger.error(f"{self.tag} broker reconcile failed: {e}", exc_info=True)

    BROKER_RECONCILE_S = 60.0

    def _enforce_kill_rails_on_resting(self) -> None:
        """When any kill rail (unverified_exit / weekly_kill / daily_kill) blocks new live orders, cancel every
        resting ENTRY order of this book at the broker — ONCE per rail per session, one INFO line with the order
        ids (2026-10-02 VIRT: the rail only stopped NEW arms; an adopted resting order stayed live, filled, and
        sat with no stop). Cancels go through `_cancel_live_order`, so a fill that races the cancel is registered
        (position + stop + watch), never dropped. Throttled to one rail evaluation per 10 s."""
        if not any(c.live_order is not None for c in self.candidates.values()):
            return
        now = time.time()
        if now - self._last_rail_check < 10.0:
            return
        self._last_rail_check = now
        blocked = self._kill_rails_blocked()
        if not blocked or blocked in self._rail_cancel_done:
            return
        cands = [c for c in self.candidates.values() if c.live_order is not None]
        ids = ', '.join(f"{c.symbol}:{c.live_order['order_id']}" for c in cands)
        fails = self._rail_fail_counts.get(blocked, 0)
        if fails == 0:
            logger.warning(f"{self.tag} KILL RAIL ({blocked}): cancelling {len(cands)} resting entry order(s) [{ids}]")
            self._notify(f"{self.tag} KILL RAIL {blocked}: cancelling {len(cands)} resting entry order(s)")
        for c in cands:
            self._cancel_live_order(c, f'kill_rail_{blocked}')
        # B3: handled ONLY when every resting entry order is confirmed cancelled (or registered as a fill and gone);
        # a failed pre/post-cancel GET leaves it ARMED, so the next 10 s pass retries it.
        left = [c for c in cands if c.live_order is not None]
        if not left:
            self._rail_cancel_done.add(blocked); self._rail_fail_counts.pop(blocked, None)
            return
        fails += 1; self._rail_fail_counts[blocked] = fails
        left_ids = ', '.join(f"{c.symbol}:{c.live_order['order_id']}" for c in left)
        if fails == 5:
            logger.error(f"{self.tag} KILL RAIL ({blocked}): {len(left)} resting entry order(s) STILL not confirmed cancelled after "
                         f"{fails} passes [{left_ids}] — they can fill after the kill; still retrying every 10 s")
        else:
            logger.warning(f"{self.tag} KILL RAIL ({blocked}): {len(left)} resting entry order(s) not confirmed cancelled "
                           f"(pass {fails}) [{left_ids}] — will retry in 10 s")

    def _arm_live_order(self, cand: Candidate, arm: dict) -> None:
        """Place, or cancel + replace, the REAL resting buy-stop-limit for `cand` at `arm` — called once per bar
        close from `_evaluate_resting`, never from the tape. 9/25 fix: a RESTING order counts only against
        `max_resting` — with ~30 armed names only the first 2 to arm got a real order when a resting slot also
        spent a max_concurrent slot. `max_per_day`/`max_concurrent` count FILLED positions only, exactly the
        spec's slot rule, via `_entered_today_count`/`_open_position_count` (both DB-backed so a fill or an exit
        made elsewhere is visible on the very next bar, not a stale poll)."""
        sym = cand.symbol
        prev = cand.live_order
        if prev is not None and abs(prev['trigger'] - arm['trigger']) < 1e-9 and abs(prev['limit'] - arm['limit']) < 1e-9:
            return                                            # unchanged level — the resting order already covers it
        if prev is not None:
            self._cancel_live_order(cand, 'replace')
            if cand.live_order is not None or cand.live_filled:
                return              # _cancel_live_order registered a fill (live_filled) or could not confirm the
                                     # cancel (live_order left untouched) — never place a second order this bar
        blocked = self._kill_rails_blocked()
        if blocked:
            logger.warning(f"{self.tag} {sym}: LIVE order blocked by kill rail ({blocked}) — arm stays tape-only"); return
        if self._entered_today_count() >= self.params.max_per_day:
            self._log_cap_once(sym, f"day cap {self.params.max_per_day} reached"); return
        if self._open_position_count() >= self.params.max_concurrent:
            self._log_cap_once(sym, f"concurrency cap {self.params.max_concurrent} reached"); return
        live_today = len(self._live_cap_slots)
        if live_today >= self.params.max_resting:
            self._log_cap_once(sym, f"resting cap {self.params.max_resting} reached (resting {live_today})"); return
        qty, qty_bound = resting_order_qty(self.risk_usd, arm, self.max_notional_usd)
        if qty < 1:
            logger.warning(f"{self.tag} {sym}: LIVE qty < 1 share at risk ${self.risk_usd:.0f} (trigger {arm['trigger']:.2f} stop {arm['stop']:.2f}) — no real order")
            return
        self._log_sizing_cap_once(sym, qty, qty_bound, arm)
        # Owner 9/25: the backtest never capped resting-order COUNT, only fills — max_resting above is a safety
        # ceiling, not a selection rule. The real limiter is NOTIONAL: skip a new resting order if the sum of
        # limit_price x qty over every resting order we hold (this one included) would exceed 25% of buying power.
        bp = self._buying_power_cached()
        if bp is None:
            self._log_cap_once(sym, "buying power unavailable — fail closed, no LIVE order"); return
        existing_notional = sum(c2.live_order['limit'] * c2.live_order['qty']
                                for s2, c2 in self.candidates.items() if s2 != sym and c2.live_order is not None)
        new_notional = existing_notional + arm['limit'] * qty
        bp_cap = 0.25 * bp
        if new_notional > bp_cap:
            self._log_cap_once(sym, f"buying-power guard: resting notional ${new_notional:,.0f} would exceed 25% of "
                                    f"BP (${bp_cap:,.0f} of ${bp:,.0f})")
            return
        coid = f"{self.LIVE_COID_PREFIX}-{sym}-{(self.session_date or '')[5:]}-{uuid.uuid4().hex[:8]}"[:48]
        try:
            od = self.alpaca.submit_stop_limit_order(symbol=sym, qty=qty, side='buy', stop_price=arm['trigger'],
                                                       limit_price=arm['limit'], client_order_id=coid)
        except Exception as e:
            logger.error(f"{self.tag} {sym}: LIVE stop-limit submit failed: {e}"); self._notify(f"{self.tag} ERROR live submit {sym}: {e}"); return
        order_id = str((od or {}).get('id') or '')
        if not order_id:
            logger.error(f"{self.tag} {sym}: LIVE stop-limit submit returned no order id — nothing tracked"); return
        cand.live_order = dict(order_id=order_id, coid=coid, level=arm['level'], trigger=arm['trigger'], limit=arm['limit'],
                               stop=arm['stop'], qty=qty, booked_qty=0, arm_ts=arm.get('arm_ts', ''), tp_leg_id='', sl_leg_id='', trade_id=None)
        if 'idx' in arm:                    # a REAL fill's ledger rows (_on_live_fill) need the arm's bar index + arm-time features (the 42/week `arm has no 'idx'` WARNING)
            cand.live_order['idx'] = int(arm['idx'])
            feats = self._compute_arm_feature_vals(cand, arm, warn=False)
            if any(v != '' for v in feats.values()): cand.live_order['arm_features'] = feats
        self._live_cap_slots.add(sym); self._live_armed_stops[sym] = float(arm['stop'])
        logger.info(f"{self.tag} {sym}: LIVE ARMED stop {arm['trigger']:.2f} limit {arm['limit']:.2f} qty {qty} order {order_id}")
        # No Telegram per arm (24 arms in a minute hit Telegram's 429 on 9/25): fills, cap events and errors only.
        self._persist_live_orders()

    def _cancel_live_order(self, cand: Candidate, reason: str) -> None:
        """Cancel `cand`'s resting entry order. 2026-09-29 PRIM/WRBY/ASTN incident: a cancel response — True,
        False, or no exception at all — is NEVER evidence the order carries zero fill. `AlpacaClient.cancel_order`
        returns False (not an exception) for an order that already filled ('422 not cancelable'), and a fill can
        land in the exact instant the cancel is in flight; the old code treated 'the call did not raise' as proof
        of NO_FILL and dropped tracking, orphaning an already-filled broker position with no StopMonitor watch, no
        exit legs and no registry entry. Fix: GET-before (skip the cancel entirely if the order already shows a
        fill) AND GET-after (whatever the cancel call returns, re-read the order and register any filled_qty
        before ever dropping tracking). Never raises; never drops tracking on an unknown (GET-failed) state — the
        order is left ARMED and retried next tick rather than risking a silent orphan.
        2026-12-11 IREZ: 'cancelled' additionally requires a TERMINAL broker status — the post-cancel GET is polled
        every CANCEL_CONFIRM_STEP_S for at most CANCEL_CONFIRM_MAX_S; on timeout tracking is HELD (`cancel_pending`)
        and `_retry_pending_cancels` resolves it on later ticks."""
        lo = cand.live_order
        if lo is None:
            return
        try:
            pre = self.alpaca.get_order(lo['order_id'])
        except Exception as e:
            logger.error(f"{self.tag} {cand.symbol}: pre-cancel GET failed for {lo['order_id']} ({reason}): {e} — order left ARMED, retried next tick")
            return
        if int((pre or {}).get('filled_qty') or 0) > int(lo.get('booked_qty') or 0):
            logger.warning(f"{self.tag} {cand.symbol}: order {lo['order_id']} already carries a fill "
                            f"({(pre or {}).get('filled_qty')} sh) before any cancel was sent ({reason}) — registering, not cancelling")
            self._on_live_fill(cand, lo, pre, str((pre or {}).get('status') or '').lower())
            return
        post, post_status = pre, str((pre or {}).get('status') or '').lower()
        try:
            self.alpaca.cancel_order(lo['order_id'])
        except Exception as e:
            logger.error(f"{self.tag} {cand.symbol}: LIVE cancel call raised for {lo['order_id']} ({reason}): {e} — checking the order directly")
        steps = max(1, int(round(CANCEL_CONFIRM_MAX_S / CANCEL_CONFIRM_STEP_S)))
        for i in range(steps + 1):
            try:
                post = self.alpaca.get_order(lo['order_id'])
            except Exception as e:
                logger.error(f"{self.tag} {cand.symbol}: post-cancel GET failed for {lo['order_id']} ({reason}): {e} — order left ARMED, retried next tick")
                return
            post_status = str((post or {}).get('status') or '').lower()
            if int((post or {}).get('filled_qty') or 0) > int(lo.get('booked_qty') or 0) or post_status in _CANCEL_TERMINAL:
                break
            if i < steps:
                time.sleep(CANCEL_CONFIRM_STEP_S)
        if int((post or {}).get('filled_qty') or 0) > int(lo.get('booked_qty') or 0):
            logger.warning(f"{self.tag} {cand.symbol}: order {lo['order_id']} FILLED during the cancel "
                            f"({(post or {}).get('filled_qty')} sh, {reason}) — registering, not dropping")
            self._on_live_fill(cand, lo, post, post_status)
            return
        if post_status not in _CANCEL_TERMINAL:
            # Budget exhausted with the order still non-terminal (pending_cancel can still fill): HOLD tracking, place
            # no replacement, and let _retry_pending_cancels re-resolve it every tick.
            first = 'cancel_pending' not in lo
            lo.setdefault('cancel_pending', {'reason': reason, 'since': time.time()})
            msg = (f"{self.tag} {cand.symbol}: cancel of {lo['order_id']} ({reason}) not confirmed after "
                   f"{CANCEL_CONFIRM_MAX_S:.1f}s (status {post_status or 'unknown'}) — holding tracking, no replacement this bar, re-checked every tick")
            if first:
                logger.warning(msg)
            else:
                self._warn_throttled(f"cancel-pending-{cand.symbol}", msg)
            return
        logger.info(f"{self.tag} {cand.symbol}: LIVE order {lo['order_id']} cancelled ({reason})")
        # 'cancelled' is a confirmed fact: the broker reported a TERMINAL status and filled_qty did not advance.
        self._append_live_parity_row(cand, lo, broker_status='cancelled', reason=reason)
        cand.live_order = None
        self._live_cap_slots.discard(cand.symbol)
        self._persist_live_orders()

    def _retry_pending_cancels(self) -> None:
        """Re-resolve every held cancel (`live_order['cancel_pending']`, set by `_cancel_live_order` when the broker
        never reached a terminal status inside the budget). Runs at the top of `_poll_live_fills` every tick; the
        pre-GET in `_cancel_live_order` registers a fill, drops a terminal cancel, or holds again (WARNING throttled
        to once / 60 s per symbol). Closes the unchanged-level hole where `_arm_live_order` returns early."""
        for cand in list(self.candidates.values()):
            lo = cand.live_order
            cp = (lo or {}).get('cancel_pending')
            if cp:
                self._cancel_live_order(cand, str(cp.get('reason') or 'retry'))

    def _log_cap_once(self, sym: str, msg: str) -> None:
        """Dedup the 'LIVE cap reached' line to once per symbol per session at INFO (was a WARNING every bar
        while a name stayed armed-but-blocked — never paged, just flooded the log; _cap_logged cleared in
        _roll_session)."""
        if sym in self._cap_logged:
            return
        self._cap_logged.add(sym)
        logger.info(f"{self.tag} {sym}: LIVE cap reached ({msg}) — arm stays tape-only")

    def _log_sizing_cap_once(self, sym: str, qty: int, bound: str, arm: dict) -> None:
        """Once per symbol per session (dedup set cleared in _roll_session, same as _cap_logged): which of the
        THREE resting_order_qty caps bound the placed qty and by how much (9/25 CDNA/VECO fix — risk alone is
        never enough, sizing must show its work in the log)."""
        if sym in self._sizing_logged:
            return
        self._sizing_logged.add(sym)
        if bound == 'risk':
            return                       # the common case — nothing capped it, no need to log
        risk_qty = shares_for(self.risk_usd, arm['trigger'], arm['stop'])
        logger.info(f"{self.tag} {sym}: LIVE sizing {bound}-bound — {qty} sh (risk-only would be {risk_qty} sh; "
                    f"trigger {arm['trigger']:.2f} stop {arm['stop']:.2f} max_notional ${self.max_notional_usd:,.0f} "
                    f"bar_volume={arm.get('bar_volume')} ask_size={arm.get('ask_size')})")

    def _buying_power_cached(self) -> Optional[float]:
        """Account buying power for the resting-notional guard, refreshed at most once a minute via
        `AlpacaClient.get_buying_power` (owner 9/25). None means unknown — a fetch failure with no prior
        value; callers fail CLOSED on None (never risk an unbounded resting book on a monitoring hiccup)."""
        now = self._et_now().timestamp()
        if self._bp_cache_value is not None and (now - self._bp_cache_ts) < 60.0:
            return self._bp_cache_value
        try:
            bp = float(self.alpaca.get_buying_power())
            self._bp_cache_value = bp; self._bp_cache_ts = now
            return bp
        except Exception as e:
            logger.error(f"{self.tag} buying-power fetch failed ({e}) — "
                        f"{'using the last cached value' if self._bp_cache_value is not None else 'NONE cached, fail closed'}")
            return self._bp_cache_value

    def _open_position_count(self) -> int:
        """Currently OPEN filled positions for this book. The resting-order path's real exit is owned by
        StopMonitor off this engine (`_on_live_fill` never populates `self.positions`), so the DB is ground
        truth here — re-queried on every cap check so a close is visible immediately, not on a stale poll."""
        today = self.session_date or self._et_now().strftime('%Y-%m-%d')
        try:
            rows = self.db.get_open_trades(today, strategy=self.STRATEGY_NAME)
            db_open = {r['symbol'] for r in rows}
        except Exception as e:
            logger.error(f"{self.tag} open-position DB query failed ({e}) — falling back to in-memory count only"); db_open = set()
        return len(set(self.positions) | db_open)

    def _cancel_all_resting(self, reason: str) -> None:
        """Cancel every resting entry order with NOTHING booked yet (never one already carrying a partial fill —
        _cancel_live_order's invariant) — called when a fill takes the open-position count to max_concurrent, or
        entered_today to max_per_day. Re-arming is blocked naturally: the next `_arm_live_order` cap check re-reads
        the DB and stays tape-only until a position actually closes."""
        syms = [s for s, c in self.candidates.items()
                if c.live_order is not None and int(c.live_order.get('booked_qty') or 0) == 0]
        for s in syms:
            self._cancel_live_order(self.candidates[s], reason)
        if syms:
            logger.info(f"{self.tag} {reason} — cancelled {len(syms)} resting orders")

    def _sweep_live_cutoffs(self) -> None:
        """Cancel ALL resting real entry orders at last_entry_minute and at flat_minute (15:55 ET) — Alpaca
        auto-cancels an untriggered DAY order at 16:00 ET on its own, but the spec's window is tighter and this
        must not depend on the broker's own cutoff. Each boundary sweeps exactly once per session."""
        mnow = self._minute_of_day()
        if not self._live_cancel_swept_entry and mnow >= getattr(self, 'last_entry_minute', self.params.last_entry_minute):
            self._live_cancel_swept_entry = True
            for cand in self.candidates.values():
                if cand.live_order is not None:
                    self._cancel_live_order(cand, 'last_entry_minute')
        if not self._live_cancel_swept_flat and mnow >= getattr(self, 'flat_minute', self.params.flat_minute):
            self._live_cancel_swept_flat = True
            for cand in self.candidates.values():
                if cand.live_order is not None:
                    self._cancel_live_order(cand, 'flat_minute')

    def _poll_live_fills(self) -> None:
        """Main-thread poll of OrderStreamWatcher for our resting entry orders — the ignition-prestage pattern
        (snapshot_by_client_prefix), not per-order REST calls (API budget: stagger, never > ~100 calls/min from
        this engine). Alpaca's stop triggers on a CONSOLIDATED-TAPE print at/through the stop, NBBO-filtered;
        partial fills arrive as discrete trade_updates events with a CUMULATIVE filled_qty per order id, which is
        exactly what `get_status`'s latest-known snapshot already carries. Held cancels are retried first."""
        self._retry_pending_cancels()
        if self.order_stream is None:
            logger.warning(f"{self.tag} no OrderStreamWatcher attached — LIVE fills cannot be detected this tick"); return
        try:
            statuses = self.order_stream.snapshot_by_client_prefix(self.LIVE_COID_PREFIX)
        except Exception as e:
            logger.error(f"{self.tag} live fill poll failed: {e}"); return
        for cand in self.candidates.values():
            lo = cand.live_order
            if lo is None:
                continue
            st = statuses.get(lo['coid'])
            if st is None:
                continue
            status = str(st.get('status') or '').lower()
            if status in ('filled', 'partially_filled'):
                self._on_live_fill(cand, lo, st, status)
            elif status in _TERMINAL:
                # 2026-09-29: this branch used to drop tracking on ANY terminal status string without ever
                # looking at filled_qty — a partial-fill-then-cancelled order (or a fill that raced a broker-side
                # reject/expire) reports a terminal status LIKE 'canceled' while still carrying real filled_qty.
                fq = int(st.get('filled_qty') or 0)
                if fq > int(lo.get('booked_qty') or 0):
                    logger.warning(f"{self.tag} {cand.symbol}: LIVE order {lo['order_id']} went {status} at the broker "
                                    f"WITH a fill ({fq} sh) — registering, not dropping")
                    self._on_live_fill(cand, lo, st, status)
                else:
                    logger.warning(f"{self.tag} {cand.symbol}: LIVE order {lo['order_id']} went {status} at the broker (not our cancel)")
                    self._append_live_parity_row(cand, lo, broker_status=status, reason='broker_terminal')
                    cand.live_order = None; self._live_cap_slots.discard(cand.symbol); self._persist_live_orders()
        self._poll_live_fills_rest_fallback()

    def _poll_live_fills_rest_fallback(self) -> None:
        """Direct REST GET of every armed order, at most once every 5 s (`REST_FALLBACK_INTERVAL_S`) — a
        redundant, idempotent backstop for `_poll_live_fills`'s stream-cache read. 2026-09-29 PRIM/WRBY/ASTN:
        the order stream can silently miss a trade_update (a reconnect window, an event drop) with no error
        anywhere — `_resync_from_rest` only re-seeds OPEN orders, so a fill that lands during a gap is never
        recovered from the stream side at all. This is the second, independent leg of fill detection the task
        spec requires: stream (sub-second, primary) AND a REST poll of every armed order (bounded staleness,
        never more than 5 s even through a total stream outage). Idempotent by order id via the same
        `filled_qty <= booked_qty` guard `_on_live_fill` already applies — safe to call every tick."""
        now = self._et_now().timestamp()
        if (now - self._last_rest_fallback_ts) < self.REST_FALLBACK_INTERVAL_S:
            return
        self._last_rest_fallback_ts = now
        for cand in list(self.candidates.values()):
            lo = cand.live_order
            if lo is None:
                continue
            try:
                st = self.alpaca.get_order(lo['order_id'])
                self._order_404_counts.pop(lo['order_id'], None)
            except Exception as e:
                is_404 = '404' in str(e) or 'not found' in str(e).lower()
                if not is_404:
                    logger.error(f"{self.tag} {cand.symbol}: REST fallback GET failed for {lo['order_id']}: {e}")
                    continue
                # 2026-09-29: a restart onto the wrong account (or any dead order id) 404-looped forever — 144
                # ERROR lines + a Telegram flood from 4 stale ids in one session. Retry a 404 at most once
                # per boot; the second consecutive 404 means the order cannot exist on this account and tracking
                # it further is pointless (and noisy) — drop it, logged ONCE, not re-raised every 5 s forever.
                n = self._order_404_counts.get(lo['order_id'], 0) + 1
                self._order_404_counts[lo['order_id']] = n
                if n == 1:
                    logger.warning(f"{self.tag} {cand.symbol}: order {lo['order_id']} 404 on REST fallback — retrying once next poll: {e}")
                else:
                    logger.warning(f"{self.tag} {cand.symbol}: order {lo['order_id']} 404 again — giving up, dropping tracking (not adopted, not cancelled — it does not exist here): {e}")
                    cand.live_order = None; self._live_cap_slots.discard(cand.symbol); self._persist_live_orders()
                continue
            status = str((st or {}).get('status') or '').lower()
            fq = int((st or {}).get('filled_qty') or 0)
            if fq > int(lo.get('booked_qty') or 0):
                logger.warning(f"{self.tag} {cand.symbol}: REST fallback caught a fill the stream missed on "
                                f"{lo['order_id']} ({fq} sh, status {status})")
                self._on_live_fill(cand, lo, st, status)

    def _on_live_fill(self, cand: Candidate, lo: dict, st: dict, status: str) -> None:
        """A real fill (full or partial) on `cand`'s resting entry order: submit safety-net TP/SL sized to the
        FULL cumulative filled qty (cancelling the previous pair first — a partial top-up must never leave a
        stale, undersized safety-net order resting) and register the position with StopMonitor exactly as the
        self-managed-stops live path elsewhere in this codebase does, tagged `strategy=self.STRATEGY_NAME` so
        scripts/hod_dry_ledger.py / EOD attribution see it as hod_break. On a PARTIAL fill the entry order is left
        resting for the remainder (Alpaca does this automatically); it is cancelled by the next bar-close replace
        or the cutoff sweep like any other resting order."""
        sym = cand.symbol
        filled_qty = int(st.get('filled_qty') or 0)
        if filled_qty <= int(lo.get('booked_qty') or 0):
            return                                            # no NEW shares since the last poll of this same status
        self._adopt_deferred_since.pop(sym, None)
        fill_px = float(st.get('filled_avg_price') or lo['trigger'])
        stop = lo['stop']; target = round(fill_px + self.params.target_r * (fill_px - stop), 2)
        if self.log_counterfactuals:      # item 2: computed at fill, dry AND live — no print-watch tracking for a live fill (a real broker exit already manages it)
            cand.cf_floor_stop_px = min(stop, fill_px * 0.975)
        logger.info(f"{self.tag} {sym}: LIVE {status.upper()} {fill_px:.2f} cum {filled_qty}/{lo['qty']} (stop {stop:.2f} target {target:.2f})")
        self._notify_trade(f"{self.tag} LIVE {status.upper()} {sym} {fill_px:.2f} x{filled_qty}")
        # Cancel the previous safety-net OCO and WAIT for its legs to reach a terminal state before the replacement
        # is submitted: Alpaca keeps the cancelled legs' qty in held_for_orders until the cancel settles (10/15 QCMU:
        # "available 2, held 58" -> replacement rejected, position unprotected). A leg that FILLED meanwhile is a real
        # exit: it is booked and no replacement is placed (the shares are gone).
        legs = [(lo.get('tp_leg_id'), 'target'), (lo.get('sl_leg_id'), 'stop')]
        cur_pos = self.positions.get(sym)
        if cur_pos is not None and cur_pos.trade_id is not None and cur_pos.trade_id == lo.get('trade_id'):
            pos_pair = (cur_pos.tp_leg_id, cur_pos.sl_leg_id)
            if {x for x in pos_pair if x} != {x for x in (lo.get('tp_leg_id'), lo.get('sl_leg_id')) if x}:
                logger.warning(f"{self.tag} {sym}: resting order carried stale safety-net ids {(lo.get('tp_leg_id'), lo.get('sl_leg_id'))} — "
                               f"registry has {pos_pair}; cancelling both before the {filled_qty}-sh replacement")
            legs += [(cur_pos.tp_leg_id, 'target'), (cur_pos.sl_leg_id, 'stop')]
        seen = set(); union = []
        for lid, reason in legs:
            if lid and lid not in seen:
                seen.add(lid); union.append((lid, reason))
        sold = self._cancel_and_settle_safety_net(sym, union)
        if sold:
            self._book_settled_exit(sym, lo, sold, filled_qty)
            return
        # Safety-net SL sits SAFETY_NET_PCT below the real stop (the bull-flag live pattern): StopMonitor sells at the
        # real stop; a broker stop at the same price could fire on the same print and leave us SHORT.
        sl_px = round(stop * (1.0 - self.SAFETY_NET_PCT), 2)
        tp_id, sl_id = self._place_safety_net(sym, filled_qty, target, sl_px)
        old_pos = self.positions.get(sym)
        pattern_data = dict(old_pos.pattern_data) if old_pos is not None and old_pos.trade_id == lo.get('trade_id') else {}
        pattern_data.update({'book': self.book, 'level': lo['level'], 'consol_low': stop, 'entry_mode': 'resting_stop_limit',
                             'target_r': self.params.target_r, 'tp_leg_id': tp_id, 'sl_leg_id': sl_id, 'limit': lo['limit'],
                             'target': target, 'client_order_id': lo['coid']})
        now_ts = datetime.now(timezone.utc)
        # 2026-09-30 bookkeeping defect: this call used to omit order_status/fill_price/filled_at, so every
        # resting-order fill (new row OR a fill on an already-tracked trade_id) landed with fill_price/filled_at/
        # filled_qty NULL forever — shares/stop/exit/pnl are set elsewhere so the row LOOKED fine and it was
        # silent until the 9/30 paper-session audit (11 rows, data/trades.db 403-413). Persist the broker's real
        # fill (filled_avg_price/now, UTC) HERE, at the moment the fill is registered, on both branches.
        # 2026-10-17 (QCMU/RBRK): the existing-trade_id branch ALSO persists pattern_data (the NEW tp/sl leg ids) —
        # otherwise a restart rehydrates the cancelled OCO's ids and the live OCO is invisible to the engine.
        if lo.get('trade_id'):
            trade_id = lo['trade_id']
            try:
                self.db.update_trade(trade_id, {'order_status': 'filled', 'fill_price': fill_px, 'filled_at': now_ts.isoformat(), 'filled_qty': filled_qty,
                                                'shares': filled_qty,   # 2026-11-04 XPEL: cumulative fill IS the position size; a completing PARTIAL left shares=21 vs broker 34
                                                'pattern_data': json.dumps(pattern_data)})
            except Exception as e:
                logger.error(f"{self.tag} {sym}: fill persistence failed for existing trade_id={trade_id} ({e}) — fill_price/filled_at/filled_qty/leg ids NOT updated")
        else:
            trade_id = self._save_pending_trade(sym, filled_qty, fill_px, stop, target, lo['order_id'], pattern_data,
                                                 order_status='filled', fill_price=fill_px, filled_at=now_ts.isoformat())
        lo['booked_qty'] = filled_qty; lo['tp_leg_id'] = tp_id; lo['sl_leg_id'] = sl_id; lo['trade_id'] = trade_id
        self._write_entry_quote(sym, trade_id, lo)
        # Register a Position so the EXISTING check_exits()/_book_leg_fill()/_record_exit() bracket-leg poll
        # (already tested against tp_leg_id/sl_leg_id fills for the direct-bracket path) also covers a fill on
        # THIS safety-net OCO — the only path that was closing VECO's TP leg (9/25: it filled at the broker but
        # nothing polled it, row 380 stayed open). ONE shared close path for both entry styles, not a second one.
        self.positions[sym] = Position(symbol=sym, trade_id=trade_id, order_id=lo['order_id'], shares=filled_qty,
                                        limit_price=lo['limit'], stop=stop, target=target, level=lo['level'], submitted_at=now_ts,
                                        tp_leg_id=tp_id, sl_leg_id=sl_id, fill_price=fill_px, filled_at=now_ts, status='open',
                                        client_order_id=lo['coid'], pattern_data=pattern_data)
        if self.stop_monitor is not None:
            try:
                self.stop_monitor.add_watch(symbol=sym, stop_price=stop, shares=filled_qty, tp_leg_id=tp_id, sl_leg_id=sl_id,
                                            trade_db_id=trade_id, entry_price=fill_px, risk_per_share=fill_px - stop, strategy=self.STRATEGY_NAME)
            except Exception as e:
                logger.error(f"{self.tag} {sym}: StopMonitor.add_watch failed after a LIVE fill — position is UNMANAGED: {e}")
                self._notify(f"{self.tag} ERROR add_watch {sym} — UNMANAGED POSITION: {e}")
        else:
            logger.error(f"{self.tag} {sym}: no StopMonitor attached — LIVE fill has no exit management")
        self.entered_today.add(sym); self.seen_today.add(sym)
        self._sync_registry_qty_to_broker(sym, _exit_qty_guard.get_signed_broker_qty(self.alpaca, sym))
        # 'partially_filled' is the ONLY status that means a remainder is still resting at the broker — every
        # other terminal status (filled, or a cancel/replace that surfaced a fill — 2026-09-29 PRIM/WRBY/ASTN)
        # means nothing is left resting and this candidate is DONE, even though the string isn't literally 'filled'.
        if status != 'partially_filled':
            cand.live_filled = True; cand.live_order = None; self._live_cap_slots.discard(sym)
            self._append_live_parity_row(cand, lo, broker_status=status or 'filled', broker_fill_ts=self._et_now(), broker_fill_px=fill_px, broker_fill_qty=filled_qty)
            # Cell 1,661: a REAL fill resolves via _on_live_fill, never through _evaluate_resting/_on_trade_print
            # (both bail out on cand.live_filled) — without this, the dry-entry ledger never sees a row for it.
            acct = 'paper' if getattr(self.alpaca, 'is_paper', True) else 'live'
            self._append_dry_ledger(cand, lo, self._et_now(), ask=float('nan'), filled=True, fill_px=fill_px,
                                     tape_accurate=False, account=acct)
            try:
                if self.stop_monitor is not None: self.stop_monitor.unsubscribe([sym])
            except Exception as e:
                logger.error(f"{self.tag} {sym}: failed to unsubscribe print-watch after a LIVE fill: {e}")
            if self._entered_today_count() >= self.params.max_per_day:
                self._cancel_all_resting('day cap reached')
            elif self._open_position_count() >= self.params.max_concurrent:
                self._cancel_all_resting('fill cap reached')
        else:
            logger.warning(f"{self.tag} {sym}: PARTIAL fill {filled_qty}/{lo['qty']} — remainder stays resting, safety-net legs cover the filled qty only")
        self._persist_live_orders()
        if status != 'partially_filled':
            self._fs_register_long(sym, fill_px, stop, filled_qty, trade_id, now_ts, target=target, level=lo['level'])

    _SETTLED = ('canceled', 'cancelled', 'filled', 'expired', 'rejected', 'done_for_day', 'replaced')

    def _cancel_and_settle_safety_net(self, sym: str, legs) -> Optional[tuple]:
        """Cancel the previous safety-net legs and poll them (REST, bounded by `oco_settle_timeout_s`, default 5 s)
        until every one is terminal, so the broker has released their held_for_orders reservation. Returns None when
        nothing sold, else `(leg_id, status_dict, reason)` of the first leg that sold shares (reason 'target' for the
        TP leg, 'stop' for the SL leg). A leg still not terminal at the deadline is a WARNING: the replacement is then
        attempted anyway (and retried), never silently skipped."""
        # `legs` = iterable of (leg_id, reason) pairs (the 2026-11-30 union of the resting order's and the registry's legs);
        # a bare 2-tuple of ids (tp, sl) is still accepted.
        legs = list(legs)
        if not all(isinstance(x, (tuple, list)) for x in legs):
            legs = list(zip(legs, ('target', 'stop')))
        legs = [(lid, reason) for lid, reason in legs if lid]
        for lid, _ in legs:
            try: self.alpaca.cancel_order(lid)
            except Exception as e: logger.error(f"{self.tag} {sym}: could not cancel the stale safety-net leg {lid}: {e}")
        deadline = time.monotonic() + self.oco_settle_timeout_s; pending = dict(legs); last: Dict[str, dict] = {}
        while pending:
            for lid in list(pending):
                st = self._order_status(lid, rest=True)
                if st:
                    last[lid] = st
                    if str(st.get('status', '')).lower() in self._SETTLED: pending.pop(lid)
            if not pending or time.monotonic() >= deadline: break
            time.sleep(self.oco_settle_poll_s)
        if pending:
            logger.warning(f"{self.tag} {sym}: cancelled safety-net leg(s) {sorted(pending)} not terminal after {self.oco_settle_timeout_s:.0f}s "
                           f"— submitting the replacement anyway (held_for_orders may still block it; it is retried)")
        for lid, reason in legs:
            st = last.get(lid)
            if st and int(st.get('filled_qty') or 0) > 0:
                return lid, st, reason
        return None

    def _book_settled_exit(self, sym: str, lo: dict, sold: tuple, filled_qty: int) -> None:
        """A safety-net leg FILLED while it was being replaced: book it through the normal exit path, place no new OCO,
        and mark the entry's shares as booked so the next poll does not repeat this. Shares bought AFTER that exit (the
        remainder of a partial entry) are picked up by the periodic broker-position adoption, not by this call."""
        lid, st, reason = sold
        logger.warning(f"{self.tag} {sym}: safety-net {reason} leg {lid} FILLED {st.get('filled_qty')} @ {st.get('filled_avg_price')} "
                       f"while being replaced — booking the exit, NOT re-placing the OCO")
        self._notify(f"{self.tag} WARNING {sym}: safety-net {reason} leg filled during an OCO replacement ({st.get('filled_qty')} sh) — exit booked")
        pos = self.positions.get(sym)
        if pos is not None:
            self._book_leg_fill(pos, lid, st, reason)
        else:
            logger.error(f"{self.tag} {sym}: filled safety-net leg {lid} has no registry position to book against — reconcile_pending_exits will settle it from the broker")
        lo['booked_qty'] = filled_qty; lo['tp_leg_id'] = ''; lo['sl_leg_id'] = ''
        self._persist_live_orders()

    def _submit_safety_net_once(self, sym: str, qty: int, target: float, sl_px: float, final: bool = True) -> tuple:
        """One attempt at the broker-side safety net: the OCO (TP limit + SL stop) and, when that gives no usable stop
        leg, a stop-only fallback. Returns `(tp_id, sl_id, last_error)`; `sl_id == ''` means NOTHING protects the shares.
        `final=False` is the first of two attempts: its broker rejects log WARNING, not ERROR (2026-11-25 UVXY: a partial
        fill's 2-sh legs were `canceled` but Alpaca still held their reservation for ~3 s, so the 60-sh replacement hit
        40310000 once and the 2-s retry was accepted — two ERROR telegrams for a race the retry is designed to absorb).
        The caller's final attempt keeps ERROR."""
        tp_id = sl_id = ''; err = ''
        fail_log = logger.error if final else logger.warning
        retry_note = '' if final else ' (first attempt — one retry follows)'
        try:
            # ONE OCO order for both legs — Alpaca rejects two independent sell orders resting on the same shares
            # (2026-09-25 VECO live defect: separate TP limit + SL stop, the second submit failed with
            # "insufficient qty available" once the first was resting).
            oco = self.alpaca.submit_oco_sell_order(symbol=sym, qty=qty, limit_price=target, stop_price=sl_px)
            # Alpaca's OCO response: the PARENT order IS the take-profit limit leg (its own 'id') — 'legs' carries
            # ONLY the dependent stop-loss leg, never a type=='limit' entry. 2026-09-29: the old parser searched
            # `legs` for 'limit' and never found it, so tp_id was always '' and every clean fill (TWST/MRNA/AXTX/
            # NBIG live; AAOI/QMCO/ARXS paper) logged a false "no leg ids" ERROR + Telegram.
            legs = (oco or {}).get('legs') or []
            tp_id = str((oco or {}).get('id') or '')
            stop_legs = [l for l in legs if l.get('type') == 'stop']
            sl_id = str(stop_legs[0]['id']) if len(stop_legs) == 1 else ''
            if not tp_id or not sl_id:
                logger.warning(f"{self.tag} {sym}: OCO submit returned no usable leg ids (parent={tp_id or 'none'}, "
                                f"stop legs={len(stop_legs)} of {len(legs)} total, legs={legs}) — falling back to a stop-only safety net")
                self._notify(f"{self.tag} WARNING OCO {sym}: no leg ids in response")
        except Exception as e:
            err = str(e)
            fail_log(f"{self.tag} {sym}: safety-net OCO submit failed after a LIVE fill: {e} — falling back to a stop-only safety net{retry_note}")
        if not sl_id:
            # Fallback: never leave the position without a broker-side stop, even without a TP leg.
            try:
                sl = self.alpaca.submit_stop_sell_order(symbol=sym, qty=qty, stop_price=sl_px); sl_id = str((sl or {}).get('id') or '')
                logger.warning(f"{self.tag} {sym}: OCO unavailable — placed a stop-only safety net at {sl_px:.2f} (no broker TP leg)")
            except Exception as e:
                err = str(e)
                fail_log(f"{self.tag} {sym}: safety-net SL submit failed after a LIVE fill: {e}{retry_note}")
        return tp_id, sl_id, err

    def _place_safety_net(self, sym: str, qty: int, target: float, sl_px: float) -> tuple:
        """Place the safety net for `qty` shares; if nothing could be placed, WARNING + ONE retry after
        `oco_retry_delay_s` (default 2 s, the cancelled legs' reservation may still be draining); still nothing ->
        ERROR + ungated `_notify` (symbol, qty, broker message). Returns `(tp_id, sl_id)`."""
        tp_id, sl_id, err = self._submit_safety_net_once(sym, qty, target, sl_px, final=False)
        if not sl_id:
            logger.warning(f"{self.tag} {sym}: safety-net placement for {qty} sh rejected ({err or 'no stop leg id'}) — retrying once in {self.oco_retry_delay_s:.1f}s")
            time.sleep(self.oco_retry_delay_s)
            tp_id, sl_id, err = self._submit_safety_net_once(sym, qty, target, sl_px, final=True)
            if not sl_id:
                cov = self._adopt_exit_coverage_stop(sym, err, qty)
                if cov:
                    return '', cov
                logger.error(f"{self.tag} {sym}: safety-net placement for {qty} sh FAILED twice ({err or 'no stop leg id'}) — position has NO broker-side stop")
                self._notify(f"{self.tag} ERROR SL {sym} — UNPROTECTED POSITION {qty} sh: {err or 'no stop leg id'}")
        return tp_id, sl_id

    def _adopt_exit_coverage_stop(self, sym: str, err: str, qty: int = 0) -> str:
        """When the safety net was rejected as 'insufficient qty' (40310000) the shares are held by another live sell: if
        that is StopMonitor's exit-coverage stop (the watch's sl_leg_id, a live stop/stop_limit) return its id so the
        caller adopts it as the SL leg; else ''. `qty` = shares being protected (a smaller leg is flagged in the WARNING). Any lookup failure returns '' (today's ERROR path, with a WARNING)."""
        if self.stop_monitor is None or not ('40310000' in (err or '') or 'insufficient qty' in (err or '').lower()):
            return ''
        try:
            snap = self.stop_monitor.get_watch_snapshot(sym)
            cov = str((snap or {}).get('sl_leg_id') or '')
            if not cov:
                return ''
            st = self.alpaca.get_order(cov) or {}
            if str(st.get('status') or '').lower() in ('new', 'accepted', 'pending_new', 'held') \
                    and str(st.get('type') or '').lower() in ('stop', 'stop_limit'):
                leg_qty = int(float(st.get('qty') or 0))
                px = st.get('stop_price') or st.get('stop')      # AlpacaClient.get_order has no top-level stop price (only legs[]) -> usually None
                partial = f" — covers {leg_qty}/{qty} sh — exit coverage places the remainder" if 0 < leg_qty < qty else ''
                logger.warning(f"{self.tag} {sym}: safety net not placed — the shares are held by exit-coverage stop {cov[:8]} "
                                f"@ {px}; adopting it as the SL leg{partial}")
                return cov
        except Exception as e:
            logger.warning(f"{self.tag} {sym}: could not verify an exit-coverage stop holding the shares ({e}) — treating the safety net as failed")
        return ''

    def _append_live_parity_row(self, cand: Candidate, lo: dict, broker_status: str, broker_fill_ts=None,
                                broker_fill_px: Optional[float] = None, broker_fill_qty: Optional[int] = None, reason: str = '') -> None:
        """One row per armed signal per day in `self.live_parity_ledger_path` — EXPECTED (tape) vs ACTUAL (broker),
        docs/hod_live_resting_orders_spec_20260925.md item 3. tape_cross_ts/tape_print/tape_ask/trigger_print_nbbo_ok
        are threaded through from `cand.tape_cross` — set ONLY by `_on_trade_print` on a real tape print, so they
        stay blank for a bar-level-fallback cross or a NO_CROSS arm (there was nothing for the print watch to see).
        slippage_vs_tape_bps is computed only when both a broker fill and a tape ask are known. tape_expected is
        read from the SAME flags the dry ledger already sets on `cand`. `log_counterfactuals` items 1-2
        (`_cf_row`) are appended the same way as the dry ledger. Never raises."""
        tape_expected = 'FILL' if cand.resting_filled else ('NO_FILL' if cand.resting_tape_cross_idx is not None else 'NO_CROSS')
        tc = cand.tape_cross or {}
        tape_ask = tc.get('ask')
        slippage_bps = '' if broker_fill_px is None or not tape_ask else f"{(broker_fill_px - tape_ask) / tape_ask * 1e4:.2f}"
        row = [self.session_date or '', cand.symbol, lo.get('arm_ts', ''), f"{lo['level']:.4f}", f"{lo['trigger']:.4f}", f"{lo['limit']:.4f}",
              lo.get('qty', ''), tape_expected,
              tc['ts'].isoformat() if tc.get('ts') else '', '' if tc.get('print') is None else f"{tc['print']:.4f}",
              '' if tape_ask is None else f"{tape_ask:.4f}", '' if tc.get('nbbo_ok') is None else int(bool(tc['nbbo_ok'])),
              lo['order_id'], broker_status,
              broker_fill_ts.isoformat() if broker_fill_ts else '', '' if broker_fill_px is None else f"{broker_fill_px:.4f}",
              '' if broker_fill_qty is None else broker_fill_qty, slippage_bps, reason]
        self._append_csv_row(
            self.live_parity_ledger_path,
            ['date', 'symbol', 'arm_ts', 'level', 'trigger', 'limit', 'qty', 'tape_expected',
             'tape_cross_ts', 'tape_print', 'tape_ask', 'trigger_print_nbbo_ok', 'broker_order_id',
             'broker_status', 'broker_fill_ts', 'broker_fill_px', 'broker_fill_qty', 'slippage_vs_tape_bps', 'reason'],
            row, cand.symbol, self._cf_row(cand),
            err_ctx=f"live parity ledger row to {self.live_parity_ledger_path}")

    # ------------------------------------------------------------------ entry
    def _try_enter(self, cand: Candidate, sig, day_open: float) -> None:
        p = self.params; sym = cand.symbol
        limit = round(sig.level * (1.0 + p.cap), 2); stop = round(sig.stop, 2)
        if sig.level < self.min_price:                        # level-based rules first: the spec applies them before the book
            cand.rejected_reason = 'price'; logger.info(f"{self.tag} {sym}: level {sig.level:.2f} below the ${self.min_price:.0f} floor — skip"); return
        if stop >= limit:
            cand.rejected_reason = 'r_min'; return
        blocked = self._kill_rails_blocked()
        if blocked:
            cand.rejected_reason = blocked; self._notify_once(blocked, f"{self.tag} {blocked}: no new entries"); return
        if self._entered_today_count() >= p.max_per_day or len(self.positions) >= p.max_concurrent:
            # Resolve the book BEFORE judging the caps: an exit or a no-fill that already happened at the broker frees its
            # slot now (the spec's causal rule: an exit on a bar strictly before this entry bar), not on the next 60 s tick.
            self._process_pending_fills(); self.check_exits()
        if self._entered_today_count() >= p.max_per_day:
            cand.rejected_reason = 'day_cap'; logger.info(f"{self.tag} {sym}: per-day cap {p.max_per_day} reached — skip"); return
        if len(self.positions) >= p.max_concurrent:
            logger.info(f"{self.tag} {sym}: concurrency cap {p.max_concurrent} — skip (signal not re-armed)"); cand.rejected_reason = 'concurrency'; return
        q = self._quote(sym)
        if q is None:
            cand.rejected_reason = 'no_quote'; logger.warning(f"{self.tag} {sym}: no quote — fail closed, no order"); return
        bid, ask = q
        spread_bps = (ask - bid) / ask * 1e4 if ask > 0 else 1e9
        if spread_bps > self.max_spread_bps:
            cand.rejected_reason = 'spread'; logger.info(f"{self.tag} {sym}: spread {spread_bps:.0f} bps > {self.max_spread_bps:.0f} — skip"); return
        if ask > limit:
            cand.rejected_reason = 'no_chase'; logger.info(f"{self.tag} {sym}: ask {ask:.2f} above cap {limit:.2f} — NO CHASE, skip"); return
        # R, the r_min gate and the size use the EXPECTED FILL = the ask (the spec uses the next bar's open, the price
        # actually paid); measuring against the limit over-states R and let tight stops through (9/14 EOD parity: 11 of 35).
        entry_est = round(ask, 2)
        r = entry_est - stop
        if r <= 0 or r / entry_est * 100.0 < p.min_r_pct:
            cand.rejected_reason = 'r_min'; logger.info(f"{self.tag} {sym}: stop {stop:.2f} within {p.min_r_pct}% of the ask {entry_est:.2f} — skip"); return
        if self.max_spread_frac_r > 0 and (ask - bid) / r > self.max_spread_frac_r:
            cand.rejected_reason = 'spread_r'; logger.info(f"{self.tag} {sym}: spread {spread_bps:.0f} bps = {(ask - bid) / r:.0%} of R {r:.2f} > {self.max_spread_frac_r:.0%} — skip"); return
        target = round(entry_est + p.target_r * r, 2)      # target from the EXPECTED fill (the spec's basis); a fill at the limit makes the real target slightly < 2R
        shares = shares_for(self.risk_usd, entry_est, stop)
        cap_shares = int(self.max_notional_usd // limit)
        if shares > cap_shares:
            logger.warning(f"{self.tag} {sym}: notional cap ${self.max_notional_usd:,.0f} binds — {shares} → {cap_shares} shares (risk ${cap_shares * r:.0f} of ${self.risk_usd:.0f}; the backtest sized by risk alone)")
            shares = cap_shares
        if shares < 1:
            cand.rejected_reason = 'size'; return
        msg = (f"{sym} level {sig.level:.2f} limit {limit:.2f} stop {stop:.2f} target {target:.2f} R {r:.2f} ({r / entry_est * 100:.1f}%) "
               f"x{shares} | +{sig.dist_open_pct:.1f}% from open, rv {sig.rv_profile:.1f}, spread {spread_bps:.0f} bps, ask {entry_est:.2f}"
               + (f", prior close {cand.prior_close:.2f}, pdr {cand.pdr_pct:.1f}%" if self.book == 'red_to_green' and cand.pdr_pct is not None else ""))
        if self.dry_run:
            if not cand.dry_logged:
                cand.dry_logged = True; cand.rejected_reason = 'dry_run'
                logger.info(f"{self.dry_tag} WOULD BUY {msg}"); self._notify_trade(f"{self.dry_tag} WOULD BUY {msg}")
            return
        coid = f"{self.coid_prefix}-{sym}-{(self.session_date or '')[5:]}-{uuid.uuid4().hex[:8]}"[:48]   # OUR id: the only key we ever adopt by
        try:
            od = self.alpaca.submit_bracket_order(symbol=sym, qty=shares, side='buy', limit_price=limit, tp_price=target, sl_price=stop, client_order_id=coid)
        except Exception as e:
            od = self._adopt_open_buy(sym, coid)               # a client-side timeout may have left OUR accepted order at the broker
            if od is None:
                cand.rejected_reason = 'submit_failed'; logger.error(f"{self.tag} {sym}: submit failed: {e}"); self._notify(f"{self.tag} ERROR submit {sym}: {e}"); return
            logger.warning(f"{self.tag} {sym}: submit raised ({e}) but our order {coid} exists at the broker — adopted {od.get('id')}")
        order_id = str(od.get('id') or ''); tp_id = sl_id = None
        for leg in od.get('legs') or []:
            if leg.get('limit_price') is not None and leg.get('stop_price') is None: tp_id = str(leg.get('id'))
            elif leg.get('stop_price') is not None: sl_id = str(leg.get('id'))
        if not order_id:
            od2 = self._adopt_open_buy(sym, coid)              # the broker may have it under our client id
            order_id = str((od2 or {}).get('id') or '')
            if not order_id:
                cand.rejected_reason = 'submit_failed'
                logger.error(f"{self.tag} {sym}: submit returned no order id and {coid} is not at the broker — nothing tracked, no order assumed"); self._notify(f"{self.tag} ERROR {sym}: order id missing"); return
        now = datetime.now(timezone.utc)
        pd_ = self._pattern_data(sig, tp_id, sl_id, bid, ask, limit, target, coid)
        trade_id = self._save_pending_trade(sym, shares, limit, stop, target, order_id, pd_)
        self.positions[sym] = Position(symbol=sym, trade_id=trade_id, order_id=order_id, shares=shares, limit_price=limit, stop=stop, target=target,
                                       level=sig.level, submitted_at=now, tp_leg_id=tp_id, sl_leg_id=sl_id, client_order_id=coid, pattern_data=pd_,
                                       fill_at_estimate_r=r)
        self.entered_today.add(sym); self.seen_today.add(sym); cand.rejected_reason = 'ordered'
        logger.info(f"{self.tag} ENTRY SUBMITTED {msg} order {order_id} ({coid})"); self._notify_trade(f"{self.tag} BUY {msg}")

    def _adopt_open_buy(self, symbol: str, client_order_id: str) -> Optional[dict]:
        """Find OUR order by client_order_id — never by symbol/side (the owner trades manually on the same account)."""
        try:
            for od in self.alpaca.get_open_orders() or []:
                if str(od.get('client_order_id') or '') == client_order_id:
                    return od
        except Exception as e:
            logger.warning(f"{self.tag} {symbol}: open-orders reconcile failed ({e})")
        return None

    def _quote(self, symbol: str, tries: int = 3):
        """Latest NBBO (bid, ask) or None. A quote older than max_quote_age_s (halted name, stalled feed) is refused:
        the spec's fill is the next print, and a pre-halt NBBO would queue a limit for the reopen."""
        for k in range(tries):
            try:
                q = self.alpaca.get_latest_quote(symbol)
                bid = float(q.get('bid_price') or 0); ask = float(q.get('ask_price') or 0)
                ts = q.get('timestamp')
                if ts and self.max_quote_age_s > 0:
                    t = ts if isinstance(ts, datetime) else datetime.fromisoformat(str(ts).replace('Z', '+00:00'))
                    if t.tzinfo is None: t = t.replace(tzinfo=timezone.utc)
                    age = (datetime.now(timezone.utc) - t).total_seconds()
                    if age > self.max_quote_age_s:
                        logger.warning(f"{self.tag} {symbol}: quote is {age:.0f}s old (halted or stalled feed) — refused"); return None
                if bid > 0 and ask > 0: return (bid, ask)
            except Exception as e:
                logger.warning(f"{self.tag} {symbol}: quote failed ({e}) try {k + 1}/{tries}")
            if k + 1 < tries: time.sleep(0.5)
        return None

    def _pattern_data(self, sig, tp_id, sl_id, bid, ask, limit, target, coid) -> dict:
        return {'book': self.book, 'level': sig.level, 'consol_low': sig.stop, 'dist_open_pct': sig.dist_open_pct, 'rv_profile': sig.rv_profile,
                'cap': self.params.cap, 'target_r': self.params.target_r, 'tp_leg_id': tp_id, 'sl_leg_id': sl_id,
                'quote_bid': bid, 'quote_ask': ask, 'limit': limit, 'target': target, 'client_order_id': coid}

    def _save_pending_trade(self, sym, shares, limit, stop, target, order_id, pattern_data: dict,
                             order_status: str = 'pending_new', fill_price=None, filled_at=None) -> Optional[int]:
        """Insert a trade row. Default shape is an unfilled resting order (order_status 'pending_new', fill_price/
        filled_at unset) — pass `order_status='filled'` (with `fill_price`/`filled_at`) for a row that is already
        known filled at insert time (boot adoption of an unregistered broker position, 2026-09-29 CONI/TTAN: the
        old always-'pending_new' insert never got restored by `sync_positions` on the next boot and was re-adopted
        as a SECOND row). `filled_qty` is set separately via `update_trade` right after insert (save_trade's INSERT
        does not carry that column — matches the existing `_confirm_fill` pattern)."""
        rec = {
            'trade_date': self.session_date or self._et_now().strftime('%Y-%m-%d'), 'symbol': sym, 'side': 'buy', 'entry_price': limit,
            'stop_loss_price': stop, 'take_profit_price': target, 'shares': shares, 'risk_per_share': limit - stop, 'total_risk': (limit - stop) * shares,
            'risk_reward_ratio': self.params.target_r, 'order_id': order_id, 'order_status': order_status, 'fill_price': fill_price, 'filled_at': filled_at,
            'exit_price': None, 'exit_reason': None, 'exited_at': None, 'pnl': None, 'pnl_pct': None, 'strategy': self.STRATEGY_NAME,
            'account': 'paper' if getattr(self.alpaca, 'is_paper', True) else 'live',
            'pattern_data': json.dumps(pattern_data),
        }
        try:
            trade_id = int(self.db.save_trade(rec))
        except Exception as e:
            logger.error(f"{self.tag} {sym}: save_trade failed ({e}) — order {order_id} is NOT in the DB"); self._notify(f"{self.tag} ERROR DB {sym}: {e}"); return None
        if order_status == 'filled':
            try: self.db.update_trade(trade_id, {'filled_qty': shares})
            except Exception as e: logger.error(f"{self.tag} {sym}: filled_qty update failed ({e})")
        return trade_id

    def _update_pattern_data(self, pos: Position, **kv) -> None:
        pos.pattern_data.update(kv)
        if pos.trade_id is not None:
            try: self.db.update_trade(pos.trade_id, {'pattern_data': json.dumps(pos.pattern_data)})
            except Exception as e: logger.error(f"{self.tag} {pos.symbol}: pattern_data update failed: {e}")

    # ------------------------------------------------------------------ failure-short overlay (2026-09-30)
    # ORDER MECHANICS only — docs/hod_failure_short_spec_20260930.md, rules in trading/hod_failure_short.py.
    # NOTE: the short's protective/target exits are two INDEPENDENT broker-resting orders (stop-limit BUY +
    # limit BUY), never a StopMonitor watch. StopMonitor's own execution path is SELL-only (grep of
    # trading/stop_monitor.py: every fire calls submit_stop_sell_order/submit_limit_sell_order/close_position,
    # never a BUY) — add_watch()'s cross-detection is long-oriented (fires when price falls to/through
    # stop_price). Registering a short with stop_price ABOVE the current price would read as "already through
    # the stop" the instant it is armed and could misfire immediately. The broker-truth exit_qty_guard used
    # elsewhere would likely block the resulting sell (broker shows us short, not long) but that is a second
    # line of defense, not a reason to arm a watch that is wrong by construction. This is a deliberate scope
    # decision, not an oversight — flagged in the spec doc's rollback/limitations section.
    def _fs_register_long(self, symbol: str, fill_px: float, stop: float, shares: int,
                           trade_id: Optional[int], filled_at: datetime, target: float = 0.0,
                           level: float = 0.0) -> None:
        """Arm the overlay for a fresh HOD long fill: track the fill bar so the signal is evaluated
        at the close of bar fill+1 and (on a GO) submitted at bar fill+entry_bar_offset. `target`
        (the long's own take-profit) and `level` (the breakout level) are carried through to the
        signal's arm_context (trading/hod_failure_signal.py needs both for k1_features/F11-F15)."""
        if not self.fs_cfg.enabled or self.book != 'hod_break' or self._fs_disabled_for_day:
            return
        if symbol in self._fs_tracked or symbol in self._fs_shorts:
            logger.warning(f"{self.tag} FAILURE-SHORT {symbol}: already tracked — skipping a second arm"); return
        fill_minute = self._minute_of_day()
        self._fs_tracked[symbol] = {'state': 'awaiting_signal', 'fill_minute': fill_minute, 'long_trade_id': trade_id,
                                     'long_shares': shares, 'long_fill_px': fill_px, 'long_stop': stop,
                                     'long_target': target, 'level': level, 'filled_at': filled_at}
        logger.info(f"{self.tag} FAILURE-SHORT {symbol}: armed at fill minute {fill_minute} (shares={shares} stop={stop:.2f}) "
                    f"— signal due at close of bar {fill_minute + 1}")

    def _process_failure_short(self) -> None:
        """Called once per process_tick. Any exception here disables the overlay for the rest of the
        session day (log + one Telegram line) and never touches the long's normal exits — this method
        runs strictly after check_exits() and never calls it."""
        if not self.fs_cfg.enabled or self.book != 'hod_break' or self._fs_disabled_for_day:
            return
        try:
            for symbol in list(self._fs_tracked.keys()):
                self._fs_advance(symbol)
            self._fs_poll_short_exits()
            self._fs_check_eod_cover()
        except Exception as e:
            logger.error(f"{self.tag} FAILURE-SHORT: unhandled exception in the overlay — DISABLING it for the "
                          f"rest of today (the long's normal exits are untouched): {e}", exc_info=True)
            if not self._fs_disabled_notified:
                self._notify(f"{self.tag} FAILURE-SHORT ERROR — overlay disabled for today: {e}")
                self._fs_disabled_notified = True
            self._fs_disabled_for_day = True

    def _fs_advance(self, symbol: str) -> None:
        st = self._fs_tracked.get(symbol)
        if st is None:
            return
        cand = self.candidates.get(symbol)
        if cand is None:
            logger.error(f"{self.tag} FAILURE-SHORT {symbol}: candidate vanished before the signal bar — dropping")
            self._fs_tracked.pop(symbol, None); return
        now_minute = self._minute_of_day()
        if st['state'] == 'awaiting_signal':
            if fs_should_evaluate_signal(now_minute, st['fill_minute']):
                self._fs_evaluate_signal(symbol, st, cand)
        elif st['state'] == 'awaiting_submit':
            if fs_should_submit(now_minute, st['fill_minute'], self.fs_cfg.entry_bar_offset):
                self._fs_submit(symbol, st)

    def _fs_asset_flags(self, symbol: str) -> tuple:
        """(shortable, easy_to_borrow), cached per session day — Alpaca get_asset is a network call."""
        cached = self._fs_asset_cache.get(symbol)
        if cached is not None:
            return cached
        try:
            flags_d = self.alpaca.get_shortability(symbol)
            flags = (bool(flags_d.get('shortable', False)), bool(flags_d.get('easy_to_borrow', False)))
        except Exception as e:
            logger.error(f"{self.tag} FAILURE-SHORT {symbol}: get_shortability failed ({e}) — fail closed (not shortable)")
            flags = (False, False)
        self._fs_asset_cache[symbol] = flags
        return flags

    def _fs_evaluate_signal(self, symbol: str, st: dict, cand: Candidate) -> None:
        arrays = self._rth_arrays(cand)
        if arrays is None:
            logger.warning(f"{self.tag} FAILURE-SHORT {symbol}: no bars at the signal bar — dropping"); self._fs_tracked.pop(symbol, None); return
        o, h, l, c, v, minutes = arrays
        mask = minutes <= st['fill_minute'] + 1
        if not mask.any():
            logger.warning(f"{self.tag} FAILURE-SHORT {symbol}: no bars through fill+1 yet — dropping"); self._fs_tracked.pop(symbol, None); return
        # Canonical project bar-dict convention (trading/hod_failure_features.py module docstring):
        # 'o','h','l','c','v','minarr', index 0 = first RTH bar of the DAY — never rename these keys,
        # trading/hod_failure_signal.py's k1_features() call depends on them byte-for-byte.
        bars_through = {'o': o[mask], 'h': h[mask], 'l': l[mask], 'c': c[mask], 'v': v[mask], 'minarr': minutes[mask]}
        arm_context = {'long_trade_id': st['long_trade_id'], 'long_shares': st['long_shares'],
                        'long_fill_price': st['long_fill_px'], 'long_stop': st['long_stop'],
                        'long_target': st.get('long_target', 0.0), 'level': st.get('level', 0.0),
                        'fill_minute': st['fill_minute'], 'adv20': self._adv_map.get(symbol),
                        'date': self.session_date}
        p: Optional[float] = None
        if self.fs_signal_fn is None:
            logger.error(f"{self.tag} FAILURE-SHORT {symbol}: no signal_fn wired — cannot evaluate")
        else:
            try:
                p = self.fs_signal_fn(symbol, bars_through, arm_context)
            except Exception as e:
                logger.error(f"{self.tag} FAILURE-SHORT {symbol}: signal_fn raised ({e}) — treating as not computable")
                p = None
        day_high = float(np.nanmax(h[mask]))
        price = float(c[mask][-1])
        rails = None
        if p is not None:
            shortable, etb = self._fs_asset_flags(symbol)
            prior_close = self._prev_day.get(symbol, (0.0, None, None))[0]
            rails = fs_rails_reason(shortable=shortable, easy_to_borrow=etb, require_etb=self.fs_cfg.require_etb,
                                     price=price, prior_close=prior_close, open_count=len(self._fs_shorts),
                                     submitted_today=self._fs_submitted_today, day_realized_r=self._fs_day_realized_r,
                                     cfg=self.fs_cfg)
        go = bool(p is not None and p >= self.fs_cfg.tau and rails is None)
        qty = fs_reversal_sell_qty(st['long_shares'])
        stop_px = fs_protective_stop_price(day_high)
        target_px = fs_target_buy_price(st['long_stop'])
        self._fs_write_ledger(symbol, st['fill_minute'], p, rails, qty, stop_px, target_px)
        if not go:
            logger.info(f"{self.tag} FAILURE-SHORT {symbol}: NO-GO (p={p} rails={rails})")
            self._fs_tracked.pop(symbol, None); return
        if self.fs_cfg.telemetry_only:
            logger.info(f"{self.tag} FAILURE-SHORT {symbol}: telemetry_only GO (p={p:.3f}) — no order submitted")
            self._fs_tracked.pop(symbol, None); return
        st.update(state='awaiting_submit', p=p, stop_px=stop_px, target_px=target_px, qty=qty)
        logger.info(f"{self.tag} FAILURE-SHORT {symbol}: GO (p={p:.3f}) — staged to submit at bar "
                    f"{st['fill_minute'] + self.fs_cfg.entry_bar_offset}")

    def _fs_write_ledger(self, symbol: str, fill_bar: int, p: Optional[float], rails: Optional[str],
                          qty: int, stop_px: float, target_px: float) -> None:
        """One row per evaluation, in BOTH telemetry_only and live modes (a superset of the spec's
        telemetry_only requirement — always safe, always useful forward measurement)."""
        row = fs_ledger_row(ts=self._et_now().isoformat(), date=self.session_date or '', symbol=symbol,
                             fill_bar=fill_bar, p=p, cfg=self.fs_cfg, rails=rails, would_be_qty=qty,
                             would_be_stop=stop_px, would_be_target=target_px)
        import csv, os
        path = self.fs_cfg.ledger_path
        try:
            is_new = not os.path.exists(path)
            d = os.path.dirname(path)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(path, 'a', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=list(row.keys()))
                if is_new:
                    w.writeheader()
                w.writerow(row)
        except Exception as e:
            logger.error(f"{self.tag} FAILURE-SHORT {symbol}: ledger write failed ({e})")

    def _fs_submit(self, symbol: str, st: dict) -> None:
        """Flip the long into a short: marketable SELL of 2x the long's shares, then the short's two
        protective/target broker orders, then the two DB rows."""
        self._fs_tracked.pop(symbol, None)
        pos = self.positions.get(symbol)
        if pos is None or pos.open_qty <= 0:
            logger.warning(f"{self.tag} FAILURE-SHORT {symbol}: long already closed by submit time — "
                            f"skipping the reversal (first version trades only reversals of our own live fills)")
            return
        qty = st['qty']
        try:
            sell_resp = self.alpaca.submit_market_sell_order(symbol, qty, client_order_id=f"{self.coid_prefix}fsrev{int(time.time())}")
        except Exception as e:
            logger.error(f"{self.tag} FAILURE-SHORT {symbol}: reversal SELL failed ({e}) — long's normal exits untouched")
            self._notify(f"{self.tag} FAILURE-SHORT ERROR {symbol}: reversal sell failed: {e}")
            return
        try:
            q = self.alpaca.get_latest_quote(symbol)
            sell_px = float(q.get('bid_price') or st['stop_px'])
        except Exception as e:
            logger.error(f"{self.tag} FAILURE-SHORT {symbol}: post-sell quote failed ({e}) — using the long's fill price as a reference")
            sell_px = st.get('long_fill_px', 0.0)
        logger.info(f"{self.tag} FAILURE-SHORT {symbol}: REVERSAL SELL {qty} sh (id={sell_resp.get('id')}) ref_px={sell_px:.2f} "
                    f"— closes the {pos.shares}sh long, opens a {fs_resulting_short_qty(pos.shares)}sh short")
        self._notify_trade(f"{self.tag} FAILURE-SHORT {symbol}: reversed {pos.shares}sh long -> short @ ~{sell_px:.2f} (p={st['p']:.2f})")
        self._record_exit(pos, exit_price=sell_px, reason='failure_reversal')
        short_qty = fs_resulting_short_qty(pos.shares)   # the long's original shares — always qty // 2
        pattern_data = fs_short_pattern_data(long_trade_id=st['long_trade_id'], p=st['p'], tp_leg_id='', sl_leg_id='',
                                              target=st['target_px'], stop=st['stop_px'])
        rec = {'trade_date': self.session_date or self._et_now().strftime('%Y-%m-%d'), 'symbol': symbol, 'side': 'sell',
               'entry_price': sell_px, 'stop_loss_price': st['stop_px'], 'take_profit_price': st['target_px'],
               'shares': short_qty, 'risk_per_share': abs(st['stop_px'] - sell_px), 'total_risk': abs(st['stop_px'] - sell_px) * short_qty,
               'risk_reward_ratio': self.params.target_r, 'order_id': sell_resp.get('id'), 'order_status': 'filled',
               'fill_price': sell_px, 'filled_at': self._et_now().isoformat(), 'exit_price': None, 'exit_reason': None,
               'exited_at': None, 'pnl': None, 'pnl_pct': None, 'strategy': self.STRATEGY_NAME,
               'account': 'paper' if getattr(self.alpaca, 'is_paper', True) else 'live', 'pattern_data': json.dumps(pattern_data)}
        try:
            short_trade_id = int(self.db.save_trade(rec))
        except Exception as e:
            logger.error(f"{self.tag} FAILURE-SHORT {symbol}: DB insert for the new short failed ({e}) — "
                          f"position IS live at the broker but NOT in the DB"); self._notify(f"{self.tag} FAILURE-SHORT ERROR DB {symbol}: {e}")
            short_trade_id = None
        broker_qty = _exit_qty_guard.get_signed_broker_qty(self.alpaca, symbol)
        cover_qty = -broker_qty if (broker_qty is not None and broker_qty < 0) else short_qty
        if broker_qty is None or broker_qty >= 0:
            logger.error(f"{self.tag} FAILURE-SHORT {symbol}: broker does not show a short after the reversal "
                          f"(signed qty={broker_qty}) — placing exits sized to the intended {short_qty} sh anyway")
        stop_id = target_id = ''
        oco_ok = False
        # ONE OCO order is PREFERRED (never two independently-resting buy orders on the same short
        # qty — the exact 9/25 VECO problem mirrored to the buy side: Alpaca rejects/mis-tracks two
        # orders each claiming the full covering qty). Falls back to two independent orders only if
        # the OCO submit itself fails; _fs_poll_short_exits then cancels the sibling on first fill.
        try:
            oco_resp = self.alpaca.submit_oco_buy_order(symbol, qty=cover_qty, limit_price=st['target_px'], stop_price=st['stop_px'])
            target_id = str(oco_resp.get('id') or '')      # parent = the limit (target) leg, matching submit_oco_sell_order's convention
            legs = oco_resp.get('legs') or []
            stop_legs = [leg for leg in legs if leg.get('type') == 'stop']
            stop_id = str(stop_legs[0]['id']) if len(stop_legs) == 1 else ''
            if target_id and stop_id:
                oco_ok = True
                logger.info(f"{self.tag} FAILURE-SHORT {symbol}: OCO cover placed target={target_id} stop={stop_id}")
            else:
                logger.warning(f"{self.tag} FAILURE-SHORT {symbol}: OCO buy returned no usable leg ids (parent={target_id or 'none'}, "
                                f"stop legs={len(stop_legs)} of {len(legs)}) — falling back to two independent orders")
        except Exception as e:
            logger.warning(f"{self.tag} FAILURE-SHORT {symbol}: OCO buy submit failed ({e}) — falling back to two independent orders")
        if not oco_ok:
            stop_id = target_id = ''
            try:
                stop_resp = self.alpaca.submit_stop_limit_order(symbol, qty=cover_qty, side='buy', stop_price=st['stop_px'],
                                                                  limit_price=round(st['stop_px'] + 0.05, 2),
                                                                  client_order_id=f"{self.coid_prefix}fsstop{int(time.time())}")
                stop_id = str(stop_resp.get('id') or '')
            except Exception as e:
                logger.error(f"{self.tag} FAILURE-SHORT {symbol}: protective stop-buy FAILED — UNPROTECTED SHORT: {e}")
                self._notify(f"{self.tag} FAILURE-SHORT ERROR {symbol}: no protective stop — UNPROTECTED SHORT: {e}")
            try:
                target_resp = self.alpaca.submit_limit_buy_order(symbol, qty=cover_qty, limit_price=st['target_px'])
                target_id = str(target_resp.get('id') or '')
            except Exception as e:
                logger.warning(f"{self.tag} FAILURE-SHORT {symbol}: target buy-limit failed (stop-only protection): {e}")
        if short_trade_id is not None and (stop_id or target_id):
            try:
                pattern_data.update(tp_leg_id=target_id, sl_leg_id=stop_id, oco=oco_ok)
                self.db.update_trade(short_trade_id, {'pattern_data': json.dumps(pattern_data)})
            except Exception as e:
                logger.error(f"{self.tag} FAILURE-SHORT {symbol}: leg-id pattern_data update failed: {e}")
        self._fs_shorts[symbol] = {'trade_id': short_trade_id, 'qty': cover_qty, 'entry_px': sell_px, 'is_oco': oco_ok,
                                    'stop_id': stop_id, 'target_id': target_id, 'stop_px': st['stop_px'], 'target_px': st['target_px']}
        self._fs_submitted_today += 1

    def _fs_poll_short_exits(self) -> None:
        """Reconcile the two resting broker legs each tick — mirrors check_exits()'s leg-poll for longs but
        with SHORT-signed pnl (entry - exit, never the long formula). Minimal by design (first version):
        checks status only, no partial-fill handling."""
        for symbol, sh in list(self._fs_shorts.items()):
            for leg_key, other_key, reason in (('stop_id', 'target_id', 'failure_short_stop'), ('target_id', 'stop_id', 'failure_short_target')):
                leg_id = sh.get(leg_key)
                if not leg_id:
                    continue
                try:
                    st_resp = self.alpaca.get_order(leg_id)
                except Exception as e:
                    logger.error(f"{self.tag} FAILURE-SHORT {symbol}: get_order({leg_id}) failed: {e}"); continue
                if str((st_resp or {}).get('status', '')).lower() != 'filled':
                    continue
                exit_px = sh['stop_px'] if leg_key == 'stop_id' else sh['target_px']
                other_id = sh.get(other_key)
                if other_id:
                    try: self.alpaca.cancel_order(other_id)
                    except Exception as e: logger.error(f"{self.tag} FAILURE-SHORT {symbol}: cancel of the other leg ({other_id}) failed: {e}")
                self._fs_close_short(symbol, exit_px, reason)
                break

    def _fs_check_eod_cover(self) -> None:
        if not self._fs_shorts or not self.is_force_close_time():
            return
        for symbol, sh in list(self._fs_shorts.items()):
            for leg_key in ('stop_id', 'target_id'):
                leg_id = sh.get(leg_key)
                if leg_id:
                    try: self.alpaca.cancel_order(leg_id)
                    except Exception as e: logger.error(f"{self.tag} FAILURE-SHORT {symbol}: EOD cancel of {leg_id} failed: {e}")
            exit_px = sh['stop_px']
            try:
                q = self.alpaca.get_latest_quote(symbol)
                exit_px = round(float(q.get('ask_price') or sh['stop_px']) * 1.01, 2)
                self.alpaca.submit_limit_buy_order(symbol, qty=sh['qty'], limit_price=exit_px)
            except Exception as e:
                logger.error(f"{self.tag} FAILURE-SHORT {symbol}: EOD cover submit failed ({e}) — "
                              f"UNCOVERED SHORT, needs a manual check"); self._notify(f"{self.tag} FAILURE-SHORT ERROR {symbol}: EOD cover failed — UNCOVERED SHORT: {e}")
            self._fs_close_short(symbol, exit_px, 'failure_short_eod')

    def _fs_close_short(self, symbol: str, exit_price: float, reason: str) -> None:
        sh = self._fs_shorts.pop(symbol, None)
        if sh is None:
            return
        pnl = (sh['entry_px'] - exit_price) * sh['qty']       # SHORT sign: profit when price falls
        r_mult = (sh['entry_px'] - exit_price) / (sh['stop_px'] - sh['entry_px']) if sh['stop_px'] > sh['entry_px'] else float('nan')
        if r_mult == r_mult:  # not nan
            self._fs_day_realized_r += r_mult
        if sh.get('trade_id') is not None:
            try:
                self.db.update_trade(sh['trade_id'], {'order_status': 'closed', 'exit_price': exit_price, 'exit_reason': reason,
                                                        'exited_at': self._et_now().isoformat(), 'pnl': pnl,
                                                        'pnl_pct': (sh['entry_px'] / exit_price - 1) * 100 if exit_price else None})
            except Exception as e:
                logger.error(f"{self.tag} FAILURE-SHORT {symbol}: DB close update failed: {e}")
        logger.info(f"{self.tag} FAILURE-SHORT EXIT {symbol} {reason} @ {exit_price:.2f} pnl {pnl:+.2f} ({r_mult:+.2f}R) day_R {self._fs_day_realized_r:+.2f}")
        self._notify_trade(f"{self.tag} FAILURE-SHORT EXIT {symbol} {reason} @ {exit_price:.2f} pnl {pnl:+.0f}")

    # ------------------------------------------------------------------ fills / exits
    def _order_status(self, order_id: str, rest: bool = False) -> Optional[dict]:
        """Order status: the stream cache only while the stream is healthy (a stalled stream must not mask a
        fill), REST otherwise or when `rest=True` (always after a cancel)."""
        st = None
        if not rest and self.order_stream is not None:
            try:
                healthy = self.order_stream.is_healthy() if hasattr(self.order_stream, 'is_healthy') else True
                st = self.order_stream.get_status(order_id) if healthy else None
            except Exception: st = None
        if st is None:
            try: st = self.alpaca.get_order(order_id)
            except Exception as e:
                logger.warning(f"{self.tag} get_order {order_id} failed ({e})"); return None
        return st

    def _process_pending_fills(self, force_timeout: Optional[str] = None) -> None:
        """Poll our working entry orders. Runs from the drain loop every ~1 s (not only from the scanner's 60 s cycle —
        the order life must really be `order_timeout_s`). `force_timeout=symbol`: that symbol's next bar closed, so the
        spec's fill window (the next bar's open) is over whatever the wall clock says."""
        self._last_pending_check = time.time()
        for sym, pos in list(self.positions.items()):
            if pos.status != 'pending':
                continue
            st = self._order_status(pos.order_id)
            status = str((st or {}).get('status', '')).lower(); fq = int((st or {}).get('filled_qty') or 0)
            age = (datetime.now(timezone.utc) - pos.submitted_at).total_seconds()
            if status == 'filled':
                self._confirm_fill(pos, st); continue
            if status in _TERMINAL:
                if fq > 0: self._confirm_fill(pos, st)
                else: self._drop_pending(pos, status)
                continue
            if age >= self.order_timeout_s or (force_timeout == sym and age >= 3.0):
                try: self.alpaca.cancel_order(pos.order_id)
                except Exception as e: logger.warning(f"{self.tag} {sym}: cancel failed ({e})")
                st2 = self._order_status(pos.order_id, rest=True) or {}
                s2 = str(st2.get('status', '')).lower()
                if int(st2.get('filled_qty') or 0) > 0: self._confirm_fill(pos, st2)
                elif s2 in _TERMINAL: self._drop_pending(pos, 'time_stop_canceled'); logger.info(f"{self.tag} {sym}: unfilled after {age:.0f}s — canceled (no chase)")
                else: logger.warning(f"{self.tag} {sym}: cancel not confirmed (status {s2 or 'unknown'}) — order kept as pending, retry next tick")

    def _drop_pending(self, pos: Position, status: str) -> None:
        self.positions.pop(pos.symbol, None); self.entered_today.discard(pos.symbol)   # a no-fill does not consume a day slot (once-per-symbol stays)
        if pos.trade_id is not None:
            try: self.db.update_trade(pos.trade_id, {'order_status': status})
            except Exception as e: logger.error(f"{self.tag} {pos.symbol}: DB update ({status}) failed: {e}")

    def _confirm_fill(self, pos: Position, st: dict) -> None:
        fq = int(st.get('filled_qty') or 0)
        if fq <= 0:
            logger.warning(f"{self.tag} {pos.symbol}: fill confirmed without filled_qty — assuming the full {pos.shares}"); fq = pos.shares
        px = float(st.get('filled_avg_price') or 0)
        if px <= 0:
            logger.warning(f"{self.tag} {pos.symbol}: fill confirmed without filled_avg_price — booking the limit {pos.limit_price:.2f} (worst case)"); px = pos.limit_price
        pos.fill_price = px; pos.filled_at = datetime.now(timezone.utc); pos.shares = fq; pos.status = 'open'
        self._anchor_target_to_fill(pos)
        r_fill = px - pos.stop; fill_delay = (pos.filled_at - pos.submitted_at).total_seconds()
        spec_no_trade = r_fill <= 0 or r_fill / px * 100.0 < self.params.min_r_pct   # the spec would have skipped this fill (r_min on the fill)
        self._update_pattern_data(pos, fill_delay_s=round(fill_delay, 1), risk_at_fill=round(r_fill * fq, 2), spec_no_trade=bool(spec_no_trade))
        if pos.trade_id is not None:
            try: self.db.update_trade(pos.trade_id, {'order_status': 'filled', 'fill_price': px, 'filled_at': pos.filled_at.isoformat(), 'shares': fq, 'filled_qty': fq,
                                                     'take_profit_price': pos.target, 'risk_per_share': r_fill, 'total_risk': r_fill * fq})
            except Exception as e: logger.error(f"{self.tag} {pos.symbol}: DB fill update failed: {e}")
        logger.info(f"{self.tag} FILLED {pos.symbol} x{fq} @ {px:.2f} after {fill_delay:.1f}s (limit {pos.limit_price:.2f}, slip {(px / pos.level - 1) * 1e4:.0f} bps vs level, "
                    f"risk ${r_fill * fq:.0f} vs ${self.risk_usd:.0f} planned{', SPEC WOULD SKIP: r_min on the fill' if spec_no_trade else ''})")
        self._notify_trade(f"{self.tag} FILLED {pos.symbol} x{fq} @ {px:.2f} stop {pos.stop:.2f} target {pos.target:.2f}")

    def _anchor_target_to_fill(self, pos: Position) -> None:
        """The spec's target is entry + target_r × (entry − stop) on the ACTUAL fill. The bracket was submitted with the
        target from the expected fill (the ask); once the real fill is known, move the take-profit leg to the spec's price."""
        if not pos.fill_price or not pos.tp_leg_id or pos.fill_price <= pos.stop:
            return
        t2 = round(pos.fill_price + self.params.target_r * (pos.fill_price - pos.stop), 2)
        if abs(t2 - pos.target) < 0.01:
            return
        old_id = pos.tp_leg_id
        try:
            res = self.alpaca.replace_order_limit_price(old_id, t2) or {}
            new_id = str(res.get('id') or '')
            # Alpaca's replace creates a NEW order (the old one becomes 'replaced'): track the new id or every later
            # target fill is invisible to check_exits and the 15:55 flat would sell shares we no longer hold.
            st = self._order_status(new_id, rest=True) if new_id else None
            status = str((st or {}).get('status', '')).lower()
            if not new_id or status in ('rejected', 'canceled', 'cancelled', 'expired'):
                logger.error(f"{self.tag} {pos.symbol}: take-profit replace to {t2:.2f} not effective (new id {new_id or 'none'}, status {status or 'unknown'}) — leg {old_id} stays at {pos.target:.2f}")
                return
            pos.tp_leg_id = new_id; pos.target = t2
            self._update_pattern_data(pos, tp_leg_id=new_id, tp_leg_replaced=old_id, target=t2)
            logger.info(f"{self.tag} {pos.symbol}: target re-anchored to the fill: {pos.target:.2f} (fill {pos.fill_price:.2f}, stop {pos.stop:.2f}); TP leg {old_id} → {new_id}")
        except Exception as e:
            logger.error(f"{self.tag} {pos.symbol}: take-profit re-anchor to {t2:.2f} FAILED ({e}) — leg {old_id} stays at {pos.target:.2f} (target {'below' if t2 > pos.target else 'above'} the spec's)")

    # ------------------------------------------------------------------ paper-exec instruments (2026-10-31)
    def _snapshot_cross_quote(self, lo: dict, symbol: str, bid: float, ask: float, qts: float) -> None:
        """Snapshot the NBBO at the moment the engine SEES THE CROSS of a resting entry onto `lo` (cross_bid/ask/
        bid_size/ask_size/ts) — consumed by `_write_entry_quote` when the fill is booked. bid/ask are the print-watch
        quote cached at the cross print (the same source the dry entry ledger's `ask` column uses); sizes come from the
        StopMonitor quote watch when one exists. A stale quote (> max_quote_age_s) is NOT stored: the reason is kept in
        `lo['cross_missing_why']` and warned at booking. Zero effect on any decision. Never raises."""
        try:
            age = time.time() - float(qts)
            if self.max_quote_age_s > 0 and age > self.max_quote_age_s:
                lo['cross_missing_why'] = f'quote {age:.1f}s old at the cross (> max_quote_age_s {self.max_quote_age_s:.1f})'; return
            if not (bid and ask and bid > 0 and ask > 0):
                lo['cross_missing_why'] = f'no two-sided quote at the cross (bid {bid} ask {ask})'; return
            bs = asz = None
            snap = self.stop_monitor.get_quote_watch_snapshot(symbol) if self.stop_monitor is not None and hasattr(self.stop_monitor, 'get_quote_watch_snapshot') else None
            if isinstance(snap, dict):
                bs = snap.get('latest_bid_size') or None; asz = snap.get('latest_ask_size') or None
            if (bs is None or asz is None) and self.stop_monitor is not None and hasattr(self.stop_monitor, 'get_print_quote_sizes'):
                # 2026-11-13: HOD symbols are PRINT-watched, not QuoteWatch-ed — the snapshot above is None for them in
                # production (the unit test mocked it), so sizes were NULL on every HOD row. The print-watch cache now
                # keeps the sizes of the very quote `bid`/`ask` came from.
                ps = self.stop_monitor.get_print_quote_sizes(symbol)
                if isinstance(ps, tuple) and len(ps) == 2:
                    bs = bs if bs is not None else (int(ps[0]) if ps[0] else None)
                    asz = asz if asz is not None else (int(ps[1]) if ps[1] else None)
            lo.update(cross_bid=float(bid), cross_ask=float(ask), cross_bid_size=bs, cross_ask_size=asz, cross_ts=self._et_now().isoformat())
            lo.pop('cross_missing_why', None)
        except Exception as e:
            lo['cross_missing_why'] = f'snapshot failed: {e}'

    def _launch_l2_at_fill(self, sym: str, trade_id, lo: dict) -> None:
        """Fire the async L2 depth snapshot for the entry fill (entry_l2_depth) ONCE per order, only when `l2_at_fill` is
        on. The helper is the bull-flag path's (`data_sources.l2_depth.log_l2_async`): a daemon thread, never blocks
        the booking, never raises here; a launch failure is ONE WARNING per symbol-day. Independent of the NBBO columns
        (a missing cross snapshot must not suppress the depth snapshot)."""
        if not self.l2_at_fill or lo.get('l2_launched') or trade_id is None:
            return
        lo['l2_launched'] = True
        try:
            from data_sources.l2_depth import log_l2_async
            log_l2_async(sym, datetime.now(timezone.utc), int(trade_id), self.db.update_trade, column='entry_l2_depth')
        except Exception as e:
            if sym not in self._l2_warned:
                self._l2_warned.add(sym)
                logger.warning(f"{self.tag} {sym}: L2 depth snapshot launch failed for trade_id={trade_id} ({e}) — entry_l2_depth stays NULL")

    def _write_entry_quote(self, sym: str, trade_id, lo: dict) -> None:
        """Write the cross snapshot onto the booked trade row as entry_quote_bid/ask/bid_size/ask_size/spread (spread =
        ask - bid in dollars, the ORB convention). No snapshot -> columns stay NULL and ONE WARNING per symbol-day.
        Written once per order (a partial top-up does not rewrite it). Never raises, never affects a decision."""
        if lo.get('entry_quote_written'):
            return
        self._launch_l2_at_fill(sym, trade_id, lo)
        if lo.get('cross_bid') is None or lo.get('cross_ask') is None:
            if sym not in self._entry_quote_warned:
                self._entry_quote_warned.add(sym)
                logger.warning(f"{self.tag} entry quote missing {sym}: {lo.get('cross_missing_why') or 'no cross snapshot was taken before the fill was booked'}")
            return
        try:
            self.db.update_trade(trade_id, {'entry_quote_bid': lo['cross_bid'], 'entry_quote_ask': lo['cross_ask'],
                                            'entry_quote_bid_size': lo.get('cross_bid_size'), 'entry_quote_ask_size': lo.get('cross_ask_size'),
                                            'entry_quote_spread': lo['cross_ask'] - lo['cross_bid']})
            lo['entry_quote_written'] = True
        except Exception as e:
            logger.error(f"{self.tag} {sym}: entry quote persistence failed for trade_id={trade_id} ({e})")

    def _squeeze_nbbo(self, sym: str):
        """(bid, ask) for the squeeze: the StopMonitor quote watch if it has a two-sided quote, else a fresh REST quote
        (refused when older than max_quote_age_s). (0.0, 0.0) when neither is available."""
        try:
            snap = self.stop_monitor.get_quote_watch_snapshot(sym) if self.stop_monitor is not None and hasattr(self.stop_monitor, 'get_quote_watch_snapshot') else None
            if isinstance(snap, dict) and (snap.get('latest_bid') or 0) > 0 and (snap.get('latest_ask') or 0) > 0:
                return float(snap['latest_bid']), float(snap['latest_ask'])
        except Exception as e:
            logger.warning(f"{self.tag} {sym}: squeeze quote-watch read failed ({e})")
        q = self._quote(sym, tries=1)
        return (float(q[0]), float(q[1])) if q else (0.0, 0.0)

    def _squeeze_warn_once(self, sym: str, why: str) -> None:
        """WARNING `[HOD] SQUEEZE skip {sym}: why`, once per symbol-day per reason."""
        if (sym, why) not in self._squeeze_warned:
            self._squeeze_warned.add((sym, why)); logger.warning(f"{self.tag} SQUEEZE skip {sym}: {why}")

    def _run_squeeze(self) -> None:
        """Passive 14:00 squeeze (docs/hod_paper_exec_instruments_spec_20261031.md; cells 1,725/1,726). At the first tick
        at or after `squeeze_minute` (and before the flat), for every open position whose unrealised R = (mid - fill) /
        (fill - stop) is STRICTLY below `squeeze_max_r`, replace the take-profit bracket leg's limit with the CURRENT ASK.
        ONE replace per position per day, never re-chased. Runners are untouched; the stop leg and the flat are untouched.
        Positions without a tp_leg_id (monitor-held) are skipped with a WARNING. OFF unless `squeeze_enabled`."""
        if not self.squeeze_enabled:
            return
        mnow = self._minute_of_day()
        if mnow < self.squeeze_minute or mnow >= getattr(self, 'flat_minute', self.params.flat_minute):
            return
        for sym, pos in list(self.positions.items()):
            if pos.status != 'open' or sym in self._squeeze_tried or pos.pattern_data.get('squeeze_done'):
                continue
            self._squeeze_tried.add(sym)                       # one attempt per symbol-day, whatever the outcome
            try:
                self._squeeze_one(sym, pos)
            except Exception as e:
                logger.error(f"{self.tag} SQUEEZE {sym} failed: {e}", exc_info=True)

    def _squeeze_one(self, sym: str, pos: Position) -> None:
        """Squeeze one position (see `_run_squeeze`). Mirrors `_anchor_target_to_fill`'s replace + new-leg-id tracking."""
        if not pos.tp_leg_id:
            self._squeeze_warn_once(sym, 'no tp_leg_id (monitor-held / reconciled position) — no new order placed'); return
        if not pos.fill_price or pos.fill_price <= pos.stop:
            self._squeeze_warn_once(sym, f'no valid fill/stop (fill {pos.fill_price}, stop {pos.stop})'); return
        bid, ask = self._squeeze_nbbo(sym)
        if bid > 0 and ask > 0:
            mid = (bid + ask) / 2.0
        else:
            cand = self.candidates.get(sym); mid = 0.0
            if cand is not None and cand.have.any():
                mid = float(cand.ohlcv[int(np.flatnonzero(cand.have)[-1]), 3])
            self._squeeze_warn_once(sym, f'no quote — unrealised R from the last bar close {mid:.2f}')
            if mid <= 0:
                return
        unreal = (mid - pos.fill_price) / (pos.fill_price - pos.stop)
        if not unreal < self.squeeze_max_r:
            return                                             # runner: untouched
        if ask <= 0 or ask <= bid:
            self._squeeze_warn_once(sym, f'ask {ask:.2f} <= bid {bid:.2f} (no usable ask) — not replaced'); return
        new_px = round(ask, 2); old_px = pos.target
        if new_px >= old_px:
            self._squeeze_warn_once(sym, f'ask {new_px:.2f} is not below the take-profit {old_px:.2f} — not replaced'); return
        old_id = pos.tp_leg_id
        try:
            res = self.alpaca.replace_order_limit_price(old_id, new_px) or {}
        except Exception as e:
            logger.error(f"{self.tag} SQUEEZE {sym}: take-profit replace to {new_px:.2f} FAILED ({e}) — leg {old_id} stays at {old_px:.2f}"); return
        new_id = str(res.get('id') or '')
        if not new_id:
            logger.error(f"{self.tag} SQUEEZE {sym}: replace returned no order id — leg {old_id} assumed unchanged"); return
        pos.tp_leg_id = new_id
        self._update_pattern_data(pos, tp_leg_id=new_id, tp_leg_replaced=old_id, squeeze_done=True, squeeze_px=new_px,
                                  squeeze_bid=bid, squeeze_ask=ask, squeeze_old_target=old_px, squeeze_unreal_r=round(unreal, 3))
        self.squeeze_placed += 1
        logger.info(f"{self.tag} SQUEEZE {sym}: unreal={unreal:+.2f}R tp {old_px:.2f} -> ask {new_px:.2f}")

    def _exit_legs(self, pos: Position):
        return ((pos.close_order_id, 'eod'), (pos.tp_leg_id, self._tp_reason(pos)), (pos.sl_leg_id, 'stop'))

    @staticmethod
    def _tp_reason(pos: Position) -> str:
        """Exit reason of the take-profit leg: 'squeeze' once the 14:00 squeeze re-priced it to the ask, else 'target'."""
        return 'squeeze' if pos.pattern_data.get('squeeze_done') else 'target'

    def _leg_status(self, pos: Position, leg_id: str, reason: str, rest: bool = False):
        """Status of an exit leg, following a replaced order to its successor (Alpaca's replace creates a new id)."""
        st = self._order_status(leg_id, rest=rest)
        if st and str(st.get('status', '')).lower() == 'replaced' and st.get('replaced_by'):
            new_id = str(st['replaced_by']); logger.warning(f"{self.tag} {pos.symbol}: {reason} leg {leg_id} was replaced by {new_id} — following it")
            if reason in ('target', 'squeeze'): pos.tp_leg_id = new_id; self._update_pattern_data(pos, tp_leg_id=new_id)
            elif reason == 'stop': pos.sl_leg_id = new_id; self._update_pattern_data(pos, sl_leg_id=new_id)
            else: pos.close_order_id = new_id; self._update_pattern_data(pos, close_order_id=new_id)
            st = self._order_status(new_id, rest=rest); leg_id = new_id
        return leg_id, st

    def _book_leg_fill(self, pos: Position, leg_id: str, st: dict, reason: str) -> int:
        """Book the shares an exit order has sold so far (partials included) — qty-based, so a partial take-profit
        followed by the stop, or a partially filled close order, is priced exactly as it happened. Returns the new shares
        booked. When every share is sold the position is recorded as exited (blended price, reason = the last seller)."""
        fq = int(st.get('filled_qty') or 0); px = float(st.get('filled_avg_price') or 0.0)
        new = fq - pos.leg_booked.get(leg_id, 0)
        if new <= 0 or px <= 0:
            return 0
        pos.leg_booked[leg_id] = fq; pos.closed_qty += new; pos.closed_notional += new * px; pos.last_close_reason = reason
        if reason == 'squeeze' and pos.symbol not in self._squeeze_filled_syms:
            self._squeeze_filled_syms.add(pos.symbol); self.squeeze_filled += 1
        if pos.closed_qty < pos.shares:
            logger.info(f"{self.tag} {pos.symbol}: {reason} sold {new} @ {px:.2f} — {pos.open_qty} still held (partial)")
            self._update_pattern_data(pos, closed_qty=pos.closed_qty, closed_notional=round(pos.closed_notional, 2), partial_exit=reason)
        else:
            from trading import eod_exit as _eod
            final_reason = reason if len(set(pos.leg_booked)) == 1 else f'{reason}+partial'
            if reason == 'eod':
                # force_close_all already captured pricing_method + the submit-instant quote on pos; the
                # NBBO mid at submit time is the honest reference for slippage (Alpaca's own trigger, not ours).
                pricing_method = pos.eod_pricing_method
                trigger_price = _eod.quote_mid(pos.eod_quote_bid, pos.eod_quote_ask) or pos.eod_quote_bid or None
                quote_bid, quote_ask = pos.eod_quote_bid, pos.eod_quote_ask
                latency_ms = (
                    max(0.0, (datetime.now(timezone.utc) - pos.close_submitted_at).total_seconds() * 1000.0)
                    if pos.close_submitted_at else None
                )
            elif reason == 'squeeze':
                # the 14:00 passive squeeze: the TP leg was re-priced to the ask at squeeze time; that NBBO is the exit's quote
                pricing_method = 'squeeze_ask'
                trigger_price = pos.pattern_data.get('squeeze_px')
                quote_bid = float(pos.pattern_data.get('squeeze_bid') or 0.0); quote_ask = float(pos.pattern_data.get('squeeze_ask') or 0.0)
                latency_ms = None
            else:
                # target/stop bracket legs: no submit-time quote capture today (that would need entry-time
                # instrumentation, out of scope here) — tag the method and the ONE trigger price we do have
                # for free (the leg's own level), so slippage is measured even without bid/ask/latency.
                pricing_method = 'bracket_target' if reason == 'target' else ('bracket_stop_limit' if reason in ('stop', 'stop_loss') else None)
                trigger_price = pos.target if reason == 'target' else (pos.stop if reason in ('stop', 'stop_loss') else None)
                quote_bid = quote_ask = 0.0
                latency_ms = None
            self._record_exit(pos, pos.closed_notional / pos.closed_qty, final_reason,
                               pricing_method=pricing_method, quote_bid=quote_bid, quote_ask=quote_ask,
                               fill_latency_ms=latency_ms, trigger_price=trigger_price)
        return new

    def check_exits(self, rest: bool = False) -> List[str]:
        """Poll the bracket legs (and the force-close order) of open positions; book fills; record completed exits."""
        done = []
        for sym, pos in list(self.positions.items()):
            if pos.status != 'open':
                continue
            for leg_id, reason in self._exit_legs(pos):
                if not leg_id:
                    continue
                leg_id, st = self._leg_status(pos, leg_id, reason, rest=rest)
                if st and int(st.get('filled_qty') or 0) > 0:
                    self._book_leg_fill(pos, leg_id, st, reason)
                    if sym not in self.positions:
                        done.append(sym)
                        for other in (pos.tp_leg_id, pos.sl_leg_id, pos.close_order_id):   # belt and braces: nothing may keep selling
                            if other and other != leg_id:
                                try: self.alpaca.cancel_order(other)
                                except Exception as e: logger.warning(f"{self.tag} {sym}: sibling cancel {other} failed ({e})")
                        break
        return done

    def _record_exit(self, pos: Position, exit_price: float, reason: str,
                      pricing_method: Optional[str] = None, quote_bid: float = 0.0, quote_ask: float = 0.0,
                      fill_latency_ms: Optional[float] = None, trigger_price: Optional[float] = None) -> None:
        """Close the DB row. `pricing_method`/`quote_bid`/`quote_ask`/`fill_latency_ms`/`trigger_price` are the
        HOD engine's own per-exit slippage telemetry (same trades columns the ORB StopMonitor path already
        writes — trading/trading_engine.py ~L2758-2767, and trading/eod_exit.py for the EOD modes): every
        caller that HAS a trigger/pricing_method should pass it so the paper run measures its own slippage
        per exit, but exit correctness (order_status/exit_price/pnl below) never depends on it."""
        self.positions.pop(pos.symbol, None)
        self._recent_close_ts[pos.symbol] = time.time()      # F4: a broker positions list lagging this exit must not re-adopt it
        if self.stop_monitor is not None:
            # The resting-entry live path (_on_live_fill) registers a StopMonitor watch alongside the
            # Position; once this leg-fill path closes the row the watch must go too, or StopMonitor keeps
            # a phantom watch on shares no longer held (9/25 VECO incident).
            try: self.stop_monitor.remove_watch(pos.symbol)
            except Exception as e: logger.error(f"{self.tag} {pos.symbol}: StopMonitor.remove_watch failed after exit: {e}")
        if pos.fill_price:
            entry = pos.fill_price
        else:
            entry = pos.limit_price
            logger.error(f"{self.tag} {pos.symbol}: fill_price is NULL at exit booking (trade_id={pos.trade_id}) — pnl cannot be computed from the real fill")
            logger.warning(f"{self.tag} {pos.symbol}: trade_id={pos.trade_id} falling back to entry_price {entry} for pnl — this must never be silent, fix fill registration")
        sold_qty = pos.closed_qty if pos.closed_qty > 0 else pos.shares      # P&L on the quantity actually sold
        if sold_qty != pos.shares:
            logger.warning(f"{self.tag} {pos.symbol}: sold {sold_qty} sh but registry held {pos.shares} — P&L booked on the {sold_qty} sold")
        pnl = (exit_price - entry) * sold_qty if exit_price > 0 else None
        upd = {'order_status': 'closed', 'exit_price': exit_price, 'exit_reason': reason, 'exited_at': datetime.now(timezone.utc).isoformat()}
        if pnl is not None:
            upd['pnl'] = pnl; upd['pnl_pct'] = (exit_price / entry - 1) * 100; self.daily_pnl += pnl
        else:
            upd['order_status'] = 'exit_pending_verification'; logger.warning(f"{self.tag} {pos.symbol}: exit price unknown — pending verification")
        slippage_bps = None
        if pricing_method:
            upd['exit_pricing_method'] = pricing_method
            upd['exit_quote_bid'] = quote_bid or None; upd['exit_quote_ask'] = quote_ask or None
            if fill_latency_ms is not None: upd['exit_fill_latency_ms'] = fill_latency_ms
            if trigger_price and exit_price > 0:
                upd['exit_slippage'] = round(trigger_price - exit_price, 4)
                slippage_bps = (trigger_price - exit_price) / trigger_price * 10_000
        if pos.trade_id is not None:
            try: self.db.update_trade(pos.trade_id, upd)
            except Exception as e: logger.error(f"{self.tag} {pos.symbol}: DB exit update failed: {e}")
        rr = (exit_price - entry) / (entry - pos.stop) if entry > pos.stop and exit_price > 0 else float('nan')
        logger.info(f"{self.tag} EXIT {pos.symbol} {reason} @ {exit_price:.2f} pnl {pnl if pnl is None else round(pnl, 2)} ({rr:+.2f}R) day {self.daily_pnl:+.0f}")
        if pricing_method:
            bps_str = 'n/a' if slippage_bps is None else f"{slippage_bps:+.1f}bps"
            logger.info(f"{self.tag} EXIT {pos.symbol} method={pricing_method} fill_vs_trigger={bps_str}")
        self._notify_trade(f"{self.tag} EXIT {pos.symbol} {reason} @ {exit_price:.2f} pnl {'?' if pnl is None else f'{pnl:+.0f}'} ({rr:+.2f}R) | day {self.daily_pnl:+.0f}")

    PHANTOM_SYNC_INTERVAL_S = 60.0

    def _drain_stop_monitor_exits(self) -> None:
        """Close the DB row + drop `self.positions` when StopMonitor executes ITS OWN stop (the real stop for
        the resting-entry live path; the broker OCO SL leg is a safety net only — see `_on_live_fill`).
        StopMonitor already cancels the sibling leg and pops its own watch before emitting the event
        (`_emit_stop_exit_event`); this only closes OUR side. 9/25 incident: CDNA's StopMonitor stop fired at
        14:55 ET but nothing ever drained this queue — row 381 stayed open. Never raises."""
        if self.stop_monitor is None:
            return
        try:
            events = self.stop_monitor.drain_exit_events(strategy=self.STRATEGY_NAME)
        except Exception as e:
            logger.error(f"{self.tag} drain_exit_events failed: {e}"); return
        for ev in events:
            sym = ev.symbol
            pos = self.positions.get(sym)
            if pos is None:
                logger.warning(f"{self.tag} {sym}: StopMonitor exit event ({ev.exit_reason}) but no tracked position — orphan, DB not updated")
                continue
            for leg in (pos.tp_leg_id, pos.sl_leg_id):                # belt and braces: StopMonitor already tried this
                if leg:
                    try: self.alpaca.cancel_order(leg)
                    except Exception: pass
            # StopMonitor's own StopExitEvent already carries the SAME telemetry the ORB engine reads
            # (trading/trading_engine.py ~L2741-2767) — previously discarded here; thread it through so a
            # StopMonitor-routed HOD exit measures its own slippage too (limit-first, market-fallback route).
            fill_latency_ms = (
                max(0.0, (time.time() - ev.submitted_at) * 1000.0) if getattr(ev, 'submitted_at', 0.0) else None
            )
            self._record_exit(
                pos, float(ev.exit_price), str(ev.exit_reason or 'stop_monitor'),
                pricing_method=str(getattr(ev, 'pricing_method', '') or 'stop_monitor'),
                quote_bid=float(getattr(ev, 'exit_quote_bid', 0.0) or 0.0),
                quote_ask=float(getattr(ev, 'exit_quote_ask', 0.0) or 0.0),
                fill_latency_ms=fill_latency_ms,
                trigger_price=(float(getattr(ev, 'exit_limit_price', 0.0) or 0.0) or pos.stop or None),
            )

    def _sync_phantom_watches(self) -> None:
        """Handle every StopMonitor watch for this strategy whose broker position is zero within
        PHANTOM_SYNC_INTERVAL_S — the last line of defence behind `_drain_stop_monitor_exits`/`check_exits`, so it
        BOOKS rather than forgets (12/03 SNDK: a squeeze leg filled inside the stream-cache lag, the REST snapshot
        showed qty 0 and the position was dropped with no exit record). For a tracked position the exit legs are read
        with REST truth (`_leg_status` follows a replaced leg); a leg with fills is booked through `_book_leg_fill`
        (-> `_record_exit`: closed row, pnl, reason) and the sibling legs are cancelled as `check_exits` does. When no
        leg shows a fill the row is marked `exit_pending_verification`/`phantom_sync_unbooked` with an ERROR, the
        position is popped and the watch removed. A watch with no tracked position is just WARNed and removed.
        Rate-limited: one REST positions call per interval, never per tick. Never raises; one symbol's failure
        does not stop the others."""
        if self.stop_monitor is None:
            return
        now = time.time()
        if now - getattr(self, '_last_phantom_sync', 0.0) < self.PHANTOM_SYNC_INTERVAL_S:
            return
        self._last_phantom_sync = now
        watched = self.stop_monitor.watched_symbols_for(self.STRATEGY_NAME)
        if not watched:
            return
        try:
            broker_positions = self.alpaca.get_open_positions()
        except Exception as e:
            logger.error(f"{self.tag} phantom-watch sync: broker snapshot failed: {e}"); return
        qty_by_symbol = {p.get('symbol'): abs(int(float(p.get('qty', 0) or 0))) for p in broker_positions}
        for sym in watched:
            if qty_by_symbol.get(sym, 0) != 0:
                continue
            try:
                self._phantom_one(sym)
            except Exception as e:
                logger.error(f"{self.tag} {sym}: phantom sync failed ({e}) — dropping the watch and the position")
                try: self.stop_monitor.remove_watch(sym)
                except Exception as e2: logger.error(f"{self.tag} {sym}: remove_watch failed during phantom sync: {e2}")
                self.positions.pop(sym, None)

    def _phantom_one(self, sym: str) -> None:
        """One zero-qty watched symbol: book a leg fill the leg poll missed, else mark the row unbooked (see
        `_sync_phantom_watches`)."""
        pos = self.positions.get(sym)
        if pos is None:
            logger.warning(f"{self.tag} {sym}: StopMonitor watch active but broker position is zero — dropping phantom watch")
            try: self.stop_monitor.remove_watch(sym)
            except Exception as e: logger.error(f"{self.tag} {sym}: remove_watch failed during phantom sync: {e}")
            return
        checked = []
        for leg_id, reason in self._exit_legs(pos):
            if not leg_id:
                continue
            leg_id, st = self._leg_status(pos, leg_id, reason, rest=True)
            checked.append(leg_id)
            if st and int(st.get('filled_qty') or 0) > 0:
                logger.info(f"{self.tag} {sym}: phantom sync booked the {reason} leg fill ({int(st.get('filled_qty') or 0)} sh @ "
                            f"{float(st.get('filled_avg_price') or 0.0):.2f}) that the leg poll had not seen yet")
                self._book_leg_fill(pos, leg_id, st, reason)
                if sym not in self.positions:
                    for other in (pos.tp_leg_id, pos.sl_leg_id, pos.close_order_id):   # belt and braces: nothing may keep selling
                        if other and other != leg_id:
                            try: self.alpaca.cancel_order(other)
                            except Exception as e: logger.warning(f"{self.tag} {sym}: sibling cancel {other} failed ({e})")
                    return
        logger.warning(f"{self.tag} {sym}: StopMonitor watch active but broker position is zero — dropping phantom watch")
        try: self.stop_monitor.remove_watch(sym)
        except Exception as e: logger.error(f"{self.tag} {sym}: remove_watch failed during phantom sync: {e}")
        self.positions.pop(sym, None)
        try:
            self.db.update_trade(pos.trade_id, {'order_status': 'exit_pending_verification', 'exit_reason': 'phantom_sync_unbooked',
                                                'exited_at': datetime.now(timezone.utc).isoformat()})
        except Exception as e:
            logger.error(f"{self.tag} {sym}: phantom sync could not mark trade_id={pos.trade_id}: {e}")
        logger.error(f"{self.tag} {sym}: phantom sync found no filled exit leg — trade_id={pos.trade_id} marked exit_pending_verification, legs checked {checked}")

    # ------------------------------------------------------------------ force close
    def is_force_close_time(self) -> bool:
        return self._minute_of_day() >= getattr(self, 'flat_minute', self.params.flat_minute)

    FC_RESUBMIT_S = 60.0
    FC_LEG_POLL_S = 10.0   # paper OMS cancel propagation is 5-7 s (live: ms) -- 3.0 raced it on 10/22 CELC/PHM

    def _cancel_pending_and_confirm(self, pos: Position, why: str) -> Optional[str]:
        """Cancel a working entry and read its REST truth: 'filled' (partial or full — the position is now open),
        'dropped' (nothing filled, terminal) or None (cancel not yet confirmed: keep it pending, never assume)."""
        try: self.alpaca.cancel_order(pos.order_id)
        except Exception as e: logger.warning(f"{self.tag} {pos.symbol}: cancel failed ({e})")
        st = self._order_status(pos.order_id, rest=True) or {}
        status = str(st.get('status', '')).lower()
        if int(st.get('filled_qty') or 0) > 0:
            self._confirm_fill(pos, st); return 'filled'
        if status in _TERMINAL:
            self._drop_pending(pos, why); return 'dropped'
        logger.warning(f"{self.tag} {pos.symbol}: cancel not confirmed (status {status or 'unknown'}) — order kept as pending, retry next pass")
        return None

    def _settle_exit_legs(self, pos: Position) -> bool:
        """Cancel the bracket legs and READ them until terminal (≤ FC_LEG_POLL_S): a leg that filled in the meantime is
        booked, never sold twice. Nothing is sold on assumptions."""
        for leg, reason in ((pos.tp_leg_id, self._tp_reason(pos)), (pos.sl_leg_id, 'stop')):
            if not leg: continue
            try: self.alpaca.cancel_order(leg)
            except Exception as e: logger.warning(f"{self.tag} FC leg cancel {pos.symbol} failed ({e}) — reading the leg")
        deadline = time.time() + self.fc_leg_poll_s
        pending = False
        while True:
            pending = False
            for leg, reason in ((pos.tp_leg_id, self._tp_reason(pos)), (pos.sl_leg_id, 'stop')):
                if not leg or pos.symbol not in self.positions: continue
                leg, st = self._leg_status(pos, leg, reason, rest=True)
                st = st or {}
                if int(st.get('filled_qty') or 0) > 0: self._book_leg_fill(pos, leg, st, reason)
                if str(st.get('status', '')).lower() not in _TERMINAL + ('filled', 'replaced'): pending = True
            if not pending or pos.symbol not in self.positions or time.time() >= deadline: break
            time.sleep(0.25)
        if pending and pos.symbol in self.positions:
            logger.warning(f"{self.tag} FORCE CLOSE {pos.symbol}: a leg is still not terminal after {self.fc_leg_poll_s:.0f}s — selling only the {pos.open_qty} shares no leg has sold")
        return bool(pending and pos.symbol in self.positions)

    FC_MARK_ATTR = '_fc_marked'

    def _mark_closing(self, sym: str) -> None:
        """Tell the StopMonitor a close is in flight for `sym` BEFORE any leg is cancelled, so exit coverage does not
        place a stop-sell that holds the shares (2026-11-11 AXSM). Cleared by `_clear_closing_marks`."""
        marked = self.__dict__.setdefault(self.FC_MARK_ATTR, set())
        sm = self.stop_monitor
        if sm is None or not hasattr(sm, 'mark_closing'): return
        try: sm.mark_closing(self.STRATEGY_NAME, sym); marked.add(sym)
        except Exception as e: logger.warning(f"{self.tag} {sym}: StopMonitor.mark_closing failed ({e}) — coverage may race the close")

    def _clear_closing_marks(self) -> None:
        """Drop the close-in-flight mark of every symbol that has left `self.positions` (closed / booked)."""
        marked = self.__dict__.get(self.FC_MARK_ATTR) or set()
        sm = self.stop_monitor
        for sym in [m for m in marked if m not in self.positions]:
            marked.discard(sym)
            if sm is not None and hasattr(sm, 'clear_closing'):
                try: sm.clear_closing(sym)
                except Exception as e: logger.warning(f"{self.tag} {sym}: StopMonitor.clear_closing failed ({e})")

    @staticmethod
    def _is_sell(order: dict) -> bool:
        return 'sell' in str(order.get('side', '')).lower()

    def _cancel_own_sells(self, pos: Position) -> int:
        """Force-close retry: cancel every open SELL on this symbol that is OURS (client id `<prefix>-...`, our leg/close ids,
        or an order exit coverage placed) and wait <= fc_leg_poll_s until each is terminal, so no order holds the shares
        (2026-11-11 AXSM). Foreign sells (the owner's) are never touched. Returns the number cancelled."""
        sym = pos.symbol
        try: orders = self.alpaca.get_open_orders() or []
        except Exception as e:
            logger.warning(f"{self.tag} FORCE CLOSE {sym}: open-order read failed ({e}) — selling without the held-shares sweep"); return 0
        own_ids = {str(x) for x in (pos.tp_leg_id, pos.sl_leg_id, pos.close_order_id) if x}
        sm = self.stop_monitor
        if sm is not None and hasattr(sm, 'coverage_order_ids'):
            try: own_ids |= {str(x) for x in sm.coverage_order_ids(sym)}
            except Exception as e: logger.warning(f"{self.tag} {sym}: coverage order ids unavailable ({e})")
        mine = [o for o in orders if o.get('symbol') == sym and self._is_sell(o)
                and (str(o.get('id') or '') in own_ids or str(o.get('client_order_id') or '').startswith(f"{self.coid_prefix}-"))]
        for o in orders:
            if o.get('symbol') == sym and self._is_sell(o) and o not in mine:
                logger.warning(f"{self.tag} FORCE CLOSE {sym}: open sell {str(o.get('id'))[:8]} is not ours — left untouched")
        for o in mine:
            try: self.alpaca.cancel_order(str(o['id']))
            except Exception as e: logger.warning(f"{self.tag} FORCE CLOSE {sym}: cancel of own sell {str(o.get('id'))[:8]} failed ({e})")
        if mine:
            logger.warning(f"{self.tag} FORCE CLOSE {sym}: cancelled {len(mine)} own open sell order(s) holding the shares")
        deadline = time.time() + self.fc_leg_poll_s
        while mine:
            live = [o for o in mine if str((self._order_status(str(o['id']), rest=True) or {}).get('status', '')).lower() not in _TERMINAL + ('filled', 'replaced')]
            if not live or time.time() >= deadline:
                if live: logger.warning(f"{self.tag} FORCE CLOSE {sym}: {len(live)} own sell(s) still not terminal after {self.fc_leg_poll_s:.0f}s")
                break
            time.sleep(0.25)
        return len(mine)

    def _close_reference_price(self, pos: Position) -> float:
        q = self._quote(pos.symbol)
        if q: return q[0]
        cand = self.candidates.get(pos.symbol)
        if cand is not None and cand.n_bars:
            last = cand.ohlcv[np.flatnonzero(cand.have)[-1]][3]
            logger.warning(f"{self.tag} FORCE CLOSE {pos.symbol}: no quote — using the last bar close {last:.2f}"); return float(last)
        logger.warning(f"{self.tag} FORCE CLOSE {pos.symbol}: no quote and no bars — using the fill {pos.fill_price or pos.limit_price:.2f}")
        return float(pos.fill_price or pos.limit_price)

    def force_close_all(self, only: Optional[set] = None) -> int:
        """Flatten OUR shares at flat_minute: cancel working entries (REST-confirmed), cancel and READ the legs (a fill
        in the race is booked, not sold again), then sell exactly the shares no exit has sold, with a marketable limit
        whose id is persisted (a restart must not sell twice). Never `close_position` (the owner trades the same
        account). Re-checked every pass; re-submitted after FC_RESUBMIT_S; a third attempt goes 3% through the bid.

        eod_exit_mode (trading/eod_exit.py, default 'market') gates the FIRST-attempt order only: 'market' is the
        ref*0.99/0.97 ladder above, byte-identical to before this flag existed. 'moc' submits ONE TimeInForce.CLS
        order and then never age-cancels it (a MOC rests until the close by design — see the never_resubmit check
        below). 'limit_then_market' rests a limit at the NBBO mid; the SECOND attempt (gated by
        eod_limit_timeout_s instead of FC_RESUBMIT_S) escalates to a true market order, not a tighter limit.

        `only` (a set of symbols) restricts the pass to those positions (overnight leftovers closed at the open); it
        never marks the book flat. Exit coverage is told a close is in flight BEFORE any leg is cancelled
        (`_mark_closing`), and every retry cancels our own open sells before submitting (`_cancel_own_sells`)."""
        from trading import eod_exit as _eod
        if self._minute_of_day() >= self.close_minute:
            # Regular session already closed (e.g. flat_minute fired late
            # because the tick loop was stalled — 2026-10-01 20:04 ET-close
            # incident): a close order resting now has no live liquidity to
            # fill, and the cancel/resubmit/leg-poll machinery below just
            # burns a tick every pass forever. Report once and return —
            # after-hours flatten is ops' call, not this engine's. In-session
            # mechanics (minute_of_day < close_minute) are untouched below.
            with self._lock:
                remaining = sorted(
                    s for s, p in self.positions.items() if p.status == 'open'
                )
            if remaining:
                if not self._post_close_fc_warned:
                    self._post_close_fc_warned = True
                    logger.error(
                        f"{self.tag} FORCE CLOSE skipped — regular session "
                        f"already closed (minute_of_day={self._minute_of_day()} "
                        f">= close_minute={self.close_minute}); "
                        f"{len(remaining)} position(s) have no live "
                        f"liquidity to fill a close order: {remaining} — "
                        f"after-hours flatten is ops' call, not this engine's"
                    )
            else:
                self._flattened = True
            return 0
        n = 0; now = datetime.now(timezone.utc)
        with self._lock:
            for sym, pos in list(self.positions.items()):
                if only is not None and sym not in only: continue
                self._mark_closing(sym)
                if pos.status == 'pending':
                    if self._cancel_pending_and_confirm(pos, 'time_stop_canceled') != 'filled':
                        continue
                if pos.close_order_id:
                    cid, st = self._leg_status(pos, pos.close_order_id, 'eod', rest=True); st = st or {}
                    status = str(st.get('status', '')).lower(); age = (now - (pos.close_submitted_at or now)).total_seconds()
                    if int(st.get('filled_qty') or 0) > 0: self._book_leg_fill(pos, cid, st, 'eod')
                    if sym not in self.positions: continue
                    never_resubmit = pos.eod_pricing_method == _eod.PM_EOD_MOC          # a resting MOC rides to the close, never age-cancelled
                    resubmit_after_s = (
                        self.eod_limit_timeout_s
                        if pos.eod_pricing_method in (_eod.PM_EOD_LIMIT, _eod.PM_EOD_MOC_CUTOFF_LIMIT)
                        else self.FC_RESUBMIT_S
                    )
                    if status not in _TERMINAL + ('filled',) and (never_resubmit or age < resubmit_after_s):
                        continue                                       # still working
                    if status not in _TERMINAL + ('filled',):
                        try: self.alpaca.cancel_order(cid)
                        except Exception: pass
                        st2 = self._order_status(cid, rest=True) or {}
                        if int(st2.get('filled_qty') or 0) > 0: self._book_leg_fill(pos, cid, st2, 'eod')
                        if sym not in self.positions: continue
                    logger.warning(f"{self.tag} FORCE CLOSE {sym}: close order {cid} {status or 'unknown'} after {age:.0f}s — re-submitting the remaining {pos.open_qty}")
                leg_timed_out = self._settle_exit_legs(pos)
                if sym not in self.positions: continue
                qty = pos.open_qty
                if qty <= 0:
                    logger.warning(f"{self.tag} FORCE CLOSE {sym}: nothing left to sell after the legs were read"); continue
                # Broker-truth guard (9/25 CDNA incident): the registry can be stale (a StopMonitor
                # exit whose drain raced a restart) -- never sell what the broker doesn't show long.
                broker_qty = _exit_qty_guard.get_signed_broker_qty(self.alpaca, sym)
                if broker_qty is None:
                    # B1 (VIRT 10/2): an API error is UNKNOWN, not flat -- never pop/skip; keep it registered, retry next tick.
                    self._fc_unknown.add(sym)
                    self._warn_throttled(f'fc-unknown-{sym}', f"{self.tag} FORCE CLOSE {sym}: broker position lookup failed — {qty} sh NOT "
                                                              f"flattened this pass, position kept registered, will retry next tick")
                    continue
                self._fc_unknown.discard(sym)
                if broker_qty > 0:
                    # B2: never sell beyond OUR quantity (fills on this book's client order ids) -- foreign shares are the owner's.
                    ours = self._our_qty(sym, qty, pos.closed_qty, max_age_s=5.0)
                    if broker_qty > ours:
                        self._warn_foreign(sym, broker_qty, ours)
                    broker_qty = min(broker_qty, ours)
                capped = _exit_qty_guard.resolve_broker_capped_sell_qty(sym, qty, broker_qty, self.tag, notify_fn=self._notify)
                if capped is None:
                    self.positions.pop(sym, None)
                    if pos.trade_id is not None:
                        try: self.db.update_trade(pos.trade_id, {'order_status': 'exit_pending_verification'})
                        except Exception as e: logger.error(f"{self.tag} {sym}: exit_pending_verification DB write failed: {e}")
                    continue
                if capped != qty:
                    # P&L is booked on the quantity actually sold: registry shares follow the broker's qty
                    pos.shares = pos.closed_qty + capped
                    if pos.trade_id is not None:
                        try: self.db.update_trade(pos.trade_id, {'shares': pos.shares, 'filled_qty': pos.shares})
                        except Exception as e: logger.error(f"{self.tag} {sym}: DB qty correction at force-close failed: {e}")
                qty = capped
                pos.fc_attempts += 1
                swept = False
                if pos.fc_attempts >= 2 or leg_timed_out:           # something may still hold the shares: cancel what is ours, wait, then sell
                    self._cancel_own_sells(pos); swept = True
                coid = f"hod-fc-{sym}-{(self.session_date or '')[5:]}-{uuid.uuid4().hex[:6]}"[:48]
                resolved = _eod.resolve_mode(_eod.MARKET if pos.overnight_from else self.eod_exit_mode, datetime.now(ZoneInfo('America/New_York')))   # a carried row closes at the open: never a MOC
                if resolved.warning: logger.warning(f"{self.tag} {sym}: {resolved.warning}")
                bid = ask = 0.0
                q = self._quote(sym)
                if q: bid, ask = q
                try:
                    if resolved.mode == _eod.MARKET:
                        ref = self._close_reference_price(pos); limit = round(ref * (0.97 if pos.fc_attempts >= 3 else 0.99), 2)
                        od = self.alpaca.submit_limit_sell_order(sym, qty, limit, **({'client_order_id': coid} if self._client_supports_coid('submit_limit_sell_order') else {}))
                        pm = _eod.PM_EOD_MARKET
                        pos.close_order_id = str(od.get('id') or '') or None; pos.close_submitted_at = now; n += 1
                        self._update_pattern_data(pos, close_order_id=pos.close_order_id, close_client_order_id=coid, close_submitted_at=now.isoformat(), closed_qty=pos.closed_qty)
                        logger.info(f"{self.tag} FORCE CLOSE {sym} x{qty} limit {limit:.2f} submitted ({pos.close_order_id}, attempt {pos.fc_attempts})")
                    elif resolved.mode == _eod.MOC:
                        od = self.alpaca.submit_moc_sell_order(sym, qty, **({'client_order_id': coid} if self._client_supports_coid('submit_moc_sell_order') else {}))
                        pm = _eod.pricing_method(resolved, 'primary')
                        pos.close_order_id = str(od.get('id') or '') or None; pos.close_submitted_at = now; n += 1
                        self._update_pattern_data(pos, close_order_id=pos.close_order_id, close_client_order_id=coid, close_submitted_at=now.isoformat(), closed_qty=pos.closed_qty)
                        logger.info(f"{self.tag} FORCE CLOSE {sym} x{qty} MOC submitted ({pos.close_order_id}, attempt {pos.fc_attempts}, pricing_method={pm})")
                    else:                                               # limit_then_market (direct, or a moc-cutoff downgrade)
                        mid = _eod.quote_mid(bid, ask)
                        if mid is not None and pos.fc_attempts == 1:
                            od = self.alpaca.submit_limit_sell_order(sym, qty, mid, **({'client_order_id': coid} if self._client_supports_coid('submit_limit_sell_order') else {}))
                            pm = _eod.pricing_method(resolved, 'primary')
                            desc = f"limit {mid:.2f} (mid)"
                        else:
                            od = self.alpaca.submit_market_sell_order(sym, qty, **({'client_order_id': coid} if self._client_supports_coid('submit_market_sell_order') else {}))
                            pm = _eod.pricing_method(resolved, 'fallback')
                            desc = "market (limit_then_market fallback)"
                        pos.close_order_id = str(od.get('id') or '') or None; pos.close_submitted_at = now; n += 1
                        self._update_pattern_data(pos, close_order_id=pos.close_order_id, close_client_order_id=coid, close_submitted_at=now.isoformat(), closed_qty=pos.closed_qty)
                        logger.info(f"{self.tag} FORCE CLOSE {sym} x{qty} {desc} submitted ({pos.close_order_id}, attempt {pos.fc_attempts}, pricing_method={pm})")
                    pos.eod_pricing_method = pm; pos.eod_quote_bid = bid; pos.eod_quote_ask = ask
                    if pos.trade_id is not None:
                        try: self.db.update_trade(pos.trade_id, _eod.build_eod_exit_telemetry(method=pm, quote_bid=bid, quote_ask=ask))
                        except Exception as e: logger.error(f"{self.tag} {sym}: eod_exit telemetry DB write failed: {e}")
                except Exception as e:
                    # 2026-10-22 CELC/PHM: attempt 1 hit Alpaca 40310000 'insufficient qty available ... held_for_orders' while a
                    # cancelled leg was still propagating (paper OMS 5-7 s); attempt 2 filled both. A self-healing race on
                    # attempt 1 is a WARNING with no Telegram; the same error on attempt >= 2, or any other error, stays ERROR.
                    if pos.fc_attempts == 1 and ('40310000' in str(e) or 'insufficient qty available' in str(e).lower()):
                        logger.warning(f"{self.tag} FORCE CLOSE {sym}: shares still held by a cancelling leg (attempt 1) — retrying in {self.FC_RESUBMIT_S:.0f}s")
                    else:
                        logger.error(f"{self.tag} FORCE CLOSE {sym} FAILED: {e}"); self._notify(f"{self.tag} ERROR force close {sym}: {e}")
            remaining = [s_ for s_, p_ in self.positions.items() if p_.status == 'open']
            if only is None: self._flattened = not remaining
            self._clear_closing_marks()
        if n:
            _flat_msg = (f"{self.tag} flat at {getattr(self, 'flat_minute', self.params.flat_minute) // 60:02d}:"
                         f"{getattr(self, 'flat_minute', self.params.flat_minute) % 60:02d} ET — {n} close order(s) submitted, "
                         f"{len(remaining)} still open, squeeze={self.squeeze_placed}/{self.squeeze_filled}")
            logger.info(_flat_msg); self._notify_trade(_flat_msg)
        return n

    def _client_supports_coid(self, method: str) -> bool:
        import inspect
        try: return 'client_order_id' in inspect.signature(getattr(self.alpaca, method)).parameters
        except (TypeError, ValueError): return False

    def reconcile_pending_exits(self, days: int = 7) -> int:
        """Rows left `exit_pending_verification` (exit price unknown, broker held fewer shares, dead-man flat): read the
        exit orders named in pattern_data from REST and write the truth — closed with P&L when the legs/close sold every
        share, restored to open (order_status 'filled', WARNING only) when the broker STILL HOLDS at least the row's
        remaining open shares, ERROR + Telegram only when the broker holds fewer shares than the row and the exit legs
        do not account for the rest. Without this the kill rails never see those losses — and (2026-09-29 CONI) a
        broker that still held the full position was wrongly declared UNRECONCILED with no broker-qty check at all."""
        path = getattr(self.db, '_trades_path', None)
        if not path: return 0
        try:
            conn = sqlite3.connect(str(path), timeout=10)
            try:
                rows = conn.execute("SELECT id, symbol, shares, fill_price, entry_price, pattern_data, trade_date FROM trades WHERE strategy=? AND order_status='exit_pending_verification' "
                                    "AND trade_date >= date('now', ?)", (self.STRATEGY_NAME, f'-{days} days')).fetchall()
            finally: conn.close()
        except Exception as e:
            logger.error(f"{self.tag} reconcile: DB read failed ({e})"); return 0
        broker: Optional[Dict[str, int]] = None
        try: broker = {p.get('symbol'): int(float(p.get('qty') or 0)) for p in (self.alpaca.get_open_positions() or [])}
        except Exception as e: logger.warning(f"{self.tag} reconcile: broker positions unavailable ({e}) — cannot confirm still-held shares, ERROR path only")
        n = 0
        for tid, sym, shares, fill, entry, pdj, tdate in rows:
            try: pd_ = json.loads(pdj or '{}')
            except Exception: pd_ = {}
            pos = Position(symbol=sym, trade_id=tid, order_id='', shares=int(shares or 0), limit_price=float(entry or 0), stop=0.0, target=0.0, level=0.0,
                           submitted_at=datetime.now(timezone.utc), tp_leg_id=pd_.get('tp_leg_id'), sl_leg_id=pd_.get('sl_leg_id'), close_order_id=pd_.get('close_order_id'),
                           fill_price=fill, pattern_data=dict(pd_), status='open')
            self.positions[sym] = pos                              # _book_leg_fill records through the normal path
            for leg, reason in self._exit_legs(pos):
                if not leg or sym not in self.positions: continue
                leg, st = self._leg_status(pos, leg, reason, rest=True)
                if st and int(st.get('filled_qty') or 0) > 0: self._book_leg_fill(pos, leg, st, reason)
            if sym in self.positions and pos.open_qty > 0:
                self._reconcile_by_broker_sells(pos, tdate)          # stored leg ids stale/cancelled: match the broker's own sells
            if sym in self.positions:
                broker_qty = broker.get(sym, 0) if broker is not None else None
                if broker_qty is not None and pos.open_qty > 0 and broker_qty >= pos.open_qty:
                    try: self.db.update_trade(tid, {'order_status': 'filled'})
                    except Exception as e: logger.error(f"{self.tag} reconcile {sym} ({tdate}): DB restore-to-open failed: {e}")
                    logger.warning(f"{self.tag} reconcile {sym} ({tdate}): broker still holds {broker_qty} sh (>= {pos.open_qty} open) "
                                    f"— restored to open, not unreconciled")
                    n += 1
                else:
                    self.positions.pop(sym)
                    logger.error(f"{self.tag} reconcile {sym} ({tdate}): {pos.closed_qty}/{pos.shares} shares accounted for by its exit orders "
                                f"(broker holds {'unknown' if broker_qty is None else broker_qty}) — still exit_pending_verification, needs a human look")
                    self._notify_trade(f"{self.tag} UNRECONCILED {sym} {tdate}: {pos.closed_qty}/{pos.shares} shares sold by our orders")
            else:
                n += 1
        if rows: logger.info(f"{self.tag} reconcile: {n} of {len(rows)} exit_pending_verification rows resolved")
        return n

    @staticmethod
    def _order_field(o, key):
        """Field `key` of an alpaca-py order object or a dict; enums collapse to their lower-case value."""
        v = o.get(key) if isinstance(o, dict) else getattr(o, key, None)
        return str(getattr(v, 'value', v) or '').lower() if key in ('side', 'order_type', 'type', 'status') else v

    @staticmethod
    def _as_utc(ts) -> Optional[datetime]:
        """A broker timestamp (datetime or ISO string) as an aware UTC datetime; None when absent or unparseable."""
        if not ts: return None
        try:
            d = ts if isinstance(ts, datetime) else datetime.fromisoformat(str(ts).replace('Z', '+00:00'))
            return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
        except Exception:
            return None

    def _reconcile_by_broker_sells(self, pos: Position, tdate: str) -> int:
        """Broker-truth fallback for `reconcile_pending_exits` (2026-10-17 RBRK: a 17-sh OCO's limit leg filled but the
        row held the cancelled 14-sh OCO's ids, so the +$22 exit was invisible and the `unverified_exit` kill rail locked
        the book for a week). Reads the account's CLOSED sell orders in the symbol since the entry fill and books every
        order that actually sold shares (symbol + sell side + filled qty + filled_at >= entry fill - 120 s) up to the row's
        remaining open shares, exit_reason by order type (limit -> 'target', stop/stop_limit -> 'stop_loss', else 'eod').
        ASSUMPTION: the HOD account holds ONLY HOD positions (no owner trades there), so any sell of this symbol after
        the entry fill is ours. Returns shares newly booked; a lookup failure is a WARNING and books nothing.
        TWO WINDOWS (2026-10-18 RBRK rehearsal: 0/17 accounted): Alpaca's `GetOrdersRequest(after=)` filters on the ORDER's
        submitted_at, never filled_at, and the row's `filled_at` is the ENGINE's booking time of the entry, which comes
        AFTER the replacement OCO was submitted (16:50:38.100 vs 16:50:38.151) — `after=since` returned []. So the broker
        query is a wide net (`after = since - 30 min`) and the meaning lives in the in-code filter: the SELL's own
        filled_at must be >= since - 120 s (tolerance for a fast stop-out between the real fill and the engine booking it)."""
        sym = pos.symbol
        entry_ts = None
        try:
            conn = sqlite3.connect(str(self.db._trades_path), timeout=10)
            try: r = conn.execute("SELECT filled_at FROM trades WHERE id=?", (pos.trade_id,)).fetchone()
            finally: conn.close()
            entry_ts = self._as_utc(r[0]) if r else None
        except Exception: entry_ts = None                                  # no filled_at column / unreadable: fall back to the trade date
        since = entry_ts or datetime.strptime(str(tdate)[:10], '%Y-%m-%d').replace(tzinfo=ZoneInfo('America/New_York')).astimezone(timezone.utc)
        try:
            from alpaca.trading.enums import QueryOrderStatus
            from alpaca.trading.requests import GetOrdersRequest
            orders = self.alpaca.trading_client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.CLOSED, symbols=[sym], after=since - timedelta(minutes=30), limit=500))
        except Exception as e:
            logger.warning(f"{self.tag} reconcile {sym} ({tdate}): broker sell-order lookup failed ({e}) — cannot match exit fills by symbol/side/qty/time")
            return 0
        cands = []; n_sells = 0
        for o in orders or []:
            if self._order_field(o, 'side') != 'sell': continue
            n_sells += 1
            try: fq = int(float(self._order_field(o, 'filled_qty') or 0)); px = float(self._order_field(o, 'filled_avg_price') or 0)
            except (TypeError, ValueError): continue
            fts = self._as_utc(self._order_field(o, 'filled_at'))
            oid = str(self._order_field(o, 'id') or '')
            if fq <= 0 or px <= 0 or not oid or oid in pos.leg_booked or (fts is not None and fts < since - timedelta(seconds=120)): continue
            otype = self._order_field(o, 'order_type') or self._order_field(o, 'type')
            reason = 'target' if otype == 'limit' else ('stop_loss' if otype in ('stop', 'stop_limit') else 'eod')
            cands.append((fts or datetime.max.replace(tzinfo=timezone.utc), oid, fq, px, reason))
        logger.debug(f"{self.tag} reconcile {sym} ({tdate}): broker returned {len(orders or [])} closed orders, {n_sells} sells, {len(cands)} candidates (since={since.isoformat()})")
        booked = 0
        for _, oid, fq, px, reason in sorted(cands):
            if booked + fq > pos.open_qty or pos.symbol not in self.positions: continue
            logger.warning(f"{self.tag} reconcile {sym} ({tdate}): stored leg ids did not show the exit — matched broker sell {oid} "
                           f"{fq} sh @ {px:.2f} ({reason}) by symbol/side/qty/time")
            booked += self._book_leg_fill(pos, oid, {'filled_qty': fq, 'filled_avg_price': px}, reason)
        return booked

    # ------------------------------------------------------------------ rails / caps
    def _realized_pnl(self, since: str) -> float:
        path = getattr(self.db, '_trades_path', None)
        if not path:
            logger.warning(f"{self.tag} realized-pnl: db has no _trades_path — FAIL CLOSED"); return -1e9
        try:
            conn = sqlite3.connect(str(path), timeout=10)
            try:
                v = conn.execute("SELECT COALESCE(SUM(pnl),0) FROM trades WHERE strategy=? AND trade_date>=?", (self.STRATEGY_NAME, since)).fetchone()[0]
            finally: conn.close()
            return float(v or 0.0)
        except Exception as e:
            logger.error(f"{self.tag} realized-pnl query failed ({e}) — FAIL CLOSED"); return -1e9

    def _unverified_exits(self, days: int = 7) -> int:
        path = getattr(self.db, '_trades_path', None)
        if not path: return 1
        try:
            conn = sqlite3.connect(str(path), timeout=10)
            try:
                return int(conn.execute("SELECT COUNT(*) FROM trades WHERE strategy=? AND order_status='exit_pending_verification' AND trade_date >= date('now', ?)",
                                        (self.STRATEGY_NAME, f'-{days} days')).fetchone()[0])
            finally: conn.close()
        except Exception as e:
            logger.error(f"{self.tag} unverified-exit query failed ({e}) — FAIL CLOSED"); return 1

    def _kill_rails_blocked(self) -> Optional[str]:
        now = self._et_now(); today = now.strftime('%Y-%m-%d'); week = (now - timedelta(days=now.weekday())).strftime('%Y-%m-%d')
        if self._unverified_exits() > 0: return 'unverified_exit'      # a loss the rails cannot see = no new risk until it is written
        if self._realized_pnl(week) <= self.weekly_kill_usd: return 'weekly_kill'
        if self._realized_pnl(today) <= self.daily_kill_usd: return 'daily_kill'
        return None

    _DEAD = _TERMINAL + ('time_stop_canceled',)            # every no-fill status: never a day slot

    def _db_symbols_today(self, include_dead: bool = False) -> set:
        """Symbols with a hod_break row today: non-dead rows (open, closed, pending) feed the per-day cap; with
        `include_dead` every row (no-fills too) feeds once-per-symbol. Restart-safe. Empty set (memory only) on DB failure."""
        today = self.session_date or self._et_now().strftime('%Y-%m-%d'); path = getattr(self.db, '_trades_path', None)
        if not path: return set()
        try:
            conn = sqlite3.connect(str(path), timeout=10)
            try:
                if include_dead:
                    rows = conn.execute("SELECT DISTINCT symbol FROM trades WHERE strategy=? AND trade_date=?", (self.STRATEGY_NAME, today)).fetchall()
                else:
                    rows = conn.execute("SELECT DISTINCT symbol FROM trades WHERE strategy=? AND trade_date=? AND COALESCE(order_status,'') NOT IN (%s)"
                                        % ','.join('?' * len(self._DEAD)), (self.STRATEGY_NAME, today, *self._DEAD)).fetchall()
            finally: conn.close()
            return {r[0] for r in rows}
        except Exception as e:
            logger.warning(f"{self.tag} symbols-today DB query failed ({e}) — using memory only"); return set()

    def _entered_today_count(self) -> int:
        db_syms = self._db_symbols_today(); self.entered_today |= db_syms
        return len(self.entered_today)

    # ------------------------------------------------------------------ restart
    def sync_positions(self) -> int:
        """Rebuild pending/open positions from the trades DB for today (restart-safe)."""
        self._roll_session(); today = self.session_date; n = 0
        try: rows = self.db.get_open_trades(today, strategy=self.STRATEGY_NAME)
        except Exception as e:
            logger.error(f"{self.tag} sync_positions: DB read failed ({e})"); return 0
        broker: Optional[Dict[str, int]] = None
        try: broker = {p.get('symbol'): int(float(p.get('qty') or 0)) for p in (self.alpaca.get_open_positions() or [])}
        except Exception as e: logger.warning(f"{self.tag} sync_positions: broker positions unavailable ({e}) — DB rows trusted as-is")
        for r in rows:
            sym = r['symbol']; pd_ = {}
            try: pd_ = json.loads(r.get('pattern_data') or '{}')
            except Exception: pass
            pos = Position(symbol=sym, trade_id=r.get('id'), order_id=str(r.get('order_id') or ''), shares=int(r.get('shares') or 0), limit_price=float(r.get('entry_price') or 0),
                           stop=float(r.get('stop_loss_price') or 0), target=float(r.get('take_profit_price') or 0), level=float(pd_.get('level') or 0),
                           submitted_at=datetime.now(timezone.utc) - timedelta(seconds=self.order_timeout_s),   # a restored pending order is past its window: the next poll cancels-or-confirms it
                           tp_leg_id=pd_.get('tp_leg_id'), sl_leg_id=pd_.get('sl_leg_id'), fill_price=r.get('fill_price'),
                           client_order_id=pd_.get('client_order_id'), pattern_data=dict(pd_), close_order_id=pd_.get('close_order_id'),
                           closed_qty=int(pd_.get('closed_qty') or 0), closed_notional=float(pd_.get('closed_notional') or 0.0))
            if pos.close_order_id and pd_.get('close_submitted_at'):
                try: pos.close_submitted_at = datetime.fromisoformat(pd_['close_submitted_at'])
                except Exception: pos.close_submitted_at = None
            status = r.get('order_status')
            if status == 'pending_new':
                pos.status = 'pending'
            elif status in _OPEN_STATUSES:
                pos.status = 'open'
                if broker is not None and broker.get(sym, 0) > pos.open_qty and pos.closed_qty == 0:
                    logger.warning(f"{self.tag} sync: {sym} DB row holds {pos.shares} sh but the broker holds {broker[sym]} — "
                                    f"registry rehydrated at the broker's qty (2026-10-02 NEBX/COHX)")
                    pos.shares = broker[sym]
                    try: self.db.update_trade(r['id'], {'shares': pos.shares, 'filled_qty': pos.shares})
                    except Exception as e: logger.error(f"{self.tag} sync: {sym} DB qty correction failed: {e}")
                if broker is not None and broker.get(sym, 0) < pos.open_qty:
                    acct = self._account_number_cached() or ('paper' if getattr(self.alpaca, 'is_paper', True) else 'live')
                    logger.warning(f"{self.tag} sync: {sym} open in DB ({r.get('shares')} sh) but broker holds {broker.get(sym, 0)} "
                                    f"on account {acct} — exit pending verification")
                    try: self.db.update_trade(r['id'], {'order_status': 'exit_pending_verification'})
                    except Exception: pass
                    continue
                if not pos.tp_leg_id and not pos.sl_leg_id:
                    # Restored open with no broker-side exit legs (an adopted position, or a fill whose OCO
                    # placement failed): nothing at the broker protects this row. Register a StopMonitor watch
                    # exactly as `_adopt_unregistered_positions_on_boot` does — else a restart silently drops
                    # the stop. Watch `pos.open_qty` (shares minus already-closed partials), not raw shares.
                    acct = self._account_number_cached() or ('paper' if getattr(self.alpaca, 'is_paper', True) else 'live')
                    if self.stop_monitor is None or not pos.stop:
                        why = 'no StopMonitor' if self.stop_monitor is None else f'no stop price ({pos.stop})'
                        logger.error(f"{self.tag} sync: {sym} restored UNMANAGED — no broker exit legs and {why} "
                                        f"to watch it (account {acct})")
                        self._notify(f"{self.tag} ERROR {sym} restored UNMANAGED — no exit legs, no stop watch (account {acct})")
                    else:
                        try:
                            self.stop_monitor.add_watch(symbol=sym, stop_price=pos.stop, shares=pos.open_qty, tp_leg_id='', sl_leg_id='',
                                                        trade_db_id=pos.trade_id, entry_price=pos.limit_price, risk_per_share=pos.limit_price - pos.stop,
                                                        strategy=self.STRATEGY_NAME)
                            logger.warning(f"{self.tag} sync: {sym} restored without broker exit legs — StopMonitor manages the stop (account {acct})")
                        except Exception as e:
                            logger.error(f"{self.tag} sync: {sym} restored UNMANAGED — StopMonitor.add_watch failed: {e}")
                            self._notify(f"{self.tag} ERROR {sym} restored UNMANAGED — add_watch failed: {e}")
            else:
                continue
            self.positions[sym] = pos; self.entered_today.add(sym); self.seen_today.add(sym); n += 1
        n += self._adopt_prior_day_open_rows(today, broker)
        self.seen_today |= self._db_symbols_today(include_dead=True); self.entered_today |= self._db_symbols_today()
        logger.info(f"{self.tag} sync_positions: {n} position(s) rehydrated for {today}")
        try: self.reconcile_pending_exits()
        except Exception as e: logger.error(f"{self.tag} reconcile_pending_exits failed: {e}")
        return n

    CARRY_ADOPT_DAYS = 7

    def _adopt_prior_day_open_rows(self, today: str, broker: Optional[Dict[str, int]]) -> int:
        """Boot adoption ACROSS DAYS (2026-10-17 QCMU: 63 sh bought 10/15, the 17:02 restart rehydrated nothing because
        `sync_positions` loads only today's rows, and the weekend position sat with no exit order). Any
        `strategy=<this book>` row from the last CARRY_ADOPT_DAYS days that is still open ('filled'/'partially_filled',
        no exit price) is handled here:
          * the broker still holds the symbol -> ADOPTED: registered in `self.positions` at min(row shares - sold,
            broker qty) (never the broker's total), the stale safety-net legs are cancelled/settled, a fresh safety-net
            OCO is placed and its leg ids persisted, a StopMonitor watch is added; WARNING + `_notify` (ungated);
          * the broker no longer holds it -> row set to `exit_pending_verification` so `reconcile_pending_exits`
            (broker-truth sell matching) books the real exit.
        ASSUMPTION: the HOD paper account holds ONLY HOD positions (no owner trades on it), so a carried HOD row whose
        symbol the account still holds is ours. Rows already in the registry (today's) are skipped. Returns adopted n."""
        if broker is None:
            logger.warning(f"{self.tag} carry-over adoption skipped: broker positions unavailable")
            return 0
        try:
            start = (datetime.strptime(today, '%Y-%m-%d') - timedelta(days=self.CARRY_ADOPT_DAYS)).strftime('%Y-%m-%d')
            rows = [r for r in self.db.get_open_trades_between(start, today, self.STRATEGY_NAME) if r.get('order_status') in ('filled', 'partially_filled')]
        except Exception as e:
            logger.error(f"{self.tag} carry-over adoption: DB read failed ({e}) — a prior-day open position would stay UNMANAGED"); return 0
        n = 0
        for r in rows:
            sym = r['symbol']; tid = r.get('id')
            if sym in self.positions: continue
            if broker.get(sym, 0) <= 0:
                logger.warning(f"{self.tag} carry-over: {sym} row {tid} ({r.get('trade_date')}) is open in the DB but the broker holds none — exit pending verification")
                try: self.db.update_trade(tid, {'order_status': 'exit_pending_verification'})
                except Exception as e: logger.error(f"{self.tag} carry-over: {sym} row {tid} status update failed: {e}")
                continue
            try: pd_ = json.loads(r.get('pattern_data') or '{}')
            except Exception: pd_ = {}
            pos = Position(symbol=sym, trade_id=tid, order_id=str(r.get('order_id') or ''), shares=int(r.get('shares') or 0), limit_price=float(r.get('entry_price') or 0),
                           stop=float(r.get('stop_loss_price') or 0), target=float(r.get('take_profit_price') or 0), level=float(pd_.get('level') or 0),
                           submitted_at=datetime.now(timezone.utc), tp_leg_id='', sl_leg_id='', fill_price=r.get('fill_price'), filled_at=datetime.now(timezone.utc),
                           status='open', client_order_id=pd_.get('client_order_id'), pattern_data=dict(pd_),
                           closed_qty=int(pd_.get('closed_qty') or 0), closed_notional=float(pd_.get('closed_notional') or 0.0))
            pos.shares = min(pos.shares, pos.closed_qty + broker[sym])      # never more than the broker holds
            pos.overnight_from = str(r.get('trade_date') or '') or None
            sold = self._cancel_and_settle_safety_net(sym, (pd_.get('tp_leg_id'), pd_.get('sl_leg_id')))
            if sold:
                self.positions[sym] = pos; pos.tp_leg_id = pd_.get('tp_leg_id'); pos.sl_leg_id = pd_.get('sl_leg_id')
                lid, st, reason = sold
                logger.warning(f"{self.tag} carry-over: {sym} row {tid} had a safety-net {reason} leg that SOLD {st.get('filled_qty')} sh — booking it")
                self._book_leg_fill(pos, lid, st, reason)
                continue
            if pos.stop <= 0 or pos.open_qty <= 0:
                logger.error(f"{self.tag} carry-over: {sym} row {tid} has no usable stop ({pos.stop}) / open qty ({pos.open_qty}) — NOT adopted, position UNMANAGED")
                self._notify(f"{self.tag} ERROR {sym} carried position row {tid} cannot be adopted (stop {pos.stop}, open {pos.open_qty}) — UNMANAGED")
                continue
            target = pos.target if pos.target > 0 else round((pos.fill_price or pos.limit_price) + self.params.target_r * ((pos.fill_price or pos.limit_price) - pos.stop), 2)
            pos.target = target
            tp_id, sl_id = self._place_safety_net(sym, pos.open_qty, target, round(pos.stop * (1.0 - self.SAFETY_NET_PCT), 2))
            pos.tp_leg_id, pos.sl_leg_id = tp_id, sl_id
            self.positions[sym] = pos; self.seen_today.add(sym)
            self._update_pattern_data(pos, tp_leg_id=tp_id, sl_leg_id=sl_id, carried_adopted_on=today)
            if self.stop_monitor is not None:
                try:
                    self.stop_monitor.add_watch(symbol=sym, stop_price=pos.stop, shares=pos.open_qty, tp_leg_id=tp_id, sl_leg_id=sl_id, trade_db_id=tid,
                                                entry_price=pos.fill_price or pos.limit_price, risk_per_share=(pos.fill_price or pos.limit_price) - pos.stop, strategy=self.STRATEGY_NAME)
                except Exception as e:
                    logger.error(f"{self.tag} carry-over: {sym} StopMonitor.add_watch failed — UNMANAGED by the monitor: {e}")
                    self._notify(f"{self.tag} ERROR add_watch {sym} — carried position UNMANAGED: {e}")
            logger.warning(f"{self.tag} carry-over: ADOPTED {sym} row {tid} ({r.get('trade_date')}) {pos.open_qty} sh — broker still holds it; safety-net OCO re-placed (tp {tp_id or 'none'} sl {sl_id or 'none'})")
            self._notify(f"{self.tag} ADOPTED carried-over {sym} {pos.open_qty} sh (row {tid}, {r.get('trade_date')}): safety net re-placed")
            logger.warning(f"{self.tag} {sym}: overnight leftover from {pos.overnight_from} — closing at the open")
            n += 1
        return n

    OVERNIGHT_CLOSE_MINUTE = 9 * 60 + 31      # first eligible tick for a carried-over leftover (09:31 ET)

    def _close_overnight_leftovers(self) -> int:
        """Force-close, at the first tick >= 09:31 ET, every open position adopted from a PRIOR session (AXSM 11/11 sat
        overnight). Same market-ladder close as 15:55; StopMonitor keeps it covered until the sell is in. Returns orders sent."""
        if self._minute_of_day() < self.OVERNIGHT_CLOSE_MINUTE: return 0
        today = self.session_date or self._et_now().strftime('%Y-%m-%d')
        with self._lock:
            syms = {s_ for s_, p_ in self.positions.items() if p_.status == 'open' and p_.overnight_from and p_.overnight_from < today}
        return self.force_close_all(only=syms) if syms else 0

    # ------------------------------------------------------------------ notify
    def _notify(self, msg: str) -> None:
        """Send a Telegram message. Thread-safe and loop-agnostic: the WS
        print-watch thread (_on_trade_print) already has an asyncio loop
        running when it calls this, so asyncio.run()/run_until_complete()
        would raise 'cannot be called from a running event loop'. Detect
        that case and hand the coroutine to the running loop via
        run_coroutine_threadsafe instead (fire-and-forget, matches the
        StopMonitor/order_stream pattern); otherwise fall back to
        asyncio.run() as before. Never raises; failure logs at most once/min.
        """
        if not self.notifier: return
        try:
            send = getattr(self.notifier, 'send_message', None)
            if send is None: return
            import asyncio
            res = send(msg)
            if asyncio.iscoroutine(res):
                try:
                    running_loop = asyncio.get_running_loop()
                except RuntimeError:
                    running_loop = None
                if running_loop is not None:
                    asyncio.run_coroutine_threadsafe(res, running_loop)
                else:
                    asyncio.run(res)
        except Exception as e:
            now = time.time()
            if now - self._last_notify_warn >= 60:
                logger.warning(f"{self.tag} Telegram notify FAILED ({e}): {msg[:80]}")
                self._last_notify_warn = now

    def _notify_trade(self, msg: str) -> None:
        """Routine per-trade Telegram line (arm/fill/partial/exit/adoption notice/reconcile INFO) -- gated by
        hod_break.telegram_per_trade (default False, 2026-10-01 owner ask: EOD-only Telegram; the daily report
        from scripts/eod_report.py already carries the HOD book line). The caller's own logger call runs
        unconditionally either way -- only the Telegram line is gated here. ERROR-level, kill-rail/day-kill
        (_notify_once) and UNMANAGED/UNPROTECTED alerts call self._notify directly and are NEVER gated."""
        if self.telegram_per_trade:
            self._notify(msg)

    def _notify_once(self, key: str, msg: str) -> None:
        if key in self._kill_notified: return
        self._kill_notified.add(key); logger.warning(msg); self._notify(msg)
