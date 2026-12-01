"""EOD report sections for the paper books and the paper->live promotion gates (spec 2026-10-03).

Three sections, each a list of text lines, each a pure function of its inputs (IO lives in the thin
`*_section` wrappers and in the injectable loaders), so the verdicts are deterministic code:

* `sleeve_section`          MOM  - momentum sleeve paper account: P&L, rotation vs the independent BT top-20,
                            broker/state reconcile, completeness.
* `orb_paper_parity_section` ORB paper account vs the nightly BT book (picks, fills, P&L, defects).
* `promotion_section`       pre-committed GO / HOLD gates, with the rule in brackets; counters persist in
                            logs/promotion_state.json (idempotent per date).

Every missing input is an explicit `NO-DATA (<why>)` line plus a WARNING, never a blank. Nothing here places
orders, sends Telegram or touches config.
"""
from __future__ import annotations

import contextlib
import csv
import io
import datetime as dt
import glob
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

log = logging.getLogger("eod_sections")

SLEEVE_START_DATE = "2026-09-29"
SLEEVE_START_EQUITY = 20000.0
SLEEVE_N = 20
SLEEVE_SLIP_MAX_BP = 20.0
SLEEVE_CLEAN_NEEDED = 2
ORB_ENTRY_TOL_BP = 30.0
ORB_CLEAN_NEEDED = 5
RAMP_MIN_DAYS = 20
RAMP_STEP_USD = 10000
REVIEW_FIX_FILES = ("docs/review_20261003/FIX_A_result.md", "docs/review_20261003/FIX_C_result.md")
TRADES_DB = ROOT / "data" / "trades.db"
HOD_PAPER_SINCE = "2026-09-29"      # first paper-account HOD fill (owner 9/28 routed HOD to its own paper account)
PROMOTION_PREFIX = "PROMOTION"

LEDGER = ROOT / "logs" / "momentum_sleeve_ledger.csv"
WEEKLY = ROOT / "logs" / "momentum_sleeve_weekly.csv"
SHADOW_GATE = ROOT / "logs" / "momentum_sleeve_shadow_gate.csv"
SLEEVE_LOG_GLOB = str(ROOT / "logs" / "momentum_sleeve*.log")
SESSION_ARCHIVE = ROOT / "logs" / "session_archive"
PROMOTION_STATE = Path(os.environ.get("ONEMIL_PROMOTION_STATE") or ROOT / "logs" / "promotion_state.json")


def no_data(label: str, why: str) -> str:
    """`<label>: NO-DATA (<why>)` and a WARNING - the single place a missing input is rendered."""
    log.warning("%s: NO-DATA (%s)", label, why)
    return f"{label}: NO-DATA ({why})"


def read_csv_rows(path) -> List[Dict]:
    """Rows of a csv as dicts; [] with a WARNING when the file is missing or unreadable."""
    try:
        with open(path, newline="") as f:
            return list(csv.DictReader(f))
    except OSError as e:
        log.warning("csv unavailable %s: %s", path, e)
        return []


def next_monday(day: str) -> str:
    """The first Monday strictly after `day` (ISO string)."""
    d = dt.date.fromisoformat(day) + dt.timedelta(days=1)
    while d.weekday() != 0:
        d += dt.timedelta(days=1)
    return d.isoformat()


# ---------------------------------------------------------------- sleeve (MOM)
def sleeve_pnl_line(weekly: List[Dict], day: str, peak_hint: float = SLEEVE_START_EQUITY) -> str:
    """`MOM P&L: day | week | since start (equity, start) | DD from peak` from the weekly equity marks.

    The mark of a date is its LAST weekly row; day P&L = that mark minus the last mark of the previous date
    (the start equity if none); week P&L = minus the last mark before this ISO week's Monday."""
    marks: Dict[str, float] = {}
    for r in weekly:
        try:
            marks[r["date"]] = float(r["equity"])
        except (KeyError, ValueError, TypeError):
            log.warning("weekly row unreadable: %r", r)
    if day not in marks:
        return no_data("MOM P&L", f"no equity mark for {day} in the weekly ledger")
    d = dt.date.fromisoformat(day)
    monday = (d - dt.timedelta(days=d.weekday())).isoformat()
    prior = [k for k in marks if k < day]
    before_week = [k for k in marks if k < monday]
    eq = marks[day]
    day_base = marks[max(prior)] if prior else SLEEVE_START_EQUITY
    week_base = marks[max(before_week)] if before_week else SLEEVE_START_EQUITY
    peak = max([peak_hint] + [v for k, v in marks.items() if k <= day])
    dd = (peak - eq) / peak * 100 if peak else 0.0
    return (f"MOM P&L: day ${eq - day_base:+,.0f} | week ${eq - week_base:+,.0f} | since {SLEEVE_START_DATE} "
            f"${eq - SLEEVE_START_EQUITY:+,.0f} (equity ${eq:,.0f}, start ${SLEEVE_START_EQUITY:,.0f}) | "
            f"DD from peak {dd:.1f} %")


def history_period(today: Optional[dt.date] = None, start: str = SLEEVE_START_DATE) -> str:
    """Alpaca portfolio-history period that reaches back to BEFORE ``start`` (the start-of-day base the since-start
    P&L needs): months since ``start`` + 1, `1A` from a year on.  A fixed `1M` lost the base after 30 days and the
    line printed `since ... n/a`."""
    today = today or dt.date.today()
    months = (today - dt.date.fromisoformat(start)).days // 30 + 2
    return "1A" if months >= 12 else f"{months}M"


def mom_history(client, period: Optional[str] = None) -> Optional[List[Dict]]:
    """The MOM paper account's daily portfolio history (reuses hourly_summary.fetch_history, read-only), long
    enough to cover the sleeve start (``history_period``); None with a WARNING on any failure or an empty history."""
    try:
        from hourly_summary import fetch_history
        hist = fetch_history(client, period=period or history_period())
    except Exception as e:  # noqa: BLE001
        log.warning("MOM portfolio history failed: %s", e)
        return None
    if not hist:
        log.warning("MOM portfolio history is empty")
        return None
    return hist


def broker_sleeve_pnl_line(history: List[Dict], day: str, live_equity: Optional[float] = None,
                           ledger_mark: Optional[float] = None) -> List[str]:
    """`MOM P&L` computed from the MOM account's own daily history (the ledger marks only rotation days).

    Session equity = the bar equity keyed by hourly_summary.session_date(stamp). Day P&L = equity(day) -
    equity(previous session); week = minus the last session before this ISO week's Monday; since start =
    minus the last session before SLEEVE_START_DATE (the start-of-day base). Cash outside the slice is
    constant, so the deltas are slice P&L; DD is on the slice equity (SLEEVE_START_EQUITY + since-start P&L).
    `live_equity` stands in for a day not yet in the history (the bar appears with the next UTC date).
    Returns [pnl_line] plus a ledger cross-check line when `ledger_mark` (slice equity) is given."""
    from hourly_summary import session_date
    sess = {session_date(b["stamp"]).isoformat(): float(b["equity"]) for b in history}
    if day not in sess:
        if live_equity is not None and (not sess or day > max(sess)):
            log.warning("MOM history has no bar for %s - using the live account equity", day)
            sess[day] = float(live_equity)
        else:
            return [no_data("MOM P&L", f"no portfolio-history bar for {day}")]
    d = dt.date.fromisoformat(day)
    monday = (d - dt.timedelta(days=d.weekday())).isoformat()
    eq = sess[day]

    def base(before: str) -> Optional[float]:
        prior = [k for k in sess if k < before]
        return sess[max(prior)] if prior else None

    day_b, week_b, start_b = base(day), base(monday), base(SLEEVE_START_DATE)
    fmt = lambda b: f"${eq - b:+,.2f}" if b is not None else "n/a"  # noqa: E731
    dd = "n/a"
    if start_b is not None:
        slice_eq = [SLEEVE_START_EQUITY + v - start_b for k, v in sess.items() if SLEEVE_START_DATE <= k <= day]
        peak = max([SLEEVE_START_EQUITY] + slice_eq)
        dd = f"{(peak - slice_eq[-1]) / peak * 100:.1f} %" if slice_eq else "n/a"
    slice_now = SLEEVE_START_EQUITY + eq - start_b if start_b is not None else None
    eq_txt = f" (slice equity ${slice_now:,.0f}, start ${SLEEVE_START_EQUITY:,.0f})" if slice_now is not None else ""
    lines = [f"MOM P&L: day {fmt(day_b)} | week {fmt(week_b)} | since {SLEEVE_START_DATE} {fmt(start_b)}{eq_txt} | "
             f"DD from peak {dd} [broker history]"]
    if ledger_mark is not None and slice_now is not None:
        diff = ledger_mark - slice_now
        lines.append(f"MOM P&L cross-check: ledger mark ${ledger_mark:,.2f} vs broker slice ${slice_now:,.2f} | "
                     + (f"DIFF ${diff:+,.2f} > $20" if abs(diff) > 20 else "OK"))
    return lines


def sleeve_pnl_lines(client, day: str, weekly_path) -> List[str]:
    """MOM P&L from the broker history (primary), the weekly ledger mark as cross-check or, with the broker
    unreachable, as a WARNING-ed fallback; NO-DATA (<why>) when neither exists."""
    weekly = read_csv_rows(weekly_path) if os.path.exists(weekly_path) else []
    mark = next((float(r["equity"]) for r in reversed(weekly) if r.get("date") == day and r.get("equity")), None)
    hist = mom_history(client) if client is not None else None
    if hist is not None:
        live_eq = None
        try:
            live_eq = float(client.trading_client.get_account().equity)
        except Exception as e:  # noqa: BLE001
            log.warning("MOM account equity unavailable: %s", e)
        return broker_sleeve_pnl_line(hist, day, live_eq, mark)
    why = "MOM broker history unavailable" if client is not None else "MOM client unavailable"
    if mark is not None:
        log.warning("MOM P&L: %s - falling back to the weekly ledger mark", why)
        return [sleeve_pnl_line(weekly, day)]
    return [no_data("MOM P&L", f"{why}; no ledger mark for {day} in {Path(weekly_path).name}")]


def rotation_stats(ledger: List[Dict], day: str) -> Optional[Dict]:
    """Fills of `day` from the sleeve ledger: names, count, slip mean/max (bp, absolute max) and size label.
    None when the ledger has no row for the day (non-rotation day)."""
    rows = [r for r in ledger if r.get("date") == day]
    if not rows:
        return None
    slips = []
    for r in rows:
        try:
            slips.append(float(r["slip_bps_vs_open"]))
        except (KeyError, ValueError, TypeError):
            log.warning("ledger row without slip: %r", r.get("symbol"))
    size = next((r.get("size_pct") for r in rows if r.get("size_pct")), "")
    return {"names": sorted({r["symbol"] for r in rows}), "n": len(rows),
            "slip_mean": sum(slips) / len(slips) if slips else None,
            "slip_max": max((abs(s) for s in slips), default=None),
            "size": f"{float(size):.0f}%" if size else "n/a"}


FORCE_TAG_RE = re.compile(r"-f\d{6}$")
SCHEDULE_WINDOW_UTC = ("13:40", "15:00")


def is_scheduled_rotation(day: str, ledger: List[Dict], log_texts: Sequence[str]) -> Tuple[bool, str]:
    """A rotation counts only when scheduled: `day` is a Monday, no ledger order id of that day carries the
    force tag (`-f<HHMMSS>`), and a sleeve log line of the day is stamped 13:40-15:00 UTC (the run started in
    the window). Returns (scheduled, why-not)."""
    if dt.date.fromisoformat(day).weekday() != 0:
        return False, "not a Monday"
    if any(FORCE_TAG_RE.search(r.get("client_order_id", "")) for r in ledger if r.get("date") == day):
        return False, "force-tagged order ids"
    stamps = [m.group(1) for t in log_texts for ln in t.splitlines() if ln.startswith(day)
              for m in [re.match(r"\S+ (\d\d:\d\d)", ln)] if m]
    if not any(SCHEDULE_WINDOW_UTC[0] <= h <= SCHEDULE_WINDOW_UTC[1] for h in stamps):
        return False, "no log line in the 13:40-15:00 UTC window"
    return True, ""


def bt_top20(day: str, panel_loader: Optional[Callable] = None, assets_loader: Optional[Callable] = None
             ) -> Tuple[Optional[List[str]], str]:
    """INDEPENDENT recomputation of the sleeve's top-20 for the rotation `day`: the latest cached panel
    strictly before `day` (asof), `eligible_universe(guard on)` + `risk_adjusted_momentum` + `select_top` -
    the functions the recon fixtures test. Returns (names, asof) or (None, why)."""
    import pandas as pd
    from trading import momentum_sleeve as ms
    import momentum_sleeve as sc
    asofs = sorted(p for p in glob.glob(os.path.join(sc.DATA_DIR, "daily_*.parquet")))
    cands = [re.search(r"daily_(\d{8})", p).group(1) for p in asofs]
    cands = [f"{c[:4]}-{c[4:6]}-{c[6:]}" for c in cands if f"{c[:4]}-{c[4:6]}-{c[6:]}" < day]
    if not cands:
        return None, f"no panel cache dated before {day}"
    asof = dt.date.fromisoformat(cands[-1])
    try:
        panel = (panel_loader or (lambda a: pd.read_parquet(sc.cache_file(a))))(asof)
        assets = (assets_loader or (lambda: None))()
        if assets is None:
            return None, "assets listing unavailable (broker read failed)"
        feat = ms.risk_adjusted_momentum(panel, asof)
        elig = [s for s in ms.eligible_universe(panel, asof, assets) if s != "SPY"]
        return ms.select_top(feat.loc[elig, "signal"], SLEEVE_N), str(asof)
    except Exception as e:  # noqa: BLE001
        log.warning("bt_top20 failed: %s", e)
        return None, f"recompute failed: {e}"


def rotation_line(day: str, stats: Dict, picks: Sequence[str], bt: Optional[Sequence[str]], bt_why: str,
                  gate: str, missing: int = 0) -> Tuple[str, bool]:
    """`MOM rotation <day>: picks n/20 = BT top-20 (diff) | fills | slip | size | gate` and whether picks == BT."""
    if bt is None:
        pk = f"picks {len(picks)}/{SLEEVE_N} BT top-20 NO-DATA ({bt_why})"
        same = False
    else:
        plus, minus = sorted(set(picks) - set(bt)), sorted(set(bt) - set(picks))
        same = not plus and not minus
        inter = len(set(picks) & set(bt))
        pk = (f"picks {inter}/{SLEEVE_N} = BT top-20"
              + ("" if same else f" (diff: {' '.join('+' + s for s in plus)} {' '.join('-' + s for s in minus)})"))
    n = len(stats["names"])
    slip = (f"slip mean {stats['slip_mean']:.1f} bp (max {stats['slip_max']:.1f})"
            if stats["slip_mean"] is not None else "slip NO-DATA (no slip in ledger)")
    return (f"MOM rotation {day}: {pk} | fills {n}/{n + missing} | {slip} | size {stats['size']} | {gate}", same)


def reconcile_line(broker: Optional[Dict[str, Tuple[float, float]]], state_pos: Dict[str, float],
                   state_prices: Dict[str, float]) -> Tuple[str, Optional[bool]]:
    """`MOM reconcile: broker n names $x vs state n names $x | OK|MISMATCH ...`.

    `broker` = {symbol: (qty, market_value)}; MISMATCH when the name sets differ, a quantity differs by more than
    0.1 %, or the dollar totals differ by more than 1 %. None broker = NO-DATA (verdict None)."""
    if broker is None:
        return no_data("MOM reconcile", "broker positions unavailable"), None
    st = {s: q for s, q in state_pos.items() if q and q > 1e-6}
    st_usd = sum(q * state_prices.get(s, 0.0) for s, q in st.items())
    b_usd = sum(mv for _, mv in broker.values())
    problems = [f"name {s}" for s in sorted(set(st) ^ set(broker))]
    for s in sorted(set(st) & set(broker)):
        bq = broker[s][0]
        if abs(bq - st[s]) > 1e-3 * max(abs(bq), 1e-9):
            problems.append(f"qty {s} broker {bq:.4f} state {st[s]:.4f}")
    if st_usd and abs(b_usd - st_usd) / st_usd > 0.01:
        problems.append(f"$ differs {abs(b_usd - st_usd):,.0f}")
    verdict = "OK" if not problems else "MISMATCH " + "; ".join(problems[:6])
    return (f"MOM reconcile: broker {len(broker)} names ${b_usd:,.0f} vs state {len(st)} names ${st_usd:,.0f} | "
            f"{verdict}", not problems)


def completeness_from_logs(log_texts: Sequence[str], day: str) -> Dict:
    """Parse the sleeve logs of `day`: last `COMPLETENESS: requested R symbols ... LOST n`, liquid ratio when the
    line carries it, and whether a `MOM REFUSED` / `REFUSED` line exists. Returns {} when no COMPLETENESS line."""
    out: Dict = {"refused": False}
    pat = re.compile(r"COMPLETENESS: requested (\d+) symbols.*?LOST (\d+)(?:.*?liquid[^0-9]*(\d+(?:\.\d+)?)\s*%)?")
    for text in log_texts:
        for ln in text.splitlines():
            if not ln.startswith(day) and not ln.startswith("COMPLETENESS"):
                continue
            if "REFUSED" in ln:
                out["refused"] = True
            m = pat.search(ln)
            if m:
                out.update(requested=int(m.group(1)), lost=int(m.group(2)),
                           liquid=float(m.group(3)) if m.group(3) else None)
    return out if "requested" in out or out["refused"] else {}


def completeness_line(info: Dict) -> Tuple[str, Optional[bool]]:
    """`MOM completeness: LOST x %, liquid x % | OK|REFUSED`; thresholds LOST <= 5 %, liquid >= 98 % (the
    sleeve's own --submit gate). A missing liquid share is stated, not guessed."""
    if not info:
        return no_data("MOM completeness", "no COMPLETENESS line in the sleeve logs"), None
    lost = 100.0 * info.get("lost", 0) / max(info.get("requested", 1), 1) if "requested" in info else None
    liquid = info.get("liquid")
    bad = info.get("refused") or (lost is not None and lost > 5.0) or (liquid is not None and liquid < 98.0)
    lost_t = f"{lost:.1f} %" if lost is not None else "n/a"
    liq_t = f"{liquid:.1f} %" if liquid is not None else "not in log"
    return f"MOM completeness: LOST {lost_t}, liquid {liq_t} | {'REFUSED' if bad else 'OK'}", not bad


def gate_label_for(day: str, rows: List[Dict], log_texts: Sequence[str]) -> str:
    """`gate pNN` from the shadow-gate csv row of `day`; falls back to the log's `gate ON/OFF (pNN)`; else `gate n/a`."""
    for r in reversed(rows):
        if r.get("run_date") == day and r.get("percentile"):
            try:
                return f"gate p{float(r['percentile']) * 100:.0f}"
            except ValueError:
                break
    for text in log_texts:
        m = re.findall(r"gate (?:STALE )?(?:ON|OFF) \(p(\d+)\)", text)
        if m:
            return f"gate p{m[-1]}"
    log.warning("shadow gate: no row for %s in %s and none in the logs", day, SHADOW_GATE)
    return "gate n/a"


def broker_positions(client) -> Optional[Dict[str, Tuple[float, float]]]:
    """Read-only broker positions {symbol: (qty, market_value)}; None with a WARNING on any failure."""
    try:
        return {p.symbol: (float(p.qty), float(p.market_value)) for p in client.trading_client.get_all_positions()
                if abs(float(p.qty)) > 1e-6}
    except Exception as e:  # noqa: BLE001
        log.warning("MOM broker positions failed: %s", e)
        return None


def _mom_client():
    """The sleeve's own paper client (scripts/momentum_sleeve.py main() factory), or None with a WARNING."""
    try:
        from config import Config
        from data_sources.alpaca_client import AlpacaClient
        Config()  # loads .env
        key, secret = os.environ.get("ALPACA_MOM_API_KEY", ""), os.environ.get("ALPACA_MOM_API_SECRET", "")
        if not key or not secret:
            log.error("ALPACA_MOM_API_KEY/SECRET not set - MOM broker reads unavailable")
            return None
        return AlpacaClient(key, secret, paper=True)
    except Exception as e:  # noqa: BLE001
        log.warning("MOM client unavailable: %s", e)
        return None


def mom_live_lines(day: str, client=None, state_path=None, weekly_path=None) -> List[str]:
    """`MOM-LIVE: day | week | since start | DD` on the LIVE slice, from state_live.json + marks of the sleeve's
    own names only (never the account equity, never other positions). [] when the state file is absent
    (the sleeve was never live -- omitted, not NO-DATA); NO-DATA when the file exists but the marks cannot be read."""
    from trading import momentum_live as ml
    state = ml.read_json(state_path or ml.LIVE_STATE_PATH)
    if state is None:
        return []
    try:
        if client is None:
            from config import Config
            from data_sources.alpaca_client import AlpacaClient
            Config()  # loads .env
            key, secret = os.environ.get("ALPACA_API_KEY", ""), os.environ.get("ALPACA_API_SECRET", "")
            if not key or not secret:
                raise RuntimeError("ALPACA_API_KEY/SECRET not set")
            client = AlpacaClient(key, secret, paper=False)
        marks, prev = ml.sleeve_marks(client.trading_client.get_all_positions(), state)
    except Exception as e:  # noqa: BLE001
        log.warning("MOM-LIVE marks unavailable: %s", e)
        return [no_data("MOM-LIVE", f"marks unavailable ({type(e).__name__})")]
    weekly = ml.read_weekly(weekly_path or ml.LIVE_WEEKLY_PATH)
    return [ml.mom_live_line(state, marks, prev, weekly, dt.date.fromisoformat(day))]


def sleeve_section(day: str, client=None, ledger_path=LEDGER, weekly_path=WEEKLY, state_path=None,
                   bt_fn: Optional[Callable] = None) -> Tuple[List[str], Dict]:
    """The MOM section lines plus the metrics the promotion gate reads.

    metrics: {'rotation': bool, 'clean': bool|None, 'why': first failing condition or ''}."""
    import momentum_sleeve as sc
    state_path = state_path or sc.STATE_PATH
    client = client if client is not None else _mom_client()
    lines = sleeve_pnl_lines(client, day, weekly_path)
    ledger = read_csv_rows(ledger_path)
    stats = rotation_stats(ledger, day)
    try:
        state = json.load(open(state_path))
    except (OSError, ValueError) as e:
        log.warning("sleeve state unreadable %s: %s", state_path, e)
        state = None
    broker = broker_positions(client) if client is not None else None
    # state value at broker marks when available, else at the ledger's last fill price
    prices = {s: (mv / q if q else 0.0) for s, (q, mv) in (broker or {}).items()}
    for r in ledger:
        try:
            prices.setdefault(r["symbol"], float(r["avg_price"]))
        except (KeyError, ValueError):
            pass
    texts = [open(p, errors="replace").read() for p in sorted(glob.glob(SLEEVE_LOG_GLOB))]
    scheduled, not_sched = (is_scheduled_rotation(day, ledger, texts) if stats is not None else (False, ""))
    metrics: Dict = {"rotation": scheduled, "clean": None, "why": ""}
    reasons: List[str] = []
    if stats is not None:
        if not scheduled:
            lines.append(f"MOM forced run (not counted): {day} {len(stats['names'])} names filled ({not_sched})")
        picks = [s for s, q in (state or {}).get("positions", {}).items() if q and q > 1e-6] \
            if state and state.get("last_rebalance") == day else stats["names"]
        assets_loader = (lambda: sc.fetch_assets(client)) if client is not None else (lambda: None)
        bt, bt_why = (bt_fn or (lambda d: bt_top20(d, assets_loader=assets_loader)))(day)
        missing = len([s for s in (bt or []) if s not in (state or {}).get("positions", {})]) if state else 0
        rl, same = rotation_line(day, stats, picks, bt, bt_why if bt is None else "",
                                 gate_label_for(day, read_csv_rows(SHADOW_GATE), texts), missing)
        lines.append(rl)
        cl, comp_ok = completeness_line(completeness_from_logs(texts, day))
        if not same:
            reasons.append("picks != BT top-20" if bt is not None else "BT top-20 unavailable")
        if missing:
            reasons.append(f"{missing} picks not filled")
        if stats["slip_mean"] is None:
            reasons.append("slip n/a")
        elif stats["slip_mean"] > SLEEVE_SLIP_MAX_BP:
            reasons.append(f"slip mean {stats['slip_mean']:.0f} bp > {SLEEVE_SLIP_MAX_BP:.0f}")
    rec, rec_ok = reconcile_line(broker, (state or {}).get("positions", {}), prices) if state else \
        (no_data("MOM reconcile", "state file unreadable"), None)
    lines.append(rec)
    if stats is not None:
        lines.append(cl)
    if scheduled:
        if rec_ok is not True:
            reasons.append("reconcile not OK")
        if comp_ok is not True:
            reasons.append("completeness not OK")
        metrics.update(clean=not reasons, why=reasons[0] if reasons else "")
    return lines, metrics


# ---------------------------------------------------------------- ORB paper parity
# ---------------------------------------------------------------- engine log source
ENGINE_LINE_PATTERNS = ("SCORED", "PICK", "VETO", "TILT", "submit_entry failed", "submit returned empty",
                        "Engine tick TIMEOUT", "GAP_GATE", "| ERROR", "WINNER STACK",
                        "PREPLACE", "range complete", "Q1 filter",   # PREPLACE..Q1: the why-not-ordered explanation
                        "ENTRY SUBMITTED",   # preplaced names are ordered with no SCORED line (10/29 CORD, IREZ)
                        "ENTRY SKIPPED")     # buy-stop guard refused the submit ("Not chasing") — 11/30 HYNX/SKHX were
                                             # "unexplained" because this line never reached the parity (journal -g filter)
JOURNAL_TIMEOUT_S = 60


def _is_engine_line(line: str) -> bool:
    """True when `line` carries one of the patterns `parse_orb_log` reads."""
    return any(p in line for p in ENGINE_LINE_PATTERNS)


def _line_key(line: str) -> str:
    """The engine's own message of a journald line (text after `<unit>[pid]: `), so the same event read through
    `-o short-iso` (journal) and `-o short` (cron archive) dedups on content, not on the journald prefix."""
    return line.split("]: ", 1)[1] if "]: " in line else line


def journal_engine_lines(day: str, runner: Callable = subprocess.run) -> List[str]:
    """Engine lines of `onemil-trader` for UTC `day` straight from journald (read-only): `journalctl --since <day>
    00:00 --until <day+1> 00:00 -o short-iso`, 60 s timeout, `-g` narrows server-side (the unfiltered DEBUG day is
    hundreds of MB and timed out in 7/2026) and the lines are filtered again in Python to ENGINE_LINE_PATTERNS.
    [] with a WARNING on any failure; the archive then serves the day."""
    nxt = (dt.date.fromisoformat(day) + dt.timedelta(days=1)).isoformat()
    cmd = ["journalctl", "-u", "onemil-trader", "--since", f"{day} 00:00", "--until", f"{nxt} 00:00",
           "--no-pager", "-o", "short-iso", "-g", "|".join(re.escape(p) for p in ENGINE_LINE_PATTERNS)]
    try:
        res = runner(cmd, capture_output=True, text=True, timeout=JOURNAL_TIMEOUT_S)
    except (subprocess.SubprocessError, OSError) as e:
        log.warning("journalctl failed for %s (%s: %s) - the session archive is the only engine log source",
                    day, type(e).__name__, e)
        return []
    if getattr(res, "returncode", 0) not in (0, 1):   # 1 = journalctl -g with no match
        log.warning("journalctl exit %s for %s: %s", res.returncode, day, (res.stderr or "")[:200])
    return [ln for ln in res.stdout.splitlines() if not ln.startswith("-- ") and _is_engine_line(ln)]


def engine_log_text(day: str, archive_path=None, journal_fn: Callable = journal_engine_lines) -> str:
    """Engine log text for `day`: the JOURNAL first (the 21:58 archive cron runs after the 21:57 EOD report and
    its grep has no ERROR/TIMEOUT pattern - 10/5: NO DECISION, ERROR 0), the archive as FALLBACK when the journal
    has no lines for the day (rotation) and UNIONED with it when both exist (archive lines whose engine message is
    not already in the journal). INFO log of which source(s) served the day and the line counts."""
    archive_path = archive_path or SESSION_ARCHIVE / f"{day}.log"
    jl = journal_fn(day)
    try:
        al = Path(archive_path).read_text(errors="replace").splitlines()
    except OSError as e:
        log.warning("ORB log archive missing %s: %s", archive_path, e)
        al = []
    if jl and al:
        seen = {_line_key(ln) for ln in jl}
        extra = [ln for ln in al if _line_key(ln) not in seen]
        used, lines = "journal+archive", jl + extra
    elif jl:
        used, lines = "journal", jl
    elif al:
        log.warning("journal returned no engine lines for %s (rotated or unreadable) - archive fallback", day)
        used, lines = "archive (fallback)", al
    else:
        log.error("no engine log for %s: journal and archive both empty", day)
        used, lines = "none", []
    log.info("engine log %s served by %s: journal %d lines, archive %d lines, used %d", day, used, len(jl),
             len(al), len(lines))
    return "\n".join(lines)


DECISION_WINDOW_ET = ("09:34", "10:00")   # last_entry_submit_time
LATE_AFTER_ET = "09:40"                    # a first scoring after this is a decision, flagged late
_STAMP_RE = re.compile(r"(\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d) \|")


def _et_hhmm(line: str) -> Optional[str]:
    """HH:MM:SS in US/Eastern of the engine's own `YYYY-MM-DD HH:MM:SS |` stamp (UTC on this node); None if absent."""
    from zoneinfo import ZoneInfo
    m = _STAMP_RE.search(line)
    if not m:
        return None
    t = dt.datetime.fromisoformat(f"{m.group(1)} {m.group(2)}").replace(tzinfo=dt.timezone.utc)
    return t.astimezone(ZoneInfo("US/Eastern")).strftime("%H:%M:%S")


P1_ID = "P1"
PRODUCTION_MIN_GAP_PCT = 5.0   # orb.yaml universe.min_gap_pct; the BT features universe (orb_backtest.MIN_GAP_PCT)


def _is_production_scored(line: str) -> bool:
    """True when an `ORB SCORED` line belongs to the PRODUCTION pool, the only pool the BT book models.
    The engine ranks each add-on pool separately (trading/orb_engine.py `_run_pool_selection`, pool_label) and
    logs `pool=<label>`; archives written before that tag fall back to the gap field (production gap >= 5 %,
    add-on P1 gap 3-5 %). A line with neither tag nor gap is treated as production (old format)."""
    m = re.search(r"\bpool=(\S+)", line)
    if m:
        return m.group(1) == "production"
    g = re.search(r"\| gap=(-?[\d.]+)", line)
    return g is None or float(g.group(1)) >= PRODUCTION_MIN_GAP_PCT


def _p1_pool_names() -> Tuple[str, ...]:
    """Names/ids of the add-on pool P1 from orb.yaml, through the engine's own pool reader."""
    from trading.orb_pool_defs import load_addon_pools
    names: List[str] = []
    for p in load_addon_pools(str(ROOT / "orb.yaml"))["pools"]:
        if p.get("pool_id") == P1_ID:
            names += [p.get("name"), p.get("pool_id")]
    return tuple(n for n in names if n)


def _is_p1_scored(line: str) -> bool:
    """True when an add-on `ORB SCORED` line carries pool=<P1 name or id> (the tag the engine logs)."""
    m = re.search(r"\bpool=(\S+)", line)
    return bool(m) and m.group(1) in _p1_pool_names()


from trading.ramp_stage import ORB_DAY_ONE, ORB_DAY_ONE_SUFFIX  # noqa: E402  (ONE constant for ORB day one)
from trading.orb_submit_timing import timing_summary_line  # noqa: E402  (one parser for the SUBMIT TIMING line)


CANCELLED_STATUSES = ("cancelled", "canceled", "rejected", "preplace_canceled")
OPEN_ORDER_STATUSES = ("pending_new", "new", "accepted", "partially_filled", "submitted", "open", "pending",
                       "pending_cancel", "replaced")


def engine_traded(rows: List[Dict]) -> set:
    """Symbols the engine really traded: a row counts only if it is not cancelled/rejected/preplace_canceled AND it
    has a fill_price or a still-open order. 11/2 PMN (preplaced at 09:35:05, cancelled by the reconcile, never filled)
    used to count as an engine pick and fabricated an engine-only line in the ORB PAPER PARITY section."""
    out = set()
    for r in rows:
        status = (r.get("order_status") or "").lower()
        if status in CANCELLED_STATUSES:
            continue
        if r.get("fill_price") or status in OPEN_ORDER_STATUSES:
            out.add(r["symbol"])
    return out


def preplace_dropped(parsed: Dict, rows: List[Dict]) -> set:
    """Preplaced names the reconcile DROPPED: the submit failed ('submit failed — no refill') or the trades row
    is preplace_canceled, and the symbol is not in the reconcile-final top-N. These never entered the ranked set."""
    cancelled = {r["symbol"] for r in rows if (r.get("order_status") or "").lower() == "preplace_canceled"}
    return (set(parsed.get("preplace_failed", ())) | cancelled) - set(parsed.get("final_ranked", ()))


# `ORB SCORED` feature key -> (features-CSV column, logged decimals); trading/orb_engine.py logs them with these formats
LIVE_FEATURE_KEYS = {"gap": ("gap_pct", 3), "rtv": ("range_total_volume", 0), "rabr": ("range_avg_bar_range_pct", 3),
                     "rs": ("range_size_pct", 3), "p20h": ("price_vs_20d_high_pct", 3),
                     "pdcp": ("prev_day_close_position", 3), "rcp": ("range_close_position", 3)}


def parse_scored_features(line: str) -> Dict[str, float]:
    """{features-CSV column: value} from the `gap=.. rtv=.. ... rcp=..` block of one `ORB SCORED` line.
    {} for an old-format line without the block; a partially present block returns what parsed (never raises)."""
    out: Dict[str, float] = {}
    for key, (col, _) in LIVE_FEATURE_KEYS.items():
        m = re.search(rf"(?<![\w]){key}=(-?[\d.]+|nan)\b", line)
        if m and m.group(1) != "nan":
            out[col] = float(m.group(1))
    return out


def parse_orb_log(text: str) -> Dict:
    """Counts from an ORB session-archive text. `scored` = symbols of `ORB SCORED` lines stamped inside the
    09:34-09:40 ET window (the 09:35 decision); `late` = SCORED symbols outside it (a restart, not a decision);
    `boots` = UTC HH:MM of each engine boot (`WINNER STACK` line). Also Engine tick TIMEOUT, GAP_GATE WARNING and
    ORB ERROR counts. The archive is grep-filtered by cron, so the TIMEOUT count is a floor."""
    lines = text.splitlines()
    scored, late, detail, first_et, addon = set(), set(), {}, None, set()
    p1_scored, p1_detail = set(), {}
    for ln in lines:
        m = re.search(r"ORB SCORED: (\S+) comp=([-\d.]+) (Q\d)?", ln)
        m0 = m or re.search(r"ORB SCORED: (\S+)", ln)
        if not m0:
            continue
        if not _is_production_scored(ln):
            addon.add(m0.group(1))
            et1 = _et_hhmm(ln)
            if (m and m.group(3) and et1 and DECISION_WINDOW_ET[0] <= et1[:5] <= DECISION_WINDOW_ET[1]
                    and _is_p1_scored(ln)):
                p1_scored.add(m0.group(1))
                p1_detail[m0.group(1)] = (float(m.group(2)), m.group(3))
            continue
        et = _et_hhmm(ln)
        if et and DECISION_WINDOW_ET[0] <= et[:5] <= DECISION_WINDOW_ET[1]:
            scored.add(m0.group(1))
            first_et = min(first_et, et) if first_et else et
            if m and m.group(3):
                detail[m0.group(1)] = (float(m.group(2)), m.group(3))
        else:
            late.add(m0.group(1))
    scored_any, range_done, preplace, notes = {}, {}, None, {}
    scored_feats: Dict[str, Dict[str, float]] = {}
    for ln in lines:
        stamp = _STAMP_RE.search(ln)
        hhmmss = stamp.group(2) if stamp else "?"
        m = re.search(r"ORB SCORED: (\S+) comp=([-\d.]+) (Q\d)?", ln)
        if m and m.group(3) and _is_production_scored(ln):
            if m.group(1) not in scored_any:
                scored_any[m.group(1)] = (float(m.group(2)), m.group(3), hhmmss)
                feats = parse_scored_features(ln)
                if feats:
                    scored_feats[m.group(1)] = feats
        m = re.search(r"ORB: (\S+) range complete", ln)
        if m:
            range_done.setdefault(m.group(1), hhmmss)
        m = re.search(r"PREPLACE\] provisional top-(\d+) @ (\S+) ET: (.*)$", ln)
        if m and preplace is None:
            preplace = {"n": int(m.group(1)), "et": m.group(2), "utc": hhmmss,
                        "syms": re.findall(r"([A-Z][A-Z0-9.]*)\(", m.group(3))}
        m = re.search(r"PDR VETO: (\S+) (.*?) \u2014", ln)
        if m:
            notes.setdefault(m.group(1), f"PDR VETO ({m.group(2)})")
        m = re.search(r"Q1 filter dropped \d+ candidate\(s\): (.*)$", ln)
        if m:
            for sym, c in re.findall(r"([A-Z][A-Z0-9.]*)\(comp=([-\d.]+)\)", m.group(1)):
                notes.setdefault(sym, f"Q1 filter dropped it (comp={c})")
        m = re.search(r"GAP_GATE (\S+) .*gap_pct=([-\d.]+)", ln)
        if m:
            notes.setdefault("gap:" + m.group(1), f"gap {m.group(2)}%")
    preplace_ranked, submitted, final_ranked, preplace_failed = set(), set(), set(), set()
    for ln in lines:
        m = re.search(r"PREPLACE\] provisional top-\d+ @ \S+ ET: (.*)$", ln)
        if m:
            preplace_ranked.update(re.findall(r"([A-Z][A-Z0-9.]*)\(", m.group(1)))
        m = re.search(r"PREPLACE\] reconcile final top-\d+ of \d+ ranked: \[(.*?)\]", ln)
        if m:
            preplace_ranked.update(re.findall(r"'([A-Z][A-Z0-9.]*)'", m.group(1)))
            final_ranked.update(re.findall(r"'([A-Z][A-Z0-9.]*)'", m.group(1)))
        m = re.search(r"PREPLACE\] ([A-Z][A-Z0-9.]*) submit failed", ln)
        if m:
            preplace_failed.add(m.group(1))
        m = re.search(r"ORB ENTRY SUBMITTED: ([A-Z][A-Z0-9.]*)", ln)
        if m:
            submitted.add(m.group(1))
    boots = []
    for ln in lines:
        if "WINNER STACK" in ln:
            m = _STAMP_RE.search(ln)
            if m:
                boots.append(m.group(2)[:5])
    return {"scored": sorted(scored), "late": sorted(late - scored), "boots": boots, "addon": sorted(addon - scored),
            "detail": detail, "first_et": first_et[:5] if first_et else None,
            "scored_any": scored_any, "scored_feats": scored_feats, "range_done": range_done, "preplace": preplace, "notes": notes,
            "preplace_ranked": sorted(preplace_ranked), "submitted": sorted(submitted),
            "final_ranked": sorted(final_ranked), "preplace_failed": sorted(preplace_failed),
            "p1_scored": sorted(p1_scored), "p1_detail": p1_detail,
            "timeouts": sum("Engine tick TIMEOUT" in ln for ln in lines),
            "gap_warn": sum("GAP_GATE" in ln and "| WARNING" in ln for ln in lines),
            "errors": sum("| ERROR" in ln and "ORB" in ln for ln in lines),
            "order_fail": order_failures(lines),
            "timing_lines": [ln for ln in lines if "SUBMIT TIMING" in ln or "SUBMIT LATENCY" in ln]}


ORDER_FAIL_RE = re.compile(r"ORB: (\S+) (submit_entry failed|alpaca submit returned empty)[:]? ?(.*)$")


def order_failures(lines: List[str]) -> List[Tuple[str, str]]:
    """(symbol, reason) for every ORB entry whose submit raised or returned empty (2026-10-05: a client signature
    mismatch failed every entry for three sessions and the report only counted ERRORs). Reason truncated to 120 chars."""
    out = []
    for ln in lines:
        m = ORDER_FAIL_RE.search(ln)
        if m:
            out.append((m.group(1), (m.group(3) or m.group(2)).strip()[:120]))
    return out


def bps(a: float, b: float) -> float:
    """Signed distance of a from b in bp of b."""
    return (a - b) / b * 1e4


def bt_ranked(day: str, features_csv: Optional[str] = None, n: Optional[int] = None,
              min_move_to_range_high: Optional[float] = None) -> Tuple[Optional[Dict], str]:
    """The BT's RANKED candidates for `day`, recomputed from the newest features CSV with the static-lock
    pipeline's own steps (replica of study_orb_pipeline_static_lock.main(), live orb.yaml params): composite >=
    threshold, not Q1, order Q4,Q5,Q3,Q2 then composite, family/super-group dedup, first N. Then the post-ranking
    vetoes (PDR, G1, range-size), no refill. Returns {'ranked', 'picks', 'rows', 'pdr', 'g1', 'range', 'dedup'}
    or (None, why) when the features CSV does not cover the day or the replica fails.
    `n` overrides the slot count (add-on pool: the whole scored set); `min_move_to_range_high` applies an add-on
    pool's 09:35 gate (NaN fails closed) before scoring, as the engine does."""
    try:
        import pandas as pd
        import yaml
        from trading.orb_csv import read_orb_csv
        from study_orb_filter import FILTER_FEATURES, composite_score
        from study_orb_sizing import assign_quintile
        from study_orb_pipeline_static_lock import load_bt_config
        from trading.orb_pdr_veto import pdr_veto_applies
        from trading.orb_g1_veto import g1_reject
        from trading.orb_range_size_veto import range_size_veto_applies
        from study_orb_correlation_filter import symbol_family, symbol_super_group
        files = sorted(glob.glob(str(ROOT / "analysis_results" / "orb_features_2*.csv")))
        path = features_csv or (files[-1] if files else None)
        if not path:
            return None, "no features CSV"
        with contextlib.redirect_stdout(io.StringIO()):   # load_bt_config prints its config banner
            cfg = load_bt_config(str(ROOT / "orb.yaml"))   # absolute: cron cwd is $HOME (11/16: relative path -> legacy N=4)
        y = yaml.safe_load(open(ROOT / "orb.yaml"))
        raw = read_orb_csv(path)
        raw["date"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
        n_rows = int((raw["date"] == day).sum())
        if not n_rows:
            return None, f"features CSV has no rows for {day}"
        need = [f for f, _ in FILTER_FEATURES]
        df = raw.dropna(subset=need + ["pnl", "date", "pnl_pct", "range_size_pct", "entry_price"]).copy()
        if min_move_to_range_high is not None:
            df = df[df["move_to_range_high_pct"] >= float(min_move_to_range_high)].copy()
        fe = y["filter"]["features"]
        params = {f: {"mean": float(fe[f]["mean"]), "std": float(fe[f]["std"]), "sign": int(fe[f]["sign"])}
                  for f in need}
        # the set in force THAT session day (weekly refit history), not today's orb.yaml (look-ahead / parity break)
        from datetime import date as _date
        from trading.orb_pit_params import params_for_day
        pp = params_for_day(_date.fromisoformat(day), current={
            "params": params, "cutoffs": [float(x) for x in y["quintile_cutoffs"]]})
        df["c"] = composite_score(df, pp.params)
        g = df[df["date"] == day]
        k = g[g["c"] >= cfg["threshold"]].copy()
        k["q"] = assign_quintile(k["c"], pp.cutoffs)
        k = k[k["q"] != "Q1"]
        k = k.assign(qr=k["q"].map({"Q4": 0, "Q5": 1, "Q3": 2, "Q2": 3})).sort_values(["qr", "c"],
                                                                                    ascending=[True, False])
        sel, fams, grps, dedup = [], set(), set(), 0
        for _, r in k.iterrows():
            f, sg = symbol_family(r.symbol), symbol_super_group(r.symbol)
            if (f and f in fams) or (sg and sg in grps):
                dedup += 1
                continue
            fams.add(f) if f else None
            grps.add(sg) if sg else None
            sel.append(r)
            if len(sel) >= (n or cfg["n"]):
                break
        ranked = [r.symbol for r in sel]
        pdr = [r for r in sel if pdr_veto_applies(None if pd.isna(r.prev_day_range_pct)
                                                   else float(r.prev_day_range_pct), cfg["pdr_min"])]
        gone = {r.symbol for r in pdr}
        g1 = [r for r in sel if r.symbol not in gone and g1_reject(
            r.return_volatility_20d, r.prev_day_range_pct, cfg["g1_rv20_min"], cfg["g1_pdr_min"],
            short_history_veto=cfg["g1_short_history_veto"])]
        gone |= {r.symbol for r in g1}
        rs = [r for r in sel if r.symbol not in gone and range_size_veto_applies(r.range_size_pct, cfg["rs_min"])]
        gone |= {r.symbol for r in rs}
        picks = [r.symbol for r in sel if r.symbol not in gone]
        vetoes = {**{r.symbol: "pdr" for r in pdr}, **{r.symbol: "g1" for r in g1},
                  **{r.symbol: "range" for r in rs}}
        return {"ranked": ranked, "picks": picks, "rows": n_rows, "pdr": len(pdr), "g1": len(g1),
                "range": len(rs), "dedup": dedup, "n": (n or cfg["n"]),
                "comp": {r.symbol: (float(r.c), r.q) for r in sel},
                # selection-parity additions (docs/orb_selection_parity_test_spec_20261111.md): who vetoed whom,
                # every symbol the BT has a feature row for that day, the full composite-ordered field, and the
                # refit timestamp / source of the parameters that scored the day
                "vetoes": vetoes, "day_symbols": sorted(set(g["symbol"])),
                "scored_field": [r.symbol for _, r in k.iterrows()],
                "range_size": {r.symbol: float(r.range_size_pct) for r in sel},
                # the seven composite inputs of every row of the day (bar-revision check, orb_pick_parity)
                "features": {r["symbol"]: {f: float(r[f]) for f in need} for r in g.to_dict("records")},
                "params_refit_ts": pp.refit_ts, "params_source": pp.source}, ""
    except Exception as e:  # noqa: BLE001
        log.warning("bt_ranked failed: %s", e, exc_info=True)
        return None, f"BT ranking replica failed: {type(e).__name__}: {e}"


def funnel_line(b: Dict) -> str:
    """`BT: rows r -> top-8 -> vetoed k (PDR a, G1 b, range c, dedup d) -> picks p`."""
    k = b["pdr"] + b["g1"] + b["range"]
    return (f"BT: rows {b['rows']} -> top-{b['n']} ({len(b['ranked'])}) -> vetoed {k} (PDR {b['pdr']}, G1 {b['g1']}, "
            f"range {b['range']}, dedup {b['dedup']}) -> picks {len(b['picks'])}")


def engine_top_n(parsed: Dict, n: int, dedup: Callable = None) -> Optional[List[str]]:
    """The engine's top-`n` by its LOGGED score, in the pipeline's order (Q4, Q5, Q3, Q2, then composite desc;
    Q1 excluded; family/super-group dedup). None when any scored symbol lacks a logged comp/quintile."""
    det = parsed.get("detail", {})
    if not parsed["scored"] or any(sym not in det for sym in parsed["scored"]):
        return None
    from study_orb_correlation_filter import symbol_family, symbol_super_group
    order = {"Q4": 0, "Q5": 1, "Q3": 2, "Q2": 3}
    cands = sorted(((order[q], -c, sym) for sym, (c, q) in det.items() if q in order))
    out, fams, grps = [], set(), set()
    for _, _, sym in cands:
        f, g = symbol_family(sym), symbol_super_group(sym)
        if (f and f in fams) or (g and g in grps):
            continue
        fams.add(f) if f else None
        grps.add(g) if g else None
        out.append(sym)
        if len(out) >= n:
            break
    return out


def why_not_ordered(sym: str, parsed: Dict, bt_rank: Optional[Dict]) -> str:
    """One-line explanation of a BT name the engine did not order / rank, from the engine log alone.
    Scored by the engine: its logged comp/quintile vs the BT comp, then the provisional (PREPLACE) set it traded
    from and whether the symbol's opening range completed AFTER that snapshot (10/5 DFDV: range complete 09:35:02,
    provisional top-2 taken 09:34:57 = JAGX, CRCG; both submits failed, no refill). Not scored: the log reason
    (PDR veto, Q1 filter, gap) or an explicit `no admission/veto line` statement."""
    if sym in parsed.get("submitted", ()):
        return ""   # the engine DID order it (ORB ENTRY SUBMITTED): there is nothing to explain
    parts: List[str] = []
    eng = parsed.get("scored_any", {}).get(sym)
    bt = (bt_rank or {}).get("comp", {}).get(sym)
    if eng:
        c, q, hh = eng
        cmp_t = ""
        if bt:
            cmp_t = f" vs BT comp {bt[0]:.4f} {bt[1]}" + (" (same)" if abs(bt[0] - c) < 5e-5 and bt[1] == q else " (DIFFERENT)")
        parts.append(f"engine SCORED comp={c:.4f} {q} at {hh} UTC{cmp_t}")
        pre, done = parsed.get("preplace"), parsed.get("range_done", {}).get(sym)
        if pre and sym not in pre["syms"]:
            late = ""
            if done and done > pre["utc"]:
                lag = (dt.datetime.strptime(done, "%H:%M:%S") - dt.datetime.strptime(pre["utc"], "%H:%M:%S")).seconds
                late = f": range completed {done} UTC, {lag} s after the snapshot"
            parts.append(f"not in the provisional top-{pre['n']} @ {pre['et']} ET ({', '.join(pre['syms']) or '-'}){late}")
            failed = {s_ for s_, _ in parsed.get("order_fail", [])}
            if pre["syms"] and set(pre["syms"]) <= failed:
                parts.append("every provisional submit FAILED, no refill")
    else:
        why_log = parsed.get("notes", {}).get(sym)
        gap = parsed.get("notes", {}).get("gap:" + sym)
        parts.append("not scored by the engine: " + (why_log or (f"{gap} passed GAP_GATE but no SCORED line "
                     "(range/volume/RVOL admission not logged)" if gap else
                     "no SCORED, veto, Q1, GAP_GATE or range line in the engine log (not admitted: gap/price/volume/"
                     "RVOL or range filter before ranking)")))
    return f"ORB why not ordered: {sym} -- " + "; ".join(parts)


def orb_parity_lines(day: str, engine_rows: List[Dict], parsed: Dict, bt_rows: Optional[List[Dict]],
                     bt_why: str = "", bt_rank: Optional[Dict] = None, rank_why: str = "") -> Tuple[List[str], Dict]:
    """The ORB PAPER PARITY lines and metrics.

    metrics['clean'] is tri-state: True (counts), False (resets), None (neutral: NO DECISION or BT NO-DATA).
    A session is clean only if the engine's RANKED set (ORB SCORED symbols, 09:34-09:40 ET) equals the BT's ranked
    top-N; with BT picks present the picks, fills (<= 30 bp), TIMEOUT and ERROR rules apply too. A 0-pick day with
    a ranked match is clean (the engine really did rank the same names)."""
    m: Dict = {"decision": bool(parsed["scored"]), "match": False, "timeouts": parsed["timeouts"],
               "errors": parsed["errors"], "clean": None, "why": "", "tol_ok": None}
    defects = (f"ORB defects: Engine tick TIMEOUT {parsed['timeouts']} | GAP_GATE WARN {parsed['gap_warn']} | "
               f"ERROR {parsed['errors']}")
    lines: List[str] = []
    fails = parsed.get("order_fail", [])
    if fails:
        # ACTION line first: every failed submit is a lost pick, never a count to skim past.
        lines.append(f"ORB ACTION: {len(fails)} entry submit(s) FAILED -- "
                     + "; ".join(f"{sym}: {why}" for sym, why in fails[:3])
                     + (" ..." if len(fails) > 3 else "") + " -- fix before the next session")
    if not parsed["scored"]:
        restart = [b for b in parsed.get("boots", []) if b >= "13:31"]
        why = (f"no SCORED line in the {DECISION_WINDOW_ET[0]}\u2013{DECISION_WINDOW_ET[1]} ET window"
               + (f"; restart {restart[0]} UTC" if restart else "")
               + (f"; {len(engine_rows)} paper rows in trades" if engine_rows else ""))
        lines.append(f"ORB picks: NO DECISION ({why})")
        if parsed.get("late"):
            lines.append(f"ORB late scoring, not a decision: {' '.join(parsed['late'])}")
        lines.append(defects)
        m["why"] = "no 09:35 decision (neutral)"
        return lines, m
    eng_scored = set(parsed["scored"])
    first = parsed.get("first_et")
    late_flag = f" | late decision ({first} ET)" if first and first > LATE_AFTER_ET else ""
    top = engine_top_n(parsed, bt_rank["n"]) if bt_rank else None
    # PREPLACE names are ranked/ordered without a SCORED line (provisional top-N, reconcile final top-N, ENTRY SUBMITTED)
    dropped = preplace_dropped(parsed, engine_rows)   # preplaced then cancelled/failed: never ranked
    preplaced = (set(parsed.get("preplace_ranked", ())) | set(parsed.get("submitted", ()))) - dropped
    eng_scored = (eng_scored | preplaced) - dropped
    # The reconcile-final list IS the engine's 09:35 ranked decision; the comp-sorted SCORED top-N also holds
    # names the engine scored but never ranked into its final set (11/2: RAM, XPOF).
    base = set(parsed["final_ranked"]) if parsed.get("final_ranked") else (set(top) if top is not None else eng_scored)
    eng = (base | preplaced) - dropped
    if bt_rank is None:
        lines.append(f"ORB ranked: engine {len(eng)} vs {no_data('BT ranked', rank_why)}")
        m["why"] = "BT ranked set NO-DATA (neutral)"
        lines.append(defects)
        return lines, m
    bt = set(bt_rank["ranked"])
    subset = top is None
    m["match"] = bt <= eng_scored if subset else eng == bt
    note = " (subset test - engine scores not logged)" if subset else ""
    lines.append(f"ORB ranked: engine {len(eng)} vs BT {len(bt)} | match {len(eng & bt)} | "
                 f"engine-only: {' '.join(sorted(eng - bt)) or '-'} | BT-only: {' '.join(sorted(bt - eng)) or '-'}"
                 f"{note}{late_flag}")
    lines.append(funnel_line(bt_rank))
    traded = engine_traded(engine_rows)
    bt_picks = set(bt_rank["picks"])
    reasons: List[str] = []
    if not m["match"]:
        reasons.append("ranked set != BT")
    if bt_picks or traded:
        lines.append(f"ORB picks: engine {len(traded)} vs BT {len(bt_picks)} | match {len(traded & bt_picks)} | "
                     f"engine-only: {' '.join(sorted(traded - bt_picks)) or '-'} | "
                     f"BT-only: {' '.join(sorted(bt_picks - traded)) or '-'}")
        if traded != bt_picks:
            reasons.append("picks != BT")
        for sym in sorted((bt_picks - traded) | (bt - eng))[:4]:   # BT names the engine never ordered / ranked
            why_line = why_not_ordered(sym, parsed, bt_rank)
            if why_line:
                lines.append(why_line)
        filled = [r for r in engine_rows if r.get("fill_price")]
        diffs = []
        if bt_rows:
            btp = {r["symbol"]: float(r["entry_price"]) for r in bt_rows if r.get("entry_price")}
            diffs = [bps(float(r["fill_price"]), btp[r["symbol"]]) for r in filled if r["symbol"] in btp]
        addon = sum(1 for r in engine_rows if "production" not in _pool(r))
        if diffs:
            mean = sum(diffs) / len(diffs)
            m["tol_ok"] = abs(mean) <= ORB_ENTRY_TOL_BP
            diff_t = f"entry diff vs BT entry: mean {mean:+.1f} bp (max {max(abs(d) for d in diffs):.1f})"
            if not m["tol_ok"]:
                reasons.append(f"entry diff > {ORB_ENTRY_TOL_BP:.0f} bp")
        else:
            diff_t = "entry diff vs BT entry: " + no_data("fills", "no engine fill matched a BT entry")
            if bt_picks:
                reasons.append("no fills to compare")
        lines.append(f"ORB fills: {len(filled)}/{len(traded)} picks filled | {diff_t} | tilt mults engine vs BT: "
                     f"{no_data('mults', 'BT book carries no mult column')} | add-on events {addon} (BT n/a)")
    else:
        lines.append("ORB picks: engine 0 vs BT 0 (0 = 0, ranked set decides)")
    closed = [r for r in engine_rows if r.get("exit_price") is not None]
    pnl = sum(float(r.get("pnl") or 0) for r in closed)
    bt_pnl = (f"${sum(float(r.get('pnl') or 0) for r in bt_rows):+,.0f}" if bt_rows else "$+0" if bt_rows == [] else "NO-DATA")
    lines.append(f"ORB P&L {ORB_DAY_ONE_SUFFIX}: day ${pnl:+,.0f} on {len(closed)} exits | BT book {bt_pnl}")
    lines.append(timing_summary_line(parsed.get("timing_lines", [])))
    lines.append(defects)
    if parsed.get("order_fail"):
        reasons.insert(0, f"entry submit FAILED x{len(parsed['order_fail'])}")
    if parsed["timeouts"]:
        reasons.append(f"Engine tick TIMEOUT {parsed['timeouts']}")
    if parsed["errors"]:
        reasons.append(f"ERROR {parsed['errors']}")
    m["why"] = reasons[0] if reasons else ""
    m["clean"] = not reasons
    return lines, m


def _pool(row: Dict) -> str:
    """pool_id carried by a trades row's pattern_data ('production' when absent)."""
    try:
        return json.loads(row.get("pattern_data") or "{}").get("pool_id") or "production"
    except (TypeError, ValueError):
        return "production"


def features_cover(day: str) -> bool:
    """True when the newest nightly features CSV (analysis_results/orb_features_<date>_<time>.csv, the BT's input)
    has rows for `day`. The BT book lists SELECTED picks only, so a day without book rows is a day with zero BT
    picks - but only if the nightly run actually covered that day; this tells the two apart."""
    from trading.orb_csv import read_orb_csv
    files = sorted(glob.glob(str(ROOT / "analysis_results" / "orb_features_2*.csv")))
    if not files:
        log.warning("no orb_features_2*.csv found - cannot tell zero BT picks from a stale book")
        return False
    try:
        return day in set(read_orb_csv(files[-1], usecols=["date"])["date"].astype(str))
    except Exception as e:  # noqa: BLE001
        log.warning("features csv unreadable %s: %s", files[-1], e)
        return False


def load_bt_rows(day: str, csv_path: Optional[str] = None,
                 covered: Callable[[str], bool] = features_cover) -> Tuple[Optional[List[Dict]], str]:
    """Rows of the nightly ORB BT book (orb.yaml backtest.nightly_book_csv via scripts/report_common, produced
    by onemil-orb-backtest.service) for `day`, read through trading.orb_csv.read_orb_csv. The book holds selected
    picks only: no rows for a day the nightly features CSV covers = zero BT picks ([] , not NO-DATA); no rows and
    no coverage = (None, why)."""
    from trading.orb_csv import read_orb_csv
    try:
        path = csv_path or __import__("report_common").bt_book_csv_path()
        df = read_orb_csv(path)
    except Exception as e:  # noqa: BLE001
        log.warning("BT book unreadable: %s", e)
        return None, f"book unreadable: {e}"
    if "date" not in df.columns:   # header-only book: the night's marker is the only proof, same guard as P1
        log.warning("BT book %s has no 'date' column (header-only?): columns %s", path, list(df.columns))
        rows_l, note = book_day_rows(path, day, "production")
        return (rows_l, "") if rows_l is not None else (None, note)
    rows = df[df["date"].astype(str) == day]
    if rows.empty:
        if covered(day):
            return [], ""
        return None, f"BT book ends {df['date'].astype(str).max()}, no rows for {day} and features do not cover it"
    return rows.to_dict("records"), ""


P1_STATE = Path(os.environ.get("ONEMIL_P1_PARITY_STATE") or ROOT / "logs" / "orb_p1_parity_state.json")


BT_FAILED_PREFIX = "FAILED: "   # `why` of a night whose BT died (status=failed marker): rendered FAILED, never NO-DATA


def bt_marker(day: str, pool_id: str, markers_path=None) -> Optional[Dict]:
    """The nightly computed-day marker row (date, pool_id, candidates, picks, status, note) for (day, pool_id),
    None when absent. `status` is `ok` unless the night's BT died (`failed`, `note` = the reason; rows written
    before 2026-10-06 have no status column = ok). The BT book files list SELECTED picks only and can be
    header-only; the marker is the proof the night ran."""
    markers_path = markers_path or ROOT / "analysis_results" / "orb_bplus_book_markers.csv"
    for r in read_csv_rows(markers_path):
        if r.get("date") == day and r.get("pool_id") == pool_id:
            try:
                return {"candidates": int(float(r.get("candidates") or 0)), "picks": int(float(r.get("picks") or 0)),
                        "status": (r.get("status") or "ok").strip().lower(), "note": r.get("note") or ""}
            except ValueError:
                log.warning("marker row unreadable for %s %s: %s", day, pool_id, r)
                return None
    return None


def book_day_rows(book_path, day: str, pool_id: str, markers_path=None) -> Tuple[Optional[List[Dict]], str]:
    """Rows of a nightly BT book for `day`; a book that is missing, empty or header-only (no `date` column - the
    10/5 P1 file held just `pool_id`) never raises: zero rows count as 0 picks only when the markers file has the
    day's row for the pool (note = its candidates/picks), else (None, 'no marker ...'). Rows present: ([...], '').
    A `status=failed` marker wins over any book row (the book is stale then): (None, 'FAILED: <reason>') + ERROR."""
    from trading.orb_csv import read_orb_csv
    mk = bt_marker(day, pool_id, markers_path)
    if mk is not None and mk["status"] == "failed":
        log.error("BT book %s for %s FAILED the nightly run: %s", pool_id, day, mk["note"])
        return None, f"{BT_FAILED_PREFIX}{mk['note'] or 'no reason recorded'}"
    rows: List[Dict] = []
    if Path(book_path).exists() and Path(book_path).stat().st_size > 2:
        df = read_orb_csv(book_path)
        if "date" in df.columns:
            rows = df[df["date"].astype(str) == day].to_dict("records")
        else:
            log.warning("BT book %s has no 'date' column (header-only?): columns %s", book_path, list(df.columns))
    if rows:
        return rows, ""
    if mk is None:
        return None, f"no marker for {day} {pool_id} (book {Path(book_path).name} has no row for it - not computed)"
    if mk["picks"] > 0:
        return None, f"marker says {mk['picks']} {pool_id} pick(s) but {Path(book_path).name} has no row for {day}"
    return [], f"marker: candidates {mk['candidates']}, picks {mk['picks']}"


def p1_bt_book(day: str, book_path=None, markers_path=None) -> Tuple[Optional[List[Dict]], str]:
    """Rows of the nightly P1 book for `day` (see `book_day_rows`). ([], note) = 0 picks proven by the marker;
    (None, why) = NO-DATA; never raises on a header-only book."""
    book_path = book_path or ROOT / "analysis_results" / f"orb_bplus_book_{P1_ID}.csv"
    try:
        return book_day_rows(book_path, day, P1_ID, markers_path)
    except Exception as e:  # noqa: BLE001
        log.warning("P1 book unreadable: %s", e)
        return None, f"P1 book unreadable: {type(e).__name__}: {e}"


def p1_ranked_loader(day: str) -> Tuple[Optional[Dict], str]:
    """BT ranked P1 set for `day` from the P1 features CSV (analysis_results/pool_P1), P1 gate applied, whole scored set."""
    from trading.orb_pool_defs import load_addon_pools
    files = sorted(f for f in glob.glob(str(ROOT / "analysis_results" / f"pool_{P1_ID}" / "orb_features_2*.csv"))
                   if "corrmatrix" not in f)
    if not files:
        return None, "no P1 features CSV"
    pool = next((p for p in load_addon_pools(str(ROOT / "orb.yaml"))["pools"] if p.get("pool_id") == P1_ID), {})
    return bt_ranked(day, files[-1], n=999, min_move_to_range_high=pool.get("min_move_to_range_high_pct"))


def p1_parity_lines(day: str, trades: List[Dict], parsed: Dict, bt_rows: Optional[List[Dict]], bt_why: str,
                    bt_rank: Optional[Dict], rank_why: str, state_path=None) -> List[str]:
    """`P1 ranked / P1 picks/fills / P1 P&L / P1 clean sessions` lines. P1 never feeds the production promotion
    counter; its own consecutive-clean counter lives in `P1_STATE` (100-fill forward read)."""
    state_path = state_path or P1_STATE
    rows = [t for t in trades if t.get("strategy") == "orb" and (t.get("account") or "") == "paper"
            and _pool(t) == P1_ID]
    eng = set(parsed.get("p1_scored", []))
    out: List[str] = []
    clean: Optional[bool] = None
    bt_failed = bt_rows is None and bt_why.startswith(BT_FAILED_PREFIX)
    if bt_failed:   # the nightly BT died (failed marker): its own line first, ERROR already logged by book_day_rows
        out.append(f"P1 BT: FAILED ({bt_why[len(BT_FAILED_PREFIX):]})")
    if bt_rank is None:
        out.append(f"P1 ranked: engine {len(eng)} vs {no_data('BT ranked', rank_why)}")
    else:
        bt = set(bt_rank["ranked"])
        eng_ranked = set(engine_top_n({"scored": sorted(eng), "detail": parsed.get("p1_detail", {})}, 999) or eng)
        ok = eng_ranked == bt
        out.append(f"P1 ranked: engine {len(eng_ranked)} vs BT {len(bt)} | match {len(eng_ranked & bt)} | "
                   f"engine-only: {' '.join(sorted(eng_ranked - bt)) or '-'} | BT-only: {' '.join(sorted(bt - eng_ranked)) or '-'}")
        clean = ok if (eng or bt) else None
    traded = engine_traded(rows)
    if bt_failed:
        clean = None   # a failed BT decides nothing: neutral for the own clean-session counter
        out.append(f"P1 picks/fills: engine {len(traded)} vs BT FAILED (see P1 BT line)")
    elif bt_rows is None:
        out.append(f"P1 picks/fills: engine {len(traded)} vs {no_data('BT book', bt_why)}")
    else:
        bp = {r["symbol"] for r in bt_rows}
        filled = [r for r in rows if r.get("fill_price")]
        out.append(f"P1 picks/fills: engine {len(traded)} vs BT {len(bp)} | match {len(traded & bp)} | "
                   f"engine-only: {' '.join(sorted(traded - bp)) or '-'} | BT-only: {' '.join(sorted(bp - traded)) or '-'} | "
                   f"{len(filled)}/{len(traded)} filled" + (f" | {bt_why}" if bt_why and not bp else ""))
    closed = [r for r in rows if r.get("exit_price") is not None]
    pnl = sum(float(r.get("pnl") or 0) for r in closed)
    bt_pnl = ("FAILED" if bt_failed else "NO-DATA" if bt_rows is None
              else f"${sum(float(r.get('pnl') or 0) for r in bt_rows):+,.0f}")
    out.append(f"P1 P&L: day ${pnl:+,.0f} on {len(closed)} exits | BT book {bt_pnl}")
    try:
        st = json.loads(Path(state_path).read_text()) if Path(state_path).exists() else {}
    except (OSError, ValueError):
        st = {}
    hist = st.setdefault("p1", {})
    if clean is not None:
        hist[day] = bool(clean)
        try:
            Path(state_path).write_text(json.dumps(st, indent=1, sort_keys=True))
        except OSError as e:
            log.error("P1 parity state not saved: %s", e)
    out.append(f"P1 clean sessions {consecutive_clean(hist)} (of {len(hist)} decided; own counter, not the promotion gate)")
    return out


def orb_paper_parity_section(day: str, trades: List[Dict], log_path: Optional[Path] = None,
                             bt_loader: Callable = load_bt_rows,
                             rank_loader: Callable = bt_ranked,
                             journal_fn: Callable = journal_engine_lines) -> Tuple[List[str], Dict]:
    """ORB paper account (trades.db strategy orb, account paper) vs the nightly BT book for `day`. Engine lines
    come from the journal first, the session archive (`log_path`) is the fallback / union (`engine_log_text`)."""
    rows = [t for t in trades if t.get("strategy") == "orb" and (t.get("account") or "") == "paper"]
    text = engine_log_text(day, archive_path=log_path, journal_fn=journal_fn)
    bt_rows, bt_why = bt_loader(day)
    parsed = parse_orb_log(text)
    bt_rank, rank_why = rank_loader(day) if parsed["scored"] else (None, "no decision")
    lines, metrics = orb_parity_lines(day, rows, parsed, bt_rows, bt_why, bt_rank, rank_why)
    try:   # P1 add-on pool: appended lines only, the production metrics (promotion counter) are untouched
        p1_rows, p1_why = p1_bt_book(day)
        p1_rank, p1_rank_why = p1_ranked_loader(day) if parsed.get("p1_scored") else (None, "no P1 scoring")
        lines += p1_parity_lines(day, trades, parsed, p1_rows, p1_why, p1_rank, p1_rank_why)
    except Exception as e:  # noqa: BLE001
        log.warning("P1 parity section failed: %s", e, exc_info=True)
        lines.append(no_data("P1 parity", f"{type(e).__name__}: {e}"))
    return lines, metrics


# ---------------------------------------------------------------- promotion
def review_closed() -> bool:
    """REVIEW_20261003_CLOSED: true once the FIX_A and FIX_C result docs exist."""
    return all((ROOT / p).exists() for p in REVIEW_FIX_FILES)


def load_state(path=PROMOTION_STATE) -> Dict:
    """Promotion state {'sleeve': {date: bool}, 'orb': {date: bool}, 'live_ramp': {...}}; fresh when missing."""
    try:
        d = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        log.warning("promotion state unreadable %s (%s) - starting fresh", path, e)
        d = {}
    d.setdefault("sleeve", {})
    d.setdefault("orb", {})
    return d


def save_state(state: Dict, path=PROMOTION_STATE) -> None:
    """Atomic write of the promotion state."""
    tmp = str(path) + ".tmp"
    Path(tmp).write_text(json.dumps(state, indent=1, sort_keys=True))
    os.replace(tmp, path)


def consecutive_clean(history: Dict[str, bool]) -> int:
    """Trailing run of True values in date order (a False resets it)."""
    n = 0
    for k in sorted(history, reverse=True):
        if not history[k]:
            break
        n += 1
    return n


def sleeve_verdict(history: Dict[str, bool], next_mon: str, closed: bool, why: str) -> str:
    """GO LIVE $20K on <Monday> at >= 2 consecutive clean rotations AND the review fixes closed, else HOLD n/2."""
    n = consecutive_clean(history)
    if not history:
        return (f"Sleeve: HOLD 0/{SLEEVE_CLEAN_NEEDED} (no scheduled rotation yet; first {next_mon}) "
                f"[{SLEEVE_CLEAN_NEEDED} clean scheduled Monday rotations, slip <= {SLEEVE_SLIP_MAX_BP:.0f} bp, "
                f"picks = BT, reconcile OK]")
    rule = f"[{SLEEVE_CLEAN_NEEDED} clean rotations, slip <= {SLEEVE_SLIP_MAX_BP:.0f} bp, picks = BT, reconcile OK]"
    if n >= SLEEVE_CLEAN_NEEDED and closed:
        return f"Sleeve: GO LIVE $20K on {next_mon} {rule}"
    reason = why or ("review fixes A/C not closed" if n >= SLEEVE_CLEAN_NEEDED else f"{SLEEVE_CLEAN_NEEDED - n} more clean rotation(s) needed")
    if n >= SLEEVE_CLEAN_NEEDED:
        reason = "review fixes A/C not closed (REVIEW_20261003_CLOSED false)"
    return f"Sleeve: HOLD {n}/{SLEEVE_CLEAN_NEEDED} clean ({reason}) {rule}"


def orb_verdict(history: Dict[str, bool], day: str, why: str) -> str:
    """GO $10K stage on <next trading day> at >= 5 consecutive clean sessions, else HOLD n/5."""
    n = consecutive_clean(history)
    rule = (f"[{ORB_CLEAN_NEEDED} sessions: picks = BT, fills within {ORB_ENTRY_TOL_BP:.0f} bp, 0 tick TIMEOUT, "
            f"0 ERROR]")
    if n >= ORB_CLEAN_NEEDED:
        d = dt.date.fromisoformat(day) + dt.timedelta(days=1)
        while d.weekday() >= 5:
            d += dt.timedelta(days=1)
        return f"ORB: GO $10K stage ($375 R) on {d} {rule}"
    return f"ORB: HOLD {n}/{ORB_CLEAN_NEEDED} ({why or 'no clean session yet'}) {rule}"


def ramp_verdict(book: str, ramp: Optional[Dict], realized: Optional[float], trading_days: Optional[int]) -> str:
    """`+$10K` only when realized P&L since the last step >= 0 and >= 20 trading days passed, else HOLD at $x.
    `ramp` = {'stage_usd', 'since'} from the state file; None means the book is not live yet."""
    rule = f"[realized since last step >= 0 and >= {RAMP_MIN_DAYS} trading days]"
    if not ramp:
        return f"Ramp {book}: HOLD (no live stage started - paper) {rule}"
    stage = ramp.get("stage_usd", 0)
    if realized is None or trading_days is None:
        return f"Ramp {book}: HOLD at ${stage:,.0f} ({no_data('ramp', 'realized P&L unavailable')}) {rule}"
    if realized >= 0 and trading_days >= RAMP_MIN_DAYS:
        return f"Ramp {book}: +${RAMP_STEP_USD:,} to ${stage + RAMP_STEP_USD:,.0f} {rule}"
    return (f"Ramp {book}: HOLD at ${stage:,.0f} (realized ${realized:+,.0f}, {trading_days} trading days) {rule}")


def _ramp_inputs(book: str, ramp: Dict, day: str) -> Tuple[Optional[float], Optional[int]]:
    """Realized P&L and trading days since the ramp step: ORB via scripts/orb_ramp_check.load_fills, the sleeve
    via the weekly equity marks. (None, None) with a WARNING on failure."""
    since = ramp.get("since")
    try:
        days = len({d for d in range((dt.date.fromisoformat(day) - dt.date.fromisoformat(since)).days + 1)
                    if (dt.date.fromisoformat(since) + dt.timedelta(days=d)).weekday() < 5})
        if book == "ORB":
            import orb_ramp_check
            since_a2 = max(since, ORB_DAY_ONE.isoformat())   # A2: nothing before day one is ever summed
            kept, _ = orb_ramp_check.split_excluded(orb_ramp_check.load_fills(since_a2), orb_ramp_check.load_exclusions())
            return sum(float(f["pnl"] or 0) for f in kept), days
        marks = {r["date"]: float(r["equity"]) for r in read_csv_rows(WEEKLY)}
        eq0 = marks[max(k for k in marks if k <= since)]
        return marks[max(marks)] - eq0, days
    except Exception as e:  # noqa: BLE001
        log.warning("ramp inputs failed for %s: %s", book, e)
        return None, None


def hod_paper_summary(db_path=None, since: str = HOD_PAPER_SINCE) -> Optional[Dict]:
    """HOD-break PAPER book from data/trades.db (strategy='hod_break', account='paper'), opened READ-ONLY:
    {n_fills, n_closed, total, since, sessions: [(trade_date, pnl)...]}.  None (WARNING) when the db or the rows
    are unreadable -- the caller prints NO-DATA."""
    import sqlite3
    path = str(db_path or TRADES_DB)
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            rows = con.execute(
                "SELECT trade_date, exit_price, pnl FROM trades WHERE strategy='hod_break' AND account='paper' "
                "AND trade_date >= ? AND COALESCE(order_status,'') NOT IN ('cancelled','canceled','expired','rejected') "
                "ORDER BY trade_date", (since,)).fetchall()
        finally:
            con.close()
    except sqlite3.Error as e:
        log.warning("HOD paper book unreadable (%s): %s", path, e)
        return None
    per_day: Dict[str, float] = {}
    for d, exit_price, pnl in rows:
        if exit_price is not None:
            per_day[d] = per_day.get(d, 0.0) + float(pnl or 0.0)
    return {"n_fills": len(rows), "n_closed": sum(1 for r in rows if r[1] is not None),
            "total": sum(per_day.values()), "since": rows[0][0] if rows else since,
            "sessions": sorted(per_day.items())}


def hod_paper_line(db_path=None) -> str:
    """`HOD (paper book): n fills since D | closed | total | trailing-20-session` from the paper trades, or NO-DATA."""
    h = hod_paper_summary(db_path)
    if h is None:
        return no_data("HOD (paper book)", "data/trades.db unreadable")
    if not h["n_fills"]:
        return no_data("HOD (paper book)", f"no paper fills since {h['since']}")
    last20 = sum(p for _, p in h["sessions"][-20:])
    return (f"HOD (paper book): {h['n_fills']} fills since {h['since']} | closed {h['n_closed']} | "
            f"total ${h['total']:+,.0f} | trailing-20-session ${last20:+,.0f} | no live gate")


def hod_guardrail_line(db_path=None) -> str:
    """The GUARDRAIL section's `hod_break (paper)` line: the same paper book, worst session included."""
    h = hod_paper_summary(db_path)
    if h is None or not h["n_fills"]:
        return "hod_break (paper): " + no_data("book", "data/trades.db unreadable" if h is None else "no paper fills")
    worst = min(h["sessions"], key=lambda x: x[1]) if h["sessions"] else None
    return (f"hod_break (paper): n={h['n_fills']} fills since {h['since']} | closed {h['n_closed']} | "
            f"total ${h['total']:+,.0f} | trailing-20-session ${sum(p for _, p in h['sessions'][-20:]):+,.0f}"
            + (f" | worst session {worst[0]} ${worst[1]:+,.0f}" if worst else ""))


def promotion_section(day: str, sleeve_m: Optional[Dict], orb_m: Optional[Dict],
                      state_path=PROMOTION_STATE, closed: Optional[bool] = None, hod_db=None) -> List[str]:
    """The PROMOTION lines: sleeve, ORB, ramps, HOD. Updates the state once per date (idempotent: the day's
    result overwrites its own key). A book whose section failed (metrics None) is not counted either way and the
    line says so."""
    state = load_state(state_path)
    closed = review_closed() if closed is None else closed
    if sleeve_m is not None and sleeve_m.get("rotation") and sleeve_m.get("clean") is not None:
        state["sleeve"][day] = bool(sleeve_m["clean"])
    if orb_m is not None and orb_m.get("clean") is not None:   # None = neutral (NO DECISION / NO-DATA): not counted
        state["orb"][day] = bool(orb_m["clean"])
    try:
        save_state(state, state_path)
    except OSError as e:
        log.error("promotion state not saved: %s", e)
    out = [PROMOTION_PREFIX + ":"]
    out.append("  " + (sleeve_verdict(state["sleeve"], next_monday(day), closed, (sleeve_m or {}).get("why", ""))
                       if sleeve_m is not None else no_data("Sleeve", "MOM section failed")))
    out.append("  " + (orb_verdict(state["orb"], day, (orb_m or {}).get("why", ""))
                       if orb_m is not None else no_data("ORB", "ORB section failed")))
    for book in ("ORB", "MOM"):
        ramp = (state.get("live_ramp") or {}).get(book)
        realized, tdays = _ramp_inputs(book, ramp, day) if ramp else (None, None)
        out.append("  " + ramp_verdict(book, ramp, realized, tdays))
    out.append("  " + hod_paper_line(hod_db))
    return out
