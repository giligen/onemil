"""ORB pick parity: a BT pick the buy-stop guard refused at submit ("ENTRY SKIPPED ... Not chasing") is `chase_skip`,
not `unexplained` (2026-11-30 HYNX / SKHX: preplaced, ask already past the stop-limit's limit at 09:35:05; the parity
never saw the line because `ENTRY SKIPPED` was not in eod_sections.ENGINE_LINE_PATTERNS, and froze the ORB ramp)."""
from __future__ import annotations

import logging

from scripts import eod_sections as es
from scripts import orb_pick_parity as opp
from tests.test_orb_pick_parity_20261111 import bt_dict, live_dict, reasons

HYNX_LINE = ("2026-11-30 14:35:05 | WARNING  | trading.orb_engine:6257 | ORB: HYNX ENTRY SKIPPED — breakout extended "
             "past limit (ask $11.34 + buf $0.02 = $11.36 > limit $11.29). Not chasing.")
SKHX_LINE = ("2026-11-30 14:35:05 | WARNING  | trading.orb_engine:6257 | ORB: SKHX ENTRY SKIPPED — breakout extended "
             "past limit (ask $6.69 + buf $0.02 = $6.71 > limit $6.69). Not chasing.")
FINAL = ["HYNX", "GDXD", "SKHU", "GILT", "AVL", "SK", "SKHX", "BMNZ"]
COMP = {s: (0.2, "Q3") for s in FINAL}   # identical on both sides: no composite drift in these replays


def _live(skips, submitted=("GDXD", "BMNZ")):
    live = live_dict(final=FINAL, submitted=list(submitted), scored=COMP, seen="\n".join(skips))
    live["chase_skips"] = opp.parse_live_chase_skips("\n".join(skips))
    return live


def test_1_parse_the_real_lines():
    out = opp.parse_live_chase_skips(HYNX_LINE + "\n" + SKHX_LINE + "\nORB ENTRY SUBMITTED: GDXD order=x")
    assert set(out) == {"HYNX", "SKHX"}
    assert out["HYNX"].startswith("breakout extended past limit (ask $11.34")
    assert out["SKHX"].endswith("> limit $6.69)")


def test_2_first_reason_per_symbol_kept():
    out = opp.parse_live_chase_skips(HYNX_LINE + "\n" + HYNX_LINE.replace("$11.34", "$11.50"))
    assert "$11.34" in out["HYNX"] and "$11.50" not in out["HYNX"]


def test_3_1130_replay_is_chase_skip_not_unexplained(caplog):
    bt = bt_dict(ranked=FINAL, picks=["HYNX", "GDXD", "SKHX", "BMNZ"], comp=COMP)
    res = opp.compare("2026-11-30", bt, _live([HYNX_LINE, SKHX_LINE]), {}, {}, None, "")
    assert reasons(res)["HYNX"] == "chase_skip" and reasons(res)["SKHX"] == "chase_skip"
    assert res["n_unexplained"] == 0 and not opp.is_error(res)
    assert "ask $11.34" in next(d["detail"] for d in res["differences"] if d["symbol"] == "HYNX")
    with caplog.at_level(logging.INFO):
        line = opp.log_result(res)
    assert "chase_skip 2" in line and "unexplained 0" in line
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_4_without_the_skip_line_stays_unexplained_pinned():
    bt = bt_dict(ranked=FINAL, picks=["HYNX", "GDXD"], comp=COMP)
    res = opp.compare("2026-11-30", bt, _live([]), {}, {}, None, "")
    assert reasons(res)["HYNX"] == "unexplained" and opp.is_error(res)


def test_5_skip_then_submitted_is_not_a_difference():
    """A later production submit of the same name (ENTRY SUBMITTED) means there is nothing to explain."""
    bt = bt_dict(ranked=FINAL, picks=["HYNX"], comp=COMP)
    res = opp.compare("2026-11-30", bt, _live([HYNX_LINE], submitted=("HYNX", "GDXD", "BMNZ")), {}, {}, None, "")
    assert "HYNX" not in reasons(res)


def test_6_live_dict_without_the_key_still_works():
    """Older callers / fixtures build the live dict without `chase_skips`."""
    bt = bt_dict(ranked=FINAL, picks=["HYNX"], comp=COMP)
    live = live_dict(final=FINAL, submitted=["GDXD"], scored=COMP)
    assert "chase_skips" not in live
    res = opp.compare("2026-11-30", bt, live, {}, {}, None, "")
    assert reasons(res)["HYNX"] == "unexplained"


def test_7_parse_live_carries_chase_skips_from_the_engine_text():
    text = "\n".join([
        "2026-11-30 14:35:06 | INFO | trading.orb_engine:4860 | [ORB PREPLACE] reconcile final top-8 of 16 ranked: "
        "['HYNX', 'GDXD'] | preplaced: ['HYNX', 'GDXD']", HYNX_LINE,
        "2026-11-30 14:35:06 | INFO | trading.orb_engine:6432 | ORB ENTRY SUBMITTED: GDXD order=3c47 qty=200 entry=$24.99 stop=$24.05 trade_id=912"])
    live = opp.parse_live(text)
    assert live["chase_skips"] == {"HYNX": "breakout extended past limit (ask $11.34 + buf $0.02 = $11.36 > limit $11.29)"}
    assert live["submitted"] == ["GDXD"]


def test_8_engine_line_filter_keeps_the_skip_line():
    assert es.is_engine_line(HYNX_LINE) if hasattr(es, "is_engine_line") else any(p in HYNX_LINE for p in es.ENGINE_LINE_PATTERNS)
    assert "ENTRY SKIPPED" in es.ENGINE_LINE_PATTERNS and "chase_skip" in opp.REASONS
