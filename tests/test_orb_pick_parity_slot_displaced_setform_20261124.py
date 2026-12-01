"""ORB pick parity: a BT top-K name the reconcile cancelled (no production `ORB SCORED` line, so no live rank) is
`slot_displaced` when the live final set minus the live-only names equals the BT top-(K-n) and the name is one of the
BT ranks K-n+1..K (2026-11-24 SKDD, 9th behind the rangeless NSLR stand-in, cancelled `preplace_reconcile`)."""
from __future__ import annotations

from scripts import orb_pick_parity as opp
from tests.test_orb_pick_parity_20261111 import bt_dict, live_dict, reasons

BT = ["RAMZ", "NVDQ", "AMDD", "MUZ", "MUD", "BOIL", "CRCD", "SKDD"]
LIVE = ["RAMZ", "NVDQ", "AMDD", "NSLR", "MUZ", "MUD", "BOIL", "CRCD"]
COMP = {s: (0.3, "Q3") for s in BT + ["NSLR"]}


def _bt():
    return bt_dict(ranked=BT, picks=["RAMZ", "NVDQ", "MUZ", "MUD", "CRCD", "SKDD"], comp={s: COMP[s] for s in BT},
                   vetoes={"AMDD": "pdr", "BOIL": "pdr"}, day_symbols=sorted(BT + ["UVXY", "NVDS"]))


def _live(submitted=("RAMZ", "NVDQ", "MUZ", "MUD", "SKDD", "CRCD")):
    scored = {s: COMP[s] for s in LIVE}          # SKDD has NO production score (cancelled by the reconcile)
    live = live_dict(final=LIVE, submitted=list(submitted), scored=scored, range_done=LIVE + ["SKDD"],
                     vetoes={"AMDD": "pdr", "NSLR": "pdr", "BOIL": "pdr"}, provisional=["SKDD"],
                     seen=" ".join(LIVE + ["SKDD"]))
    live["final_ranges"] = {"SKDD": (10.51, 10.05)}
    return live


def test_1_1124_skdd_is_slot_displaced_by_the_standin():
    res = opp.compare("2026-11-24", _bt(), _live(), {}, {}, None, "")
    r = reasons(res)
    assert r["SKDD"] == "slot_displaced" and r["NSLR"] == "universe_live_only"
    d = next(x["detail"] for x in res["differences"] if x["symbol"] == "SKDD")
    assert "live rank unknown" in d and "BT #8" in d and "NSLR" in d
    assert res["n_unexplained"] == 0


def test_2_prefix_mismatch_stays_unexplained():
    """If the live final (minus live-only) is not the BT top-7, the set form proves nothing."""
    bt = _bt()
    bt["ranked"] = ["RAMZ", "NVDQ", "AMDD", "MUZ", "MUD", "BOIL", "ZZZQ", "SKDD"]
    bt["comp"]["ZZZQ"] = (0.3, "Q3"); bt["day_symbols"].append("ZZZQ")
    res = opp.compare("2026-11-24", bt, _live(), {}, {}, None, "")
    assert reasons(res)["SKDD"] == "unexplained"


def test_3_name_outside_the_displaced_tail_stays_unexplained():
    """BT #7 CRCD is in the live final; a BT name at rank <= K-n cannot have been displaced by one live-only name."""
    bt = _bt()
    bt["ranked"] = ["RAMZ", "NVDQ", "SKDD", "AMDD", "MUZ", "MUD", "BOIL", "CRCD"]   # SKDD now BT #3
    live = _live()
    res = opp.compare("2026-11-24", bt, live, {}, {}, None, "")
    assert reasons(res)["SKDD"] == "unexplained"


def test_4_rank_form_still_wins_when_a_live_rank_exists():
    live, bt = _live(), _bt()
    live["scored"]["SKDD"] = bt["comp"]["SKDD"] = (0.2, "Q3")        # scored 9th in the live field, same comp both sides
    res = opp.compare("2026-11-24", bt, live, {}, {}, None, "")
    d = next(x["detail"] for x in res["differences"] if x["symbol"] == "SKDD")
    assert reasons(res)["SKDD"] == "slot_displaced" and d.startswith("live rank 9 > K=8")


def test_5_no_live_only_name_never_reclassifies():
    live = _live()
    live["final"] = sorted(["RAMZ", "NVDQ", "AMDD", "MUZ", "MUD", "BOIL", "CRCD", "UVXY"])   # UVXY has a BT row
    live["scored"]["UVXY"] = (0.31, "Q4")
    res = opp.compare("2026-11-24", _bt(), live, {}, {}, None, "")
    assert reasons(res)["SKDD"] == "unexplained"
