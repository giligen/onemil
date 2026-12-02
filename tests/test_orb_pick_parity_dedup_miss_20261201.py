"""ORB pick parity, 2026-12-01 BMNU/MSTU: (1) a production fill outside the final set whose family / super-group a final
name already holds is `dedup_miss` on days before the dedup slot memory went live (2026-12-02, commit 24161a8) and stays
`unexplained` after it; (2) `live_ranks` applies the engine's dedup, so family / super-group duplicates no longer inflate
the live rank of the BT name they displaced (12/01: MSTU, BITU, ETHT, ETHU sat ahead of BMNU only because live had no
memory of MSTX -> BMNU 13th; deduped it is 9th = K + 1 behind the LINC stand-in -> `slot_displaced`)."""
from __future__ import annotations

from scripts import orb_pick_parity as opp
from tests.test_orb_pick_parity_20261111 import bt_dict, live_dict, reasons

BT = ["MSTX", "CRCG", "SMCX", "UMC", "BULL", "BOIL", "WDS", "BMNU"]
FINAL = ["MSTX", "LINC", "CRCG", "SMCX", "UMC", "BULL", "BOIL", "WDS"]
# the 12/01 production field in live ranking order (quintile Q4 first, then composite DESC)
SCORED = {"LINC": (0.3643, "Q4"), "CRCG": (0.364, "Q4"), "MSTU": (0.363, "Q4"), "SMCX": (0.3545, "Q4"),
          "UMC": (0.3488, "Q4"), "BULL": (0.3141, "Q4"), "BOIL": (0.5431, "Q5"), "BITU": (0.5191, "Q5"),
          "WDS": (0.5148, "Q5"), "ETHT": (0.5036, "Q5"), "ETHU": (0.4735, "Q5"), "BMNU": (0.4717, "Q5")}
COMP = {s: SCORED.get(s, (0.3851, "Q4")) for s in BT}      # MSTX: preplaced, no production score line


def _bt():
    # 12/01 BT picks: MSTX (and CRCG, a chase skip, left out of this replay)
    return bt_dict(ranked=BT, picks=["MSTX"], comp=COMP, day_symbols=sorted(set(BT) | set(SCORED) - {"LINC"}))


def _live():
    return live_dict(final=FINAL, submitted=["MSTX", "MSTU"], scored=SCORED, range_done=sorted(set(FINAL) | set(SCORED)),
                     vetoes={"LINC": "pdr"}, provisional=["MSTX"], seen=" ".join(sorted(set(FINAL) | set(SCORED))))


def _fills(sym="MSTU", pool="production", et="09:35:16"):
    return {sym: {"pool": pool, "composite": None, "filled_et": et, "status": "filled"}}


def test_1_1201_replay_mstu_dedup_miss_bmnu_slot_displaced_unexplained_zero():
    res = opp.compare("2026-12-01", _bt(), _live(), _fills(), {}, None, "")
    r = reasons(res)
    assert r["MSTU"] == "dedup_miss" and r["BMNU"] == "slot_displaced" and r["LINC"] == "universe_live_only"
    d = {x["symbol"]: x["detail"] for x in res["differences"]}
    assert "family mstr_leveraged" in d["MSTU"] and "MSTX" in d["MSTU"]
    assert "live rank 9" in d["BMNU"]
    assert res["n_unexplained"] == 0


def test_2_after_the_fix_went_live_the_same_fill_is_unexplained():
    res = opp.compare("2026-12-02", _bt(), _live(), _fills(), {}, None, "")
    r = reasons(res)
    assert r["MSTU"] == "unexplained" and r["BMNU"] == "slot_displaced"
    d = next(x["detail"] for x in res["differences"] if x["symbol"] == "MSTU")
    assert "should have dropped it" in d
    assert res["n_unexplained"] == 1


def test_3_live_ranks_apply_the_dedup():
    ranks = opp.live_ranks(_live())
    assert ranks["MSTX"] == 1 and ranks["BMNU"] == 9
    for dup in ("MSTU", "BITU", "ETHT", "ETHU"):       # mstr family / lev_long super-group behind MSTX
        assert dup not in ranks


def test_4_fill_with_no_family_holder_stays_unexplained():
    live = _live()
    live["scored"]["ZZZQ"] = (0.2, "Q3"); live["submitted"].append("ZZZQ"); live["range_done"].append("ZZZQ")
    bt = _bt(); bt["day_symbols"].append("ZZZQ")
    res = opp.compare("2026-12-01", bt, live, _fills("ZZZQ"), {}, None, "")
    assert reasons(res)["ZZZQ"] == "unexplained"
    assert "neither provisional nor late" in next(x["detail"] for x in res["differences"] if x["symbol"] == "ZZZQ")
