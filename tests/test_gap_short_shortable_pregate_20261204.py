"""GAPSHORT 2026-12-04: the shortability / threshold gate runs BEFORE the top-K (spec docs/gap_short_shortable_pregate_20261204.md)."""
import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import gap_short_paper as gp  # noqa: E402
import gap_short_parity as gpar  # noqa: E402
import locate_ledger as ll  # noqa: E402
from data_sources.alpaca_client import AlpacaClient  # noqa: E402
from trading import gap_short_rules as R  # noqa: E402

DAY = "2026-12-03"
NOW = datetime(2026, 12, 3, 9, 20, tzinfo=R.ET)
TS = datetime(2026, 12, 3, 9, 10, tzinfo=R.ET)


def _cands(n, l1=9e6):
    """n gap-ranked candidates C01 (largest gap) .. Cnn, all L1-qualified."""
    return [{"symbol": f"C{i:02d}", "gap": 0.50 - i * 0.01, "l1": l1, "pm_last": 10.0} for i in range(1, n + 1)]


def test_1_gate_before_topk_keeps_ten_in_gap_order():
    bad = {"C01", "C03", "C05"}
    kept, examined = R.select_picks_detail(_cands(13), eligible=lambda c: c["symbol"] not in bad)
    assert [c["symbol"] for c in kept] == ["C02", "C04"] + [f"C{i:02d}" for i in range(6, 14)]
    assert len(kept) == 10 and len(examined) == 13
    assert [e["outcome"] for e in examined if e["outcome"].startswith("gate:")] == ["gate:ineligible"] * 3


def test_2_lookup_cap_reached_returns_what_it_has():
    kept, examined = R.select_picks_detail(_cands(30), eligible=lambda c: False)
    assert kept == [] and len(examined) == R.MAX_GATE_LOOKUPS == 25
    kept, examined = R.select_picks_detail(_cands(30), eligible=lambda c: int(c["symbol"][1:]) > 20)
    assert [c["symbol"] for c in kept] == [f"C{i:02d}" for i in range(21, 26)] and len(examined) == 25


def test_3_eligible_none_is_the_bt_form():
    cands = _cands(14)
    cands[2]["l1"] = 10.0                      # a sub-cutoff name inside the top-10 still burns its slot in the BT form
    got = [c["symbol"] for c in R.select_picks(cands)]
    assert got == [f"C{i:02d}" for i in range(1, 11) if i != 3]
    assert got == [c["symbol"] for c in R.select_picks(cands, eligible=None)]


# ---- run_pick replay -----------------------------------------------------------------------------------------------------
@pytest.fixture
def paths(tmp_path, monkeypatch):
    """Redirect ledger/gappers/pause files to tmp and disable the asset-GET pacing."""
    monkeypatch.setattr(gp, "LEDGER", tmp_path / "ledger.csv")
    monkeypatch.setattr(gp, "GAPPERS", tmp_path / "gappers.csv")
    monkeypatch.setattr(gp, "PAUSE_FLAG", tmp_path / "pause.flag")
    monkeypatch.setattr(ll, "ASSET_GET_MIN_INTERVAL_S", 0)
    return tmp_path


def _bars(dollars):
    """Pre-market bars df of the given dollar volume."""
    ts = pd.Timestamp("2026-12-03 05:00", tz="America/New_York")
    return pd.DataFrame([{"timestamp": ts, "close": 1.0, "volume": dollars}])


def _session(assets, locates=None):
    """Session mock answering /v2/assets/<sym> from `assets` ({sym: body or int status}) and locate quotes from `locates`."""
    s = MagicMock(spec=requests.Session)

    def get(url, **kw):
        r = MagicMock(spec=requests.Response)
        r.text = ""
        if "/v1/locates/quotes" in url:
            r.status_code = 200
            r.json.return_value = {"quotes": [], "errors": [{"code": c, "symbol": sy, "message": "m"} for sy, c in (locates or {}).items()]}
            return r
        body = assets.get(url.rsplit("/", 1)[1], {"shortable": True, "borrow_status": "easy_to_borrow"})
        r.status_code = body if isinstance(body, int) else 200
        r.json.return_value = {} if isinstance(body, int) else body
        return r
    s.get.side_effect = get
    return s


def _field(syms):
    """snapshots + bars + universe for symbols in gap order (first = biggest gap)."""
    snaps = {s: {"latest_price": 10.0 * (1.9 - 0.05 * i), "latest_trade_ts": TS} for i, s in enumerate(syms)}
    return ({s: 10.0 for s in syms}, snaps, {s: _bars(9e6) for s in syms})


def _client(snaps, bars):
    c = MagicMock(spec=AlpacaClient)
    c.get_snapshots.return_value = snaps
    c.get_premarket_1min_bars_multi.return_value = bars
    return c


def _broker():
    b = MagicMock(spec=gp.PaperBroker)
    b.positions.return_value = {}
    b.orders_today.return_value = []
    b.short_at_open.return_value = {"id": "oid1", "status": "accepted"}
    return b


def _replay_1203():
    """12/03: 8 top gappers blocked (7 shortable=false + IONX threshold), 4 shortable gappers ranked 9-12."""
    syms = [f"S{i}" for i in range(1, 8)] + ["IONX", "OK1", "OK2", "OK3", "OK4"]
    assets = {f"S{i}": {"shortable": False, "borrow_status": "not_borrowable"} for i in range(1, 8)}
    assets["IONX"] = {"shortable": True, "borrow_status": "threshold_security"}
    return syms, assets


def test_4_run_pick_1203_replay(paths, caplog):
    caplog.set_level("INFO")
    syms, assets = _replay_1203()
    uni, snaps, bars = _field(syms)
    broker = _broker()
    assert gp.run_pick(False, _client(snaps, bars), broker, _session(assets), uni, NOW) == 0
    assert [c.args[0] for c in broker.short_at_open.call_args_list] == ["OK1", "OK2", "OK3", "OK4"]
    rows = {r["symbol"]: r for r in gp.read_ledger()}
    assert len(rows) == 12
    assert all(rows[f"S{i}"]["entry_status"] == "skipped" and rows[f"S{i}"]["note"] == "not shortable (asset.shortable=false)" for i in range(1, 8))
    assert rows["IONX"]["entry_status"] == "skipped" and rows["IONX"]["note"] == "threshold-list"
    assert all(rows[s]["entry_status"] == "accepted" for s in ("OK1", "OK2", "OK3", "OK4"))
    gaps = {r["symbol"]: r["picked"] for r in gp.read_ledger(gp.GAPPERS)}
    assert [gaps[s] for s in syms] == ["0"] * 8 + ["1"] * 4
    assert any("GAPSHORT PICK 2026-12-03: 12 gappers, 12 examined, 8 gate-skipped, 4 picks" in r.message for r in caplog.records)


@pytest.mark.parametrize("body", [{"shortable": None, "borrow_status": "easy_to_borrow"}, 500, 429])
def test_5_unknown_or_error_flags_never_exclude(paths, monkeypatch, body):
    monkeypatch.setattr(ll.time, "sleep", lambda s: None)
    uni, snaps, bars = _field(["AAA"])
    broker = _broker()
    gp.run_pick(False, _client(snaps, bars), broker, _session({"AAA": body}), uni, NOW)
    assert broker.short_at_open.call_count == 1 and gp.read_ledger()[0]["entry_status"] == "accepted"


def test_6_deadline_mid_walk_marks_remaining_not_submitted(paths):
    uni, snaps, bars = _field(["AAA", "BBB", "CCC"])
    times = iter([datetime(2026, 12, 3, 9, 27, 0, tzinfo=R.ET)] + [datetime(2026, 12, 3, 9, 27, 40, tzinfo=R.ET)] * 5)
    broker = _broker()
    gp.run_pick(False, _client(snaps, bars), broker, _session({}), uni, NOW, clock=lambda: next(times))
    rows = {r["symbol"]: r for r in gp.read_ledger()}
    assert broker.short_at_open.call_count == 1
    assert rows["BBB"]["entry_status"] == rows["CCC"]["entry_status"] == "not_submitted" and rows["CCC"]["note"] == "opg deadline"


def test_7_parity_classification_and_live_only_rank(paths):
    skipped = {"entry_status": "skipped", "note": "not shortable (asset.shortable=false)"}
    assert gpar.classify_bt_only("S1", skipped, {"universe": {"S1"}, "open_price": 10.0}) == "not_shortable"
    assert gpar.classify_bt_only("IONX", {"entry_status": "skipped", "note": "threshold-list"}, {"open_price": 10.0}) == "rejected_htb"
    lg = {f"G{i:02d}": {"picked": "1" if i != 11 else "0", "gap_pct": str(60 - i), "l1": "1e6"} for i in range(1, 13)}
    lg["G11"]["picked"] = "1"                                             # live picked its 11th-by-gap name (gate skipped 3 above it)
    live_row = {"date": DAY, "symbol": "G11", "entry_status": "accepted", "order_id": "x", "gap_pct": "49"}
    out = gpar.compare(DAY, [], [live_row], {"live_gappers": lg, "universe": {"G11"}})
    assert out[0]["side"] == "live_only" and out[0]["reason"] == "rank_displaced_live"
    out = gpar.compare(DAY, [], [dict(live_row, symbol="G03")], {"live_gappers": lg, "universe": {"G03"}})
    assert out[0]["reason"] == "universe_diff"                            # inside the BT's top 10 -> not a rank effect


def test_8_dry_run_prints_gate_outcomes_and_writes_nothing(paths, capsys):
    syms, assets = _replay_1203()
    uni, snaps, bars = _field(syms)
    broker = _broker()
    gp.run_pick(True, _client(snaps, bars), broker, _session(assets), uni, NOW)
    broker.short_at_open.assert_not_called()
    assert not gp.LEDGER.exists() and not gp.GAPPERS.exists()
    out = capsys.readouterr().out
    assert out.count("not shortable (asset.shortable=false)") == 7 and "threshold-list" in out and "dry_run" in out
