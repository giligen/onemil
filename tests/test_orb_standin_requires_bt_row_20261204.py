"""A rangeless name burns a top-K stand-in slot only when the BT will have a row (2026-12-04).

Spec: docs/orb_standin_requires_bt_row_20261204.md (11/24 NSLR, 12/01 LINC): an interior
minute missing from the 09:30-09:34 window can never be filled, the BT drops the name
(< 5 bars), so the live stand-in must not burn a slot for it.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

import pandas as pd

from tests.test_orb_grace_waitlist_20261008 import (  # noqa: F401  (fixtures + helpers)
    engine, rank_engine, _seed, _standin, _select)
from tests.test_orb_range_sweep_hardening_20261110 import Clock, T0935
from trading.orb_engine import _classify_rangeless


def _bars(minutes, day=(2026, 11, 24), hour=14):
    """1-min bars at `hour`:30+m Z (14Z = EST, 13Z = EDT)."""
    return pd.DataFrame([{'timestamp': datetime(*day, hour, 30 + m, tzinfo=timezone.utc),
                          'open': 10.0, 'high': 10.1, 'low': 9.9, 'close': 10.0,
                          'volume': 1000} for m in minutes])


class TestClassify:
    def test_nslr_replay_is_interior_gap(self):
        assert _classify_rangeless(_bars([0, 3])) == 'short_window_interior_gap'

    def test_linc_replay_is_interior_gap(self):
        assert _classify_rangeless(_bars([0, 2, 3, 4], day=(2026, 12, 1))) == 'short_window_interior_gap'

    def test_contiguous_prefix_is_trailing(self):
        assert _classify_rangeless(_bars([0, 1, 2, 3])) == 'short_window_trailing'

    def test_open_bar_alone_is_trailing(self):
        assert _classify_rangeless(_bars([0])) == 'short_window_trailing'

    def test_no_open_bar(self):
        assert _classify_rangeless(_bars([1, 2])) == 'no_open_bar'

    def test_edt_date_pinned(self):
        b = _bars([0, 3], day=(2026, 7, 6), hour=13)
        assert _classify_rangeless(b) == 'short_window_interior_gap'


class TestSweepRecordsClass:
    def test_nslr_shaped_bars_recorded_split_and_logged_once(self, engine, caplog):
        caplog.set_level(logging.INFO)
        engine.sweep_retry_delay_s = 0.01
        engine.build_universe(source_loader=lambda: ['NSLR'])
        engine.alpaca.get_1min_bars_multi = lambda symbols, lookback_minutes=60: {
            s: _bars([0, 3], day=(2026, 11, 9)) for s in symbols}
        with Clock(T0935):
            engine._ensure_ranges_post_open()   # pass 1 + retry
        assert engine._sweep_classes_today['NSLR'] == 'short_window_interior_gap'
        msgs = [r.getMessage() for r in caplog.records]
        never = [m for m in msgs if 'NSLR opening range can never complete' in m]
        assert len(never) == 1                 # not repeated on the retry
        assert '09:31,09:32' in never[0] and 'no stand-in slot' in never[0]

    def test_summary_carries_the_split(self, engine, caplog):
        caplog.set_level(logging.INFO)
        engine.build_universe(source_loader=lambda: ['AAA', 'BBB'])
        engine._sweep_initial_missing = ['AAA', 'BBB']
        engine._sweep_classes_today = {'AAA': 'short_window_interior_gap',
                                       'BBB': 'short_window_trailing'}
        from zoneinfo import ZoneInfo
        et = datetime(2026, 11, 9, 9, 41, tzinfo=ZoneInfo('America/New_York'))
        engine._finalize_sweep(['AAA', 'BBB'], et)
        text = ' '.join(r.getMessage() for r in caplog.records)
        assert 'short_window [AAA,BBB] (interior 1 / trailing 1)' in text



class TestStandInSkipsBtRowlessNames:
    def test_interior_gap_gets_no_standin_and_skdd_keeps_slot(self, rank_engine):
        """11/24 replay: NSLR (pdr_veto stand-in) must not displace SKDD from the top-K."""
        e = rank_engine
        _seed(e, ['A', 'B'], ['VETO'])
        _standin(e, 'VETO')
        e._provisional_veto_reason['VETO'] = 'pdr_veto'
        e._sweep_classes_today['VETO'] = 'short_window_interior_gap'
        assert e._provisional_standins() == []
        _select(e, ['A', 'B'])
        assert e._built == ['A', 'B']          # B (the "SKDD") is placed, not cancelled

    def test_no_open_bar_gets_no_standin(self, rank_engine):
        e = rank_engine
        _seed(e, ['A'], ['VETO'])
        _standin(e, 'VETO')
        e._provisional_veto_reason['VETO'] = 'pdr_veto'
        e._sweep_classes_today['VETO'] = 'no_open_bar'
        assert e._provisional_standins() == []

    def test_trailing_keeps_standin_and_burns_slot(self, rank_engine):
        e = rank_engine
        _seed(e, ['A', 'B'], ['VETO'])
        _standin(e, 'VETO')
        e._provisional_veto_reason['VETO'] = 'pdr_veto'
        e._sweep_classes_today['VETO'] = 'short_window_trailing'
        assert [t.symbol for t in e._provisional_standins()] == ['VETO']
        _select(e, ['A', 'B'])
        assert e._built == ['A']               # 10/08 behaviour pinned

    def test_missing_class_keeps_standin_and_warns(self, rank_engine, caplog):
        caplog.set_level(logging.INFO)
        e = rank_engine
        _seed(e, ['A', 'B'], ['VETO'])
        _standin(e, 'VETO')
        e._provisional_veto_reason['VETO'] = 'pdr_veto'
        assert [t.symbol for t in e._provisional_standins(log=True)] == ['VETO']
        assert any(r.levelno == logging.WARNING and 'no sweep class' in r.getMessage()
                   for r in caplog.records)

    def test_phantom_still_excluded_and_spread_standin_unchanged(self, rank_engine):
        import time
        e = rank_engine
        _seed(e, ['A', 'B'], ['MIN', 'WIDE'])
        _standin(e, 'MIN')
        _standin(e, 'WIDE')
        e._snapshot_cache['MIN'] = {'volume': 188, 'open': 13.68}
        e._spread_quote_cache['WIDE'] = (time.time(), e.max_spread_bps + 100)
        e._sweep_classes_today['MIN'] = 'short_window_trailing'
        e._sweep_classes_today['WIDE'] = 'short_window_trailing'
        assert [t.symbol for t in e._provisional_standins()] == ['WIDE']
