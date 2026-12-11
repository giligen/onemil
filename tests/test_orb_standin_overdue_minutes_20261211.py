"""12/11 YHGJ: an opening-window minute overdue by the clock is provably missing
(spec docs/orb_standin_overdue_minutes_20261211.md)."""
from __future__ import annotations

import logging
from datetime import datetime, timezone

import pytest

from tests.test_orb_grace_waitlist_20261008 import (  # noqa: F401  (fixtures + helpers)
    engine, rank_engine, _seed, _standin, _select)
from tests.test_orb_range_sweep_hardening_20261110 import Clock
from tests.test_orb_standin_requires_bt_row_20261204 import _bars
from trading.orb_engine import _classify_rangeless, _interior_missing_minutes

DAY = (2026, 12, 11)


def _z(h, m, s=0):
    """UTC instant on the incident day (14Z = 09:xx ET, EST)."""
    return datetime(*DAY, h, m, s, tzinfo=timezone.utc)


def _hm(stamps):
    """UTC Timestamps -> 'HH:MM' UTC strings."""
    return [t.strftime('%H:%M') for t in stamps]


class TestOverdueClock:
    def test_yhgj_replay(self):
        b = _bars([0], day=DAY)
        assert _hm(_interior_missing_minutes(b, now=_z(14, 35, 1))) == ['14:31', '14:32', '14:33']
        assert _classify_rangeless(b, now=_z(14, 35, 1)) == 'short_window_interior_gap'

    def test_nothing_closed_long_enough_is_trailing(self):
        b = _bars([0], day=DAY)
        assert _interior_missing_minutes(b, now=_z(14, 31, 30)) == []
        assert _classify_rangeless(b, now=_z(14, 31, 30)) == 'short_window_trailing'

    def test_consolidation_lag_case_pinned(self):
        b = _bars([0, 1, 2, 3], day=DAY)
        assert _classify_rangeless(b, now=_z(14, 35, 25)) == 'short_window_trailing'
        assert _hm(_interior_missing_minutes(b, now=_z(14, 36, 5))) == ['14:34']
        assert _classify_rangeless(b, now=_z(14, 36, 5)) == 'short_window_interior_gap'

    def test_boundary_is_inclusive_at_60s(self):
        b = _bars([0, 1, 2, 3], day=DAY)
        assert _hm(_interior_missing_minutes(b, now=_z(14, 36, 0))) == ['14:34']
        assert _interior_missing_minutes(b, now=_z(14, 35, 59)) == []


@pytest.mark.parametrize('minutes,cls,missing', [
    ([0, 3], 'short_window_interior_gap', ['14:31', '14:32']),
    ([0, 2, 3, 4], 'short_window_interior_gap', ['14:31']),
    ([0, 1, 2, 3], 'short_window_trailing', []),
    ([0], 'short_window_trailing', []),
    ([1, 2], 'no_open_bar', []),
])
def test_now_none_is_bars_only_rule(minutes, cls, missing):
    b = _bars(minutes, day=DAY)
    assert _classify_rangeless(b) == cls
    assert _hm(_interior_missing_minutes(b)) == missing


class TestSweepAndStandin:
    def test_sweep_yhgj_interior_logged_once_and_no_standin(self, engine, rank_engine, caplog):
        caplog.set_level(logging.INFO)
        engine.sweep_retry_delay_s = 0.01
        engine.build_universe(source_loader=lambda: ['YHGJ'])
        engine.alpaca.get_1min_bars_multi = lambda symbols, lookback_minutes=60: {
            s: _bars([0], day=DAY) for s in symbols}
        with Clock(_z(14, 35, 1)):
            engine._ensure_ranges_post_open()   # pass 1 + retry
        assert engine._sweep_classes_today['YHGJ'] == 'short_window_interior_gap'
        never = [r.getMessage() for r in caplog.records
                 if 'YHGJ opening range can never complete' in r.getMessage()]
        assert len(never) == 1
        assert '09:31,09:32,09:33' in never[0] and '(overdue by the clock)' in never[0]
        # mirror of the 12/04 stand-in test: the class removes the stand-in, next name keeps its slot
        e = rank_engine
        _seed(e, ['A', 'B'], ['YHGJ'])
        _standin(e, 'YHGJ')
        e._provisional_veto_reason['YHGJ'] = 'pdr_veto'
        e._sweep_classes_today['YHGJ'] = engine._sweep_classes_today['YHGJ']
        assert e._provisional_standins() == []
        _select(e, ['A', 'B'])
        assert e._built == ['A', 'B']
