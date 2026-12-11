"""2026-12-11 IREZ: a cancel is confirmed only by a TERMINAL broker status (docs/hod_cancel_confirm_terminal_20261211.md).
The post-cancel GET used to declare 'cancelled' on filled_qty alone, while the order was still pending_cancel and
could fill 1 share in the 0.2-3 s before the cancel landed."""
import dataclasses
import time as _real_time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import trading.hod_break_engine as hbe
from tests.test_hod_live_resting import live_engine, admit, BIG_VOL_ARM

NEW_ARM = dict(BIG_VOL_ARM, level=11.5, trigger=11.51, limit=11.5173, stop=10.9)


def _o(oid, status, fq=0, px=None):
    """A broker order dict as AlpacaClient.get_order returns it."""
    return {'id': oid, 'status': status, 'filled_qty': fq, 'filled_avg_price': px}


def _script(alpaca, oid, reads):
    """get_order returns `reads` in call order for `oid` (the last repeats); other ids read 'new'."""
    state = {'i': 0}

    def _get(x):
        if x != oid:
            return _o(x, 'new')
        r = reads[min(state['i'], len(reads) - 1)]
        state['i'] += 1
        return r
    alpaca.get_order.side_effect = _get
    return state


@pytest.fixture
def fake_time(monkeypatch):
    """Module `time` with a recording sleep (no test sleeps for real); everything else is the real clock."""
    t = SimpleNamespace(sleep=MagicMock(), time=_real_time.time, monotonic=_real_time.monotonic)
    monkeypatch.setattr(hbe, 'time', t)
    return t


def _armed(hod_live_alpaca, hod_live_db, hod_live_sm, hod_live_stream, tmp_path):
    e = live_engine(hod_live_alpaca, hod_live_db, hod_live_sm, hod_live_stream, tmp_path)
    admit(e)
    cand = e.candidates['ABC']
    e._arm_live_order(cand, dict(BIG_VOL_ARM))
    return e, cand, cand.live_order['order_id']


def test_irez_replay_fill_during_pending_cancel_is_registered_no_replacement(
        hod_live_alpaca, hod_live_db, hod_live_sm, hod_live_stream, tmp_path, fake_time):
    e, cand, oid = _armed(hod_live_alpaca, hod_live_db, hod_live_sm, hod_live_stream, tmp_path)
    _script(hod_live_alpaca, oid, [_o(oid, 'new'), _o(oid, 'pending_cancel'), _o(oid, 'canceled', 1, 29.37)])
    e._arm_live_order(cand, dict(NEW_ARM))
    assert hod_live_alpaca.submit_stop_limit_order.call_count == 1          # no replacement
    hod_live_sm.add_watch.assert_called_once()
    assert hod_live_sm.add_watch.call_args.kwargs['shares'] == 1
    assert cand.live_filled is True and 'ABC' in e.positions


def test_common_case_pending_then_canceled_confirms_and_replaces(
        hod_live_alpaca, hod_live_db, hod_live_sm, hod_live_stream, tmp_path, fake_time):
    e, cand, oid = _armed(hod_live_alpaca, hod_live_db, hod_live_sm, hod_live_stream, tmp_path)
    _script(hod_live_alpaca, oid, [_o(oid, 'new'), _o(oid, 'pending_cancel'), _o(oid, 'canceled')])
    e._arm_live_order(cand, dict(NEW_ARM))
    assert hod_live_alpaca.submit_stop_limit_order.call_count == 2          # replacement placed
    assert cand.live_order is not None and cand.live_order['order_id'] != oid
    assert 'ABC' not in e.positions and not cand.live_filled
    assert fake_time.sleep.called


def _hold(e, cand, oid, alpaca):
    _script(alpaca, oid, [_o(oid, 'new')] + [_o(oid, 'pending_cancel')] * 40)
    e._arm_live_order(cand, dict(NEW_ARM))


def test_budget_exhausted_holds_tracking_one_warning_no_replacement(
        hod_live_alpaca, hod_live_db, hod_live_sm, hod_live_stream, tmp_path, fake_time, caplog):
    e, cand, oid = _armed(hod_live_alpaca, hod_live_db, hod_live_sm, hod_live_stream, tmp_path)
    with caplog.at_level('WARNING'):
        _hold(e, cand, oid, hod_live_alpaca)
    assert cand.live_order is not None and cand.live_order['order_id'] == oid
    assert cand.live_order['cancel_pending']['reason'] == 'replace'
    assert hod_live_alpaca.submit_stop_limit_order.call_count == 1
    assert 'ABC' in e._live_cap_slots
    assert len([r for r in caplog.records if 'not confirmed' in r.getMessage()]) == 1
    assert fake_time.sleep.call_count == int(round(hbe.CANCEL_CONFIRM_MAX_S / hbe.CANCEL_CONFIRM_STEP_S))


def test_held_order_resolved_by_poll_canceled_dropped_with_parity_row(
        hod_live_alpaca, hod_live_db, hod_live_sm, hod_live_stream, tmp_path, fake_time):
    e, cand, oid = _armed(hod_live_alpaca, hod_live_db, hod_live_sm, hod_live_stream, tmp_path)
    _hold(e, cand, oid, hod_live_alpaca)
    _script(hod_live_alpaca, oid, [_o(oid, 'canceled')])
    e._poll_live_fills()
    assert cand.live_order is None and 'ABC' not in e._live_cap_slots
    assert 'cancelled' in open(e.live_parity_ledger_path).read()


def test_held_order_resolved_by_poll_with_fill_registers_shares(
        hod_live_alpaca, hod_live_db, hod_live_sm, hod_live_stream, tmp_path, fake_time):
    e, cand, oid = _armed(hod_live_alpaca, hod_live_db, hod_live_sm, hod_live_stream, tmp_path)
    _hold(e, cand, oid, hod_live_alpaca)
    _script(hod_live_alpaca, oid, [_o(oid, 'canceled', 5, 11.02)])
    e._poll_live_fills()
    assert hod_live_sm.add_watch.call_args.kwargs['shares'] == 5
    assert cand.live_filled is True and 'ABC' in e.positions


def test_unchanged_level_hole_poll_still_resolves_held_order(
        hod_live_alpaca, hod_live_db, hod_live_sm, hod_live_stream, tmp_path, fake_time):
    e, cand, oid = _armed(hod_live_alpaca, hod_live_db, hod_live_sm, hod_live_stream, tmp_path)
    _hold(e, cand, oid, hod_live_alpaca)
    n = hod_live_alpaca.cancel_order.call_count
    e._arm_live_order(cand, dict(BIG_VOL_ARM))  # unchanged vs the held order -> early return, no new cancel/order
    assert hod_live_alpaca.cancel_order.call_count == n
    assert hod_live_alpaca.submit_stop_limit_order.call_count == 1
    _script(hod_live_alpaca, oid, [_o(oid, 'canceled', 0)])
    e._poll_live_fills()
    assert cand.live_order is None
    assert n >= 1


def test_cancel_all_resting_middle_slow_others_dropped_slow_held_then_resolved(
        hod_live_alpaca, hod_live_db, hod_live_sm, hod_live_stream, tmp_path, fake_time):
    e = live_engine(hod_live_alpaca, hod_live_db, hod_live_sm, hod_live_stream, tmp_path)
    ids = {}
    admit(e)                                   # only ABC passes the ADV gate; clone it for the other two names
    for sym in ('BBB', 'CCC'):
        e.candidates[sym] = dataclasses.replace(e.candidates['ABC'], symbol=sym)
    for sym in ('ABC', 'BBB', 'CCC'):
        c = e.candidates[sym]
        e._arm_live_order(c, dict(BIG_VOL_ARM))
        ids[sym] = c.live_order['order_id']
    slow = ids['BBB']

    def _get(x):
        if x == slow:
            return _o(x, 'pending_cancel')
        return _o(x, 'canceled')
    hod_live_alpaca.get_order.side_effect = _get
    e._cancel_all_resting('fill cap reached')
    assert e.candidates['ABC'].live_order is None and e.candidates['CCC'].live_order is None
    assert e.candidates['BBB'].live_order is not None
    hod_live_alpaca.get_order.side_effect = lambda x: _o(x, 'canceled')
    e._poll_live_fills()
    assert e.candidates['BBB'].live_order is None


def test_fast_broker_first_get_canceled_no_sleep(
        hod_live_alpaca, hod_live_db, hod_live_sm, hod_live_stream, tmp_path, fake_time):
    e, cand, oid = _armed(hod_live_alpaca, hod_live_db, hod_live_sm, hod_live_stream, tmp_path)
    _script(hod_live_alpaca, oid, [_o(oid, 'new'), _o(oid, 'canceled')])
    e._cancel_live_order(cand, 'flat_minute')
    assert cand.live_order is None
    fake_time.sleep.assert_not_called()
