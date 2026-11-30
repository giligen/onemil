"""2026-11-30 FLY: a partial-fill top-up whose tail registry sync resized the OCO left the resting order carrying the
dead pre-resize leg ids, so the full fill cancelled the wrong legs. Spec: docs/hod_partial_topup_stale_legs_20261130.md."""
import json
import logging
from unittest.mock import MagicMock

import pytest

from data_sources.alpaca_client import AlpacaAPIError
from trading.hod_break_engine import HodBreakEngine, Candidate, Position
from tests.hod_fills_helper import set_our_fills
from tests.test_hod_reconcile_adopt_race_20261120 import _engine, _net_engine, LOG
from tests.test_hod_break_engine_boot_defects import real_db, mock_alpaca, mock_sm, TODAY  # noqa: F401  (fixtures)

PARTIAL = {'status': 'partially_filled', 'filled_qty': 10, 'filled_avg_price': 20.68}
FILLED = {'status': 'filled', 'filled_qty': 73, 'filled_avg_price': 20.68}


def _fly(eng, order_id='bb7d2626', trade_id=None):
    """FLY candidate with a tracked, unbooked 73-sh resting order (the engine's real live_order keys)."""
    cand = Candidate(symbol='FLY', day_open=19.0, adv20=1e6)
    cand.live_order = {'order_id': order_id, 'coid': 'hod-rest-FLY-11-30-ab12cd34', 'qty': 73, 'stop': 20.04, 'limit': 20.74,
                       'level': 20.6, 'trigger': 20.72, 'booked_qty': 0, 'tp_leg_id': '', 'sl_leg_id': '', 'trade_id': trade_id}
    eng.candidates['FLY'] = cand
    return cand


def _wire(mock_alpaca, broker_qty=48):
    """Broker long `broker_qty`; every OCO gets distinct ids oco-N/sl-N and its qty is recorded; cancel_order is
    recorded; cancelled legs report canceled/0 filled."""
    state = {'n': 0, 'qty': [], 'cancels': []}
    mock_alpaca.get_open_positions.return_value = [{'symbol': 'FLY', 'qty': broker_qty, 'avg_entry_price': 20.68}]
    set_our_fills(mock_alpaca, {'FLY': broker_qty})

    def oco(symbol, qty, limit_price, stop_price):
        state['n'] += 1; state['qty'].append(qty)
        return {'id': f"oco-{state['n']}", 'legs': [{'id': f"sl-{state['n']}", 'type': 'stop'}]}
    mock_alpaca.submit_oco_sell_order.side_effect = oco
    mock_alpaca.cancel_order.side_effect = lambda lid: state['cancels'].append(lid)
    mock_alpaca.get_order.side_effect = lambda oid: {'status': 'canceled', 'filled_qty': 0}
    return state


def _step1(real_db, mock_alpaca, mock_sm, tmp_path, caplog=None):
    """First (partial 10/73) fill while the broker already holds 48."""
    state = _wire(mock_alpaca, 48)
    eng = _engine(mock_alpaca, real_db, mock_sm, tmp_path)
    cand = _fly(eng); lo = cand.live_order
    eng._on_live_fill(cand, lo, dict(PARTIAL), 'partially_filled')
    return eng, cand, lo, state


def test_1_resized_legs_written_back_to_resting_order(real_db, mock_alpaca, mock_sm, tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger=LOG):
        eng, cand, lo, state = _step1(real_db, mock_alpaca, mock_sm, tmp_path)
    pos = eng.positions['FLY']
    assert state['qty'] == [10, 48]
    assert lo['tp_leg_id'] == 'oco-2' and lo['sl_leg_id'] == 'sl-2'
    assert pos.tp_leg_id == 'oco-2' and pos.sl_leg_id == 'sl-2'
    saved = json.dumps(json.load(open(tmp_path / 'state.json')))
    assert 'sl-2' in saved and 'sl-1' not in saved
    msgs = [r for r in caplog.records if 'now carries the resized safety-net legs' in r.getMessage()]
    assert len(msgs) == 1 and msgs[0].levelno == logging.INFO


def test_2_full_fill_cancels_the_live_resized_legs(real_db, mock_alpaca, mock_sm, tmp_path, caplog):
    eng, cand, lo, state = _step1(real_db, mock_alpaca, mock_sm, tmp_path)
    state['cancels'].clear(); caplog.clear()
    mock_alpaca.get_open_positions.return_value = [{'symbol': 'FLY', 'qty': 73, 'avg_entry_price': 20.68}]
    set_our_fills(mock_alpaca, {'FLY': 73})
    with caplog.at_level(logging.INFO, logger=LOG):
        eng._on_live_fill(cand, lo, dict(FILLED), 'filled')
    pos = eng.positions['FLY']
    assert set(state['cancels']) >= {'oco-2', 'sl-2'}
    assert state['qty'][-1] == 73 and len(state['qty']) == 3
    assert not any(r.levelno >= logging.ERROR for r in caplog.records)
    assert pos.shares == 73 and pos.sl_leg_id == 'sl-3'
    assert mock_sm.add_watch.call_args.kwargs['shares'] == 73 and mock_sm.add_watch.call_args.kwargs['sl_leg_id'] == 'sl-3'


def test_3_union_cancels_registry_legs_when_lo_is_stale(real_db, mock_alpaca, mock_sm, tmp_path, caplog):
    state = _wire(mock_alpaca, 73)
    eng = _engine(mock_alpaca, real_db, mock_sm, tmp_path)
    cand = _fly(eng, trade_id=77); lo = cand.live_order
    lo.update(tp_leg_id='dead-tp', sl_leg_id='dead-sl', booked_qty=10)
    eng.positions['FLY'] = Position(symbol='FLY', trade_id=77, order_id=lo['order_id'], shares=48, limit_price=20.74, stop=20.04,
                                    target=21.97, level=20.6, submitted_at=None, tp_leg_id='oco-2', sl_leg_id='sl-2',
                                    fill_price=20.68, filled_at=None, status='open', client_order_id=lo['coid'], pattern_data={})
    with caplog.at_level(logging.WARNING, logger=LOG):
        eng._on_live_fill(cand, lo, dict(FILLED), 'filled')
    assert sorted(state['cancels']) == sorted(['dead-tp', 'dead-sl', 'oco-2', 'sl-2'])
    assert state['qty'] == [73]
    assert any('stale safety-net ids' in r.getMessage() and r.levelno == logging.WARNING for r in caplog.records)


def test_3b_other_trades_legs_are_never_touched(real_db, mock_alpaca, mock_sm, tmp_path):
    state = _wire(mock_alpaca, 73)
    eng = _engine(mock_alpaca, real_db, mock_sm, tmp_path)
    cand = _fly(eng, trade_id=77); lo = cand.live_order
    lo.update(tp_leg_id='dead-tp', sl_leg_id='dead-sl', booked_qty=10)
    eng.positions['FLY'] = Position(symbol='FLY', trade_id=999, order_id='other', shares=48, limit_price=20.74, stop=20.04,
                                    target=21.97, level=20.6, submitted_at=None, tp_leg_id='oco-2', sl_leg_id='sl-2',
                                    fill_price=20.68, filled_at=None, status='open', client_order_id='x', pattern_data={})
    eng._on_live_fill(cand, lo, dict(FILLED), 'filled')
    assert sorted(state['cancels']) == ['dead-sl', 'dead-tp']


@pytest.mark.parametrize('filled_leg', ['dead-sl', 'sl-2'])
def test_4_a_union_leg_that_filled_is_booked_no_replacement(real_db, mock_alpaca, mock_sm, tmp_path, filled_leg):
    state = _wire(mock_alpaca, 73)
    mock_alpaca.get_order.side_effect = lambda oid: ({'status': 'filled', 'filled_qty': 48, 'filled_avg_price': 19.9}
                                                     if oid == filled_leg else {'status': 'canceled', 'filled_qty': 0})
    eng = _engine(mock_alpaca, real_db, mock_sm, tmp_path)
    eng._book_settled_exit = MagicMock()
    cand = _fly(eng, trade_id=77); lo = cand.live_order
    lo.update(tp_leg_id='dead-tp', sl_leg_id='dead-sl', booked_qty=10)
    eng.positions['FLY'] = Position(symbol='FLY', trade_id=77, order_id=lo['order_id'], shares=48, limit_price=20.74, stop=20.04,
                                    target=21.97, level=20.6, submitted_at=None, tp_leg_id='oco-2', sl_leg_id='sl-2',
                                    fill_price=20.68, filled_at=None, status='open', client_order_id=lo['coid'], pattern_data={})
    eng._on_live_fill(cand, lo, dict(FILLED), 'filled')
    assert eng._book_settled_exit.call_count == 1 and eng._book_settled_exit.call_args.args[2][0] == filled_leg
    assert state['qty'] == []


def test_5_write_legs_helper_noops(real_db, mock_alpaca, mock_sm, tmp_path):
    eng = _engine(mock_alpaca, real_db, mock_sm, tmp_path)
    pos = Position(symbol='FLY', trade_id=77, order_id='o1', shares=48, limit_price=1.0, stop=0.5, target=2.0, level=1.0,
                   submitted_at=None, status='open')
    assert eng._write_legs_to_live_order('FLY', pos, 'a', 'b') is False                    # no candidate
    cand = _fly(eng, trade_id=5); cand.live_order = None
    assert eng._write_legs_to_live_order('FLY', pos, 'a', 'b') is False                    # no live order
    cand.live_order = {'order_id': 'zzz', 'trade_id': 5, 'tp_leg_id': 'x', 'sl_leg_id': 'y'}
    assert eng._write_legs_to_live_order('FLY', pos, 'a', 'b') is False                    # another trade
    assert cand.live_order['tp_leg_id'] == 'x' and cand.live_order['sl_leg_id'] == 'y'
    cand.live_order['trade_id'] = 77
    assert eng._write_legs_to_live_order('FLY', pos, 'a', 'b') is True
    assert cand.live_order['sl_leg_id'] == 'b'


def test_6_adopted_leg_qty_is_called_out(real_db, mock_alpaca, mock_sm, tmp_path, caplog):
    order = {'status': 'held', 'type': 'stop', 'qty': 48, 'stop_price': 19.04}
    eng = _net_engine(mock_alpaca, mock_sm, real_db, tmp_path, order, {'sl_leg_id': '4b11b2fa', 'tp_leg_id': ''})
    err = '40310000 insufficient qty'
    with caplog.at_level(logging.INFO, logger=LOG):
        assert eng._adopt_exit_coverage_stop('FLY', err, qty=73) == '4b11b2fa'
    assert any('covers 48/73 sh' in r.getMessage() and '19.04' in r.getMessage() for r in caplog.records)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=LOG):
        assert eng._adopt_exit_coverage_stop('FLY', err, qty=48) == '4b11b2fa'
    assert not any('covers' in r.getMessage() for r in caplog.records)


def test_7_integration_db_row_after_both_steps(real_db, mock_alpaca, mock_sm, tmp_path):
    eng, cand, lo, state = _step1(real_db, mock_alpaca, mock_sm, tmp_path)
    mock_alpaca.get_open_positions.return_value = [{'symbol': 'FLY', 'qty': 73, 'avg_entry_price': 20.68}]
    set_our_fills(mock_alpaca, {'FLY': 73})
    eng._on_live_fill(cand, lo, dict(FILLED), 'filled')
    rows = real_db.get_open_trades(TODAY, strategy='hod_break')
    assert len(rows) == 1 and rows[0]['shares'] == 73 and rows[0]['filled_qty'] == 73
    pd = json.loads(rows[0]['pattern_data'])
    assert pd['tp_leg_id'] == 'oco-3' and pd['sl_leg_id'] == 'sl-3'
