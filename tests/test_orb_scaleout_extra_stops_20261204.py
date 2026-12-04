"""2026-12-04 CBRZ (docs/orb_scaleout_extra_stops_20261204.md): a scale-out shrinks the plain extra stops
(exit-coverage / add stops) that hold shares before the +3R limit sell, never the bracket legs; FC sync closes rows."""
import json
import logging
import time
from datetime import date, datetime, timezone
from unittest.mock import MagicMock

import pytest

from data_sources.alpaca_client import AlpacaClient
from persistence.database import Database
from trading.orb_engine import ORBEngine
from trading.stop_monitor import StopMonitor
from tests.test_orb_add_on import _make_pos, orb_cfg, mock_db, mock_stop_monitor  # noqa: F401  (fixtures)
from tests.test_orb_add_on_bracket_leg_stop_20261124 import _build  # noqa: F401
from tests.test_orb_winner_stack_engine import _skeleton_engine, TestSyncDbAfterFc

SL, TP = 'sl-bracket-aaaa', 'tp-bracket-bbbb'


def _mon(orders, broker_qty=576, shares=576, sl=SL, tp=TP, scale_qty=115):
    """Real StopMonitor + MagicMock(spec=AlpacaClient) whose get_order serves `orders` {id: (qty, status)}."""
    c = MagicMock(spec=AlpacaClient)
    c.get_order.side_effect = lambda oid: {'id': oid, 'qty': orders[oid][0], 'status': orders[oid][1]}
    c.replace_order_qty.side_effect = lambda oid, q: {'id': f'new-{oid}', 'status': 'accepted'}
    c.submit_limit_sell_order.return_value = {'id': 'scale-1', 'status': 'accepted'}
    c.submit_stop_sell_order.return_value = {'id': 'restored-1', 'status': 'accepted'}
    c.get_open_positions.return_value = [{'symbol': 'CBRZ', 'qty': broker_qty, 'side': 'long'}]
    m = StopMonitor(api_key='k', api_secret='s', alpaca_client=c)
    m.add_watch(symbol='CBRZ', stop_price=12.0, shares=shares, tp_leg_id=tp, sl_leg_id=sl, trade_db_id=1,
                entry_price=11.0, risk_per_share=0.5, strategy='orb')
    m.arm_scale_out('CBRZ', 12.69, scale_qty)
    return m, c, m._watches['CBRZ']


BRACKET = {SL: (288, 'held'), TP: (288, 'new')}


def test_cbrz_replay_shrinks_coverage_stop_not_bracket():
    m, c, w = _mon({**BRACKET, 'cov-1': (288, 'new')})
    m._coverage_placed_ids['CBRZ'] = {'cov-1'}
    assert m._scale_submit_core('CBRZ', w) is True
    c.replace_order_qty.assert_called_once_with('cov-1', 173)
    c.submit_limit_sell_order.assert_called_once_with(symbol='CBRZ', qty=115, limit_price=12.69)
    assert m.coverage_order_ids('CBRZ') == {'new-cov-1'}
    assert w.sl_leg_id == SL and w.tp_leg_id == TP and w.scale_fail_count == 0


def test_monday_shape_registered_add_stop():
    m, c, w = _mon({**BRACKET, 'add-1': (288, 'new')})
    m.register_extra_stop('CBRZ', 'add-1')
    assert m._scale_submit_core('CBRZ', w) is True
    c.replace_order_qty.assert_called_once_with('add-1', 173)
    assert m.extra_sell_order_ids('CBRZ') == {'new-add-1'}
    c.submit_limit_sell_order.assert_called_once()


def test_deficit_larger_than_one_extra_cancels_then_shrinks(caplog):
    m, c, w = _mon({'e100': (100, 'new'), 'e288': (288, 'new')}, broker_qty=388, shares=388, sl='', tp='',
                   scale_qty=300)
    m.register_extra_stop('CBRZ', 'e100')
    m.register_extra_stop('CBRZ', 'e288')
    with caplog.at_level(logging.WARNING):
        assert m._scale_submit_core('CBRZ', w) is True
    c.cancel_order.assert_called_once_with('e288')
    c.replace_order_qty.assert_called_once_with('e100', 88)
    assert 'e288'[:8] in caplog.text and 'protected by the in-engine stop only' in caplog.text
    c.submit_limit_sell_order.assert_called_once()


def test_submit_failure_restores_shrunk_and_cancelled_extras():
    m, c, w = _mon({'e100': (100, 'new'), 'e288': (288, 'new')}, broker_qty=388, shares=388, sl='', tp='',
                   scale_qty=300)
    m.register_extra_stop('CBRZ', 'e100')
    m.register_extra_stop('CBRZ', 'e288')
    c.submit_limit_sell_order.side_effect = RuntimeError('boom')
    assert m._scale_submit_core('CBRZ', w) is False
    c.submit_stop_sell_order.assert_called_once_with('CBRZ', 288, 12.0)      # the cancelled one, re-placed
    c.replace_order_qty.assert_any_call('new-e100', 100)                      # the shrunk one, put back
    assert w.scale_fail_count == 1 and w.sl_leg_id == '' and w.tp_leg_id == ''


def test_submit_failure_restores_coverage_stop_to_288():
    m, c, w = _mon({**BRACKET, 'cov-1': (288, 'new')})
    m._coverage_placed_ids['CBRZ'] = {'cov-1'}
    c.submit_limit_sell_order.side_effect = RuntimeError('boom')
    assert m._scale_submit_core('CBRZ', w) is False
    c.replace_order_qty.assert_any_call('new-cov-1', 288)
    assert w.scale_fail_count == 1 and w.sl_leg_id == SL and w.tp_leg_id == TP


def test_free_enough_no_replace_old_path():
    m, c, w = _mon({SL: (173, 'held'), TP: (173, 'new')}, broker_qty=576, shares=576)
    assert m._scale_submit_core('CBRZ', w) is True
    c.replace_order_qty.assert_not_called()
    c.submit_limit_sell_order.assert_called_once()


def test_unreadable_extra_warns_no_submit(caplog):
    m, c, w = _mon({**BRACKET})           # 'add-x' missing -> KeyError from get_order
    m.register_extra_stop('CBRZ', 'add-x')
    with caplog.at_level(logging.WARNING):
        assert m._scale_submit_core('CBRZ', w) is False
    c.submit_limit_sell_order.assert_not_called()
    assert w.scale_fail_count == 1
    assert any(r.levelno == logging.WARNING and 'unreadable' in r.getMessage() for r in caplog.records)


def test_registry_unregister_and_terminal_extra_skipped():
    m, c, w = _mon({SL: (173, 'held'), TP: (173, 'new'), 'dead': (288, 'canceled')})
    m.register_extra_stop('CBRZ', 'dead')
    assert m._scale_submit_core('CBRZ', w) is True
    c.replace_order_qty.assert_not_called()
    m.unregister_extra_stop('CBRZ', 'dead')
    m.unregister_extra_stop('CBRZ', 'dead')       # idempotent
    assert m.extra_sell_order_ids('CBRZ') == set()


def test_engine_registers_and_unregisters_add_stop(orb_cfg, mock_db):
    eng, alpaca, sm, pos = _build(orb_cfg, mock_db, real_monitor=True)
    assert eng._resize_exit_legs_for_add(pos, 432) == 432
    assert sm.extra_sell_order_ids('RAMZ') == {'add-stop-1234'}
    eng._cancel_add_stops(pos)
    assert sm.extra_sell_order_ids('RAMZ') == set()


def test_fc_sync_closes_row_in_real_database(tmp_path):
    db = Database(db_path=str(tmp_path / 'c.db'), cache_path=str(tmp_path / 'c.db'),
                  trades_path=str(tmp_path / 't.db'))
    today = date.today().isoformat()
    tid = db.save_trade({
        'trade_date': today, 'symbol': 'RAMZ', 'side': 'buy', 'entry_price': 10.0,
        'stop_loss_price': 9.0, 'take_profit_price': 13.0, 'shares': 100, 'risk_per_share': 1.0,
        'total_risk': 100.0, 'risk_reward_ratio': 2.0, 'order_id': '', 'order_status': 'filled',
        'fill_price': 10.0, 'filled_qty': 100, 'filled_at': datetime.now(timezone.utc), 'exit_price': None,
        'exit_reason': None, 'exited_at': None, 'pnl': None, 'pnl_pct': None,
        'pattern_data': json.dumps({'range_high': 10.0, 'range_low': 9.0}), 'strategy': 'orb', 'account': 'paper'})
    eng = _skeleton_engine()
    eng.db = db
    eng.alpaca.trading_client.get_orders.return_value = [
        TestSyncDbAfterFc._sell_order(TestSyncDbAfterFc(), price=11.0, qty=100)]
    eng.check_exits = MagicMock(return_value=[])
    eng._sync_db_after_fc(['RAMZ'])
    row = db.get_trade_by_id(tid)
    assert row['order_status'] == 'closed' and row['exit_reason'] == 'force_close'
    assert row['pnl'] == pytest.approx(100.0, abs=0.01)
