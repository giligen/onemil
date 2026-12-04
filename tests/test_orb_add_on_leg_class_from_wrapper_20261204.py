"""CBRZ 2026-12-04: AlpacaClient.get_order dropped order_class/stop_price/limit_price, so the engine's
bracket-leg check never fired live (42210000 on both legs, add shares NAKED 39 s).  Fix: the wrapper
carries the fields; the engine routes a 42210000 reject on an unclassified leg to the add-stop path."""
from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

from alpaca.trading.enums import OrderClass

from data_sources.alpaca_client import AlpacaAPIError, AlpacaClient
from tests.test_orb_add_on import orb_cfg, mock_db  # noqa: F401  (fixtures)
from tests.test_orb_add_on_bracket_leg_stop_20261124 import _build, SL, TP
from tests.test_alpaca_client_bracket_legs import _client_with_mocked_sdk

REJECT = AlpacaAPIError('Failed to replace order qty ...: {"code":42210000,"message":"qty cannot be '
                        'changed for advanced orders"}')
PRE_FIX = {SL: {'id': SL, 'qty': 288, 'status': 'held'}, TP: {'id': TP, 'qty': 288, 'status': 'new'}}


def _sdk_order(order_class=OrderClass.BRACKET, stop_price='10.38', limit_price=None, qty='288'):
    """SDK-shaped order (real enum for order_class) as get_order_by_id returns it."""
    st = MagicMock(); st.value = 'held'
    sd = MagicMock(); sd.value = 'sell'
    ty = MagicMock(); ty.value = 'stop'
    return SimpleNamespace(id='b4c0171c-0000', status=st, symbol='CBRZ', qty=qty, filled_qty='0',
                           filled_avg_price=None, replaced_by=None, client_order_id='x', side=sd, type=ty,
                           order_class=order_class, stop_price=stop_price, limit_price=limit_price, legs=[])


def _wrapper_dict(**kw):
    c = _client_with_mocked_sdk()
    c.trading_client.get_order_by_id.return_value = _sdk_order(**kw)
    return c.get_order('b4c0171c-0000')


def _replay(orb_cfg, mock_db, legs=None, replace_exc=REJECT):
    eng, alpaca, sm, pos = _build(orb_cfg, mock_db, watch_stop=11.11)
    sm._watches['RAMZ'].shares = 288
    pos.symbol = 'CBRZ'
    legs = PRE_FIX if legs is None else legs
    alpaca.get_order.side_effect = (lambda oid: legs[oid]) if isinstance(legs, dict) else legs
    alpaca.get_open_positions.return_value = [{'symbol': 'CBRZ', 'qty': 576}]
    alpaca.replace_order_qty.side_effect = replace_exc
    sm._watches['CBRZ'] = sm._watches.pop('RAMZ')
    pos.shares = 288
    return eng, alpaca, sm, pos


def test_1_wrapper_carries_bracket_class_and_prices():
    d = _wrapper_dict()
    assert d['order_class'] == 'bracket' and d['stop_price'] == 10.38 and d['limit_price'] is None
    for k in ('id', 'status', 'symbol', 'qty', 'filled_qty', 'filled_avg_price', 'replaced_by',
              'client_order_id', 'side', 'type', 'legs'):
        assert k in d
    assert d['qty'] == 288


def test_2_wrapper_simple_and_none_class():
    assert _wrapper_dict(order_class=OrderClass.SIMPLE)['order_class'] == 'simple'
    assert _wrapper_dict(order_class=None)['order_class'] == ''


def test_3_cbrz_replay_routes_42210000_to_add_stop(orb_cfg, mock_db, caplog):
    eng, alpaca, sm, pos = _replay(orb_cfg, mock_db)
    with caplog.at_level(logging.INFO):
        eng._resize_exit_legs_for_add(pos, 576)
    alpaca.submit_stop_sell_order.assert_called_once_with('CBRZ', 288, 11.11)
    assert pos.add_stop_leg_ids == ['add-stop-1234']
    warns = [r for r in caplog.records if r.levelno == logging.WARNING and 'did not classify' in r.getMessage()]
    assert len(warns) == 2
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert 'safety leg still covers' not in caplog.text


def test_4_new_wrapper_shape_never_replaces(orb_cfg, mock_db):
    legs = {SL: {'id': SL, 'qty': 288, 'order_class': 'bracket', 'stop_price': 10.38, 'status': 'held'},
            TP: {'id': TP, 'qty': 288, 'order_class': 'bracket', 'limit_price': 34.59, 'status': 'new'}}
    eng, alpaca, sm, pos = _replay(orb_cfg, mock_db, legs=legs)
    eng._resize_exit_legs_for_add(pos, 576)
    alpaca.replace_order_qty.assert_not_called()
    alpaca.submit_stop_sell_order.assert_called_once_with('CBRZ', 288, 11.11)


def test_5_other_replace_error_keeps_error_no_stop(orb_cfg, mock_db, caplog):
    eng, alpaca, sm, pos = _replay(orb_cfg, mock_db, replace_exc=AlpacaAPIError('timeout'))
    with caplog.at_level(logging.INFO):
        eng._resize_exit_legs_for_add(pos, 576)
    alpaca.submit_stop_sell_order.assert_not_called()
    assert 'safety leg still covers' in caplog.text


def test_6_unreadable_leg_no_stop(orb_cfg, mock_db, caplog):
    def boom(oid):
        raise RuntimeError('get_order down')
    eng, alpaca, sm, pos = _replay(orb_cfg, mock_db, legs=boom)
    with caplog.at_level(logging.INFO):
        eng._resize_exit_legs_for_add(pos, 576)
    alpaca.submit_stop_sell_order.assert_not_called()
    assert 'safety leg still covers' in caplog.text


def test_7_real_leg_info_over_real_wrapper_dict(orb_cfg, mock_db):
    c = _client_with_mocked_sdk()
    c.trading_client.get_order_by_id.return_value = _sdk_order()
    eng, alpaca, sm, pos = _build(orb_cfg, mock_db)
    eng.alpaca = c
    assert eng._leg_info('b4c0171c-0000') == {'qty': 288, 'order_class': 'bracket', 'stop_price': 10.38}
