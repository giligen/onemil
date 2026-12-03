"""2026-12-03 SNDK: the phantom-watch sync saw broker qty 0 (a squeeze leg had just filled) and dropped the position
without booking the fill. It must poll the exit legs with REST truth and book the fill.
Spec: docs/hod_phantom_sync_books_leg_fill_20261203.md."""
import logging
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from trading.hod_break_engine import HodBreakEngine, Position
from tests.test_hod_reconcile_adopt_race_20261120 import _engine, LOG
from tests.test_hod_break_engine_boot_defects import real_db, mock_alpaca, mock_sm, _seed_row  # noqa: F401  (fixtures)


def _seat(eng, db, sym='SNDK', squeeze=True, tp='tp-old', sl='sl-1'):
    """Open 32-sh position backed by a real DB row, watched by StopMonitor."""
    tid = _seed_row(db, sym, 'hod_break', 32, 101.248438, 'filled', stop=99.69)
    pd_ = {'squeeze_done': True, 'squeeze_px': 100.72, 'squeeze_bid': 100.70, 'squeeze_ask': 100.72} if squeeze else {}
    eng.positions[sym] = Position(symbol=sym, trade_id=tid, order_id=f'seed-{sym}', shares=32, limit_price=101.25, stop=99.69,
                                  target=104.37, level=101.0, submitted_at=datetime.now(timezone.utc), tp_leg_id=tp, sl_leg_id=sl,
                                  fill_price=101.248438, status='open', pattern_data=pd_)
    return tid


def _wire(mock_alpaca, mock_sm, orders, watched=('SNDK',), broker=()):
    mock_sm.watched_symbols_for.return_value = list(watched)
    mock_alpaca.get_open_positions.return_value = list(broker)
    mock_alpaca.get_order.side_effect = lambda oid: orders[oid] if not isinstance(orders[oid], Exception) else (_ for _ in ()).throw(orders[oid])


SQUEEZE_ORDERS = {'tp-old': {'status': 'replaced', 'replaced_by': 'tp-new'},
                  'tp-new': {'status': 'filled', 'filled_qty': 32, 'filled_avg_price': 100.72},
                  'sl-1': {'status': 'canceled', 'filled_qty': 0}}


def _row(db, tid):
    return dict(db._trades_conn.execute("SELECT * FROM trades WHERE id=?", (tid,)).fetchone())


def test_1_sndk_replay_books_squeeze_fill(real_db, mock_alpaca, mock_sm, tmp_path, caplog):
    eng = _engine(mock_alpaca, real_db, mock_sm, tmp_path); tid = _seat(eng, real_db)
    _wire(mock_alpaca, mock_sm, SQUEEZE_ORDERS)
    with caplog.at_level(logging.INFO, logger=LOG):
        eng._sync_phantom_watches()
    row = _row(real_db, tid)
    assert row['order_status'] == 'closed' and row['exit_price'] == 100.72 and row['exit_reason'] == 'squeeze'
    assert row['pnl'] == pytest.approx(-16.91, abs=0.01)
    assert row['exit_pricing_method'] == 'squeeze_ask'
    assert 'SNDK' not in eng.positions
    mock_sm.remove_watch.assert_any_call('SNDK')
    mock_alpaca.cancel_order.assert_any_call('sl-1')
    assert eng.squeeze_filled == 1
    assert any('phantom sync booked the squeeze leg fill' in r.getMessage() for r in caplog.records)


def test_2_target_leg_filled(real_db, mock_alpaca, mock_sm, tmp_path):
    eng = _engine(mock_alpaca, real_db, mock_sm, tmp_path); tid = _seat(eng, real_db, squeeze=False)
    _wire(mock_alpaca, mock_sm, {'tp-old': {'status': 'filled', 'filled_qty': 32, 'filled_avg_price': 104.37},
                                 'sl-1': {'status': 'canceled', 'filled_qty': 0}})
    eng._sync_phantom_watches()
    row = _row(real_db, tid)
    assert row['exit_reason'] == 'target' and row['exit_pricing_method'] == 'bracket_target' and row['order_status'] == 'closed'
    assert 'SNDK' not in eng.positions


def test_3_no_leg_filled_marks_row_and_errors(real_db, mock_alpaca, mock_sm, tmp_path, caplog):
    eng = _engine(mock_alpaca, real_db, mock_sm, tmp_path); tid = _seat(eng, real_db)
    _wire(mock_alpaca, mock_sm, {'tp-old': {'status': 'canceled', 'filled_qty': 0}, 'sl-1': {'status': 'canceled', 'filled_qty': 0}})
    with caplog.at_level(logging.INFO, logger=LOG):
        eng._sync_phantom_watches()
    row = _row(real_db, tid)
    assert row['order_status'] == 'exit_pending_verification' and row['exit_reason'] == 'phantom_sync_unbooked' and row['exited_at']
    assert 'SNDK' not in eng.positions
    mock_sm.remove_watch.assert_any_call('SNDK')
    errs = [r for r in caplog.records if r.levelno == logging.ERROR and 'SNDK' in r.getMessage() and str(tid) in r.getMessage()]
    assert len(errs) == 1


def test_4_broker_still_holds_nothing_happens(real_db, mock_alpaca, mock_sm, tmp_path):
    eng = _engine(mock_alpaca, real_db, mock_sm, tmp_path); tid = _seat(eng, real_db)
    _wire(mock_alpaca, mock_sm, SQUEEZE_ORDERS, broker=[{'symbol': 'SNDK', 'qty': '32'}])
    eng._sync_phantom_watches()
    mock_alpaca.get_order.assert_not_called()
    assert _row(real_db, tid)['order_status'] == 'filled' and 'SNDK' in eng.positions
    mock_sm.remove_watch.assert_not_called()


def test_5_watch_without_position_warns_and_removes(real_db, mock_alpaca, mock_sm, tmp_path, caplog):
    eng = _engine(mock_alpaca, real_db, mock_sm, tmp_path)
    real_db.update_trade = MagicMock()
    _wire(mock_alpaca, mock_sm, {})
    with caplog.at_level(logging.WARNING, logger=LOG):
        eng._sync_phantom_watches()
    assert any('dropping phantom watch' in r.getMessage() for r in caplog.records)
    mock_sm.remove_watch.assert_called_once_with('SNDK')
    real_db.update_trade.assert_not_called(); mock_alpaca.get_order.assert_not_called()


def test_6_rate_limit(real_db, mock_alpaca, mock_sm, tmp_path):
    assert HodBreakEngine.PHANTOM_SYNC_INTERVAL_S == 60.0
    eng = _engine(mock_alpaca, real_db, mock_sm, tmp_path)
    _wire(mock_alpaca, mock_sm, {})
    eng._sync_phantom_watches(); mock_alpaca.get_open_positions.reset_mock()
    eng._sync_phantom_watches()
    mock_alpaca.get_open_positions.assert_not_called()


def test_7_get_order_raising_does_not_stop_other_symbols(real_db, mock_alpaca, mock_sm, tmp_path, caplog):
    eng = _engine(mock_alpaca, real_db, mock_sm, tmp_path)
    t1 = _seat(eng, real_db, 'SNDK', tp='tpA', sl='slA'); t2 = _seat(eng, real_db, 'MRVU', squeeze=False, tp='tpB', sl='slB')
    _wire(mock_alpaca, mock_sm, {'tpA': RuntimeError('boom'), 'slA': RuntimeError('boom'),
                                 'tpB': {'status': 'filled', 'filled_qty': 32, 'filled_avg_price': 104.37},
                                 'slB': {'status': 'canceled', 'filled_qty': 0}}, watched=('SNDK', 'MRVU'))
    with caplog.at_level(logging.WARNING, logger=LOG):
        eng._sync_phantom_watches()
    assert _row(real_db, t2)['order_status'] == 'closed'
    assert 'MRVU' not in eng.positions and 'SNDK' not in eng.positions
    assert any(r.levelno >= logging.WARNING and 'boom' in r.getMessage() for r in caplog.records)


def test_8_real_db_row_has_pnl_and_exited_at(real_db, mock_alpaca, mock_sm, tmp_path):
    eng = _engine(mock_alpaca, real_db, mock_sm, tmp_path); tid = _seat(eng, real_db)
    _wire(mock_alpaca, mock_sm, SQUEEZE_ORDERS)
    eng._sync_phantom_watches()
    row = real_db.get_trade_by_order_id('seed-SNDK')
    assert row['id'] == tid and row['pnl'] == pytest.approx(-16.91, abs=0.01) and row['exited_at'] and row['order_status'] == 'closed'
