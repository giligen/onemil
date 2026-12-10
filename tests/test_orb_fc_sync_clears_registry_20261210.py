"""FC DB SYNC clears the engine registry when it books a verified close (2026-12-10 RAMZ).

12/10 RAMZ: the FC sync booked the close at 20:45:13 but left the symbol in open_positions, so the 21:00 pass
logged the Phase 1b 'state mismatch' WARNING 15 minutes later. See docs/orb_fc_sync_clears_registry_20261210.md.
"""
import logging
from unittest.mock import MagicMock

from trading.exit_reasons import ExitReason
from tests.test_orb_winner_stack_engine import _skeleton_engine, _scaled_db_row, _db_updates, TestSyncDbAfterFc


def _row(sym='RAMZ', row_id=1010, **over):
    row = _scaled_db_row()
    row.update({'id': row_id, 'symbol': sym, 'fill_price': 17.0, 'entry_price': 17.0,
                'shares': 598, 'filled_qty': 598, 'exit_price': None, 'pnl': None,
                'scale_qty': None, 'scale_price': None, 'scale_pnl': None, 'scaled_at': None})
    row.update(over)
    return row


def _engine(rows, sells):
    """Engine whose DB holds `rows` and whose broker returns `sells` (list of (price, qty)) as closed orders."""
    eng = _skeleton_engine()
    eng.db.get_open_trades.return_value = rows
    eng.alpaca.trading_client.get_orders.return_value = [
        TestSyncDbAfterFc._sell_order(TestSyncDbAfterFc(), price=p, qty=q) for p, q in sells]
    eng.check_exits = MagicMock(return_value=[])
    return eng


class TestFcSyncClearsRegistry:
    def test_ramz_replay_pops_registry(self, caplog):
        eng = _engine([_row()], [(17.30, 598)])
        eng.open_positions = {'RAMZ': object()}
        with caplog.at_level(logging.INFO):
            eng._sync_db_after_fc(['RAMZ'])
        assert _db_updates(eng.db)[-1]['exit_reason'] == ExitReason.FORCE_CLOSE.value
        assert 'RAMZ' not in eng.open_positions
        assert any('ORB FC SYNC: RAMZ removed from the engine registry (close verified)' in r.getMessage()
                   for r in caplog.records)

    def test_no_filled_sell_keeps_registry(self):
        eng = _engine([_row()], [])
        eng.open_positions = {'RAMZ': object()}
        eng._sync_db_after_fc(['RAMZ'])
        assert _db_updates(eng.db) == []
        assert 'RAMZ' in eng.open_positions

    def test_already_booked_row_keeps_registry(self):
        eng = _engine([_row(pnl=163.44)], [(17.30, 598)])
        eng.open_positions = {'RAMZ': object()}
        eng._sync_db_after_fc(['RAMZ'])
        assert _db_updates(eng.db) == []
        assert 'RAMZ' in eng.open_positions

    def test_only_confirmed_symbol_is_popped(self):
        eng = _engine([_row('RAMZ', 1010), _row('NVDQ', 1011)], [(17.30, 598)])
        eng.alpaca.trading_client.get_orders.side_effect = lambda req: (
            [TestSyncDbAfterFc._sell_order(TestSyncDbAfterFc(), price=17.30, qty=598)]
            if req.symbols == ['RAMZ'] else [])
        eng.open_positions = {'RAMZ': object(), 'NVDQ': object()}
        eng._sync_db_after_fc(['RAMZ', 'NVDQ'])
        assert 'RAMZ' not in eng.open_positions
        assert 'NVDQ' in eng.open_positions

    def test_symbol_already_absent_is_a_noop(self):
        eng = _engine([_row()], [(17.30, 598)])
        eng.open_positions = {}
        eng._sync_db_after_fc(['RAMZ'])
        assert _db_updates(eng.db)[-1]['exit_reason'] == ExitReason.FORCE_CLOSE.value
        assert eng.open_positions == {}
