"""Paper OMS has no closing auction (QQQ MOC expired 10/5, 10/6, 11/30): paper entries use the 15:58 fallback
for every symbol; the live path is pinned unchanged; _unreentered_entries reports only recent sessions.
Spec: docs/tom_sleeve_paper_moc_expired_20261130.md. Fixtures are imported from tests/test_tom_sleeve.py."""
import datetime as dt
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tom_sleeve import tom, make_alpaca, make_notifier, et_dt, _row  # noqa: E402

PAPER_WARN = 'paper OMS has no closing auction'


def _warns(caplog):
    return [r for r in caplog.records if r.levelno == logging.WARNING and PAPER_WARN in r.getMessage()]


def _syms(a):
    return [c.args[0].symbol for c in a.trading_client.submit_order.call_args_list]


def test_paper_moc_window_submits_no_moc_and_warns_once(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    a = make_alpaca(is_paper=True)
    tom.run(a, make_notifier(), et_dt(2026, 9, 30, 15, 45), dry_run=False, ledger_path=str(tmp_path / 'l.csv'))
    a.trading_client.submit_order.assert_not_called()
    skips = [r for r in caplog.records if 'late fallback window not active this tick' in r.getMessage()]
    assert len(skips) == 3
    assert len(_warns(caplog)) == 1


def test_paper_late_window_submits_fallback_for_all_three(tmp_path):
    ledger = str(tmp_path / 'l.csv')
    a = make_alpaca(is_paper=True)
    tom.run(a, make_notifier(), et_dt(2026, 9, 30, 15, 58), dry_run=False, ledger_path=ledger)
    assert sorted(_syms(a)) == ['IWM', 'QQQ', 'SPY']
    for c in a.trading_client.submit_order.call_args_list:
        assert c.args[0].time_in_force.value == 'day'
    rows = tom.read_ledger(ledger)
    assert sorted(r['client_order_id'] for r in rows) == [f'tom-202609-{s}-in' for s in ('IWM', 'QQQ', 'SPY')]


def test_live_flag_moc_window_pins_qqq_moc_only(tmp_path, monkeypatch):
    a = make_alpaca(is_paper=False)
    a.trading_client._base_url.value = 'https://paper-api.alpaca.markets'
    monkeypatch.setattr(tom, 'assert_paper_account', lambda *_a, **_k: None)
    tom.run(a, make_notifier(), et_dt(2026, 9, 30, 15, 45), dry_run=False, ledger_path=str(tmp_path / 'l.csv'))
    assert _syms(a) == ['QQQ']
    assert a.trading_client.submit_order.call_args.args[0].time_in_force.value == 'cls'


def test_live_flag_late_window_leaves_live_qqq_moc_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(tom, 'assert_paper_account', lambda *_a, **_k: None)
    ledger = str(tmp_path / 'l.csv')
    coid = 'tom-202609-QQQ-in'
    tom.append_ledger_row(_row('2026-09-30', 'entry', 'QQQ', coid, 'submitted', order_id='id-q', qty=50), ledger)
    a = make_alpaca(is_paper=False,
                    open_orders=[{'client_order_id': coid, 'id': 'id-q', 'time_in_force': 'cls'}])
    a.get_order.return_value = {'status': 'accepted'}
    tom.run(a, make_notifier(), et_dt(2026, 9, 30, 15, 58), dry_run=False, ledger_path=ledger)
    assert sorted(_syms(a)) == ['IWM', 'SPY']
    a.cancel_order.assert_not_called()


def test_moc_reliable_symbols_paper_live_and_missing_attr(caplog):
    caplog.set_level(logging.INFO)
    assert tom.moc_reliable_symbols(make_alpaca(is_paper=True)) == ()
    assert len(_warns(caplog)) == 1
    caplog.clear()
    assert tom.moc_reliable_symbols(make_alpaca(is_paper=False)) == ('QQQ',)
    assert _warns(caplog) == []

    class _NoAttr:
        pass
    assert tom.moc_reliable_symbols(_NoAttr()) == ('QQQ',)


def _fc(date, sym, status='expired'):
    r = _row(date, 'entry_fillcheck', sym, f'tom-x-{sym}-in', status)
    return r


def test_unreentered_entries_35_day_guard():
    today = dt.date(2026, 11, 30)
    ago = lambda n: (today - dt.timedelta(days=n)).isoformat()
    rows = [_fc(ago(61), 'AAA'), _fc(ago(36), 'BBB'), _fc(ago(30), 'CCC'), _fc(ago(1), 'DDD')]
    assert set(tom._unreentered_entries(rows, today)) == {'CCC', 'DDD'}


def test_unreentered_entries_never_reports_held_symbol():
    today = dt.date(2026, 11, 30)
    d = (today - dt.timedelta(days=3)).isoformat()
    rows = [_row(d, 'entry', 'QQQ', 'tom-x-QQQ-in', 'filled'), _fc(d, 'QQQ', 'filled'), _fc(d, 'SPY')]
    rows[1]['status'] = tom.PARTIAL_STATUS  # unfilled fillcheck, but QQQ is still held per the ledger
    assert set(tom._unreentered_entries(rows, today)) == {'SPY'}


def test_paper_second_late_tick_is_idempotent(tmp_path):
    ledger = str(tmp_path / 'l.csv')
    a = make_alpaca(is_paper=True)
    tom.run(a, make_notifier(), et_dt(2026, 9, 30, 15, 58), dry_run=False, ledger_path=ledger)
    a.trading_client.submit_order.reset_mock()
    tom.run(a, make_notifier(), et_dt(2026, 9, 30, 15, 59), dry_run=False, ledger_path=ledger)
    a.trading_client.submit_order.assert_not_called()
