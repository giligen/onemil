"""Owner-dated entry override (2026-12-04): QQQ enters Monday 2026-12-07 instead of waiting for the month end.
Spec: docs/tom_sleeve_entry_override_20261204.md. Fixtures are imported from tests/test_tom_sleeve.py."""
import datetime as dt
import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tom_sleeve import tom, make_alpaca, make_notifier, et_dt, _row  # noqa: E402

OV = {"entry": {"2026-12-07": ["QQQ"]}}


def _syms(a):
    """Symbols of every order submitted through the trading client, in order."""
    return [c.args[0].symbol for c in a.trading_client.submit_order.call_args_list]


def test_load_overrides_missing_malformed_valid(tmp_path, caplog):
    assert tom.load_overrides(str(tmp_path / 'nope.json')) == {}
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    bad = tmp_path / 'bad.json'
    bad.write_text('{not json')
    assert tom.load_overrides(str(bad)) == {}
    assert [r for r in caplog.records if r.levelno == logging.ERROR]
    good = tmp_path / 'good.json'
    good.write_text(json.dumps(OV))
    assert tom.load_overrides(str(good)) == OV


def test_override_entry_symbols(caplog):
    assert tom.override_entry_symbols(dt.date(2026, 12, 7), OV) == ('QQQ',)
    assert tom.override_entry_symbols(dt.date(2026, 12, 8), OV) == ()
    ov = {"entry": {"2026-12-07": ["QQQ", "XYZ"]}}
    assert tom.override_entry_symbols(dt.date(2026, 12, 7), ov) == ('QQQ',)
    assert [r for r in caplog.records if r.levelno == logging.WARNING and 'XYZ' in r.getMessage()]


def test_override_entry_symbols_symbols_order_and_garbage():
    ov = {"entry": {"2026-12-07": ["IWM", "SPY"]}}
    assert tom.override_entry_symbols(dt.date(2026, 12, 7), ov) == ('SPY', 'IWM')
    assert tom.override_entry_symbols(dt.date(2026, 12, 7), {}) == ()
    assert tom.override_entry_symbols(dt.date(2026, 12, 7), None) == ()


def test_classify_day_override_skips_calendar_and_pins_none_without():
    a = make_alpaca()
    assert tom.classify_day(dt.date(2026, 12, 7), a, OV) == 'entry'
    a.get_market_calendar.assert_not_called()
    assert tom.classify_day(dt.date(2026, 12, 7), make_alpaca()) == 'none'
    assert tom.classify_day(dt.date(2026, 12, 7), make_alpaca(), {}) == 'none'


def test_monday_late_window_buys_only_qqq(tmp_path):
    ledger = str(tmp_path / 'l.csv')
    a = make_alpaca(is_paper=True)
    out = tom.run(a, make_notifier(), et_dt(2026, 12, 7, 15, 58), dry_run=False, ledger_path=ledger, overrides=OV)
    assert _syms(a) == ['QQQ']
    assert a.trading_client.submit_order.call_args.args[0].time_in_force.value == 'day'
    rows = tom.read_ledger(ledger)
    assert len(rows) == 1
    assert rows[0]['action'] == 'entry' and rows[0]['client_order_id'] == 'tom-202612-QQQ-in'
    assert rows[0]['deviation'] == 'override_entry'
    assert 'QQQ' in out


def test_monday_telegram_line_says_override():
    import tempfile
    n = make_notifier()
    with tempfile.TemporaryDirectory() as d:
        tom.run(make_alpaca(is_paper=True), n, et_dt(2026, 12, 7, 15, 58), dry_run=False,
                ledger_path=os.path.join(d, 'l.csv'), overrides=OV)
    assert 'override entry (owner 12/04)' in n.send_message_sync.call_args.args[0]


def test_monday_moc_window_tick_places_nothing_on_paper(tmp_path):
    a = make_alpaca(is_paper=True)
    tom.run(a, make_notifier(), et_dt(2026, 12, 7, 15, 45), dry_run=False,
            ledger_path=str(tmp_path / 'l.csv'), overrides=OV)
    a.trading_client.submit_order.assert_not_called()


def test_monday_second_tick_is_idempotent(tmp_path):
    ledger = str(tmp_path / 'l.csv')
    a = make_alpaca(is_paper=True)
    tom.run(a, make_notifier(), et_dt(2026, 12, 7, 15, 58), dry_run=False, ledger_path=ledger, overrides=OV)
    a.trading_client.submit_order.reset_mock()
    tom.run(a, make_notifier(), et_dt(2026, 12, 7, 15, 59), dry_run=False, ledger_path=ledger, overrides=OV)
    a.trading_client.submit_order.assert_not_called()


def test_monday_dry_run_shows_qqq_only(tmp_path):
    a = make_alpaca(is_paper=True)
    out = tom.run(a, make_notifier(), et_dt(2026, 12, 7, 15, 58), dry_run=True,
                  ledger_path=str(tmp_path / 'l.csv'), overrides=OV)
    assert 'QQQ' in out and 'SPY' not in out and 'IWM' not in out
    a.trading_client.submit_order.assert_not_called()


def _held_qqq_ledger(tmp_path):
    """QQQ bought (filled) on the 12/07 override day."""
    ledger = str(tmp_path / 'l.csv')
    coid = 'tom-202612-QQQ-in'
    tom.append_ledger_row(_row('2026-12-07', 'entry', 'QQQ', coid, 'submitted', qty=50), ledger)
    tom.append_ledger_row(_row('2026-12-07', 'entry_fillcheck', 'QQQ', coid, 'filled', qty=50), ledger)
    return ledger


def test_month_end_entry_skips_held_qqq_buys_spy_iwm(tmp_path):
    ledger = _held_qqq_ledger(tmp_path)
    a = make_alpaca(is_paper=True)
    tom.run(a, make_notifier(), et_dt(2026, 12, 31, 15, 58), dry_run=False, ledger_path=ledger, overrides=OV)
    assert sorted(_syms(a)) == ['IWM', 'SPY']


def test_january_exit_session_includes_qqq(tmp_path):
    ledger = _held_qqq_ledger(tmp_path)
    for s in ('SPY', 'IWM'):
        coid = f'tom-202612-{s}-in'
        tom.append_ledger_row(_row('2026-12-31', 'entry', s, coid, 'submitted', qty=40), ledger)
        tom.append_ledger_row(_row('2026-12-31', 'entry_fillcheck', s, coid, 'filled', qty=40), ledger)
    a = make_alpaca(is_paper=True, open_positions=[
        {'symbol': 'QQQ', 'qty': 50}, {'symbol': 'SPY', 'qty': 40}, {'symbol': 'IWM', 'qty': 40}])
    tom.run(a, make_notifier(), et_dt(2027, 1, 6, 15, 58), dry_run=False, ledger_path=ledger, overrides=OV)
    sold = sorted(c.args[0] if c.args else c.kwargs['symbol'] for c in a.submit_market_sell_order.call_args_list)
    assert sold == ['IWM', 'QQQ', 'SPY']


def test_override_on_regular_exit_day_runs_exit_then_entry(tmp_path):
    ledger = str(tmp_path / 'l.csv')
    for s in ('SPY', 'IWM'):
        coid = f'tom-202611-{s}-in'
        tom.append_ledger_row(_row('2026-11-30', 'entry', s, coid, 'submitted', qty=40), ledger)
        tom.append_ledger_row(_row('2026-11-30', 'entry_fillcheck', s, coid, 'filled', qty=40), ledger)
    a = make_alpaca(is_paper=True, open_positions=[{'symbol': 'SPY', 'qty': 40}, {'symbol': 'IWM', 'qty': 40}])
    ov = {"entry": {"2026-12-03": ["QQQ"]}}
    out = tom.run(a, make_notifier(), et_dt(2026, 12, 3, 15, 58), dry_run=False, ledger_path=ledger, overrides=ov)
    assert _syms(a) == ['QQQ']
    sold = sorted(c.args[0] if c.args else c.kwargs['symbol'] for c in a.submit_market_sell_order.call_args_list)
    assert sold == ['IWM', 'SPY']
    assert 'SELL' in out and 'BUY' in out


def test_print_status_shows_overrides(tmp_path, capsys, monkeypatch):
    p = tmp_path / 'o.json'
    p.write_text(json.dumps(OV))
    monkeypatch.setattr(tom, 'OVERRIDES_PATH', str(p))
    tom.print_status(None, ledger_path=str(tmp_path / 'l.csv'))
    out = capsys.readouterr().out
    assert 'overrides' in out and '2026-12-07' in out and 'QQQ' in out
