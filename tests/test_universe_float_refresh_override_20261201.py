"""--float-max-age-days: the Saturday build carries the bulk float refresh (2026-12-01).

11/23 and 12/01 the whole universe's float cache (~7,200 names) went stale on the same weekday morning: Step 5
spent 90 min on yfinance, the build ended 12:25 UTC (past the 12:20 watchdog, 5 min before the 12:30 boot).
The flag lets the Saturday 06:00 UTC cron refresh everything older than 3 days so weekdays only fetch new names.
"""
from __future__ import annotations

import logging
import sys
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

import main
from persistence.database import Database


class _Cfg:
    float_cache_refresh_days = 7
    alpaca_api_key = 'k'
    alpaca_api_secret = 's'
    alpaca_paper = True
    db_path = cache_db_path = trades_db_path = None
    price_min, price_max, float_max, volume_profile_days = 1.0, 30.0, 50_000_000, 20


def test_1_flag_parses_and_defaults_to_none(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['main.py', '--batch'])
    assert main.parse_args().float_max_age_days is None
    monkeypatch.setattr(sys, 'argv', ['main.py', '--batch', '--float-max-age-days', '3'])
    assert main.parse_args().float_max_age_days == 3


def test_2_no_override_uses_config_silently(caplog):
    with caplog.at_level(logging.WARNING):
        assert main.float_refresh_age_days(_Cfg(), None) == 7
    assert not [r for r in caplog.records if 'overridden' in r.getMessage()]


def test_3_override_wins_and_warns(caplog):
    with caplog.at_level(logging.WARNING):
        assert main.float_refresh_age_days(_Cfg(), 3) == 3
    warns = [r for r in caplog.records if r.levelno == logging.WARNING and 'overridden: 3 days (config 7)' in r.getMessage()]
    assert len(warns) == 1


def test_4_negative_override_rejected():
    with pytest.raises(ValueError):
        main.float_refresh_age_days(_Cfg(), -1)


def _run_with(override):
    builder_cls = MagicMock()
    builder_cls.return_value.build.return_value = {}
    alpaca = MagicMock()
    alpaca.test_connection.return_value = True
    with patch.object(main, 'AlpacaClient', return_value=alpaca), \
            patch.object(main, 'FloatProvider'), patch.object(main, 'get_database'), \
            patch.object(main, 'UniverseBuilder', builder_cls):
        main.run_batch(_Cfg(), float_max_age_days=override)
    return builder_cls.call_args.kwargs['float_cache_refresh_days']


def test_5_run_batch_passes_override_to_builder():
    assert _run_with(3) == 3


def test_6_run_batch_without_override_passes_config():
    assert _run_with(None) == 7


def test_7_integration_real_db_three_day_cutoff_selects_the_stale_cohort(tmp_path):
    """Saturday math: names refreshed last Tuesday (4 d) are re-fetched at 3 d, yesterday's are not, NULL always is."""
    db = Database(cache_path=str(tmp_path / 'c.db'), trades_path=str(tmp_path / 't.db'))
    now = datetime.now(timezone.utc)
    base = dict(company_name='x', exchange='NASDAQ', sector=None, country=None, price_close=5.0,
                float_shares=1_000_000, avg_volume_daily=1_000_000, last_updated=now, active=1)
    db.upsert_universe_stock(dict(base, symbol='OLD', float_updated_at=now - timedelta(days=4)))
    db.upsert_universe_stock(dict(base, symbol='NEW', float_updated_at=now - timedelta(days=1)))
    db.upsert_universe_stock(dict(base, symbol='NUL', float_shares=None, float_updated_at=None))
    db.upsert_universe_stock(dict(base, symbol='OFF', float_updated_at=now - timedelta(days=30), active=0))
    assert db.get_symbols_needing_float_update(max_age_days=3) == ['NUL', 'OLD']
    assert db.get_symbols_needing_float_update(max_age_days=7) == ['NUL']
