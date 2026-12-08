"""Print-sanity guard in StopMonitor._on_trade (spec docs/stop_monitor_print_sanity_20261208.md, FTNT 12/08)."""
import logging
import time
from unittest.mock import MagicMock

import pytest

from trading.stop_monitor import implausible_print, StopMonitor
from tests.test_stop_monitor import mock_alpaca, monitor  # noqa: F401  (reuse fixtures)

BID, ASK = 184.68, 184.91


def _trade(sym, price, size=1):
    """Build a minimal trade object."""
    return MagicMock(symbol=sym, price=price, size=size)


def _quote(sym, bid, ask):
    """Build a minimal quote object."""
    return MagicMock(symbol=sym, bid_price=bid, ask_price=ask, bid_size=100, ask_size=100)


def _ftnt(monitor, quote_age=0.1, **kw):
    """Add the FTNT watch and prime its quote cache `quote_age` seconds old."""
    monitor.add_watch('FTNT', 174.67, 13, 'tp-1', 'sl-1', entry_price=178.59, **kw)
    w = monitor._watches['FTNT']
    w.latest_bid, w.latest_ask = BID, ASK
    w.latest_quote_ts = time.time() - quote_age
    return w


class TestHelper:
    """Pure helper."""

    def test_cases(self):
        now = 1000.0
        assert implausible_print(168.39, BID, ASK, now - 0.3, now) == pytest.approx(-882, abs=2)
        assert implausible_print(184.70, BID, ASK, now - 0.3, now) is None
        assert implausible_print(186.80, BID, ASK, now - 0.3, now) == pytest.approx(102, abs=2)
        assert implausible_print(168.39, BID, ASK, now - 2.5, now) is None   # stale
        assert implausible_print(168.39, 0.0, ASK, now - 0.3, now) is None   # no bid
        assert implausible_print(168.39, BID, ASK, 0.0, now) is None          # never quoted
        assert implausible_print(BID * 0.99, BID, ASK, now, now) is None      # exactly the edge


class TestOnTrade:
    """_on_trade integration with the guard."""

    @pytest.mark.asyncio
    async def test_ftnt_bad_print_ignored(self, monitor, mock_alpaca, caplog):
        w = _ftnt(monitor)
        with caplog.at_level(logging.WARNING, logger='trading.stop_monitor'):
            await monitor._on_trade(_trade('FTNT', 168.39))
            mock_alpaca.submit_limit_sell_order.assert_not_called()
            assert w.stop_price == 174.67 and w.implausible_prints == 1
            await monitor._on_trade(_trade('FTNT', 168.39))
        assert w.implausible_prints == 2
        assert len([r for r in caplog.records if 'IMPLAUSIBLE PRINT' in r.getMessage()]) == 1
        mock_alpaca.submit_limit_sell_order.assert_not_called()

    @pytest.mark.asyncio
    async def test_real_plunge_fires(self, monitor, mock_alpaca):
        _ftnt(monitor)
        await monitor._on_quote(_quote('FTNT', 170.00, 170.20))
        await monitor._on_trade(_trade('FTNT', 168.39))
        mock_alpaca.submit_limit_sell_order.assert_called_once()

    @pytest.mark.asyncio
    async def test_stale_quote_fails_open(self, monitor, mock_alpaca, caplog):
        w = _ftnt(monitor, quote_age=5.0)
        with caplog.at_level(logging.WARNING, logger='trading.stop_monitor'):
            await monitor._on_trade(_trade('FTNT', 168.39))
        mock_alpaca.submit_limit_sell_order.assert_called_once()
        assert w.implausible_prints == 0
        assert not [r for r in caplog.records if 'IMPLAUSIBLE PRINT' in r.getMessage()]

    @pytest.mark.asyncio
    async def test_upward_bad_print_no_ratchet(self, monitor):
        w = _ftnt(monitor, trail_pct=0.003)
        h0 = w.highest_since_entry
        await monitor._on_trade(_trade('FTNT', ASK * 1.05))
        assert w.highest_since_entry == h0 and w.implausible_prints == 1
        good = ASK * 1.002
        await monitor._on_trade(_trade('FTNT', good))
        assert w.highest_since_entry == pytest.approx(good)

    @pytest.mark.asyncio
    async def test_print_handlers_still_receive(self, monitor):
        _ftnt(monitor)
        got = []
        monitor.register_trade_print_handler('t', lambda s, p, z, t: got.append((s, p)))
        monitor._print_watch_symbols.add('FTNT')
        await monitor._on_trade(_trade('FTNT', 168.39))
        assert got == [('FTNT', 168.39)]
