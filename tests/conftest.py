"""Shared pytest fixtures (CLAUDE.md: fixtures live here, not duplicated
per test file).

Currently backs the BF wrapper-guard tests (2026-09-24 RGTZ parity defect,
docs/bf_wrapper_guard_spec_20260924.md): a real `TradingEngine` wired with
`MagicMock(spec=...)` collaborators so `on_stock_qualified` / `run_pattern_check`
exercise the actual production choke point, not a re-description of it.
"""
import copy
import hashlib
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from data_sources.alpaca_client import AlpacaClient
from persistence.database import Database
from trading.order_executor import OrderExecutor
from trading.order_stream import OrderStreamWatcher
from trading.pattern_detector import BullFlagDetector
from trading.position_manager import PositionManager
from trading.stop_monitor import StopMonitor
from trading.trade_planner import TradePlanner
from trading.trading_engine import TradingEngine

ROOT = Path(__file__).parent.parent


def load_orb_yaml_pinned(**overrides):
    """Load the repo's (gitignored, node-local) orb.yaml with test-neutral pins.

    The live orb.yaml carries whatever production mode is active on this node
    (e.g. strategy.dry_run: true / execution.prewarm_seed: true during the
    2026-09-25 ORB dry week, docs/orb_dry_run_spec_20260925.md). Most tests
    want a real, non-dry engine regardless of the node's current live mode, so
    this pins strategy.enabled=True, strategy.dry_run=False,
    execution.prewarm_seed=False before returning the dict. Mode-specific
    tests (tests/test_orb_dry_run.py, tests/test_orb_prewarm_seed.py) set
    their own values directly and do NOT use this helper.

    `overrides` is a flat {"section.key": value} mapping applied after the
    pins, e.g. load_orb_yaml_pinned(**{"sizing.pm_dollar_vol_mult.enabled": True}).
    """
    with open(ROOT / 'orb.yaml') as f:
        cfg = yaml.safe_load(f)
    cfg['strategy']['enabled'] = True
    cfg['strategy']['dry_run'] = False
    cfg.setdefault('execution', {})['prewarm_seed'] = False
    for dotted_key, value in overrides.items():
        *path, leaf = dotted_key.split('.')
        node = cfg
        for part in path:
            node = node.setdefault(part, {})
        node[leaf] = value
    return cfg


@pytest.fixture(autouse=True)
def _isolated_guardrail_state(tmp_path, monkeypatch):
    """No test ever reads or writes the PRODUCTION guardrail state file.

    trading/live_guardrail.py's boot-time `is_paused()` (called by every
    live engine at init) defaults to `data/guardrail_state.json` unless
    `ONEMIL_GUARDRAIL_STATE` is set. Point every test at a fresh temp file
    so engine tests are never gated by today's real pause state."""
    monkeypatch.setenv("ONEMIL_GUARDRAIL_STATE", str(tmp_path / "guardrail_state_test.json"))


@pytest.fixture(autouse=True)
def _isolated_hod_state(tmp_path, monkeypatch):
    """No test ever writes the PRODUCTION HOD ledgers or resting-order state.

    9/25: engine tests that build HodBreakEngine with a cfg lacking the ledger keys appended fixture rows (ZZZ / o9)
    to logs/hod_live_parity_ledger.csv — the file Monday's go/no-go reads. Redirect every module default to
    tmp_path; a cfg that names a path explicitly still wins (those tests already use tmp_path)."""
    import trading.hod_break_engine as hbe
    monkeypatch.setattr(hbe, "DEFAULT_DRY_LEDGER_PATH", str(tmp_path / "hod_dry_entry_ledger.csv"))
    monkeypatch.setattr(hbe, "DEFAULT_LIVE_PARITY_LEDGER_PATH", str(tmp_path / "hod_live_parity_ledger.csv"))
    monkeypatch.setattr(hbe, "DEFAULT_LIVE_ORDERS_STATE_PATH", str(tmp_path / "hod_live_resting_orders_state.json"))


@pytest.fixture(autouse=True)
def _isolated_orb_state(tmp_path, monkeypatch):
    """No test ever writes the PRODUCTION ORB dry ledger, selection audit,
    or news-lag snapshot files.

    Same defect class as _isolated_hod_state above (9/25 HOD incident):
    on 9/28 ORB engine tests without a per-test __file__/attribute patch
    appended fixture rows (SYMQ2, Q5SYM, Q1SYM, Q4SYM) to
    logs/orb_dry_ledger.csv, the live dry-run book. Redirect every module
    default to tmp_path; a test that patches `trading.orb_engine.__file__`
    or sets `engine._news_snapshot_dir` directly still wins for that test."""
    import trading.orb_engine as orbe
    monkeypatch.setattr(orbe, "DEFAULT_DRY_LEDGER_PATH", str(tmp_path / "logs" / "orb_dry_ledger.csv"))
    monkeypatch.setattr(orbe, "DEFAULT_SELECTION_AUDIT_PATH", str(tmp_path / "logs" / "orb_selection_audit.jsonl"))
    monkeypatch.setattr(orbe, "DEFAULT_NEWS_SNAPSHOT_DIR", str(tmp_path / "logs"))


@pytest.fixture
def bf_db(tmp_path):
    """Real Database on a temp file, closed after the test."""
    database = Database(db_path=str(tmp_path / "bf_conftest.db"))
    yield database
    database.close()


@pytest.fixture
def bf_mock_alpaca():
    """Mocked AlpacaClient (domain class, so MagicMock(spec=...) per CLAUDE.md)."""
    return MagicMock(spec=AlpacaClient)


@pytest.fixture
def bf_engine(bf_mock_alpaca, bf_db):
    """Real TradingEngine with mocked collaborators, for BF wrapper-guard tests."""
    eng = TradingEngine(
        alpaca_client=bf_mock_alpaca,
        db=bf_db,
        detector=MagicMock(spec=BullFlagDetector),
        planner=MagicMock(spec=TradePlanner),
        executor=MagicMock(spec=OrderExecutor),
        position_manager=MagicMock(spec=PositionManager),
        pattern_poll_interval=60,
        enabled=True,
    )
    eng.quality_filter_enabled = False
    eng.conviction_enabled = False
    eng.news_gate_enabled = False
    return eng


@pytest.fixture
def guardrail_trades_db(tmp_path):
    """A real trades.db (full schema, via persistence.database.Database — includes
    the `strategy` migration column) at a temp path, for tests/test_live_guardrail.py.
    Never touches production data/trades.db."""
    path = tmp_path / "guardrail_trades.db"
    db = Database(trades_path=str(path), cache_path=str(tmp_path / "guardrail_cache.db"))
    db.close()
    return path


@pytest.fixture
def hod_live_alpaca():
    """Mocked AlpacaClient wired for the LIVE resting-order path
    (docs/hod_live_resting_orders_spec_20260925.md, tests/test_hod_live_resting.py): a real submit/cancel/list
    surface, plus the ask the DRY tape side also reads so the two never disagree by fixture accident."""
    a = MagicMock(spec=AlpacaClient)
    a.get_latest_quote.return_value = {'bid_price': 11.00, 'ask_price': 11.015, 'bid_size': 100, 'ask_size': 100}
    a.get_1min_bars_multi.return_value = {}
    a.get_open_positions.return_value = []
    a.get_open_orders.return_value = []
    a.submit_stop_limit_order.side_effect = lambda **kw: {'id': f"broker-{kw['client_order_id']}", 'status': 'accepted'}
    a.cancel_order.return_value = True
    # Default: any order queried directly is unfilled and still open — the common case for _cancel_live_order's
    # GET-before/GET-after checks and _poll_live_fills_rest_fallback. Tests simulating a fill racing a cancel
    # override this per-order-id (see tests/test_hod_live_resting.py TestCancelNeverDropsAFill).
    cancelled_ids = set()          # 2026-10-17: a cancelled order reads back terminal ('canceled'), as the engine's settle-poll expects
    a.cancel_order.side_effect = lambda oid: cancelled_ids.add(oid) or True
    a.get_order.side_effect = lambda oid: {'id': oid, 'status': 'canceled' if oid in cancelled_ids else 'accepted', 'filled_qty': 0, 'filled_avg_price': None}
    a.submit_limit_sell_order.return_value = {'id': 'tp-1', 'status': 'accepted'}
    a.submit_stop_sell_order.return_value = {'id': 'sl-1', 'status': 'accepted'}
    # Real Alpaca OCO shape (verified 2026-09-29 from the live broker's order list): the PARENT order IS the
    # take-profit limit leg (its own 'id') — 'legs' carries ONLY the dependent stop-loss leg, never a type=='limit'
    # entry. A fixture with a synthetic 'limit'-type leg here previously let a broken parser (hod_break_engine.py
    # _on_live_fill) pass unit tests while erroring on every real fill.
    a.submit_oco_sell_order.return_value = {
        'id': 'tp-1', 'status': 'accepted',
        'legs': [{'id': 'sl-1', 'type': 'stop', 'side': 'sell', 'stop_price': 10.0, 'limit_price': None}],
    }
    a.get_buying_power.return_value = 1_000_000.0   # large enough that the 25%-of-BP notional guard never binds by default
    return a


@pytest.fixture
def hod_live_db(tmp_path):
    """A real trades table on a temp file (as `_trades_path` on a `MagicMock(spec=Database)`) so
    `_entered_today_count`/day-cap bookkeeping runs unmocked, same pattern as tests/test_hod_break_engine.py."""
    p = tmp_path / 'hod_live_trades.db'
    con = sqlite3.connect(p)
    con.execute("create table trades (id integer primary key, strategy text, trade_date text, pnl real, symbol text, order_status text)")
    con.commit(); con.close()
    d = MagicMock(spec=Database)
    d._trades_path = str(p)
    d.get_active_universe.return_value = [{'symbol': 'ABC', 'avg_volume_daily': 1_000_000}]
    d.get_open_trades.return_value = []
    d.save_trade.return_value = 7
    return d


@pytest.fixture
def hod_live_sm():
    s = MagicMock(spec=StopMonitor)
    s.polling_mode = False
    return s


@pytest.fixture
def hod_live_stream():
    """Mocked OrderStreamWatcher (trading/order_stream.py) — the live fill-poll source
    (`_poll_live_fills` -> `snapshot_by_client_prefix`); tests override `.return_value` per case."""
    w = MagicMock(spec=OrderStreamWatcher)
    w.snapshot_by_client_prefix.return_value = {}
    return w


@pytest.fixture
def insert_trade(guardrail_trades_db):
    """Insert one closed trade row into `guardrail_trades_db` for guardrail tests.

    Defaults give a coherent, riskless-to-reason-about fill (entry 100, stop 99,
    100 shares -> total_risk 100) that individual tests override as needed.
    `account` defaults to None (NULL) — the pre-migration-17 legacy state,
    which trading/live_guardrail.py's 'live' filter treats as live (NULL or
    'live'); pass account='paper' to exercise the paper-account exclusion.
    """
    def _insert(strategy, trade_date, pnl, total_risk=None, entry_price=100.0,
               stop_loss_price=99.0, shares=100, symbol='TEST', exited_at=None,
               account=None):
        conn = sqlite3.connect(str(guardrail_trades_db))
        now = datetime.now(timezone.utc).isoformat()
        risk = total_risk if total_risk is not None else abs(entry_price - stop_loss_price) * shares
        conn.execute(
            "INSERT INTO trades (trade_date, symbol, side, entry_price, stop_loss_price, "
            "take_profit_price, shares, risk_per_share, total_risk, risk_reward_ratio, "
            "pnl, exited_at, strategy, account, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (trade_date, symbol, 'buy', entry_price, stop_loss_price,
             entry_price + 2 * (entry_price - stop_loss_price), shares,
             abs(entry_price - stop_loss_price), risk, 2.0, pnl,
             exited_at or f"{trade_date}T12:00:00", strategy, account, now, now))
        conn.commit()
        conn.close()
    return _insert


@pytest.fixture(autouse=True)
def _fast_stop_monitor_polls(monkeypatch):
    """Shrink StopMonitor's wall-clock fill-poll intervals (production 1 s) for every test; tests that assert on
    timing set the instance attribute themselves. Class defaults used in production are unchanged."""
    monkeypatch.setattr(StopMonitor, '_STOP_EXIT_POLL_INTERVAL_S', 0.05)
    monkeypatch.setattr(StopMonitor, '_PARTIAL_FILL_POLL_S', 0.0)


@pytest.fixture(autouse=True)
def _fast_scanner_cycle_poll(monkeypatch):
    """Shrink the scanner's 0.5 s drain-poll while a cycle's Alpaca fetches are in flight (16+ tests x 0.5 s).
    The class default used in production is unchanged."""
    from scanner.realtime_scanner import RealtimeScanner
    monkeypatch.setattr(RealtimeScanner, '_CYCLE_FETCH_POLL_S', 0.01)


@pytest.fixture(autouse=True)
def _fast_emergency_close_poll(monkeypatch):
    """Shrink TradingEngine's 0.5 s emergency-close fill poll (6 tests x 5 polls x 0.5 s). Production default unchanged."""
    from trading.trading_engine import TradingEngine
    monkeypatch.setattr(TradingEngine, '_CLOSE_FILL_POLL_S', 0.0)


@pytest.fixture(scope="session", autouse=True)
def _cached_yaml_safe_load():
    """Parse each distinct YAML text once per session (config.yaml is ~25 KB and PyYAML's pure-Python loader takes
    ~0.12 s; Config._load_yaml_only ran it ~100 times in test_scanner.py alone = 12 s of 27).

    Cache key = sha1 of the text read from the stream/str, value = the parsed object; every caller gets a
    ``copy.deepcopy`` so a test that mutates its config can never leak into another (copy-on-read). Streams without
    a usable ``read()`` fall through to the real ``yaml.safe_load``; a test that monkeypatches ``yaml.safe_load``
    itself overrides this wrapper for its duration."""
    real = yaml.safe_load
    cache = {}

    def cached_safe_load(stream):
        """yaml.safe_load with a parse cache keyed by content hash; deep-copies on every return."""
        try:
            text = stream if isinstance(stream, (str, bytes)) else stream.read()
        except Exception:
            return real(stream)
        if not isinstance(text, (str, bytes)):
            return real(stream)
        raw = text.encode() if isinstance(text, str) else text
        key = hashlib.sha1(raw).hexdigest()
        if key not in cache:
            cache[key] = real(text)
        return copy.deepcopy(cache[key])

    yaml.safe_load = cached_safe_load
    yield
    yaml.safe_load = real


# --------------------------------------------------------------------------- Database schema template (pass 4)
# A fresh Database() costs ~17 ms (executescript of every table + the migrations' ALTER/CREATE INDEX commits); the suite
# builds thousands. The schema is built ONCE per session by the real constructor into a template file and copied to the
# target path of every single-file ``Database(path)`` whose file does not exist yet; the real __init__ then still runs
# (CREATE IF NOT EXISTS + the migration checks, ~2.5 ms), so the code path under test is unchanged. Split
# (cache_path/trades_path) databases, existing files (migration tests build old-schema files first) and ':memory:' are
# never touched. Equivalence: tests/test_database_template_equivalence_20261102.py (schema dump identical).
_REAL_DB_INIT = Database.__init__
_DB_TEMPLATE = {}


def build_database_template(directory) -> Path:
    """Create the template once with the real, untouched constructor; returns its path."""
    template = Path(directory) / "database_template.db"
    inst = object.__new__(Database)
    _REAL_DB_INIT(inst, str(template))
    inst._cache_conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    inst._cache_conn.commit()
    inst._cache_conn.close()
    return template


@pytest.fixture(scope="session", autouse=True)
def _database_schema_template(tmp_path_factory):
    """Install the template-copying ``Database.__init__`` for the session (restored on teardown)."""
    import shutil
    template = build_database_template(tmp_path_factory.mktemp("db_template"))
    _DB_TEMPLATE["path"] = template

    def init_from_template(self, db_path=None, cache_path=None, trades_path=None):
        if db_path and not (cache_path and trades_path) and str(db_path) != ":memory:":
            target = Path(db_path)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(template, target)
        _REAL_DB_INIT(self, db_path, cache_path, trades_path)

    Database.__init__ = init_from_template
    yield template
    Database.__init__ = _REAL_DB_INIT


@pytest.fixture(autouse=True)
def _orb_asset_names_isolated(monkeypatch):
    """Isolate every test from the shared 14K-row asset-name file (data/research/orb_asset_names.csv, refreshed
    nightly): the name-derived dedup path (docs/orb_wrapper_family_from_name_20261204.md) stays ON, as in production,
    but starts from an EMPTY name map, so historical replays built from real symbols (AMDD, NVDQ, ...) keep the static
    grouping they were written against. Tests of the name path register names explicitly (their `names` fixture)."""
    import trading.orb_correlation as _oc
    monkeypatch.setattr(_oc, '_ASSET_NAMES', {})
