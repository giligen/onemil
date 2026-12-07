"""ORB dedup parity (2026-12-07): name-derived FAMILY in BT and live, name-derived SUPER-GROUP in neither by default.

Spec: docs/orb_name_dedup_parity_20261207.md (12/07 MUD collapsed 16 inverse wrappers into one lev_short slot)."""
from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

import study_orb_correlation_filter as B
import trading.orb_correlation as oc
from data_sources.alpaca_client import AlpacaClient
from persistence.database import Database
from trading.orb_engine import ORBEngine
from trading.stop_monitor import StopMonitor
from tests.test_orb_grace_waitlist_20261008 import (  # noqa: F401  (fixtures + helpers)
    engine, rank_engine, _seed, _standin)

MUD = 'Direxion Shares ETF Trust Direxion Daily MU Bear 1X ETF'
ORDER = ['MUD', 'ANTQ', 'NVDS', 'ANTZ', 'AMDD', 'ANSS', 'RAMZ', 'ANS', 'SKDD', 'ANTY', 'MUZ', 'ANDD', 'NVDQ',
         'ANTD', 'BTCZ', 'NVD', 'DAMD']
NAMES_1207 = {
    'MUD': MUD, 'ANTQ': 'Tidal Trust II Defiance 2X ANT Short Daily ETF',
    'NVDS': 'Investment Managers Series Trust II Tradr 1.5X Short NVDA Daily ETF',
    'ANTZ': 'Tradr 2X Short Anthropic Daily ETF',
    'AMDD': 'Direxion Shares ETF Trust Direxion Daily AMD Bear 1X ETF',
    'ANSS': 'Leverage Shares 1X Short Anthropic Daily ETF', 'RAMZ': 'T-REX 2X Inverse DRAM Daily Target ETF',
    'ANS': 'GraniteShares ETF Trust GraniteShares 2x Short Anthropic Daily ETF',
    'SKDD': 'GraniteShares ETF Trust GraniteShares 2x Short SK Hynix Daily ETF',
    'ANTY': 'ProShares Trust ProShares UltraShort Anthropic', 'MUZ': 'Defiance Daily Target 2X Short MU ETF',
    'ANDD': 'Leverage Shares 2X Short Anthropic Daily ETF', 'NVDQ': 'T-Rex 2X Inverse NVIDIA Daily Target ETF',
    'ANTD': 'Direxion Shares ETF Trust Direxion Daily Anthropic Bear 2X ETF',
    'BTCZ': 'T-Rex 2X Inverse Bitcoin Daily Target ETF',
    'NVD': 'GraniteShares ETF Trust GraniteShares 2x Short NVDA Daily ETF',
    'DAMD': 'Defiance Daily Target 2X Short AMD ETF'}
EXPECTED_KEPT = ['MUD', 'ANTQ', 'NVDS', 'AMDD', 'RAMZ', 'SKDD', 'BTCZ']  # 7 distinct families / static group
FIELD_1204 = ['ANTQ', 'ANTY', 'ANS', 'AXTQ', 'MUZ', 'MUD', 'SKDD', 'SKHZ', 'IREZ', 'CBRZ', 'DAMD', 'AMDD',
              'RAMZ', 'BMNZ', 'BMNU']
NAMES_1204 = {
    'IREZ': 'Tradr 2X Short IREN Daily ETF', 'SKHZ': 'Leverage Shares 1X Short SK Hynix Daily ETF',
    'CBRZ': 'Tradr 2X Short CBRS Daily ETF', 'AXTQ': 'Tradr 2X Short AXTI Daily ETF',
    'BMNZ': 'Defiance Daily Target 2X Short BMNR ETF', 'BMNU': 'T-REX 2X Long BMNR Daily Target ETF'}


@pytest.fixture
def names(monkeypatch):
    """Isolated name map with the 12/07 + 12/04 wrappers; super-group switch reset around the test."""
    m = {**NAMES_1204, **NAMES_1207}
    monkeypatch.setattr(oc, '_ASSET_NAMES', m)
    monkeypatch.delenv('ORB_NAME_FAMILIES', raising=False)
    monkeypatch.delenv('ORB_NAME_SUPER_GROUP', raising=False)
    monkeypatch.setattr(oc, '_NAME_SUPER_GROUP', False)
    return m


def _bt_loop(order, by_family=True, by_super=True, k=8):
    """The BT dedup loop shape (study_orb_pipeline_static_lock.py ~1232-1247) on the BT module's helpers."""
    seen_fam, seen_sup, kept = set(), set(), []
    for s in order:
        fam = B.symbol_family(s) if by_family else None
        sup = B.symbol_super_group(s) if by_super else None
        if fam and fam in seen_fam:
            continue
        if sup and sup in seen_sup:
            continue
        if fam:
            seen_fam.add(fam)
        if sup:
            seen_sup.add(sup)
        kept.append(s)
        if len(kept) >= k:
            break
    return kept


def test_1_static_lists_are_one_object():
    assert B.FAMILIES is oc.FAMILIES
    assert B.LEVERAGED_SHORT_ALL is oc.LEVERAGED_SHORT_ALL
    assert B.LEVERAGED_LONG_ALL is oc.LEVERAGED_LONG_ALL
    assert B.LEV_SHORT_SET == set(oc.LEVERAGED_SHORT_ALL) and B.LEV_LONG_SET == set(oc.LEVERAGED_LONG_ALL)


def test_2_default_rule_family_yes_super_group_no(names):
    for mod in (oc, B):
        assert mod.symbol_family('MUD') == 'name:mu'
        assert mod.symbol_super_group('MUD') is None
        assert mod.symbol_super_group('NVDQ') == 'lev_short'
    assert oc.wrapper_family_from_name('MUD', MUD) == ('name:mu', 'lev_short')
    assert oc.name_super_group_on() is False


def test_3_switch_flag_env_reset(names, monkeypatch):
    oc.set_name_super_group(True)
    assert oc.name_super_group_on() is True
    for mod in (oc, B):
        assert mod.symbol_super_group('MUD') == 'lev_short'
    oc.set_name_super_group(False)
    assert oc.symbol_super_group('MUD') is None and B.symbol_super_group('MUD') is None
    monkeypatch.setenv('ORB_NAME_SUPER_GROUP', '1')
    assert oc.symbol_super_group('MUD') == 'lev_short' and B.symbol_super_group('MUD') == 'lev_short'
    monkeypatch.delenv('ORB_NAME_SUPER_GROUP')
    assert oc.symbol_super_group('MUD') is None


def test_3b_name_path_off_disables_name_super_group(names, monkeypatch):
    oc.set_name_super_group(True)
    monkeypatch.setenv('ORB_NAME_FAMILIES', '0')
    assert oc.symbol_super_group('MUD') is None


def test_4_replay_1207_default_and_switch_and_bt_parity(names):
    kept = oc.dedup_candidates(ORDER, max_keep=8)
    fams = [oc.symbol_family(s) for s in kept]
    assert len(kept) == 7 and len(set(fams)) == 7
    assert kept == EXPECTED_KEPT
    for gone in ('MUZ', 'DAMD', 'ANTZ', 'NVD'):
        assert gone not in kept
    dropped = oc.dedup_dropped(ORDER, kept)
    for s in ('MUZ', 'DAMD', 'ANTZ', 'ANSS', 'ANS', 'ANTY', 'ANDD', 'ANTD'):
        assert dropped[s].startswith('family '), (s, dropped[s])      # name-only wrappers: never 'super-group'
    assert dropped['NVDQ'].startswith('super-group lev_short') and dropped['NVD'].startswith('super-group lev_short')
    assert _bt_loop(ORDER) == kept
    oc.set_name_super_group(True)
    kept_on = oc.dedup_candidates(ORDER, max_keep=8)
    assert [s for s in kept_on if oc.symbol_super_group(s) == 'lev_short'] == ['MUD']
    assert _bt_loop(ORDER) == kept_on


def test_5_field_1204_modules_agree(names):
    for flag in (False, True):
        oc.set_name_super_group(flag)
        for s in FIELD_1204:
            assert oc.symbol_family(s) == B.symbol_family(s), s
            assert oc.symbol_super_group(s) == B.symbol_super_group(s), s


def _cfg(dedup):
    """Live orb.yaml with the dedup block replaced."""
    with open(Path(__file__).parent.parent / 'orb.yaml') as f:
        cfg = yaml.safe_load(f)
    cfg['strategy']['enabled'] = True
    cfg['dedup'] = dedup
    return cfg


def _build(cfg):
    """ORBEngine with mocked IO."""
    alpaca = MagicMock(spec=AlpacaClient)
    return ORBEngine(alpaca_client=alpaca, db=MagicMock(spec=Database),
                      stop_monitor=MagicMock(spec=StopMonitor), config=cfg)


def test_6_engine_config_flips_module_flag(names, caplog):
    caplog.set_level(logging.INFO)
    e = _build(_cfg({'by_family': True, 'by_super_group': True}))
    assert e.dedup_name_super_group is False and oc.name_super_group_on() is False
    assert any('dedup rule:' in r.getMessage() and 'static lists only' in r.getMessage() for r in caplog.records)
    e = _build(_cfg({'by_family': True, 'by_super_group': True, 'name_super_group': True}))
    assert e.dedup_name_super_group is True and oc.name_super_group_on() is True


def test_7_standin_info_once_per_symbol_per_day(rank_engine, caplog):
    caplog.set_level(logging.DEBUG)
    e = rank_engine
    _seed(e, ['A', 'B'], ['VETO'])
    _standin(e, 'VETO')
    e._provisional_veto_reason['VETO'] = 'pdr_veto'
    e._sweep_classes_today['VETO'] = 'short_window_interior_gap'

    def n(level):
        return sum(1 for r in caplog.records if r.levelno == level and 'GRACE stand-in VETO not ranked' in r.getMessage())
    e._provisional_standins(log=True)
    e._provisional_standins(log=True)
    assert n(logging.INFO) == 1 and n(logging.DEBUG) == 1
    e._reset_daily_locked()
    _seed(e, ['A', 'B'], ['VETO'])
    _standin(e, 'VETO')
    e._provisional_veto_reason['VETO'] = 'pdr_veto'
    e._sweep_classes_today['VETO'] = 'short_window_interior_gap'
    e._provisional_standins(log=True)
    assert n(logging.INFO) == 2


def test_8_tom_no_not_reentered_warning_when_today_entry_exists(tmp_path, caplog):
    """12/07 15:58 override rehearsal with a QQQ entry owed since 11/30: the same tick submits it -> no WARNING."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_tom_sleeve import tom, make_alpaca, make_notifier, et_dt, _row
    ledger = str(tmp_path / 'l.csv')
    tom.append_ledger_row(_row('2026-11-30', 'entry', 'QQQ', 'tom-202611-QQQ-in', 'submitted', qty=50), ledger)
    tom.append_ledger_row(_row('2026-11-30', 'entry_fillcheck', 'QQQ', 'tom-202611-QQQ-in', 'expired', qty=50), ledger)
    caplog.set_level(logging.INFO)
    a = make_alpaca(is_paper=True)
    tom.run(a, make_notifier(), et_dt(2026, 12, 7, 15, 58), dry_run=False, ledger_path=ledger,
            overrides={"entry": {"2026-12-07": ["QQQ"]}})
    msgs = [(r.levelno, r.getMessage()) for r in caplog.records]
    assert not [m for m in msgs if 'NOT re-entered' in m[1]], msgs
    assert any("satisfied by today's entry" in m[1] for m in msgs), msgs
