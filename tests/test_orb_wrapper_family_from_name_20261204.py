"""ORB dedup: wrapper families / direction from the fund name (docs/orb_wrapper_family_from_name_20261204.md)."""
from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import trading.orb_correlation as oc
from data_sources.alpaca_client import AlpacaClient
from scripts import orb_pick_parity as opp
from scripts import refresh_asset_names as ran
from tests.test_orb_preplace_budget_20261006 import eng  # noqa: F401  (fixture re-export)

NAMES = {
    'IREZ': 'Tradr 2X Short IREN Daily ETF', 'SKHZ': 'Leverage Shares 1X Short SK Hynix Daily ETF',
    'RAMZ': 'T-REX 2X Inverse DRAM Daily Target ETF', 'AMDD': 'Direxion Daily AMD Bear 1X ETF',
    'DAMD': 'Defiance Daily Target 2X Short AMD ETF', 'CBRZ': 'Tradr 2X Short CBRS Daily ETF',
    'AXTQ': 'Tradr 2X Short AXTI Daily ETF', 'SKDD': 'GraniteShares 2x Short SK Hynix Daily ETF',
    'MUD': 'Direxion Daily MU Bear 1X ETF', 'BMNZ': 'Defiance Daily Target 2X Short BMNR ETF',
    'MUZ': 'Defiance Daily Target 2X Short MU ETF', 'ANTQ': 'Defiance 2X ANT Short Daily ETF',
    'ANTY': 'ProShares UltraShort Anthropic', 'ANS': 'GraniteShares 2x Short Anthropic Daily ETF',
    'MUU': 'Direxion Daily MU Bull 2X ETF', 'HYNX': 'T-REX 2X Long SKHY Daily Target ETF',
    'BMNU': 'T-REX 2X Long BMNR Daily Target ETF'}
GRAMMAR = {
    'ANTQ': ('name:anthropic', 'lev_short'), 'ANTY': ('name:anthropic', 'lev_short'),
    'ANS': ('name:anthropic', 'lev_short'), 'AXTQ': ('name:axti', 'lev_short'),
    'MUZ': ('name:mu', 'lev_short'), 'MUD': ('name:mu', 'lev_short'), 'MUU': ('name:mu', 'lev_long'),
    'SKDD': ('name:skhynix', 'lev_short'), 'SKHZ': ('name:skhynix', 'lev_short'),
    'HYNX': ('name:skhynix', 'lev_long'), 'IREZ': ('name:iren', 'lev_short'),
    'CBRZ': ('name:cbrs', 'lev_short'), 'DAMD': ('name:amd', 'lev_short'), 'AMDD': ('name:amd', 'lev_short'),
    'RAMZ': ('name:dram', 'lev_short'), 'BMNZ': ('name:bmnr', 'lev_short'), 'BMNU': ('name:bmnr', 'lev_long')}
FIELD = ['IREZ', 'SKHZ', 'RAMZ', 'AMDD', 'DAMD', 'CBRZ', 'AXTQ', 'SKDD', 'CORD', 'MUD', 'BMNZ', 'MUZ']


@pytest.fixture
def names(monkeypatch):
    """Isolated shared name map pre-filled with the 12/04 wrapper names."""
    m = dict(NAMES)
    monkeypatch.setattr(oc, '_ASSET_NAMES', m)
    monkeypatch.delenv('ORB_NAME_FAMILIES', raising=False)
    # 12/07: the name-derived super-group is default OFF; these 12/04 tests pin the rule with the switch ON.
    monkeypatch.setattr(oc, '_NAME_SUPER_GROUP', True)
    return m


@pytest.mark.parametrize('sym,expect', sorted(GRAMMAR.items()))
def test_1_grammar_table(sym, expect):
    assert oc.wrapper_family_from_name(sym, NAMES[sym]) == expect


def test_2_static_wins(names):
    names['MSTU'] = 'Tradr 2X Short SOMETHING Daily ETF'
    names['UVXY'] = 'Tradr 2X Long SOMETHING Daily ETF'
    assert oc.symbol_family('MSTU') == 'mstr_leveraged'
    assert oc.symbol_super_group('UVXY') == 'lev_short'


def test_3_common_stock_and_empty():
    assert oc.wrapper_family_from_name('AMD', 'Advanced Micro Devices, Inc. Common Stock') == (None, None)
    assert oc.wrapper_family_from_name('X', '') == (None, None)
    assert oc.wrapper_family_from_name('X', None) == (None, None)


def test_4_env_toggle_off(names, monkeypatch):
    assert oc.symbol_family('IREZ') == 'name:iren' and oc.symbol_super_group('IREZ') == 'lev_short'
    monkeypatch.setenv('ORB_NAME_FAMILIES', '0')
    assert oc.symbol_family('IREZ') is None and oc.symbol_super_group('IREZ') is None


def test_5_dec04_replay(names):
    kept = oc.dedup_candidates(FIELD, max_keep=8, by_family=True, by_super_group=False)
    assert len(kept) == 8
    why = oc.dedup_dropped(FIELD, kept, by_super_group=False)
    assert set(why) == {'DAMD', 'SKDD', 'MUZ', 'BMNZ'}  # BMNZ (own family) is only beyond the 8-name cap; see below
    assert 'AMDD' in str(why['DAMD']) and 'SKHZ' in str(why['SKDD']) and 'MUD' in str(why['MUZ'])
    assert why['BMNZ'] == 'beyond max_keep'
    live = oc.dedup_candidates(FIELD, max_keep=8, by_family=True, by_super_group=True)
    assert live == ['IREZ', 'CORD']
    why = oc.dedup_dropped(FIELD, live)
    assert 'IREZ' in str(why['SKHZ']) and 'lev_short' in str(why['SKHZ'])


def test_6_engine_ensure_asset_names(eng, names, caplog):  # noqa: F811
    eng.alpaca.get_asset_name = MagicMock(side_effect=lambda s: {'CBRZ': NAMES['CBRZ']}[s] if s == 'CBRZ'
                                          else (_ for _ in ()).throw(RuntimeError('boom')))
    del names['CBRZ']
    names['KNOWN'] = 'Tradr 2X Short KNOWN Daily ETF'
    with caplog.at_level(logging.INFO):
        eng._ensure_asset_names(['MSTU', 'KNOWN', 'CBRZ', 'ZZZZ'])
    called = [c.args[0] for c in eng.alpaca.get_asset_name.call_args_list]
    assert called == ['CBRZ', 'ZZZZ']                       # not MSTU (static), not KNOWN (in the map)
    assert oc.asset_name('CBRZ') == NAMES['CBRZ']
    assert any('FAMILY CBRZ -> name:cbrs/lev_short (name-derived)' in r.message for r in caplog.records
               if r.levelno == logging.INFO)
    assert any('ZZZZ' in r.message and r.levelno == logging.WARNING for r in caplog.records)


def test_6b_engine_no_name_warns(eng, names, caplog):  # noqa: F811
    eng.alpaca.get_asset_name = MagicMock(return_value=None)
    with caplog.at_level(logging.WARNING):
        eng._ensure_asset_names(['QQQQ9'])
    assert any('no asset name' in r.message for r in caplog.records)


def _assets(n):
    return [SimpleNamespace(symbol=f"S{i}", name=f"Name {i}") for i in range(n)]


def test_7_refresh_writes_atomically(tmp_path):
    client = MagicMock(spec=AlpacaClient)
    client.get_assets_tolerant.return_value = _assets(5200) + [SimpleNamespace(symbol='NONAME', name=None)]
    path = tmp_path / 'names.csv'
    assert ran.refresh(client, str(path)) == 0
    lines = path.read_text().splitlines()
    assert lines[0] == 'symbol,name' and len(lines) == 5201
    assert not list(tmp_path.glob('*.tmp*'))


def test_7b_refresh_refuses_incomplete(tmp_path):
    path = tmp_path / 'names.csv'
    path.write_text('symbol,name\nKEEP,Keep Me\n')
    client = MagicMock(spec=AlpacaClient)
    client.get_assets_tolerant.return_value = _assets(4999)
    assert ran.refresh(client, str(path)) == 2
    assert path.read_text() == 'symbol,name\nKEEP,Keep Me\n'


def test_8_parity_uses_the_one_rule(names):
    assert opp.symbol_family is oc.symbol_family
    assert opp.dedup_candidates is oc.dedup_candidates
    assert opp._dedup_holder('DAMD', ['AMDD']) == ('family name:amd', 'AMDD')
    assert opp._dedup_holder('SKDD', ['IREZ']) == ('super-group lev_short', 'IREZ')


@pytest.mark.parametrize('sym,name,fam,grp', [
    ('BOIL', 'ProShares Ultra Bloomberg Natural Gas', 'name:bloombergnaturalgas', None),
    ('KOLD', 'ProShares UltraShort Bloomberg Natural Gas', 'name:bloombergnaturalgas', None),
    ('TMV', 'Direxion Daily 20+ Year Treasury Bear 3X ETF', 'name:20+yeartreasury', None),
    ('UVIX', '2x Long VIX Futures ETF', 'name:vixfutures', None),
])
def test_9_commodity_rates_vol_wrappers_get_a_family_but_no_super_group(sym, name, fam, grp):
    """The super-group mechanism is equity-market direction; a nat-gas / treasury / VIX wrapper is not that bet."""
    from trading.orb_correlation import wrapper_family_from_name
    assert wrapper_family_from_name(sym, name) == (fam, grp)


def test_9b_static_volatility_members_keep_their_static_group(names):
    from trading.orb_correlation import register_asset_name, symbol_super_group
    register_asset_name('UVXY', 'ProShares Ultra VIX Short-Term Futures ETF')
    assert symbol_super_group('UVXY') == 'lev_short'   # static list wins over the name rule
