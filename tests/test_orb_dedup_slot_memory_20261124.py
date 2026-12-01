"""ORB dedup slot memory (docs/orb_dedup_slot_memory_20261124.md).

11/24/2026 CRCD: the second ranking burst had no memory that NVDQ already held
the `lev_short` slot, so UVXY took a budget slot the BT gives to CRCD.
"""
from __future__ import annotations

import logging

import pytest

import tests.test_orb_preplace_budget_20261006 as pb
from tests.test_orb_preplace_budget_20261006 import (  # noqa: F401  (fixture re-export)
    _final_pass, eng)
from trading.orb_correlation import dedup_candidates, dedup_dropped

BT_FIELD = ['RAMZ', 'NVDQ', 'AMDD', 'UVXY', 'MUZ', 'MUD', 'NVDS', 'BOIL', 'CRCD',
            'SKDD', 'ANTD', 'AMTM', 'ANDD', 'SMCZ', 'NVD']
BT_TOP8 = ['RAMZ', 'NVDQ', 'AMDD', 'MUZ', 'MUD', 'BOIL', 'CRCD', 'SKDD']


class TestPure:
    def test_nov24_replay_with_and_without_taken(self):
        field = ['AMDD', 'NSLR', 'UVXY', 'NVDS', 'BOIL', 'CRCD', 'ANTD']
        assert dedup_candidates(field, 4, taken=['NVDQ']) == ['AMDD', 'NSLR', 'BOIL', 'CRCD']
        assert dedup_candidates(field, 4) == ['AMDD', 'NSLR', 'UVXY', 'BOIL']

    def test_taken_seeds_family_even_without_super_group(self):
        from trading.orb_correlation import symbol_family
        fam_mates = [s for s in ('TSLZ', 'TSLS', 'TSLQ', 'TSLL', 'TSLR') if symbol_family(s) == 'tsla_leveraged']
        assert len(fam_mates) >= 2
        a, b = fam_mates[:2]
        assert dedup_candidates([b, 'AAPL'], 3, by_super_group=False, taken=[a]) == ['AAPL']
        assert dedup_candidates([b, 'AAPL'], 3, by_family=False, by_super_group=False,
                                taken=[a]) == [b, 'AAPL']

    def test_dedup_dropped_names_the_holder(self):
        field = ['AMDD', 'NSLR', 'UVXY', 'NVDS', 'BOIL', 'CRCD', 'ANTD']
        kept = dedup_candidates(field, 4, taken=['NVDQ'])
        why = dedup_dropped(field, kept, taken=['NVDQ'])
        assert why['UVXY'] == 'super-group lev_short held by NVDQ'
        assert why['NVDS'] == 'super-group lev_short held by NVDQ'
        assert why['ANTD'] == 'beyond max_keep'
        assert set(why) == {'UVXY', 'NVDS', 'ANTD'}

    def test_bt_parity_single_walk_equals_split_bursts(self):
        assert dedup_candidates(BT_FIELD, 8) == BT_TOP8
        burst1 = dedup_candidates(BT_FIELD, 8)[:2] + ['MUZ', 'MUD']
        rest = [s for s in BT_FIELD if s not in burst1]
        burst2 = dedup_candidates(rest, 4, taken=burst1)
        assert set(burst1) | set(burst2) == set(BT_TOP8)


@pytest.fixture
def extra(monkeypatch):
    """Add NVDQ-world names to the 10/5 fixture tables (must precede `eng`)."""
    monkeypatch.setitem(pb.FINAL, 'UVXY', (0.95, 'Q4', 15.0))
    monkeypatch.setitem(pb.FINAL, 'CRCD', (0.94, 'Q4', 15.0))
    monkeypatch.setitem(pb.FINAL, 'NVDQ', (0.30, 'Q4', 15.0))
    monkeypatch.setattr(pb, 'PROV_TOP8',
                        ['UVXY', 'CRCD', 'EWZS', 'BCYC', 'PURR', 'SUPV', 'HOG', 'ALVO'])


def _dedup_on(eng):
    eng.dedup_by_family = True
    eng.dedup_by_super_group = True


class TestEngine:
    def test_run_pool_selection_remembers_held_super_group(self, extra, eng, caplog):
        _dedup_on(eng)
        eng.candidates.pop('NVDQ', None)
        eng.open_positions['NVDQ'] = object()
        pb._go_final(eng)
        with caplog.at_level(logging.INFO):
            _final_pass(eng)
        submitted = {c.args[0].symbol for c in eng._submit_entry.call_args_list}
        assert 'UVXY' not in submitted and 'CRCD' in submitted
        assert any('DEDUP UVXY dropped' in r.message and 'super-group lev_short held by NVDQ' in r.message
                   for r in caplog.records)

    def test_provisional_rank_remembers_held_super_group(self, extra, eng):
        _dedup_on(eng)
        eng.candidates.pop('NVDQ', None)
        eng._symbols_entered_today_db = lambda: {'NVDQ'}
        eng._preplace_provisional_rank()
        assert 'UVXY' not in eng._provisional_state
        assert 'CRCD' in eng._provisional_state

    def test_slot_holders_helper_is_the_old_budget_expression(self, eng):
        eng._pdr_vetoed_today = {'V1'}
        eng.open_positions['O1'] = object()
        eng._preplace_dropped_today = {'D1', 'V1'}
        assert eng._slot_holders_today({'E1', 'D1'}) == {'E1', 'O1'}
        eng._preplace_dropped_today = set()
        assert eng._slot_holders_today({'E1'}) == {'E1', 'V1', 'O1'}
