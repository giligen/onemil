# ORB selection: the family / super-group dedup forgets the names that already hold a slot today (2026-11-24 CRCD)

## The incident (verified read-only: journal 11/24 14:35, logs/orb_selection_audit.jsonl, the parity's BT replica)
* 09:35:05 ET the preplace burst submitted RAMZ, NVDQ, SKDD, MUD, MUZ. 09:35:06 the reconcile final top-8 =
  RAMZ, NVDQ, AMDD, NSLR, MUZ, MUD, BOIL, CRCD (SKDD 9th behind the rangeless NSLR stand-in -> cancelled).
* 09:35:19 the production pass ("first burst — ranking the full field (43 candidates)") ranked the names NOT yet
  entered: AMDD(Q4 .3282), NSLR(Q4 .3235), UVXY(Q4 .3091), NVDS(Q5 .4953), BOIL(Q3 .2748), CRCD(Q3 .2708), ANTD, ...
  (audit record). Budget = 8 - 4 entered = 4. `dedup_candidates(ranked, max_keep=4)` kept AMDD, NSLR, UVXY, BOIL
  (NVDS dropped: same `lev_short` super-group as UVXY). AMDD/NSLR/BOIL were PDR-vetoed and UVXY range-size-vetoed,
  every slot "left empty (no backfill)". CRCD was never submitted — no log line names it.
* The BT (scripts/eod_sections.bt_ranked, the replica of study_orb_pipeline_static_lock) ranks the WHOLE day field once:
  RAMZ, NVDQ, AMDD, UVXY, MUZ, MUD, NVDS, BOIL, CRCD, SKDD ... and its dedup drops UVXY and NVDS because NVDQ
  (`nvda_leveraged`, super-group `lev_short`) ranked first. BT top-8 = RAMZ NVDQ AMDD MUZ MUD BOIL CRCD SKDD; BT picks
  include CRCD (BT P&L +$2,167 that day) and SKDD (+$2,975).
* Root cause: `trading/orb_correlation.dedup_candidates` starts with empty `seen_fam` / `seen_sup`. The live engine
  ranks in BURSTS and removes already-entered names from the ranked field (`plan_submitted`, `open_positions`,
  `symbols_entered_today`), so a second burst has no memory that NVDQ already holds the `lev_short` slot. The BT's one
  ranking per day keeps that memory by construction. Same shape every time a preplaced name's family member shows up
  with a later range (the "multi-burst morning" the 2026-07-07 budget fix already handles for slot COUNTS, not families).
* Parity: `ORB pick parity 2026-11-24 ... CRCD bt_only unexplained "BT pick, in live final top-K, no live veto and
  never submitted"` — a true finding, this fix. (SKDD is the NSLR stand-in slot rule — separate, owner question.)

## The fix (TDD: failing tests first). No change to sizing, vetoes, budget counts, the stand-in rule or any constant.
1. `trading/orb_correlation.py`: `dedup_candidates(ranked_symbols, max_keep, by_family=True, by_super_group=True,
   taken=())` — new keyword `taken: Iterable[str]`: symbols that already hold a slot today. Their family (when
   `by_family`) and super-group (when `by_super_group`) pre-populate `seen_fam` / `seen_sup` before the walk. Pure,
   backward compatible (default = today's behaviour). Docstring with the 11/24 example. Also add
   `dedup_dropped(ranked_symbols, kept, taken=()) -> Dict[str, str]`: for every ranked symbol not kept, the reason
   `"family <f> held by <holder>"` / `"super-group <sg> held by <holder>"` (holder = the earlier kept or taken symbol),
   `"beyond max_keep"` otherwise — logging support only.
2. `trading/orb_engine.py`: one helper `_slot_holders_today(self, entered: set) -> set` returning
   `(entered | self._pdr_vetoed_today | set(self.open_positions)) - self._preplace_dropped_today` — the SAME expression
   the budget already uses at `_run_pool_selection` (~4166) and `_preplace_provisional_rank` (~4594); both budget
   computations use the helper (behaviour unchanged) and the three `dedup_candidates` calls pass
   `taken=self._slot_holders_today(entered)`:
   - `_run_pool_selection` (~4172): `entered` = `symbols_entered_today` already in scope.
   - `_preplace_provisional_rank` (~4603): `entered` from `self._symbols_entered_today_db()` already in scope.
   - `_reconcile_preplaced` (~4858): `entered = self._symbols_entered_today_db()` (one DB read; the ranked field there
     contains the preplaced names already, so `taken` is a no-op on 11/24 — it matters after a restart or a late burst).
   After each dedup, log ONE INFO line per dropped name whose reason is a family / super-group hold:
   `[ORB] DEDUP {sym} dropped — {reason}` (via `dedup_dropped`); nothing for "beyond max_keep". 11/24 would have logged
   `UVXY dropped — super-group lev_short held by NVDQ` and `NVDS dropped — super-group lev_short held by NVDQ`.
3. Nothing else: `orb.yaml` keys `dedup.by_family` / `by_super_group` keep their meaning; when a flag is off its
   `taken` seeding is off too.

## Tests — `tests/test_orb_dedup_slot_memory_20261124.py` (reuse `eng`, `_go_final`, `_final_pass`, `_range`,
`_fake_submit`, `_preplace` from tests/test_orb_preplace_budget_20261006.py; family/super-group facts from
tests/test_orb_correlation.py)
1. Pure 11/24 replay: `dedup_candidates(['AMDD','NSLR','UVXY','NVDS','BOIL','CRCD','ANTD'], 4, taken=['NVDQ'])`
   == `['AMDD','NSLR','BOIL','CRCD']`; without `taken` == `['AMDD','NSLR','UVXY','BOIL']` (pinned old behaviour).
2. `taken` seeds the FAMILY too: `taken=['TSLZ']` drops another `tsla_leveraged` name even when `by_super_group=False`;
   with `by_family=False, by_super_group=False` `taken` changes nothing.
3. `dedup_dropped` names the holder: UVXY -> "super-group lev_short held by NVDQ"; NVDS -> same; ANTD -> "beyond max_keep".
4. BT parity by construction: walking the BT's 11/24 composite-ordered field
   `['RAMZ','NVDQ','AMDD','UVXY','MUZ','MUD','NVDS','BOIL','CRCD','SKDD','ANTD','AMTM','ANDD','SMCZ','NVD']` with
   `max_keep=8` and no `taken` gives `['RAMZ','NVDQ','AMDD','MUZ','MUD','BOIL','CRCD','SKDD']` (= eod_sections.bt_ranked);
   and splitting it the live way — burst 1 keeps RAMZ, NVDQ, MUZ, MUD (taken), burst 2 over the rest with `max_keep=4,
   taken=burst1` — yields the same 8 names. That equality is the invariant.
5. Engine: `_run_pool_selection`-level test — NVDQ already in `eng.open_positions` (or returned by
   `_symbols_entered_today_db`), candidates UVXY (lev_short), CRCD, both ranged and scored so UVXY ranks first:
   UVXY is NOT in the submitted set, CRCD is; an INFO record "DEDUP UVXY dropped — super-group lev_short held by NVDQ".
6. Engine: `_preplace_provisional_rank` with NVDQ entered today -> UVXY not planned (same seeding on the provisional pass).
7. Budget unchanged: the helper returns exactly the old expression (a name in `_preplace_dropped_today` is not a holder;
   a `_pdr_vetoed_today` name is) — assert `_slot_holders_today` on a constructed engine state.
8. Default call sites in the existing suites still pass unchanged (run list below).

## Run (these files only; the main session runs the full suite post-close — NEVER start it yourself)
`python3 -m pytest tests/test_orb_dedup_slot_memory_20261124.py tests/test_orb_correlation.py tests/test_orb_anchor_dedup.py
tests/test_orb_preplace_budget_20261006.py tests/test_orb_preplace_at_close.py tests/test_orb_fast_submit.py
tests/test_orb_preplace_replaced_row_20261120.py tests/test_orb_engine.py -q -p no:cacheprovider --ignore=tests/integration`
-> all green. If tests/test_orb_engine.py does not exist, drop it from the list and say so.

## Rules
Sonnet, ≤ 60 calls. The LIVE service is running (ORB is a paper book inside it): no `git commit`/`git stash`, no service
restart, no orders, no writes to `data/*.db`, `logs/*`, `orb.yaml`, `config.yaml`, `.env`, crontab. Files you may edit:
`trading/orb_correlation.py`, `trading/orb_engine.py` (the helper, the two budget expressions, the three dedup calls and
their INFO lines only), the new test file, and a "Result" section appended to THIS file. Docstrings on every new
function. Return ≤ 150 words: files changed, test counts (failing before / passing after), anything you could not do,
verified facts separated from guesses.

## Result (2026-12-01)
* Implemented as specced. `trading/orb_correlation.py`: `dedup_candidates(..., taken=())`, new `dedup_dropped`, helper `_seed_taken`.
  `trading/orb_engine.py`: `_slot_holders_today` (+ `_log_dedup_drops`) near `_symbols_entered_today_db` (~9028); budget + `taken=` in
  `_run_pool_selection` (~4166), `_preplace_provisional_rank` (~4598), `_reconcile_preplaced` (~4860).
* Deviations: in `_reconcile_preplaced`, `taken` excludes names inside the ranked field (otherwise an entered/preplaced name would be its
  own holder and drop itself). `dedup_dropped` prefers the super-group reason over the family reason (NVDS shares NVDQ's family AND
  super-group; spec wants "super-group lev_short held by NVDQ").
* Tests: new file 8 tests, all failing before (ImportError at collection), 8 passing after. The spec's Run command: 173 passed, 0 failed
  (tests/test_orb_engine.py exists). Full suite not run.
* Test 5/6 fixture note: PDR veto is a quiet-prev-day veto (<= 11 %), so the added names carry PDR 15.0.
