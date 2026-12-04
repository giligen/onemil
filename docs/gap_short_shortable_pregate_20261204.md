# GAPSHORT paper: rank within the SHORTABLE universe — the shortability / threshold gate moves BEFORE the top-K (2026-12-04, owner: "fix 5")

## The problem (logs/gap_short_parity.csv 2026-11-16 .. 12-03, read-only)
* Rule today (`scripts/gap_short_paper.py run_pick` + `trading/gap_short_rules.select_picks`): gap-qualified gappers → rank by
  gap desc → top-K (`TOP_K = 10`) → keep L1 ≥ cutoff → THEN per pick: threshold-list / `asset.shortable=false` → `skipped`.
  Result: 47 of 59 BT picks blocked by the gate (BT mean −274 bp: not_shortable n 34 −318 bp, rejected_htb n 13 −160 bp),
  12 allowed (+93 bp), 6 paper fills in 14 sessions (mean −321 bp), 0 fills on 12/03 (8/8 skipped) and 12/04 (4/4 skipped).
  The instrument is not trading; the BT line (+145 bp, 5 names/day) assumed every name is shortable.
* The gate is right to exclude those names (they cannot be shorted). The defect is ordering: a blocked name consumes a top-K
  slot and nothing replaces it. PREREG for the forward paper book: the live rule becomes "top-K by gap among SHORTABLE
  L1-qualified gappers"; expectation from the parity window = allowed names +93 bp mean (n 12, wide); the gross cap, qty,
  L1 cutoff, OPG deadline, pause flag and the weekly −$300 rail are unchanged. Kill: the existing pause flag.

## The fix (TDD; `trading/gap_short_rules.py`, `scripts/gap_short_paper.py`; `scripts/gap_short_parity.py` only if a test
proves a classification changes)
1. `gap_short_rules.select_picks(cands, ..., top_n, eligible=None)`: new optional `eligible: Callable[[dict], bool]`. The
   gap-ranked pool is walked in order; a candidate is kept only when `eligible(c)` is True (None = every candidate, the BT
   form); the walk stops when `top_n` kept names are collected OR after `MAX_GATE_LOOKUPS = 25` candidates examined
   (`gap_short_rules.MAX_GATE_LOOKUPS`, constant with a comment: 09:20 ET pick, 09:27:30 deadline, one paced asset GET per
   name). L1 cutoff applies as today (a name failing L1 is skipped without a gate lookup — gate the L1-qualified only).
   Returns the kept list; also expose `select_picks_detail(...) -> (kept, examined)` where `examined` lists every candidate
   walked with its outcome (`picked` / `gate:<reason>` / `l1`) so the caller can write ledger rows for gate-skipped names.
2. `run_pick`: build `eligible` from the existing helpers: `ll.fetch_asset_flags(session, sym)` (paced; `shortable is False`
   → `not shortable (asset.shortable=false)`; `borrow_status == 'threshold_security'` → `threshold-list`; `None`/`'error'`
   never excludes — the broker decides, exactly today's rule) plus `ll.fetch_locates` for the examined names in ONE batch
   AFTER the walk (locate `threshold` → the pick is still skipped as today; the locate call is advisory and batch-only, so it
   cannot be inside the walk without 25 calls — keep it post-walk as now). Gate-skipped names get the same ledger row shape
   as today's skipped picks (`entry_status='skipped'`, `note=<reason>`, `picked=0` in the gappers log) so
   `scripts/gap_short_parity.py classify_bt_only` keeps returning `not_shortable` / `rejected_htb` for them. One INFO per
   pick run: `GAPSHORT PICK {day}: {n} gappers, {examined} examined, {gate_skipped} gate-skipped, {picks} picks`.
3. Dry-run (`--pick --dry-run`) performs the lookups and prints the same rows (no orders) — the rehearsal path.

## Tests — `tests/test_gap_short_shortable_pregate_20261204.py` (reuse `tests/test_gap_short_paper.py` fixtures `_client`,
`_broker`, `_session`, `paths`, and `tests/test_gap_short_rules.py` helpers; the session mock must answer
`/v2/assets/<sym>` per symbol — extend the mock with a dict of per-symbol bodies)
1. Rules: 12 gap-ranked L1-qualified candidates, `eligible` rejects ranks 1, 3, 5 → kept = ranks 2, 4, 6, 7, 8, 9, 10, 11, 12,
   13? No: exactly `top_n=10` kept in gap order, `examined` has 13 entries with the three `gate:` outcomes.
2. Rules: `MAX_GATE_LOOKUPS` = 25 reached with fewer than `top_n` eligible → returns what it has; a test with 30 candidates all
   ineligible → kept [] and examined has 25 entries.
3. Rules: `eligible=None` → identical to today's result on the 12/03 field (pin the BT form with the existing
   test_gap_short_rules fixture).
4. run_pick 12/03 replay: 8 gappers in the top-K, 7 `shortable=false` + IONX threshold, 4 more shortable gappers ranked 9-12
   → 4 OPG shorts submitted for the shortable names, 8 ledger rows `skipped` with today's note texts, gappers log `picked`
   flags right, the INFO summary line.
5. Flags `error` / `shortable None` → eligible (broker decides) — pinned.
6. Deadline: clock passes 09:27:30 mid-walk → remaining submissions `not_submitted` ("opg deadline"), as today.
7. Parity: `classify_bt_only` on a 12/03-style BT pick with the skipped ledger row → `not_shortable`; a live pick ranked 11
   by gap that the BT (top-10) did not pick → `rank_displaced_live` on the live-only side (read how the script classifies
   live-only rows; add the test, change the script only if the test proves a wrong reason).
8. Dry-run writes nothing to the ledger and submits nothing, but prints the gate outcomes.

## Run (these files only; the main session runs the full suite tonight — NEVER start it yourself)
`python3 -m pytest tests/test_gap_short_shortable_pregate_20261204.py tests/test_gap_short_paper.py
tests/test_gap_short_rules.py tests/test_gap_short_parity.py tests/test_locate_ledger.py -q -p no:cacheprovider
--ignore=tests/integration` → all green. Then `python3 scripts/gap_short_paper.py --pick --dry-run` ONLY IF the clock is
outside 09:00-09:30 ET (it is evening UTC — fine): paste its summary line (≤ 2 lines) into the Result (it will say the
universe is stale / no gappers after hours — that is fine, the point is no crash).

## Rules
Sonnet, ≤ 60 calls. No `git commit`/`git stash`, no orders, no writes to `logs/*`, `data/*.db`, `.env`, crontab, config
files. Never print secrets. Files you may edit: `trading/gap_short_rules.py`, `scripts/gap_short_paper.py`,
`scripts/gap_short_parity.py` (only with a proving test), the new test file, and a "Result (2026-12-04)" section appended to
THIS file. Docstrings on every new function. Return ≤ 150 words: files + line numbers, failed-before / passed-after,
Run-set total, the dry-run line, anything not done, guesses marked.

## Result (2026-12-04)
* Code: `trading/gap_short_rules.py` (`MAX_GATE_LOOKUPS`, `select_picks_detail`, `select_picks(eligible=)`), `scripts/gap_short_paper.py run_pick`
  (eligible closure over `ll.fetch_asset_flags`, one `fetch_locates` batch post-walk, gate-skipped ledger rows, new INFO line),
  `scripts/gap_short_parity.py` (`live_only_reason`: test 7 proved live-only was always `universe_diff`; now `rank_displaced_live` when the
  name ranks below TOP_K by gap in the live gappers log).
* Tests: new file, 10 cases; before the fix tests 1, 2, 3, 4, 7 failed (5, 6, 8 already held). Run set: 133 passed.
* Deviation noted: the spec's test 1 was garbled; used 13 candidates, ranks 1/3/5 rejected -> 10 kept, 13 examined. With `eligible` the
  L1-failing names do not burn a top-K slot (ranking is among L1-qualified); `eligible=None` keeps the BT form exactly.
* Dry-run: `GAPSHORT PICK 2026-12-04: 73 gappers, 73 examined, 13 gate-skipped, 1 picks` (live data was present; no orders, no ledger writes).
