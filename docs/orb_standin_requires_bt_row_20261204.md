# ORB stand-in: a rangeless name burns its top-K slot ONLY when the BT will have a row for it (2026-12-04, owner: "fix 4" — 11/24 NSLR, 12/01 LINC)

## The incident (verified read-only: journal 11/24 + 12/01 14:35 UTC, Alpaca SIP minute bars, logs/orb_pick_parity.log)
* 11/24 14:35:19 `GRACE stand-in NSLR ranks from its 09:34:57 provisional state (provisional pdr_veto …); burns its slot`,
  then `GRACE stand-in NSLR burned its top-K slot (pdr_veto); not placed (no real range)`. SKDD (BT #8) was 9th live and
  was cancelled by the reconcile → parity `SKDD slot_displaced (NSLR stand-in)`, `NSLR universe_live_only — no BT feature row`.
* 12/01 14:35:15 the same for LINC → BMNU (BT #8) displaced (`BMNU slot_displaced`, `LINC universe_live_only`).
* SIP minute bars inside the 09:30–09:34 ET window (14:30–14:34Z): NSLR 11/24 has bars at 14:30 and 14:33 only (2 of 5;
  minutes 31, 32, 34 never printed); LINC 12/01 has 14:30, 14:32, 14:33, 14:34 (4 of 5; minute 31 never printed). Both
  stayed rangeless through every sweep retry until 09:40 ("0 applied").
* The BT (`study_orb_pipeline_static_lock.py` ~863-866): `range_bars = bars[open_ts <= ts < range_end]`;
  `if len(range_bars) < RANGE_MINUTES: continue` — a name without FIVE bars in the window gets NO row, so the BT never ranks
  it and never burns a slot on it. The live stand-in (`_provisional_standins`, 2026-10-08 parity fix) assumes the opposite:
  that a rangeless-at-09:35 name is a bar-consolidation lag the BT will have. True when only TRAILING minutes are missing
  (the 09:34 bar not yet published at 09:35:05); false when an INTERIOR minute is missing (no prints in that minute — it can
  never be filled, the BT drops the name). Both incidents are the interior case, so the stand-in burned a slot the BT gave
  to the next name. Twice in the 10 counted stage sessions.

## The rule, made exact (parity by construction with the BT's `len(range_bars) < RANGE_MINUTES` drop)
A stand-in may burn a slot only while the BT could still end up with five bars for the name: the sweep's REST bars show the
09:30 open bar and every minute from 09:30 up to the LATEST fetched bar is present (only trailing minutes missing). A gap
strictly inside [09:30, latest fetched bar] can never close → the BT has no row → NO stand-in, the slot goes to the next
ranked name exactly as in the BT. This is not a refill (the name was never in the BT's field).

## The fix (TDD; `trading/orb_engine.py` only: `_classify_rangeless`, the sweep's class recording, `_provisional_standins`)
1. `_classify_rangeless(bars_df)` returns one of `'no_open_bar'`, `'short_window_interior_gap'` (open bar present, fewer
   than 5 bars inside [open, open+5min), and at least one minute strictly before the latest fetched bar in that window is
   missing) or `'short_window_trailing'` (open bar present, bars contiguous from the open, only the last minute(s) missing).
   Existing callers / counters that use the old `'short_window'` key must keep working: count both new keys under the
   existing summary line (extend the summary text with the split, e.g. `short_window 3 (interior 2 / trailing 1)`).
2. The sweep already stores `self._sweep_classes_today[sym] = why`; keep it (now with the finer key). Add one INFO per
   symbol the FIRST time a name is classified interior-gap: `ORB: {sym} opening range can never complete — minute(s)
   {missing} inside the 09:30-09:34 window never printed; the BT drops it (fewer than 5 bars), no stand-in slot`.
3. `_provisional_standins`: skip a candidate whose `self._sweep_classes_today.get(sym)` is `'short_window_interior_gap'` or
   `'no_open_bar'` (log INFO `GRACE stand-in {sym} not ranked — {class}: the BT has no row for a name without five
   opening bars`). `'short_window_trailing'`, an unknown/missing class (sweep fetch failed → the old behaviour, WARNING) and
   the phantom/veto/spread logic stay as today. A name whose class later flips (a late bar completes the range) is handled by
   the existing "real range exists → the real candidate wins" rule.

## Tests — `tests/test_orb_standin_requires_bt_row_20261204.py` (reuse the sweep / stand-in fixtures of
`tests/test_orb_grace_waitlist*.py`, `tests/test_orb_preplace_budget_20261006.py` (`eng`, `_go_final`, `_range`) — do not copy)
1. `_classify_rangeless`: bars at 14:30, 14:33 (NSLR replay) → `short_window_interior_gap`; 14:30, 14:32, 14:33, 14:34 (LINC)
   → `short_window_interior_gap`; 14:30, 14:31, 14:32, 14:33 → `short_window_trailing`; 14:30 alone → `short_window_trailing`;
   no 14:30 bar → `no_open_bar`. EDT dates use 13:30Z (pin one case).
2. Sweep: with the NSLR-shaped bars the sweep records `_sweep_classes_today['NSLR'] == 'short_window_interior_gap'`, the
   summary line carries the split, the per-symbol INFO fires once (not on the retry).
3. 11/24 replay: ranked field with NSLR provisional (pdr_veto, provisional range) and class interior-gap → `_provisional_standins`
   returns no NSLR stand-in; the final top-8 of the reconcile contains SKDD (#8) — i.e., SKDD is NOT cancelled.
4. Trailing case: same setup with class `short_window_trailing` → the stand-in IS returned and burns the slot (pins 10/08).
5. Missing class (sweep never ran / fetch failed) → stand-in returned as today + the WARNING.
6. Phantom still excluded first; spread stand-in unchanged (pin two existing paths through the new code).
7. Parity harness: `scripts/orb_pick_parity.py` logic is untouched; a test asserting the 11/24 live top-8 computed with the fix
   (SKDD in) yields `matched 8/8` for a BT top-8 [RAMZ, NVDQ, AMDD, NSLR?...] — if the harness cannot be driven offline, say so
   and skip this test (do not fake it).

## Run (these files only; the main session runs the full suite tonight — NEVER start it yourself)
`python3 -m pytest tests/test_orb_standin_requires_bt_row_20261204.py tests/test_orb_grace_waitlist*.py
tests/test_orb_preplace_budget_20261006.py tests/test_orb_preplace_replaced_row_20261120.py tests/test_orb_dedup_slot_memory_20261124.py
-q -p no:cacheprovider --ignore=tests/integration` → all green.

## Rules
Sonnet, ≤ 60 calls. No `git commit`/`git stash`, no service restart (stopped for the night — leave it), no orders, no writes
to `data/*.db`, `logs/*`, `orb.yaml`, `config.yaml`, `.env`, crontab. Never print secrets. Files you may edit:
`trading/orb_engine.py` (`_classify_rangeless`, the sweep class recording + summary, `_provisional_standins` ONLY — the
file carries three other uncommitted changes: the 42210000 reroute, `_ensure_asset_names`, the extra-stop registry and FC
`order_status`; never touch them), the new test file, and a "Result (2026-12-04)" section appended to THIS file. Docstrings
on every changed function. Return ≤ 150 words: files + line numbers, failed-before / passed-after, Run-set total, anything
not done, guesses marked.

## Result (2026-12-04)
* `trading/orb_engine.py`: `_classify_rangeless` (~9702) now returns `no_open_bar` / `short_window_interior_gap` / `short_window_trailing`, new helper `_interior_missing_minutes` (~9687); sweep class recording + once-per-symbol INFO (~1963-1980) and `_finalize_sweep` summary `short_window [..] (interior N / trailing M)`; `_provisional_standins` (~6008) skips interior-gap / no_open_bar classes (INFO), missing class keeps the stand-in with a WARNING.
* Tests: `tests/test_orb_standin_requires_bt_row_20261204.py`, 13 passed. Test 7 (parity-harness 8/8) NOT written: the harness cannot be driven offline.
* Run set (+ range_sweep_hardening file): 79 passed. Failed-before not demonstrated by a literal pre-fix run (tests written alongside the code); the new keys/behaviour did not exist before.
