# ORB stand-in: an opening-window minute whose bar is OVERDUE by the clock counts as a gap the BT will never fill (2026-12-11, YHGJ)

## The incident (verified read-only: journal 12/11 14:30-14:40 UTC, Alpaca SIP minute bars)
* 14:34:57 `[ORB PREPLACE] provisional PDR VETO: YHGJ prev-day range 4.95% <= 11.0%`; 14:35:01 sweep: 9 candidates rangeless,
  YHGJ among them; WULX/NAVI/ZLAB/SMHU were classified `short_window_interior_gap` at 14:35:01, YHGJ was NOT (its only bar was
  09:30, so `_classify_rangeless` saw "bars contiguous from the open, only trailing minutes missing" → `short_window_trailing`).
* 14:35:25 `GRACE stand-in YHGJ ranks from its 09:34:57 provisional state (...) burns its slot if it lands in the top-K` →
  `[ORB] PDR VETO: YHGJ ... slot left empty (no backfill)` → `GRACE stand-in YHGJ burned its top-K slot (pdr_veto); not placed`.
  The final set was 8 names, every one vetoed (SCO, CAL, YHGJ, ULCC, TRLV, AAL, JBLU, LI) → 0 ORB orders; the 9th-ranked
  name (which the BT ranks into its top-8 because the BT has no YHGJ row) got no slot live.
* 14:37:00 the sweep (latest fetched bar now 09:35/09:36) flipped YHGJ to interior: `minute(s) 09:31,09:32,09:33,09:34 inside
  the 09:30-09:34 window never printed; the BT drops it (fewer than 5 bars), no stand-in slot` — 95 s too late, the slot was burned.
* SIP bars YHGJ 12/11: 14:30 (3.42/3.47 v 2108), 14:36, 14:41 — the 09:31-09:34 bars never existed. The BT's
  `len(range_bars) < RANGE_MINUTES` drop removes YHGJ from the BT field (same mechanism as 11/24 NSLR, 12/01 LINC,
  `docs/orb_standin_requires_bt_row_20261204.md`).

## Why the 12/04 rule missed it
`_interior_missing_minutes` (trading/orb_engine.py ~9707) bounds "provably missing" by the LATEST FETCHED BAR: a minute is interior
only when `t < latest`. At 09:35:01 the latest YHGJ bar was 09:30, so nothing was interior although the 09:31, 09:32 and 09:33 bars
had closed 1-4 minutes earlier and were never going to arrive. The clock proves the gap just as well as a later bar does: a bar
that closed more than a publish grace ago and is still absent will not be published (Alpaca minute bars arrive within seconds of
the minute close; the 10/08 stand-in fix only ever meant to cover the 09:34 bar not yet published at 09:35:05).

## The rule, made exact (parity by construction with the BT's 5-bar drop)
A missing opening-window minute `m` (bar covers [m, m+60 s)) is PROVABLY missing when EITHER `m < latest fetched bar` (today's
rule) OR `now - (m + 60 s) >= OPENING_BAR_OVERDUE_S` with `OPENING_BAR_OVERDUE_S = 60` (module constant, comment: Alpaca
consolidated minute bars publish within a few seconds of the minute close; 60 s is 10x the observed lag and still leaves the
09:34 bar as "trailing" at the 09:35:05 preplace and the 09:35:25 final). Any provably-missing minute → `short_window_interior_gap`
→ no stand-in slot (the 12/04 behaviour). `now = None` → exactly today's rule (bars-only), so every existing caller/test is unchanged.

## The fix (TDD; `trading/orb_engine.py` only)
1. `_interior_missing_minutes(bars_df, range_minutes=5, now=None)`: add the clock bound as above; docstring updated. Keep the
   return type (UTC Timestamps, ascending).
2. `_classify_rangeless(bars_df, now=None)`: pass `now` through; docstring names both bounds.
3. The sweep's `_ingest_batch` (~1950-1985): pass the sweep's clock to both calls (`_classify_rangeless(b, now=...)` and the INFO's
   `_interior_missing_minutes(b, now=...)`). Use the SAME clock the sweep already uses for `minutes_since_open` / the 09:40 give-up
   (the 11/10 hardening tests inject it via `Clock` in tests/test_orb_range_sweep_hardening_20261110.py — find the attribute/helper
   the sweep reads and reuse it; never a bare `datetime.now()` that the tests cannot freeze). Capture it once per batch.
4. The once-per-symbol INFO stays; when a minute is listed because of the clock bound add " (overdue by the clock)" after the
   minute list so the journal says which bound proved it.

## Tests — `tests/test_orb_standin_overdue_minutes_20261211.py` (reuse `_bars` from tests/test_orb_standin_requires_bt_row_20261204.py,
`Clock`/`T0935` from tests/test_orb_range_sweep_hardening_20261110.py, `engine`/`rank_engine`/`_seed`/`_standin`/`_select` from
tests/test_orb_grace_waitlist_20261008.py — import, do not copy)
1. YHGJ replay: bars [0] only (14Z = EST day 2026-12-11), now = 14:35:01Z → `_interior_missing_minutes` == [14:31, 14:32, 14:33]
   (14:34 closed 1 s ago: within grace, not listed); `_classify_rangeless` → `short_window_interior_gap`.
2. Same bars, now = 14:31:30Z → [] and `short_window_trailing` (nothing has closed long enough ago).
3. Bars [0, 1, 2, 3], now = 14:35:25Z → trailing (the 09:34 bar closed 25 s ago: the 10/08 consolidation-lag case, pinned);
   same bars, now = 14:36:05Z → interior with [14:34] and the INFO suffix "(overdue by the clock)" when driven through the sweep.
4. Boundary: now = 14:35:00Z + 60 s exactly for bars [0,1,2,3] → [14:34] (>=); 59 s → [].
5. `now=None` → identical to the bars-only rule on the five 12/04 shapes ([0,3], [0,2,3,4], [0,1,2,3], [0], [1,2]) — parametrize.
6. Sweep + stand-in: YHGJ-shaped bars with the clock frozen at 09:35:01 ET → `_sweep_classes_today['YHGJ'] == 'short_window_interior_gap'`,
   the INFO fires once (not on the retry), and `_provisional_standins` returns NO YHGJ stand-in while the next-ranked name keeps its
   slot (mirror of test 3 in the 12/04 file).
7. The 12/04 regression file still passes untouched.

## Run (these files only; the main session runs the full suite after the close — NEVER start it yourself; the service is LIVE and
trading right now, never touch it)
`python3 -m pytest tests/test_orb_standin_overdue_minutes_20261211.py tests/test_orb_standin_requires_bt_row_20261204.py
tests/test_orb_range_sweep_hardening_20261110.py tests/test_orb_grace_waitlist_20261008.py -q -p no:cacheprovider
--ignore=tests/integration` → all green.

## Rules
Sonnet, ≤ 60 calls. No `git commit`/`git stash`, no service restart/stop, no orders, no writes to `data/*.db`, `logs/*`, `orb.yaml`,
`config.yaml`, `.env`, crontab. Never print secrets. Files you may edit: `trading/orb_engine.py` (`_interior_missing_minutes`,
`_classify_rangeless`, the `_ingest_batch` call site, the new constant — nothing else in that file), the new test file, and a
"## Result (2026-12-11)" section appended to THIS file. Docstrings on every changed function. Return ≤ 150 words: files + line
numbers, failed-before / passed-after (run the new file BEFORE the code change once and quote the failure count), run-set total,
anything not done, guesses marked.

## Result (2026-12-11)
* Implemented in `trading/orb_engine.py`: `OPENING_BAR_OVERDUE_S = 60` (~9717), `_interior_missing_minutes(..., now=None)`, `_classify_rangeless(..., now=None)`, `_ingest_batch` captures `batch_now = datetime.now(timezone.utc)` once per batch (~1949; the sweep's own frozen-able clock) and passes it to both calls; the INFO appends " (overdue by the clock)" when the clock bound added minutes.
* New `tests/test_orb_standin_overdue_minutes_20261211.py`: 5 failed / 5 passed before the change (10 tests); 10 passed after.
* Run set (spec Run command): 63 passed. Full suite NOT run (main session, after the close).
