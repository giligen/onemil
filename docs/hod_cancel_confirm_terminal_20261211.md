# HOD resting entry: a cancel is confirmed only by a TERMINAL broker status — the post-cancel GET must wait for it (2026-12-11, IREZ 1 sh)

## The incident (verified read-only: journal 12/11, HOD paper account orders)
* 15:01:02 IREZ resting buy stop-limit `db8f0bfb` 43 sh (stop 29.36 / limit 29.39). 15:02:03 the bar re-armed the level
  (29.44 / 29.47): `_cancel_live_order(cand, 'replace')` → pre-GET filled_qty 0 → cancel → post-GET filled_qty 0 →
  `LIVE order db8f0bfb cancelled (replace)` → replacement `212d60d0` 50 sh submitted at 15:02:03.
* Broker truth: `db8f0bfb` filled 1 sh @ 29.37 at 15:02:04 and reached `canceled` at 15:02:05.390 — i.e. the post-GET saw a
  NON-terminal status (pending_cancel) with filled_qty 0 and the code treated "filled_qty did not advance" as proof of no fill
  (comment in `_cancel_live_order`: "the exact transient status string ... is not the signal that matters" — wrong: a pending
  cancel can still fill).
* 15:02:09 reconcile: `broker long 1 sh while resting order 212d60d0 is still tracked (new) — waiting for the fill poll`; 15:03:10
  `212d60d0 cancelled (fill cap reached)`; 15:03:12 `ADOPTED 1 sh unregistered broker position on reconcile (entry 29.37 stop 28.45)`
  (DB row 1032, stop = the CURRENT arm's stop, no target); 15:03:54 `EXIT COVERAGE: hod_break IREZ NAKED 1/1 sh — placed stop-sell
  @ 28.45` (ERROR, the designed loud safety net). Money today: 1 sh, ≈ $1 of risk. The same race with a 40-of-43 partial leaves a
  real position ~70 s without stop/target legs and a replacement order live at the same time (double exposure).
* Measurement, today's 31 HOD cancels (engine "cancelled (...)" log second vs broker `canceled_at`): in 23 of 31 the broker
  cancelled AFTER the engine had already declared the cancel confirmed; deltas up to 3.0 s (OXM 1.7, AAOZ 1.2, DUST 2.1, IREZ 2.4,
  ROCK 3.0 s). The paper endpoint's cancel latency makes the post-GET see `pending_cancel` routinely; one fill landed in that
  window today (first in 7 days of journal: `ADOPTED` / `FILLED during the cancel` had never fired before).

## The rule
`_cancel_live_order` may declare an order cancelled (parity row `cancelled`, `cand.live_order = None`, cap slot released) ONLY
when the broker reports a TERMINAL status: `canceled`, `expired`, `rejected`, `filled`, `done_for_day` (a `filled`/partial-fill
terminal read goes through `_on_live_fill` as today). A non-terminal post-cancel read (`pending_cancel`, `new`, `accepted`,
`partially_filled`, …) is polled again every `CANCEL_CONFIRM_STEP_S = 0.25` s for at most `CANCEL_CONFIRM_MAX_S = 3.0` s
(module constants with a comment citing this spec and the measured 0.2–3.0 s deltas); any read with filled_qty > booked_qty →
`_on_live_fill` (existing path). If the budget runs out: KEEP `cand.live_order` (hold), store `lo['cancel_pending'] = {'reason':
reason, 'since': time.time()}`, one WARNING `"{sym}: cancel of {oid} ({reason}) not confirmed after {s:.1f}s (status {status}) —
holding tracking, no replacement this bar, re-checked every tick"`, return. Callers already tolerate a held order (`_arm_live_order`:
"never place a second order this bar"; the kill-rail path retries; `_cancel_all_resting` / cutoff sweeps just continue).
New `_retry_pending_cancels()` runs at the top of `_poll_live_fills` (main-thread, every tick): for every candidate whose
`live_order` carries `cancel_pending`, call `_cancel_live_order(cand, cancel_pending['reason'])` again (the pre-GET resolves it: a
fill → registered; terminal `canceled` → dropped with the parity row; still pending → held, WARNING throttled to once / 60 s per
symbol via `_warn_throttled`). This closes the hole where `_arm_live_order` returns early on an UNCHANGED level and would otherwise
never touch the held order again (it could fill above the fill cap).
`time.sleep` for the poll must be `time.sleep` from the module namespace (tests patch `trading.hod_break_engine.time`).

## Tests — `tests/test_hod_cancel_confirm_terminal_20261211.py` (reuse `live_engine`, `admit`, `BIG_VOL_ARM` from
tests/test_hod_live_resting.py and the `hod_live_*` fixtures from tests/conftest.py — import, do not copy; patch
`trading.hod_break_engine.time` so no test sleeps for real; `get_order.side_effect` as a per-call sequence)
1. IREZ replay: pre-GET `new` fq 0 → cancel → post reads `pending_cancel` fq 0, then `canceled` fq 1 avg 29.37 → `_on_live_fill`
   registers 1 sh (add_watch shares 1), `cand.live_filled` True, NO replacement `submit_stop_limit_order` call in that
   `_arm_live_order`, position in `e.positions`.
2. Common case: post reads `pending_cancel` fq 0 then `canceled` fq 0 within the budget → confirmed: parity row `cancelled`,
   `live_order` None, the replacement order IS placed in the same `_arm_live_order` call (today's behaviour preserved).
3. Budget exhausted: every post read `pending_cancel` fq 0 → `live_order` kept with `cancel_pending`, exactly one WARNING, NO
   replacement order, cap slot NOT released. Then `_poll_live_fills()` with pre-GET `canceled` fq 0 → dropped + parity row; a
   second variant with pre-GET `canceled` fq 5 → registered 5 sh.
4. Unchanged-level hole: after test 3's hold, `_arm_live_order` with the SAME level returns early; `_poll_live_fills()` still
   resolves the held order.
5. `_cancel_all_resting('fill cap reached')` with three resting orders, the middle one slow (budget exhausted): the other two
   confirmed and dropped, the slow one held; next `_poll_live_fills()` resolves it.
6. Pin: a post read `canceled` fq 0 on the FIRST GET (fast broker) → no sleep called, confirmed immediately.

## Run (these files only; the main session runs the full suite after the close — NEVER start it yourself; the service is LIVE
and trading right now, never touch it)
`python3 -m pytest tests/test_hod_cancel_confirm_terminal_20261211.py tests/test_hod_live_resting.py -q -p no:cacheprovider
--ignore=tests/integration` plus every other `tests/test_hod_*.py` file that imports or exercises `_cancel_live_order` /
`_poll_live_fills` (grep; list them in the Result) → all green.

## Rules
Sonnet, ≤ 60 calls. No `git commit`/`git stash`/`git add`, no service restart/stop, no orders, no writes to `data/*.db`, `logs/*`,
`config.yaml`, `orb.yaml`, `.env`, crontab. Never print secrets. Files you may edit: `trading/hod_break_engine.py`
(`_cancel_live_order`, the two constants, new `_retry_pending_cancels`, its one call at the top of `_poll_live_fills` — nothing
else), the new test file, and a "## Result (2026-12-11)" section appended to THIS file. Docstrings on every changed function.
Return ≤ 150 words: files + line numbers, failed-before / passed-after for the new file (run it once BEFORE the code change),
run-set total + the file list, anything not done, guesses marked.

## Result (2026-12-11)
* `trading/hod_break_engine.py`: constants `CANCEL_CONFIRM_MAX_S`/`CANCEL_CONFIRM_STEP_S`/`_CANCEL_TERMINAL` (after `_OPEN_STATUSES`);
  `_cancel_live_order` now polls the post-cancel GET until a terminal status or a fill (12 sleeps of 0.25 s max), else holds
  (`lo['cancel_pending']`, one WARNING, no replacement); new `_retry_pending_cancels`, called first in `_poll_live_fills`.
  The cancel call is still always sent (idempotent; a terminal pre-GET breaks the loop with no sleep).
* New `tests/test_hod_cancel_confirm_terminal_20261211.py` (8 tests): 7 failed / 1 passed before the change, 8 passed after.
* Run set (130 passed): new file + test_hod_live_resting, test_hod_exec_instruments_20261031, test_hod_killrail_restart_qty,
  test_hod_partial_fill_shares_20261104, test_hod_reconcile_adopt_race_20261120, test_hod_resting_entry, test_hod_resting_stream.
* Full suite not run (per instructions). Live service not touched; takes effect at the next boot.
