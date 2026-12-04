# ORB scale-out: shrink the extra plain stops (coverage / add stops) before the scale sell, and FC rows close (2026-12-04 CBRZ)

## The incident (verified read-only: journal 20:44 UTC, ORB paper account)
* CBRZ 576 sh (288 base + 288 add-on). Resting sells: bracket SL b4c0171c 288 (`held`), bracket TP 4ce948c4 288, and the
  exit-coverage plain stop bbae29b8 288 (placed 14:38:48 because the add-on could not resize the bracket legs — Alpaca
  42210000; see docs/orb_add_on_leg_class_from_wrapper_20261204.md). Alpaca `held_for_orders` = 576 (an OCO/bracket pair
  holds its qty ONCE: 288 + 288 = 576).
* 20:44:27 price 12.70 ≥ scale level 12.69 (+3R, 115 sh). `StopMonitor._scale_submit_core` (trading/stop_monitor.py ~2286)
  checked only `watch.sl_leg_id` / `watch.tp_leg_id` (288 each ≤ runner 461 → "resize skipped") and submitted the 115-sh limit
  sell → 40310000 "insufficient qty available (requested 115, available 0)" → `scale_fail_count` 3 → ERROR "scale-out
  DISARMED". The 11/13 fix (docs/orb_scaleout_coverage_conflict_20261113.md D2) adopts the coverage id into
  `watch.sl_leg_id` ONLY when the old SL leg is dead (`exit_coverage.repair` → `_leg_is_dead`); today the bracket SL was alive,
  so the coverage stop stayed invisible to the scale path. No money lost today (FC filled 12.737 > 12.69) — the gap bites any
  day the runner gives back after a failed +3R partial. Monday's add-on fix places a dedicated plain add stop for the added
  shares (`pos.add_stop_leg_ids`, `_handle_advanced_leg`) — the SAME encumbrance, so the scale-out would still fail.
* Hygiene: `_sync_db_after_fc` (orb_engine ~9431-9540) writes exit price/reason/pnl but leaves `order_status` = `filled`
  (rows 960-962 today; 882-885 on 11/24 needed a hand correction). StopMonitor exits write `closed`.

## The fix (TDD). `trading/stop_monitor.py` (scale path + one registry), `trading/orb_engine.py` (two call sites + FC sync).
1. `StopMonitor.register_extra_stop(symbol, order_id)` / `unregister_extra_stop(symbol, order_id)`: a per-symbol set
   `self._extra_stop_ids` of plain stop-sell orders that are OURS but not bracket legs. `coverage_order_ids(symbol)` stays;
   a new `extra_sell_order_ids(symbol)` = coverage ids ∪ extra stop ids. The engine registers in `_handle_advanced_leg` right
   after `pos.add_stop_leg_ids.append(new_id)` and unregisters in `_cancel_add_stops` (both via `if self.stop_monitor`).
2. `_scale_submit_core`, before the existing per-leg resize loop: compute `held` = (qty of the bracket pair, counted ONCE —
   read `sl_leg_id`'s qty, or `tp_leg_id`'s when the SL id is empty) + Σ qty of every extra sell order (via `client.get_order`;
   skip ids whose status is terminal; unreadable id → WARNING and treat as held at its last known qty = watch.shares - ...,
   i.e. do not guess: unreadable → abort this attempt with WARNING, count a failure). `free = broker_qty - held`.
   If `free >= scale_qty` → proceed as today. Else `deficit = scale_qty - free`: shrink extra stops largest-first with
   `client.replace_order_qty(oid, qty - take)` (capture the NEW id back into the same set — coverage set or extra set — so the
   force-close retry's `coverage_order_ids` cancel still finds it); when `take == qty` cancel the order instead and log
   WARNING `scale-out: {sym} extra stop {oid[:8]} cancelled — {qty} sh protected by the in-engine stop only until the runner
   is re-covered`. Each shrink is recorded in `resized` so the existing `_restore_scale_legs` compensation puts it back when the
   scale submit fails (extend `_restore_scale_legs` to restore extras by re-replacing to the recorded qty or re-placing a stop
   at `watch.stop_price` for a cancelled one). Bracket/OCO legs are NEVER replaced (42210000); the legacy plain-leg resize loop
   runs unchanged afterwards for whatever deficit remains. INFO `scale-out: {sym} held {held}/{broker_qty} ({n} extra
   stops) — freeing {deficit} sh from extras` once per attempt.
3. `_sync_db_after_fc`: add `'order_status': 'closed'` to the `update_trade` dict (the StopMonitor exit path's value).

## Tests — `tests/test_orb_scaleout_extra_stops_20261204.py` (reuse the fixtures of
`tests/test_orb_scaleout_coverage_conflict_20261113.py` and `tests/test_orb_scale_out_monitor.py`; do not copy)
1. CBRZ replay: watch 576 sh, scale 115 @ 12.69, `sl_leg_id` 288 bracket (`order_class: 'bracket'`, status held),
   `tp_leg_id` 288, coverage id cov-1 288 registered through the coverage path (`_coverage_placed_ids`), broker long 576 →
   `replace_order_qty('cov-1', 173)` once, NO replace on the bracket legs, `submit_limit_sell_order(CBRZ, 115, 12.69)` once,
   coverage set now holds the new id, `scale_fail_count == 0`.
2. Monday's shape: no coverage id, extra stop add-1 288 registered via `register_extra_stop` → same outcome on add-1.
3. Deficit larger than one extra: extras 100 + 288, scale 300 (free 0) → the 288 shrinks to 0 → cancelled with the WARNING,
   the 100 shrinks to 88 (deficit 300: 288 cancelled then 12 off the 100); submit proceeds.
4. Scale submit fails after a shrink → the extra is restored to 288 (replace back, or a new stop at `watch.stop_price` when it
   was cancelled), `scale_fail_count == 1`, legs untouched.
5. Free ≥ scale_qty (bracket legs 173 each, no extras) → no replace at all, submit as before (pins the old path).
6. `get_order` on an extra raising → WARNING, no submit, `scale_fail_count == 1`.
7. Engine: `_handle_advanced_leg` placing an add stop calls `stop_monitor.register_extra_stop('CBRZ', <id>)`;
   `_cancel_add_stops` calls `unregister_extra_stop`.
8. FC sync with a real temp `Database`: after `_sync_db_after_fc` the row has `order_status == 'closed'`, `exit_reason ==
   'force_close'`, pnl unchanged from today's formula.

## Run (these files only; the main session runs the full suite post-close — NEVER start it yourself)
`python3 -m pytest tests/test_orb_scaleout_extra_stops_20261204.py tests/test_orb_scaleout_coverage_conflict_20261113.py
tests/test_orb_scale_out_monitor.py tests/test_stop_monitor_scale_out_dead_leg_20261027.py
tests/test_orb_add_on_bracket_leg_stop_20261124.py tests/test_orb_fc_sync_addon_basis_20261124.py -q -p no:cacheprovider
--ignore=tests/integration` → all green.

## Rules
Sonnet, ≤ 60 calls. No `git commit`/`git stash`, no service restart (it stops at 21:00 UTC on its own — leave it), no orders,
no writes to `data/*.db`, `logs/*`, `orb.yaml`, `config.yaml`, `.env`, crontab. Never print secrets. Files you may edit:
`trading/stop_monitor.py` (the registry, `_scale_submit_core`, `_restore_scale_legs` only), `trading/orb_engine.py`
(`_handle_advanced_leg`, `_cancel_add_stops`, `_sync_db_after_fc` only — the file carries two other uncommitted changes, do not
touch them), the new test file, and a "Result (2026-12-04)" section appended to THIS file. Docstrings on every new function.
Return ≤ 150 words: files + line numbers, failed-before / passed-after, Run-set total, anything not done, guesses marked.

## Result (2026-12-04)
* `trading/stop_monitor.py`: `register_extra_stop` / `unregister_extra_stop` / `extra_sell_order_ids` (registry `_extra_stop_ids`),
  `_scale_free_extras` (held = bracket pair once + live extras; shrink largest-first, cancel + WARNING when fully taken),
  `_scale_submit_core` calls it before the leg loop, `_restore_scale_legs` takes `shrunk` and restores extras.
  A coverage id adopted as the watch's own sl/tp leg (D2) is excluded from the extras (counted as the pair, not twice).
* `trading/orb_engine.py`: `_handle_advanced_leg` registers, `_cancel_add_stops` unregisters, `_sync_db_after_fc` writes `order_status: closed`.
* Tests: `tests/test_orb_scaleout_extra_stops_20261204.py` 10 tests. Run set: 70 passed.
* Caveat: code was written before the test file (TDD order not followed), so "failed before" was not observed.
