# HOD: a partial-fill top-up cancels the WRONG safety-net legs — the resized OCO is never written back to the resting order (2026-11-30 FLY)

## The incident (verified read-only: journal 14:43–14:46 UTC, data/trades.db row 917, HOD paper account GET)
* 14:44:01 HOD rested FLY buy stop-limit 73 sh (order bb7d2626, stop 20.72 / limit 20.74, stop 20.04).
* 14:45:01 the fill poll saw PARTIAL 10/73 → `_on_live_fill` (trading/hod_break_engine.py ~2140) placed the safety-net
  OCO d1ca09fd (TP 21.97 / SL 19.04, 10 sh, stop leg 7c0f69a0) and wrote those ids into BOTH `cand.live_order`
  (`lo['tp_leg_id']/['sl_leg_id']`) and the registry `Position`.
* 14:45:02, still inside that same `_on_live_fill`, the tail call `_sync_registry_qty_to_broker` (~1757) found the broker
  already long 48 (more fills had landed): it cancelled d1ca09fd/7c0f69a0, re-placed the OCO as 2dd2119b (48 sh, stop leg
  4b11b2fa), updated `pos.tp_leg_id/sl_leg_id`, pattern_data and the StopMonitor watch (48 sh) — **but NOT
  `cand.live_order`**, which still carried the dead 10-sh ids.
* 14:45:10 FILLED 73/73 → `_on_live_fill` → `_cancel_and_settle_safety_net(sym, (lo['tp_leg_id'], lo['sl_leg_id']))`
  cancelled the already-cancelled 10-sh ids (settled instantly) and left the LIVE 48-sh OCO 2dd2119b resting → the 73-sh
  replacement was rejected `40310000 insufficient qty (requested 73, available 25, held_for_orders 48, related 2dd2119b)`
  on both attempts (first WARNING per c8c2159, retry ERROR ×2) → `_adopt_exit_coverage_stop` (~2344) found the watch's
  `sl_leg_id` = 4b11b2fa (status `held`, type `stop`) and adopted a **48-sh** leg as the SL of a **73-sh** position
  (WARNING "… @ None" — `st.get('stop_price')` was None although the broker shows 19.04).
* 14:45:49 the StopMonitor exit-coverage cycle correctly saw NAKED 25/73 and placed stop-sell 23259cc7 (25 sh @ 20.04,
  ERROR by design, trading/exit_coverage.py:212). The watch's `sl_leg_id` stays 4b11b2fa (not dead → not replaced).
* End state at 14:50 UTC (broker GET): long 73 @ 20.68; OCO 2dd2119b 48 sh (TP 21.97 limit `new`, SL 19.04 stop `held`);
  plain stop 23259cc7 25 sh @ 20.04 `new`. Covered, but the engine/watch believe one 73-sh watch is protected by one
  48-sh leg; the exit path will sell 73 while 25 are held by the coverage stop (StopMonitor's held-qty retry →
  close_position fallback absorbs it; no short possible because total resting sells = 73).
* Precedent: 2026-11-25 UVXY 2/60 → 60/60 (c8c2159) was the SAME shape but the resize had not fired in between, so the
  cancel hit the right legs and the 2-s retry absorbed the reservation. 11/04 XPEL (shares 21 vs 34) is the row-size
  cousin. Three ERROR lines + one false "insufficient qty" path per partial top-up whenever a fill lands between the poll
  and the registry sync — i.e. on every fast partial.

## The fix (TDD: failing tests first). trading/hod_break_engine.py only. No strategy, sizing, cap, constant or boot change.
1. `_sync_registry_qty_to_broker`: after the OCO re-place (where `pos.tp_leg_id/sl_leg_id` are set, ~1805) ALSO write the
   new ids into the tracked resting order of this symbol when one exists and belongs to this position:
   `cand = self.candidates.get(sym); lo = cand.live_order if cand is not None else None;
   if lo and (lo.get('trade_id') == pos.trade_id or lo.get('order_id') == pos.order_id): lo['tp_leg_id'] = tp_id;
   lo['sl_leg_id'] = sl_id; self._persist_live_orders()` with an INFO line
   `{tag} {sym}: resting order {order_id} now carries the resized safety-net legs (tp {tp_id[:8] or '-'}, sl {sl_id[:8] or '-'})`.
   Put this in a small helper `_write_legs_to_live_order(self, sym, pos, tp_id, sl_id) -> bool` (docstring; never raises;
   returns whether a live order was updated) so a future re-place site can call it too.
2. `_on_live_fill`, belt and braces: cancel the UNION of the resting order's legs and the registry position's legs when the
   position is this trade (`old_pos = self.positions.get(sym)`; include `old_pos.tp_leg_id/sl_leg_id` when
   `old_pos is not None and old_pos.trade_id == lo.get('trade_id')`), de-duplicated, empty ids dropped. Pass the union to
   `_cancel_and_settle_safety_net` (its signature takes a 2-tuple zipped with ('target','stop') — extend it to accept
   any iterable of `(leg_id, reason)` pairs OR keep the 2-tuple and pass the position's pair in a second call; choose the
   smaller diff and keep its "a leg that FILLED meanwhile is booked" behaviour for every leg). Log WARNING when the union
   differs from `lo`'s pair: `{tag} {sym}: resting order carried stale safety-net ids {lo pair} — registry has {pos pair};
   cancelling both before the {qty}-sh replacement`.
3. `_adopt_exit_coverage_stop(sym, err)` → add a `qty: int` parameter (the qty being protected; the caller passes it):
   read `int(st.get('qty') or 0)` from the held order and when `0 < leg_qty < qty` make the WARNING say
   `… covers {leg_qty}/{qty} sh — exit coverage places the remainder` (still adopt; exit coverage is the designed
   backstop, as today). Also log the stop price from `st.get('stop_price') or st.get('stop')` — if neither exists in the
   client's order dict say so in the Result (do not change alpaca_client).
4. Nothing else: the exit-coverage repair, `_cancel_and_settle_safety_net`'s timeout, `SAFETY_NET_PCT`,
   `BROKER_RECONCILE_S`, the first-attempt WARNING (c8c2159) all stay.

## Tests — `tests/test_hod_partial_topup_stale_legs_20261130.py`
Reuse (import, do not copy) `_engine`, the live_order dict shape and `_setup` style from
`tests/test_hod_reconcile_adopt_race_20261120.py`; fixtures `real_db`, `mock_alpaca`, `mock_sm` from
`tests/test_hod_break_engine_boot_defects.py`; `set_our_fills` from `tests/hod_fills_helper.py`. Mock
`submit_oco_sell_order` with a side_effect that returns distinct ids per call (`oco-1`/`sl-1`, `oco-2`/`sl-2`, …) and
records `qty`; `cancel_order` records ids; `get_order` returns `{'status': 'canceled', 'filled_qty': 0}` for cancelled
legs and the entry order's status for the entry id.
1. FLY replay, step 1: candidate with a resting 73-sh order; `_on_live_fill(cand, lo, {'status':'partially_filled',
   'filled_qty':10,'filled_avg_price':20.68}, 'partially_filled')` while `get_signed_position_qty`/`set_our_fills` say 48
   → after the call `lo['sl_leg_id'] == 'sl-2'` and `lo['tp_leg_id'] == 'oco-2'` (the RESIZED legs), `pos.sl_leg_id ==
   'sl-2'`, the persisted state file carries `sl-2`, one INFO "now carries the resized safety-net legs". (FAILS before
   the fix: `lo` keeps `sl-1`.)
2. FLY replay, step 2: continue from test 1 with `{'status':'filled','filled_qty':73,'filled_avg_price':20.68}` →
   `cancel_order` was called with `oco-2` and `sl-2` (the live 48-sh legs) BEFORE the third `submit_oco_sell_order`,
   which is called with `qty=73`; no ERROR record; `pos.shares == 73`, `pos.sl_leg_id == 'sl-3'`; `mock_sm.add_watch`'s
   last call has `shares=73, sl_leg_id='sl-3'`.
3. Belt and braces (item 2 alone): `lo` deliberately carries stale ids `('dead-tp','dead-sl')` while `pos` (same
   trade_id) carries `('oco-2','sl-2')` → the full fill cancels all four (de-duplicated), one WARNING "stale safety-net
   ids", replacement placed at 73. Variant: `pos.trade_id != lo['trade_id']` → only `lo`'s pair is cancelled (pinned —
   another trade's legs are never touched).
4. A leg of the union that reports `filled_qty > 0` during the settle → `_book_settled_exit` path, no replacement
   (pin the existing behaviour for the position's pair too).
5. `_write_legs_to_live_order` with no candidate / no live order / a live order of another trade → returns False, no
   write, no exception.
6. Item 3: `_adopt_exit_coverage_stop('FLY', err_40310000, qty=73)` with `get_order` → `{'status':'held','type':'stop',
   'qty':48,'stop_price':19.04}` → returns the id, WARNING contains "covers 48/73 sh"; with `qty: 73` → the old wording
   (no "covers"). The three existing test_7 variants in `tests/test_hod_reconcile_adopt_race_20261120.py` must still pass
   (update their call if the signature changed).
7. Integration (real temp `Database`, as test_1 of the 11/20 file): after tests 1+2's sequence, row 917-style trade has
   `shares == 73`, `filled_qty == 73`, `pattern_data` leg ids == the third OCO's ids.

## Run (these files only; the main session runs the full suite post-close — NEVER start it yourself)
`python3 -m pytest tests/test_hod_partial_topup_stale_legs_20261130.py tests/test_hod_reconcile_adopt_race_20261120.py
tests/test_hod_review_b_fixes.py tests/test_hod_break_engine_boot_defects.py tests/test_hod_oco_persistence.py
tests/test_hod_live_resting.py tests/test_hod_break_engine.py -q -p no:cacheprovider --ignore=tests/integration` → all green.

## Rules
Sonnet, ≤ 50 calls. The LIVE service is running and the market is open: no `git commit`/`git stash`, no service restart, no
orders, no broker calls, no writes to `data/*.db`, `logs/*`, `config.yaml`, `orb.yaml`, `.env`. Files you may edit:
`trading/hod_break_engine.py` (the three sites above only), the new test file, the test_7 call sites in
`tests/test_hod_reconcile_adopt_race_20261120.py` if the signature changed, and a "Result" section appended to THIS file.
Docstrings on every new function; every fallback logs WARNING or ERROR. Return ≤ 150 words: files changed, test counts
(before/after), the stop_price-key answer, anything you could not do, verified facts separated from guesses.

## Result (2026-11-30)
* `trading/hod_break_engine.py`: new helper `_write_legs_to_live_order` (called from `_sync_registry_qty_to_broker` after the OCO re-place);
  `_on_live_fill` cancels the de-duplicated UNION of the resting order's and the same-trade registry position's legs (WARNING on a mismatch);
  `_cancel_and_settle_safety_net` now takes an iterable of `(leg_id, reason)` pairs (a bare `(tp, sl)` 2-tuple still works);
  `_adopt_exit_coverage_stop(sym, err, qty=0)` says "covers {leg_qty}/{qty} sh" when the adopted leg is smaller.
* Tests: `tests/test_hod_partial_topup_stale_legs_20261130.py` 8 cases (incl. integration with real Database); spec Run command: 201 passed.
  Test 1 verified FAILING before the fix (resting order kept the dead 10-sh ids); the existing test_7 variants needed no change (qty defaults to 0).
* stop_price question: `AlpacaClient.get_order` returns NO top-level `stop_price`/`stop` key (only `legs[].stop_price`), so the adoption WARNING
  prints `@ None` for a plain stop order. Logged `stop_price or stop` as specified; alpaca_client untouched.

## Review (main session, 2026-11-30 15:0x UTC)
Diff read: `_write_legs_to_live_order` (same-trade guard, persists state), the leg-cancel union in `_on_live_fill` with the
"stale safety-net ids" WARNING, `_cancel_and_settle_safety_net` accepting pairs, `_adopt_exit_coverage_stop(qty)` — match
the spec, nothing outside the three sites. Touched HOD files re-run in the main session: 201 passed. Commit after the
post-close full suite (one-shot 21:14 UTC, session job b83ba2c9); live at Tuesday's 12:30 UTC boot. FLY (row 917, 73 sh)
stays covered today by the 48-sh OCO 2dd2119b + the 25-sh coverage stop 23259cc7; its exit is checked by the same one-shot.
