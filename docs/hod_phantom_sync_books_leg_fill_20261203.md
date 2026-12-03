# HOD: the phantom-watch sync must book the leg fill that emptied the position, not just drop it (2026-12-03 SNDK)

## The incident (verified read-only: journal 19:00-19:03 UTC, paper broker orders, data/trades.db rows 954/957)
* 19:00:20 `[HOD] SQUEEZE MRVU` re-priced the take-profit leg to the ask 42.37 (`replace_order_limit_price` -> new leg
  fc576fe6); the broker filled it at once (49 sh @ 42.37). 19:00:21 `[HOD] SQUEEZE SNDK` did the same (new leg e3fcc533,
  filled at once: 32 sh @ 100.72).
* 19:00:32 `_sync_phantom_watches` (trading/hod_break_engine.py ~3292, rate-limited to one broker snapshot per 60 s)
  saw SNDK's broker qty 0 while its StopMonitor watch was active -> WARNING "dropping phantom watch",
  `stop_monitor.remove_watch('SNDK')`, `self.positions.pop('SNDK')`. NOTHING booked the fill: no `[HOD] EXIT SNDK`,
  DB row 957 is still `order_status='filled'`, exit_price NULL, pnl NULL (true exit: 32 @ 100.72, pnl -16.91).
* MRVU survived only because the broker snapshot at 19:00:32 still listed it (paper OMS lag): `check_exits` (~3183)
  booked its squeeze fill at 19:02:17 through `_leg_status` -> `_book_leg_fill` (EXIT MRVU squeeze @ 42.37 -8.82, row
  954 closed). The StopMonitor exit-coverage sweep had booked the same close at 19:01:35, so the drained event was the
  "orphan, DB not updated" WARNING at 19:02:17 — benign duplicate.
* Root cause: `check_exits` polls the legs through `_order_status(rest=False)` (the order-stream cache, which lags a
  just-created replacement order by minutes), while the phantom sync reads the REST positions snapshot. When a squeeze
  (or any leg) fills inside that lag, the phantom sync wins the race and discards the position without an exit record.
  The docstring calls it "the last line of defence" — a last line of defence must book, not forget.

## The fix (TDD: failing tests first). trading/hod_break_engine.py, `_sync_phantom_watches` only. No new orders, no
selection/sizing change. Keep the 60 s rate limit and the one-REST-positions-call-per-interval shape.
For every watched symbol whose broker qty is 0:
1. `pos = self.positions.get(sym)`. If `pos` is None: existing behaviour (WARNING, `remove_watch`), unchanged.
2. If `pos` exists: poll its exit legs with REST truth — `for leg_id, reason in self._exit_legs(pos)`: skip empty ids,
   `leg_id, st = self._leg_status(pos, leg_id, reason, rest=True)` (this already follows a `replaced` leg to its
   successor, which is exactly the squeeze case), and if `int(st.get('filled_qty') or 0) > 0` call
   `self._book_leg_fill(pos, leg_id, st, reason)`. `_book_leg_fill` -> `_record_exit` closes the DB row (pnl, exit
   reason 'squeeze' / 'target' / 'stop' / 'eod', pricing telemetry), pops `self.positions` and removes the watch. Log one
   INFO `"{tag} {sym}: phantom sync booked the {reason} leg fill ({qty} sh @ {px}) that the leg poll had not seen yet"`.
   Cancel the sibling legs the way `check_exits` does (belt and braces; `cancel_order` failures -> WARNING, never raise).
3. If no leg shows a fill (a manual close, or a fill the REST read cannot see): keep the existing WARNING and
   `remove_watch`, pop the position, AND mark the row so nothing stays silently open:
   `self.db.update_trade(pos.trade_id, {'order_status': 'exit_pending_verification', 'exit_reason': 'phantom_sync_unbooked',
   'exited_at': <utc iso>})` (try/except -> logger.error), plus one ERROR line naming the symbol, trade_id and the leg ids
   checked. (`exit_pending_verification` is the status `_record_exit` already uses for an unknown exit price.)
4. Never raise out of `_sync_phantom_watches`; a REST failure on one symbol must not stop the others.

## Tests — `tests/test_hod_phantom_sync_books_leg_fill_20261203.py` (fixtures `engine`, `mock_alpaca`, `mock_db`,
`mock_sm`, `trades_db` from tests/test_hod_break_engine.py — reuse, do not copy; `MagicMock(spec=...)` for domain classes)
Seat an OPEN `Position` (status 'open', shares 32, fill_price 101.248438, stop 99.69, target 104.37, trade_id = a real
row saved in the temp trades DB, tp_leg_id 'tp-old', sl_leg_id 'sl-1', pattern_data squeeze_done=True, squeeze_px 100.72,
squeeze_bid/ask) and make `mock_sm.watched_symbols_for` return ['SNDK']; `mock_alpaca.get_open_positions` returns [].
1. SNDK replay: `get_order('tp-old')` -> {'status': 'replaced', 'replaced_by': 'tp-new'}, `get_order('tp-new')` ->
   {'status': 'filled', 'filled_qty': 32, 'filled_avg_price': 100.72}; `get_order('sl-1')` -> {'status': 'canceled',
   'filled_qty': 0}. After `_sync_phantom_watches()`: the DB row is `closed`, exit_price 100.72, exit_reason 'squeeze',
   pnl == pytest.approx(-16.91, abs=0.01), exit_pricing_method 'squeeze_ask'; 'SNDK' not in `engine.positions`;
   `mock_sm.remove_watch` called with 'SNDK'; the sibling 'sl-1' cancel was attempted; `engine.squeeze_filled == 1`.
2. Target leg filled (no squeeze): exit_reason 'target', pricing 'bracket_target'.
3. No leg filled (all `canceled`, filled_qty 0): row `exit_pending_verification` / 'phantom_sync_unbooked', position
   popped, watch removed, one ERROR record with 'SNDK' and the trade_id (caplog).
4. Broker still holds the shares (`get_open_positions` -> [{'symbol': 'SNDK', 'qty': '32'}]): nothing happens — no
   `get_order` call, row untouched, position kept.
5. Watch with no tracked position: WARNING + `remove_watch`, no DB write (existing behaviour pinned).
6. Rate limit: a second call inside 60 s makes no broker call (pin `PHANTOM_SYNC_INTERVAL_S`).
7. `get_order` raising on one symbol: ERROR/WARNING logged, the other watched symbol is still processed, nothing raises.
8. Integration with the real temp `Database` (fixture `trades_db`): after test 1's flow, `get_trade_by_order_id` / a
   direct SELECT shows the closed row with pnl and `exited_at` set.

## Run (these files only; the main session runs the full suite post-close — NEVER start it yourself; it is RTH now,
no heavy CPU)
`python3 -m pytest tests/test_hod_phantom_sync_books_leg_fill_20261203.py tests/test_hod_break_engine.py
tests/test_hod_partial_topup_stale_legs_20261130.py tests/test_hod_oco_persistence.py
tests/test_hod_reconcile_adopt_race_20261120.py -q -p no:cacheprovider --ignore=tests/integration` -> all green.

## Rules
Sonnet, <= 50 calls. No `git commit`/`git stash`/`git add`, no service restart (it is LIVE and trading — leave it), no
orders, no writes to `data/*.db`, `logs/*`, `orb.yaml`, `config.yaml`, `.env`, crontab. Files you may edit:
`trading/hod_break_engine.py` (`_sync_phantom_watches` only), the new test file, and a "Result" section appended to THIS
file. Docstring on the function must describe the new booking step. Return <= 120 words: files changed, test counts
(failed-before / passed-after), anything you could not do.

## Result (2026-12-03)
Implemented in trading/hod_break_engine.py: `_sync_phantom_watches` (docstring updated; per-symbol try/except) now delegates each zero-qty
symbol to a small new helper `_phantom_one` (REST leg poll via `_leg_status`/`_book_leg_fill`, sibling cancel, else
`exit_pending_verification`/`phantom_sync_unbooked` + ERROR). 8 new tests in tests/test_hod_phantom_sync_books_leg_fill_20261203.py (real temp
`Database` via the boot-defects `real_db` fixture, since the `trades_db` fixture is a bare sqlite file): 5 failed before the fix, all pass after.
Spec'd run: 130 passed. Full suite NOT run (per instructions).
