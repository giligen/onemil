# ORB force-close: the VERIFY sync clears the engine registry when it books a confirmed close (2026-12-10 RAMZ)

## The incident (journal 2026-12-10, read-only)
* 20:45:02 `ORB FORCE-CLOSE: RAMZ canceled 2 bracket/safety legs`; 20:45:03 attempt 1 hit Alpaca 40310000 (`available 299 of 598`,
  the add-stop cancel had not settled); 20:45:04 retry closed 598 @ 17.30; 20:45:13 `FC DB SYNC: RAMZ updated exit=$17.30 pnl=$+163`,
  `ORB FC SYNC: RAMZ pnl=+163.44 booked`, `[ORB] FORCE_CLOSE RAMZ`. Row 1010 closed, broker flat. Correct so far.
* 21:00:01 the market-close pass re-attempted RAMZ: `close_position(RAMZ): broker reports no open position (already flat)` and then
  **WARNING** `ORB FC Phase 1b: RAMZ broker reports no open position but engine registry still tracked it as open — state mismatch,
  clearing` (`trading/orb_engine.py` ~7980). The registry (`self.open_positions`) kept RAMZ for 15 minutes after the close was
  verified and booked. The StopMonitor was fine (`EXIT COVERAGE: RAMZ close in flight — skipped`, 0 watches, every minute).
* Cause: `_sync_db_after_fc` (~9480) updates the DB row (`exit_price`, `exit_reason=force_close`, `order_status=closed`, pnl),
  adds to `self.daily_pnl` and logs the FORCE_CLOSE tag, but never removes the symbol from `self.open_positions`. Every other
  booking path pops the registry (4997, 5026, 6620, 7165, 7306). Phase 1b's WARNING is written for a REAL mismatch (crash/drift);
  today it fired on the deferred-clear path, so the signal is noise on every FC day with a position.

## The fix (TDD; `trading/orb_engine.py` `_sync_db_after_fc` ONLY)
1. Right after the successful `self.db.update_trade(...)` + `self.daily_pnl += pnl` block for `sym` (inside the same `try`, after
   the `[ORB] FORCE_CLOSE` INFO), pop the registry: `self.open_positions.pop(sym, None)` and log one INFO
   `ORB FC SYNC: {sym} removed from the engine registry (close verified)`. Do NOT touch the registry when the pass skips the
   symbol (no filled sell found, row already booked, db failure) — those paths stay exactly as today.
2. Nothing else changes: Phase 1b keeps its WARNING (it is now a true mismatch signal), the StopMonitor flow is untouched.
   Docstring of `_sync_db_after_fc` gets one line describing the registry clear.

## Tests — new file `tests/test_orb_fc_sync_clears_registry_20261210.py` (reuse `_skeleton_engine`, `_scaled_db_row`,
`_db_updates`, `TestSyncDbAfterFc._sell_order` from `tests/test_orb_winner_stack_engine.py` exactly as
`tests/test_orb_fc_sync_addon_basis_20261124.py` does — do not copy the helpers)
1. RAMZ replay: `eng.open_positions = {'RAMZ': <any object>}`, DB open row for RAMZ with fill, a filled sell order 598 @ 17.30 →
   after `eng._sync_db_after_fc(['RAMZ'])` the row update carries `exit_reason == force_close` AND `'RAMZ' not in eng.open_positions`;
   the INFO line is in caplog.
2. No filled sell found (orders list empty) → the row is NOT updated and `'RAMZ'` STAYS in `eng.open_positions`.
3. Row already booked (`pnl` set) → skipped as today, registry untouched.
4. Two symbols, one confirmed one not → only the confirmed one is popped.
5. `self.open_positions` missing the symbol (StopMonitor already popped it) → no error, pop is a no-op.

## Run (these files only; the main session runs the full suite — NEVER start it yourself)
`python3 -m pytest tests/test_orb_fc_sync_clears_registry_20261210.py tests/test_orb_fc_sync_addon_basis_20261124.py
tests/test_orb_winner_stack_engine.py tests/test_orb_force_close_chain.py tests/test_orb_force_close_fix.py -q -p no:cacheprovider
--ignore=tests/integration` → all green.

## Rules
Sonnet, ≤ 50 calls. No `git commit`/`git stash`, no service restart, no orders, no writes to `logs/*`, `data/*.db`, `.env`, crontab,
config files. Never print secrets. Files you may edit: `trading/orb_engine.py` (`_sync_db_after_fc` only), the new test file, and a
"## Result (2026-12-10)" section appended to THIS file. Return ≤ 120 words: file + line numbers, failed-before / passed-after,
Run-set total, anything not done, guesses marked.

## Result (2026-12-10)
* `trading/orb_engine.py` `_sync_db_after_fc`: docstring line (~9487) + `self.open_positions.pop(sym, None)` and the
  `ORB FC SYNC: {sym} removed from the engine registry (close verified)` INFO (~9619-9623), inside the same `try` after the
  FORCE_CLOSE INFO. Skip paths untouched.
* New `tests/test_orb_fc_sync_clears_registry_20261210.py` (5 cases): before the change 2 failed (RAMZ replay, two-symbol),
  3 passed (the negative / no-op cases); after the change all 5 pass.
* Run set: 73 passed.
