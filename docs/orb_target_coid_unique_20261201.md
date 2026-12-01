# ORB target-resting-limit: a second same-day reprice reuses the client_order_id and Alpaca rejects it (2026-12-01)

## The incident (verified read-only: journal 14:36-14:37 UTC, data/trades.db row 920, archive 10/27-11/30)
* 14:36:01 MSTX touchgo `tag_bb` rested the target: `replace_order_limit_price(a18399cb, $4.79, client_order_id=orb-tp-MSTX-20261201)` -> new leg ab08eb09. Fine.
* 14:37:00 MSTX touchgo `tag_b1` tried to reprice the same leg to $4.76 with the SAME `orb-tp-MSTX-20261201`
  -> Alpaca `{"code":40010001,"message":"client_order_id must be unique"}` (the 14:36 order already carries it).
  `reprice_target` returned FAILED, the engine WARNED "target-resting-limit did not rest — falling back to the
  chase-and-sell path", the StopMonitor force-exit sold 688 sh: limit $4.73 unfilled 10 s -> market close.
  Row 920 closed -$76.1 vs the touchgo's own estimate -$55 (exit ≈ $4.76): about $21 of avoidable slip.
* First occurrence: `trading/orb_target_limit.target_client_order_id` is `orb-tp-<sym>-<yyyymmdd>` (one string per
  symbol per day), so ANY second touchgo reprice of one name in one session fails. The session archives 10/27-11/30
  show one reprice per name per day (the "2" counts are the module + engine log lines of the same event); 12/01 MSTX
  was the first day two touchgo tags fired on one name. Latent since the module shipped (spec 2026-09-29).

## The fix (TDD: failing test first). `trading/orb_target_limit.py` only; no selection, sizing or exit-rule change.
1. In `reprice_target`, build the client id as `f"{target_client_order_id(symbol, as_of)}-{int(now * 1000)}"[:48]`
   (unique per millisecond; `REPLACE_RATE_LIMIT_S = 5.0` already spaces replaces, so two calls can never share it;
   48 is Alpaca's client_order_id cap; `orb-tp-` + a 6-char symbol + `-yyyymmdd-` + 13 digits = 36 chars).
   `target_client_order_id` itself stays as it is (the day-form string is still the documented family name and
   `tests/test_orb_target_limit.py:61-66` pin it). Update the module docstring (lines ~33-40: "every replace call …
   explicitly passes `client_order_id`") with one sentence on why the suffix exists (this incident).
2. Rule 7's orphan sweep (`reconcile_orphan_targets`, line ~315) matches by `startswith(TARGET_COID_PREFIX)` and the
   engine's boot sync (`trading/orb_engine.py` ~8622-8662) only forwards that function — state in the Result that
   you grepped `trading/ scripts/` for any EXACT comparison against `orb-tp-<sym>-<yyyymmdd>` (I found none; confirm).
3. The RESTED log line already prints `coid=`; keep it, so tomorrow's journal shows the suffix.

## Tests — add to `tests/test_orb_target_limit.py` (reuse its fixtures / fake alpaca; do not copy them)
1. MSTX replay: two `reprice_target` calls on the same symbol and day, `now` 59 s apart and `last_replace_ts`
   honoured (second call after the rate limit) -> the two `client_order_id` kwargs passed to
   `replace_order_limit_price` DIFFER, both start with `orb-tp-MSTX-20261201-`, both `len <= 48`.
2. The fake broker refuses a duplicate client_order_id (raise `Exception('{"code":40010001,...}')` when it has seen
   the id) -> with the fix the second call is RESTED with the new leg id (before the fix: FAILED). This is the
   failing-first test.
3. `reconcile_orphan_targets` treats `orb-tp-KOLD-20260929-1764600000000` exactly like the day form (orphan
   cancelled when no position, kept when the symbol has a target_resting position).
4. `target_client_order_id('KOLD', as_of)` is still `orb-tp-KOLD-20260929` (pins the family name; existing test 61).

## Run (these files only; the main session runs the full suite — NEVER start it yourself, and check
`pgrep -af pytest` is empty before you run anything)
`python3 -m pytest tests/test_orb_target_limit.py tests/test_orb_engine_touchgo.py tests/test_orb_touchgo_filter.py
tests/test_orb_touchgo_parity.py tests/test_touchgo_audit.py -q -p no:cacheprovider --ignore=tests/integration` -> all green.

## Rules
Sonnet, <= 40 calls. No `git commit`/`git stash`, no service restart (it exited at 21:00 UTC — leave it), no orders, no
writes to `data/*.db`, `logs/*`, `orb.yaml`, `config.yaml`, `.env`, crontab. Files you may edit: `trading/orb_target_limit.py`
(`reprice_target` + the module docstring only), `tests/test_orb_target_limit.py` (append), and a "Result" section
appended to THIS file. Return <= 120 words: files changed with line numbers, test counts before/after, the exact-match
grep answer, anything you could not do.

## Result (2026-12-01)
* `trading/orb_target_limit.py`: docstring sentence lines 38-42; `reprice_target` coid now `<day form>-<int(now*1000)>`[:48] (lines ~166-170). `target_client_order_id` unchanged.
* `tests/test_orb_target_limit.py`: 4 tests appended (class `TestRepriceUniqueClientOrderId`, from line ~988). Before the fix 2 of 4 failed (MSTX replay, duplicate-rejecting broker); the orphan-sweep and family-name pins passed both ways.
* Tests: 143 passed before, 147 after, all green (5 listed files).
* Grep of trading/ and scripts/: no exact comparison against `orb-tp-<sym>-<yyyymmdd>`; only `startswith(TARGET_COID_PREFIX)` in `reconcile_orphan_targets`, plus comments/imports in orb_engine.py and a prefix list comment in scripts/hod_owner_list_score.py.
* Nothing left undone.
