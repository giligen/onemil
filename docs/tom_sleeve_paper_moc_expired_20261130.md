# TOM sleeve: a QQQ MOC entry on the PAPER endpoint expires unfilled at the close — the paper OMS has no closing auction (2026-11-30)

## The incident (verified read-only: logs/tom_sleeve_cron.log, logs/tom_sleeve_ledger.csv, ORB paper account GET 21:06 UTC)
* The sleeve runs on the ORB PAPER account (scripts/tom_sleeve.py line 13 / 1161; `assert_paper` at ~194). 11/30 is the
  November entry session. 20:45 UTC (15:45 ET, MOC window): QQQ MOC BUY 30 submitted (`tom-202611-QQQ-in`, order 2601d3e6);
  SPY/IWM skipped by design (not in `MOC_RELIABLE_SYMBOLS`, they enter on the 15:58 fallback).
* 20:58 UTC (late window): SPY BUY 27 limit → filled 733.72; IWM BUY 72 limit → filled 274.17; QQQ:
  "tom-202611-QQQ-in MOC live — fills at the close, left alone" (`is_live_cls`, commit 276d21f of 11/4).
* Broker at 21:06: the QQQ order is `expired`, filled 0. The November QQQ leg is MISSED; `_unreentered_entries` will log
  "QQQ entry owed since 2026-11-30 was NOT re-entered" on every later entry tick, like the SPY/IWM 9/30 lines do today.
* The paper OMS has NEVER crossed a CLS order for this book: QQQ exits expired 10/5 and 10/6 (feb7c90 moved every exit to a
  15:58 MARKET for that reason), the 10/30 entry MOC was still unfilled at 15:58 and was replaced by a market order (filled
  29 @ 690.51), and today's expired. 276d21f made the 15:58 fallback leave live MOC orders alone — correct against a real
  closing cross, wrong on the paper OMS, so since 11/4 every QQQ paper ENTRY is lost. Live money is not involved.
* The same memory applies to the GAPSHORT paper book (opg orders expire on paper, fix 8a30904 → day orders).

## The fix (TDD: failing tests first). scripts/tom_sleeve.py only. No window, notional, symbol, exit-leg or live-path change.
1. New helper `moc_reliable_symbols(alpaca_client) -> tuple` (docstring): returns `()` when `getattr(alpaca_client,
   'is_paper', False)` is truthy, logging ONE WARNING per run `tom_sleeve: paper OMS has no closing auction (QQQ MOC expired
   10/5, 10/6, 11/30; unfilled 10/30) — entries use the 15:58 ET fallback for every symbol on this endpoint`; else
   `MOC_RELIABLE_SYMBOLS` unchanged. Use it at the entry loop (`is_moc = symbol in moc_reliable_symbols(alpaca_client)`,
   compute once before the loop) and in `is_live_cls`'s inference branch (pass the tuple in, or keep the module constant
   there — state in the Result which and why; the broker `tif` read stays first). The live path (is_paper False) is
   byte-for-byte today's behaviour: pin it.
2. `_unreentered_entries(ledger_rows, today)`: report only entry sessions within the last 35 calendar days (an entry owed
   from an older month is dead by definition — the 9/30 SPY/IWM lines have been noise on 10/30 and 11/30). Older rows are
   skipped silently with one DEBUG line. The 11/30 QQQ row WILL be reported on the next entry tick (correct, it is recent).
3. Do not touch the ledger, never submit or cancel anything, do not add a "late re-entry" for the missed 11/30 QQQ leg
   (that is the owner's call — the sleeve's rule is "entry window gone → not re-entered").

## Tests — `tests/test_tom_sleeve_paper_moc_20261130.py` (reuse the fixtures / fake client of `tests/test_tom_sleeve.py`,
import, do not copy; look at how it drives `run()`/the entry loop with a fake clock in the MOC and late windows)
1. Paper client, entry session, MOC-window tick: NO MOC order for QQQ (no `submit_moc_buy_order` call), INFO "late fallback
   window not active this tick — skip" for all three, the WARNING "paper OMS has no closing auction" exactly once.
2. Paper client, late-window tick: fallback limit buys submitted for SPY, QQQ, IWM (three `submit_fallback_limit_buy_order`
   calls, coids `tom-YYYYMM-<SYM>-in`), ledger rows appended.
3. Live-flag client (`is_paper` False) — pin: MOC-window tick submits the QQQ MOC and skips SPY/IWM; late-window tick with
   the QQQ MOC live (`tif='cls'`) leaves it alone and submits SPY/IWM fallbacks (today's 276d21f behaviour).
4. `moc_reliable_symbols`: paper → `()` + one WARNING; live → `('QQQ',)`, no WARNING; client without the attribute → treated
   as live (pin the `getattr` default and say in the Result whether that default is the safe one given `assert_paper`).
5. `_unreentered_entries`: rows dated 61 and 36 days ago are NOT reported, a row 30 days ago and yesterday's are; a held
   symbol is never reported (existing rule pinned).
6. Idempotence: a second late-window tick after test 2 submits nothing (chain state `live`/`filled` → skip).

## Run (these files only)
`python3 -m pytest tests/test_tom_sleeve_paper_moc_20261130.py tests/test_tom_sleeve.py -q -p no:cacheprovider
--ignore=tests/integration` → all green (63 existing + new).

## Rules
Sonnet, ≤ 40 calls. No `git commit`/`git stash`, no service action, no broker calls, no writes to `data/*.db`, `logs/*`,
`config.yaml`, `orb.yaml`, `.env`, crontab. Files you may edit: `scripts/tom_sleeve.py` (the helper, the entry-loop line, the
`is_live_cls` inference branch, `_unreentered_entries`), the new test file, and a "Result" section appended to THIS file.
Docstrings on every new function; every fallback logs WARNING or ERROR. Return ≤ 150 words: files changed with line numbers,
test counts before/after (which new tests failed before the fix), the two "state in the Result" answers, verified facts
separated from guesses. No file dumps.

## Result (2026-11-30)
* scripts/tom_sleeve.py: `moc_reliable_symbols` (~l.505), `UNREENTERED_MAX_AGE_DAYS` (l.104), entry loop uses it once per run, `is_live_cls(st, rows, moc_symbols=MOC_RELIABLE_SYMBOLS)` (the tuple is passed in from `run`, so paper never infers CLS; tif read stays first), 35-day guard in `_unreentered_entries`, plus a fifth necessary site: `submit_fallback_limit_buy_order` guard widened to FALLBACK_LIMIT_SYMBOLS + MOC_RELIABLE_SYMBOLS (it raised ValueError for QQQ).
* `getattr(client, 'is_paper', False)` default = live behaviour; safe because `assert_paper_account` refuses any client whose is_paper is not truthy before run() reaches the entry loop.
* New tests: tests/test_tom_sleeve_paper_moc_20261130.py (8). Failed before the fix: paper MOC window, paper late window, moc_reliable_symbols, 35-day guard (4); the live pins and idempotence passed before and after.
* OPEN: 6 existing tests in tests/test_tom_sleeve.py use make_alpaca(is_paper=True) and expect QQQ MOC; they now fail by design. They need an autouse fixture patching `tom.moc_reliable_symbols` to MOC_RELIABLE_SYMBOLS (edit to that file was outside the allowed list and was denied).

## Review (main session, 2026-11-30 21:2x UTC)
Diff read: `moc_reliable_symbols` (paper → (), one WARNING), `is_live_cls(moc_symbols)`, the entry loop, the 35-day guard,
plus one site the spec missed — the `submit_fallback_limit_buy_order` ValueError guard now admits MOC_RELIABLE_SYMBOLS
(without it paper QQQ could not use the fallback). The six existing tests that drove a paper client and expected a QQQ MOC
are kept as auction-path pins through an autouse fixture in tests/test_tom_sleeve.py (`_real_closing_auction`). 71 passed.
Committed on the current branch; first paper effect = the December entry session (12/31). The missed 11/30 QQQ leg is NOT
re-entered (sleeve rule) — the owner may say otherwise.
