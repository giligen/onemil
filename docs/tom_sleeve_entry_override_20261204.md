# TOM sleeve: owner-dated entry override — QQQ enters Monday 2026-12-07 instead of waiting for the December month-end (owner 2026-12-04: "Don't wait for Dec month end. Enter on Monday")

## Context (scripts/tom_sleeve.py, ORB PAPER account only)
* Rule: enter on the LAST trading session of the month (`classify_day` → 'entry'), exit on the THIRD trading session of the
  next month ('exit'). 11/30 the QQQ entry (MOC) expired unfilled on the paper OMS (fixed 92b837d: every paper entry now uses
  the 15:58 ET fallback); SPY/IWM entered 11/30 and exited 12/03. QQQ is the missed leg; the owner wants it in on Monday.
* A held symbol is skipped on an entry session ("tom-position already held per ledger — skipping re-entry", ~769), and the
  exit session targets every held symbol (~808-816) — so a QQQ bought 12/07 stays held through the 12/31 entry session
  (SPY/IWM enter, QQQ skipped) and exits with them on the January exit session (3rd session, 2027-01-06). State that in the
  module docstring.

## The fix (TDD; `scripts/tom_sleeve.py` only)
1. `OVERRIDES_PATH = logs/tom_sleeve_overrides.json` (the main session writes it; schema
   `{"entry": {"YYYY-MM-DD": ["QQQ", ...]}}`). `load_overrides(path) -> Dict` — missing file → `{}` silently; unreadable /
   malformed → ERROR and `{}` (never raise). `override_entry_symbols(today, overrides) -> Tuple[str, ...]` (symbols ∩
   `SYMBOLS`, in `SYMBOLS` order; unknown symbols → WARNING and dropped).
2. `classify_day(today, alpaca_client, overrides=None)`: when `override_entry_symbols(today)` is non-empty → `'entry'`
   (before the calendar call; the regular 'entry' / 'exit' logic unchanged otherwise). An override on a day that is already a
   regular 'exit' session: the exit leg runs first as today, then the entry leg for the override symbols (document; a test).
3. Entry leg: `entry_symbols = override symbols if today is an override day and not the regular entry session else SYMBOLS`.
   Everything else identical (fallback window on paper, idempotency, `assert_buying_power`, sizing by NOTIONAL_PER_SYMBOL).
   The ledger entry row gets `deviation='override_entry'`; the Telegram line says "override entry (owner 12/04)".
   Client order id stays the day form `tom-<YYYYMM>-<SYM>-in` (a later regular entry that month skips the held symbol).
4. `--status` prints the loaded overrides (one line) so the owner can see what is armed.

## Tests — `tests/test_tom_sleeve_entry_override_20261204.py` (reuse the fixtures/helpers of `tests/test_tom_sleeve.py`
and `tests/test_tom_sleeve_paper_moc_20261130.py`; the `--now-et` rehearsal path exists — use the same harness)
1. `load_overrides`: missing → {}; malformed JSON → {} + ERROR; valid → dict.
2. `override_entry_symbols`: {"entry": {"2026-12-07": ["QQQ"]}} on 12/07 → ('QQQ',); on 12/08 → (); ["QQQ","XYZ"] → ('QQQ',)
   + WARNING.
3. `classify_day(date(2026,12,7), client, overrides)` → 'entry' WITHOUT calling the calendar; without overrides and a
   calendar saying 12/07 is a mid-month session → 'none' (pinned).
4. Monday 12/07 15:58 ET rehearsal (paper client, `is_paper=True`): ONLY QQQ gets a fallback limit buy (SPY/IWM untouched),
   coid `tom-202612-QQQ-in`, ledger row `action=entry`, `deviation='override_entry'`; 15:45 ET tick → no order (fallback
   window only on paper).
5. Idempotency: a second 15:58 tick with the entry `live`/`filled` → no new order (pinned through the existing chain logic).
6. 12/31 regular entry with QQQ held per ledger (filled 12/07 row) → SPY and IWM buy, QQQ "already held" WARNING, no QQQ order.
7. 2027-01-06 exit session → QQQ is among the exit targets (held) together with SPY/IWM.
8. Override on a regular exit day → the exit leg runs and the override entry also runs (both lines present).

## Run (these files only; the main session runs the full suite tonight — NEVER start it yourself)
`python3 -m pytest tests/test_tom_sleeve_entry_override_20261204.py tests/test_tom_sleeve.py
tests/test_tom_sleeve_paper_moc_20261130.py -q -p no:cacheprovider --ignore=tests/integration` → all green.
Then `python3 scripts/tom_sleeve.py --dry-run --now-et "2026-12-07 15:58"` (the override file exists) and paste its DRY-RUN
line into the Result (≤ 3 lines; it must show QQQ only).

## Rules
Sonnet, ≤ 50 calls. No `git commit`/`git stash`, no orders, no writes to `logs/*` (the override file is already written by the
main session — read it, never modify it), `data/*.db`, `.env`, crontab, config files. Never print secrets. Files you may
edit: `scripts/tom_sleeve.py`, the new test file, and a "Result (2026-12-04)" section appended to THIS file. Docstrings on
every new function. Return ≤ 120 words: files + line numbers, failed-before / passed-after, Run-set total, the dry-run line,
anything not done, guesses marked.

## Result (2026-12-04)
* `scripts/tom_sleeve.py`: `load_overrides`, `override_entry_symbols`, `classify_day(..., overrides=None)`, `run(..., overrides=None)` (None loads `OVERRIDES_PATH`), entry leg over `entry_symbols`, ledger `deviation='override_entry'`, Telegram "override entry (owner 12/04)", `--status` prints overrides, docstring note. Exit leg and owed-exit logic key off the REGULAR classification, so an override on an exit day runs exit then entry.
* New file `tests/test_tom_sleeve_entry_override_20261204.py` (13 tests): all failed before the code (no `load_overrides`/`overrides` kwarg), all pass after. Run set: 84 passed.
* Pinned: at 12/31 QQQ's coid `tom-202612-QQQ-in` is already filled in the chain, so the skip logs "filled — skip (idempotent)" (not the "already held" WARNING); no QQQ order either way.
* Dry-run `--now-et "2026-12-07 15:58"`: `DRY-RUN would BUY LIMIT 30 QQQ (~$654.14 -> ~$19,624) id=tom-202612-QQQ-in [override_entry]` (QQQ only).
