# StopMonitor: an implausible trade print must not trigger a stop or ratchet a trail (2026-12-08 FTNT)

## The incident (verified read-only: journal 20:42 UTC, Alpaca SIP trades, HOD paper account)
* HOD FTNT long 13 sh @ 178.59, stop raised to 174.67. 20:42:10.18Z two 1-share prints at **168.39** (exchange D =
  off-exchange TRF, conditions `['@', 'I']` = odd lot) arrived while the NBBO was **184.68 / 184.91** (quote age 278 ms
  in the engine's own log). `_on_trade` (trading/stop_monitor.py ~4036, stop check ~4154 `if price <= watch.stop_price`)
  evaluates EVERY print against the stop with no plausibility check → `StopMonitor: FTNT price $168.39 <= stop $174.67 —
  triggering stop_loss` → SL leg replaced to 184.61, unfilled 10 s, market fallback filled 184.77. Row 995 closed +$80.32
  (+1.58R) — profitable today, but the exit was forced by a print 8.8 % below the bid, not by the market. The same path
  would exit a position at a loss on a bad print below the stop, and a bad print ABOVE the ask ratchets
  `highest_since_entry` / the trailing stop upward (~4100-4140), which then exits on a normal pullback.
* The bid-based path (~2633 `0 < w.latest_bid <= w.stop_price` → fire) catches a REAL plunge: the bid moves with it.
  `_on_quote` (~3970) keeps `watch.latest_bid / latest_ask / latest_quote_ts` fresh on every quote.

## The rule
A trade print is **implausible** when the watch has a fresh quote (`now - watch.latest_quote_ts <= PRINT_SANITY_QUOTE_MAX_AGE_S
= 2.0` and `latest_bid > 0`) and the print is more than `PRINT_SANITY_BPS = 100` (1 %) through it:
`price < latest_bid * (1 - 0.01)` or `price > latest_ask * (1 + 0.01)`. An implausible print is ignored for the stop check,
the trail / lock ratchet and `highest_since_entry` (the print handlers `_print_handlers` still receive it — they are
analytics, unchanged). Without a fresh quote the old behaviour stands (fail-open to the stop: a stalled quote feed must
never disarm the stop). One WARNING per symbol per 60 s:
`StopMonitor: {sym} IMPLAUSIBLE PRINT ${price:.2f} ignored — NBBO ${bid:.2f}/${ask:.2f} ({dev_bps:+.0f} bps vs bid/ask,
quote age {age_ms} ms); stop ${stop:.2f} not evaluated on it`. Count them in a per-symbol counter `watch.implausible_prints`
(new WatchEntry field, default 0) so the exit event / EOD line can show it later (no other plumbing now).

## The fix (TDD; `trading/stop_monitor.py` only)
1. Module constants `PRINT_SANITY_BPS = 100` and `PRINT_SANITY_QUOTE_MAX_AGE_S = 2.0` with a comment citing this file.
2. Pure helper `implausible_print(price, bid, ask, quote_ts, now, bps=PRINT_SANITY_BPS, max_age_s=PRINT_SANITY_QUOTE_MAX_AGE_S)
   -> Optional[float]` returning the deviation in bps (negative below bid, positive above ask) when implausible, else None
   (quote missing/stale → None). Docstring.
3. `_on_trade`: after the print-handler fan-out and the `watch is None` return, call the helper with
   `watch.latest_bid, watch.latest_ask, watch.latest_quote_ts, now`; when it returns a value → increment
   `watch.implausible_prints`, rate-limited WARNING (dict `self._implausible_print_warned: Dict[str, float]`), `return`.
   Everything after (entry-bar skip, trail update, lock, stop check) is unchanged.
4. Nothing else changes: the poll path, the bid path at ~2633, `_on_quote`, the exit pricing.

## Tests — `tests/test_stop_monitor_print_sanity_20261208.py` (reuse the fixtures of `tests/test_stop_monitor.py`; do not copy)
1. Helper: (168.39, 184.68, 184.91, fresh) → ≈ −882 bps; (184.70, 184.68, 184.91, fresh) → None; (186.80, 184.68, 184.91,
   fresh) → ≈ +102 bps; stale quote (age 2.5 s) → None; bid 0 → None; exactly at the 1 % edge → None (strict >).
2. FTNT replay through `_on_trade`: watch stop 174.67, latest_bid 184.68 / ask 184.91 / quote_ts fresh; a trade at 168.39 →
   NO exit (no exit callback / no exit event, `watch.stop_price` unchanged), `watch.implausible_prints == 1`, one WARNING;
   a second bad print 1 s later → counter 2, still ONE WARNING (rate limit).
3. Real plunge: the same watch, quote first updated to bid 170.00 / ask 170.20 (via `_on_quote`), then a trade at 168.39 →
   the stop fires as today (pins the old behaviour when the NBBO agrees).
4. Stale quote: `latest_quote_ts` 5 s old, trade at 168.39 → the stop fires (fail-open), WARNING not emitted.
5. Upward bad print: trailing watch, trade at ask × 1.05 → `highest_since_entry` unchanged, no ratchet; a plausible print
   at ask × 1.002 → ratchets as before.
6. Print handlers still receive the implausible print (register a handler, assert it was called with 168.39).

## Run (these files only; the main session runs the full suite post-close — NEVER start it yourself)
`python3 -m pytest tests/test_stop_monitor_print_sanity_20261208.py tests/test_stop_monitor.py tests/test_stop_monitor_race_guard.py
tests/test_orb_stop_monitor_routing.py tests/test_stop_monitor_strategy_scoping.py tests/test_stop_monitor_open_bars_20261110.py
-q -p no:cacheprovider --ignore=tests/integration` → all green.

## Rules
Sonnet, ≤ 50 calls. No `git commit`/`git stash`, no service restart (it exits at 21:00 UTC on its own — leave it), no orders,
no writes to `data/*.db`, `logs/*`, `orb.yaml`, `config.yaml`, `.env`, crontab. Never print secrets. Files you may edit:
`trading/stop_monitor.py` (constants, the helper, `_on_trade`, the WatchEntry field, the dict in `__init__` ONLY), the new
test file, and a "Result (2026-12-08)" section appended to THIS file. Docstrings on every new/changed function. Return
≤ 150 words: files + line numbers, failed-before / passed-after, Run-set total, anything not done, guesses marked.

## Result (2026-12-08)
Implemented as specced in `trading/stop_monitor.py` (constants + `implausible_print` helper, `WatchEntry.implausible_prints`,
`_implausible_print_warned` dict in `__init__`, early return in `_on_trade` after the `watch is None` check; print handlers
run before it). New `tests/test_stop_monitor_print_sanity_20261208.py` (6 tests; failed at collection before the change —
no helper). Run set: 162 passed. Full suite not run (main session, post-close).
