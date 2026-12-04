# ORB add-on: the bracket-leg check never fires live because the wrapper's `get_order` dict has no `order_class` (2026-12-04 CBRZ)

## The incident (verified read-only: journal 14:38 UTC, ORB paper account GET)
* 14:35:05 UTC CBRZ preplaced stop-bracket 288 sh (row 960); filled 14:36:00 @ 11.52; bracket legs TP 4ce948c4 (288 @ 34.59,
  `new`) and SL b4c0171c (288 @ 10.38, `held`). StopMonitor watching 288, stop 11.11.
* 14:38:00 ADD +1.0R: limit buy 288 @ 11.98 filled → 576 sh. `_resize_exit_legs_for_add` (trading/orb_engine.py ~2930-2990)
  called `replace_order_qty` on BOTH legs; Alpaca rejected both with `{"code":42210000,"message":"qty cannot be changed for
  advanced orders"}` → two ERRORs "safety leg still covers only the pre-add qty". 288 sh were NAKED for 39 s until
  `exit_coverage.repair` (14:38:48) placed the plain stop-sell bbae29b8 (288 @ 11.11). End state is safe (576 long, 288 bracket
  + 288 coverage stop, watch 576) — but the designed path never ran.
* Root cause: commit ad6f1d3 (11/24, `docs/orb_add_on_bracket_leg_stop_20261124.md`) added `_handle_advanced_leg` behind
  `if info and info['order_class'] in ADVANCED_ORDER_CLASSES`. `_leg_info` (~3039) reads `order_class` from the dict returned by
  `AlpacaClient.get_order` (data_sources/alpaca_client.py 2040-2088) — and that dict has NO `order_class` key (nor top-level
  `stop_price` / `limit_price`), so `oc == ''`, the check is always False and the legacy replace runs. The 11/24 tests fed mock
  dicts that carried `order_class`; the agent's own Result flagged "Guess: real Alpaca get_order returns order_class" — the SDK
  object does (`OrderClass.BRACKET`, verified today on both legs), the wrapper strips it. Today was the first add-on since 11/24.

## The fix (TDD: failing tests first). Two files; no selection, sizing or exit-rule change.
1. `data_sources/alpaca_client.py get_order`: add to the returned dict
   `'order_class': str(getattr(getattr(order, 'order_class', ''), 'value', getattr(order, 'order_class', '')) or '')`
   (the exact expression already used at ~1722-1724), plus `'stop_price': float(order.stop_price) if order.stop_price else None`
   and `'limit_price': float(order.limit_price) if order.limit_price else None` (same pattern as the legs). Nothing removed.
2. `trading/orb_engine.py _resize_exit_legs_for_add`: in the `except Exception as e` around `replace_order_qty`, when
   `info is not None` and the error text contains `42210000` or `advanced orders`, log ONE WARNING
   `[ORB] ADD {sym}: {attr} ({leg_id[:8]}) is an advanced-order leg the wrapper did not classify — routing to the add-stop path`
   and call `self._handle_advanced_leg(pos, attr, leg_id, info, applied)`; otherwise the existing ERROR stays. When `info is None`
   (leg unreadable) keep the ERROR and do NOT place a stop — without the leg's qty the delta is unknown and an over-sized stop
   could short the account if both resting stops ever fired. Docstring updated.

## Tests — `tests/test_orb_add_on_leg_class_from_wrapper_20261204.py` (reuse the fixtures/helpers of
`tests/test_orb_add_on_bracket_leg_stop_20261124.py`; find the AlpacaClient-with-mocked-trading_client pattern in
`tests/test_alpaca_client*.py` — reuse, do not copy)
1. Wrapper: a mocked SDK order with `order_class=OrderClass.BRACKET`, `stop_price='10.38'`, `limit_price=None`, qty '288' →
   `get_order` dict has `order_class == 'bracket'`, `stop_price == 10.38`, `limit_price is None`; every pre-existing key still present.
2. Wrapper: `order_class=OrderClass.SIMPLE` → `'simple'`; `order_class=None` → `''`.
3. CBRZ replay (engine): `get_order` returns the PRE-FIX production dict shape (no `order_class`, qty 288) for both legs and
   `replace_order_qty` raises `AlpacaAPIError('Failed to replace order qty ...: {"code":42210000,"message":"qty cannot be changed
   for advanced orders"}')` → exactly one `submit_stop_sell_order('CBRZ', 288, 11.11)` (watch stop 11.11), `pos.add_stop_leg_ids
   == [<new id>]`, TP leg left alone (no stop for it), one WARNING per leg, NO ERROR containing "safety leg still covers".
4. New wrapper shape (`order_class: 'bracket'` present) → `replace_order_qty` never called, add stop placed (pins 11/24 through
   the real key).
5. Replace raises a non-42210000 error → the existing ERROR, no add stop (pinned).
6. `get_order` raises (`_leg_info` → None) and replace raises 42210000 → ERROR, `submit_stop_sell_order` NOT called (safety).
7. Integration: the real `_leg_info` over the dict the real wrapper builds from a mocked SDK order (`OrderClass.BRACKET`,
   stop_price '10.38') → `{'qty': 288, 'order_class': 'bracket', 'stop_price': 10.38}`.

## Run (these files only; the main session runs the full suite post-close — NEVER start it yourself; the live service is
running — no heavy CPU)
`python3 -m pytest tests/test_orb_add_on_leg_class_from_wrapper_20261204.py tests/test_orb_add_on_bracket_leg_stop_20261124.py
tests/test_orb_add_on*.py tests/test_alpaca_client*.py -q -p no:cacheprovider --ignore=tests/integration` → all green.

## Rules
Sonnet, ≤ 50 calls. The LIVE service is running: no `git commit`/`git stash`, no service restart, no orders, no writes to
`data/*.db`, `logs/*`, `orb.yaml`, `config.yaml`, `.env`, crontab. Files you may edit: `data_sources/alpaca_client.py`
(`get_order` dict only), `trading/orb_engine.py` (`_resize_exit_legs_for_add` only), the new test file, and a "Result" section
appended to THIS file. Never print secrets. Return ≤ 120 words: files changed, test counts (failed-before / passed-after),
anything you could not do.

## Result (2026-12-04)
* `data_sources/alpaca_client.py get_order`: added `order_class`, `stop_price`, `limit_price` to the returned dict (nothing removed).
* `trading/orb_engine.py _resize_exit_legs_for_add`: 42210000 / "advanced orders" reject with a readable leg -> one WARNING + `_handle_advanced_leg`; unreadable leg keeps the ERROR and places no stop. Docstring updated.
* New tests `tests/test_orb_add_on_leg_class_from_wrapper_20261204.py` (7): before the fix 4 failed (1, 2, 3, 7), 3 passed (4, 5, 6 are pins of existing behaviour); after: 7 passed.
* Run set: 176 passed. Full suite not run (per rules). No commit.
