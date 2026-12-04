# ORB dedup: wrapper families and direction derived from the fund name when the static lists do not know the symbol (2026-12-04)

## The incident (verified read-only: journal 14:35 UTC, Alpaca asset names)
* Final top-8 at 09:35:06 ET: IREZ, SKHZ, RAMZ, AMDD, DAMD, CBRZ, AXTQ, SKDD. Asset names (Alpaca `get_asset`):
  IREZ "Tradr 2X Short IREN Daily ETF", SKHZ "Leverage Shares 1X Short SK Hynix Daily ETF", RAMZ "T-REX 2X Inverse DRAM
  Daily Target ETF", AMDD "Direxion Daily AMD Bear 1X ETF", DAMD "Defiance Daily Target 2X Short AMD ETF", CBRZ "Tradr 2X
  Short CBRS Daily ETF", AXTQ "Tradr 2X Short AXTI Daily ETF", SKDD "GraniteShares 2x Short SK Hynix Daily ETF".
  Beyond: CORD, MUD "Direxion Daily MU Bear 1X ETF", BMNZ "Defiance Daily Target 2X Short BMNR ETF", MUZ "Defiance Daily
  Target 2X Short MU ETF". Also listed ~11/21: ANTQ "Defiance 2X ANT Short Daily ETF", ANTY "ProShares UltraShort
  Anthropic", ANS "GraniteShares 2x Short Anthropic Daily ETF"; MUU "Direxion Daily MU Bull 2X ETF", HYNX "T-REX 2X Long
  SKHY Daily Target ETF", BMNU "T-REX 2X Long BMNR Daily Target ETF".
* All eight picks are leveraged SHORT wrappers; AMD is shorted twice (AMDD + DAMD) and SK Hynix twice (SKHZ + SKDD).
  `orb.yaml dedup: by_family: true, by_super_group: true` — the rule (one pick per underlying, one per direction super-group;
  evidence 3/6/25 UVXY+TSLZ+SMST, `trading/orb_correlation.py` header) did not fire because `symbol_family` /
  `symbol_super_group` only know the hardcoded `FAMILIES` / `LEVERAGED_SHORT_ALL` / `LEVERAGED_LONG_ALL` lists (curated
  2025; none of the 2026 single-stock issuers Tradr / Defiance / GraniteShares / T-REX / Leverage Shares / new Direxion names).
* The 14K-symbol class map `data/research/orb_asset_class_map_20260711.csv` (symbol, asset_class, name) predates these
  listings; the live engine already fetches a missing name via `AlpacaClient.get_asset_name` (orb_engine ~5450) for the
  class check, but the dedup never sees it. `scripts/orb_pick_parity.py` imports the same `symbol_family` (the ONE rule).

## The rule, unchanged; the data, completed
Mechanism: wrappers on one underlying move together; leveraged shorts (longs) across underlyings are one directional bet.
The static lists stay authoritative for every symbol they name (BT history untouched). For any other symbol with a known fund
name, family and direction are read from the name. ONE shared symbol→name file feeds BT, parity and live.

## The fix (TDD; `trading/orb_correlation.py`, `trading/orb_engine.py` (one helper + 3 call sites), new
`scripts/refresh_asset_names.py`; no sizing/exit/order-path change)
1. `trading/orb_correlation.py`
   * `wrapper_family_from_name(symbol, name) -> Tuple[Optional[str], Optional[str]]` → `(family_key, super_group)` or
     `(None, None)` when the name is empty or not a wrapper (`trading.orb_asset_class.WRAPPER_RE`, reuse — do not copy).
     Direction: `lev_short` if the name matches `\b(Short|Bear|Inverse|UltraShort)\b` (case-insensitive), else `lev_long` if
     `\b(Long|Bull|Ultra|UltraPro)\b`, else `None` (plain ETF/ETN: family only when an underlying resolves, no super-group).
     Underlying: tokens of the name after dropping issuer/structure words — a module constant `_NAME_STOP` = `_ANCHOR_STOP`
     (import from orb_asset_class) ∪ {TIDAL, TRUST, II, DEFIANCE, PROSHARES, GRANITESHARES, TRADR, DIREXION, LEVERAGE,
     SHARES, T, REX, T-REX, DAILY, TARGET, ETF, ETN, 1X, 2X, 3X, 1.5X, SHORT, LONG, BULL, BEAR, INVERSE, ULTRA, ULTRASHORT,
     ULTRAPRO, AND, THE, OF}; the remaining tokens (upper-cased, joined by a space) are the underlying; alias map
     `_UNDERLYING_ALIAS = {'ANT': 'ANTHROPIC', 'ANTHROPIC': 'ANTHROPIC', 'SK HYNIX': 'SKHYNIX', 'SKHY': 'SKHYNIX',
     'HYNIX': 'SKHYNIX'}`; family_key = `f"name:{underlying.lower()}"` (namespaced — never collides with a static family
     name). Empty underlying → family `None` (direction may still resolve).
   * Shared names: `ASSET_NAMES_PATH = data/research/orb_asset_names.csv` (columns `symbol,name`); lazy `load_asset_names()`
     (missing file → WARNING once, empty map); `register_asset_name(symbol, name)` (in-memory; used by live for names the
     file lacks); `asset_name(symbol)`.
   * `symbol_family(sym)`: static `_SYM_TO_FAMILY` first, else `wrapper_family_from_name(sym, asset_name(sym))[0]`.
     `symbol_super_group(sym)`: static sets first, else `[1]`. Env `ORB_NAME_FAMILIES=0` disables the name path (research
     A/B toggle only; default on; documented in the module header). `dedup_dropped` / holder text unchanged.
2. `trading/orb_engine.py`: `_ensure_asset_names(self, symbols)` — for each symbol with no static family/super-group and no
   name in the shared map: `name = self.alpaca.get_asset_name(sym)` (already bounded) → `register_asset_name`; INFO
   `[ORB] FAMILY {sym} -> {family}/{group} (name-derived)` when a family or group resolves, WARNING `[ORB] FAMILY {sym}: no
   asset name — dedup cannot group it` when the fetch returns nothing; exceptions → WARNING, never raise. Call it with the
   ranked field immediately before each of the three `dedup_candidates` calls (~4180, ~4612, ~4873).
3. `scripts/refresh_asset_names.py`: `AlpacaClient(ALPACA_ORB_API_KEY/SECRET, paper=True)`, `get_all_assets` (active
   us_equity; use the client's existing survivable wrapper ~529), write `symbol,name` to a temp file and `os.replace` onto
   `ASSET_NAMES_PATH`; refuse (exit 2, ERROR, file untouched) when < 5,000 rows (fetch completeness gate). Prints the count.
   The main session adds the cron line (22:20 UTC weekdays, before the 23:15 parity run) — do NOT edit crontab.
4. Run the refresh once now so the file exists (one REST call) and state the row count in the Result.

## Tests — `tests/test_orb_wrapper_family_from_name_20261204.py` (fixtures from `tests/test_orb_dedup_slot_memory_20261124.py`
and `tests/test_orb_correlation*.py` — reuse, do not copy)
1. Grammar table, every name above: ANTQ/ANTY/ANS → (`name:anthropic`, lev_short); AXTQ → (`name:axti`, lev_short); MUZ,
   MUD → (`name:mu`, lev_short); MUU → (`name:mu`, lev_long); SKDD, SKHZ → (`name:skhynix`, lev_short); HYNX →
   (`name:skhynix`, lev_long); IREZ → (`name:iren`, lev_short); CBRZ → (`name:cbrs`, lev_short); DAMD, AMDD → (`name:amd`,
   lev_short); RAMZ → (`name:dram`, lev_short); BMNZ → (`name:bmnr`, lev_short); BMNU → (`name:bmnr`, lev_long).
2. Static wins: with a registered name, `symbol_family('MSTU') == 'mstr_leveraged'`, `symbol_super_group('UVXY') == 'lev_short'`.
3. A common stock name ("Advanced Micro Devices, Inc. Common Stock") → (None, None); empty/None name → (None, None).
4. `ORB_NAME_FAMILIES=0` → name path off (monkeypatch env; registered wrapper returns None).
5. 12/04 replay: field `['IREZ','SKHZ','RAMZ','AMDD','DAMD','CBRZ','AXTQ','SKDD','CORD','MUD','BMNZ','MUZ']`, names
   registered for every wrapper, CORD unregistered: `dedup_candidates(field, max_keep=8, by_family=True,
   by_super_group=False)` drops exactly DAMD, SKDD, MUZ (holders AMDD, SKHZ, MUD) and keeps 8; with `by_super_group=True`
   (the live config) keeps `['IREZ', 'CORD']` and `dedup_dropped` names IREZ as the lev_short holder for the others.
6. Engine: `_ensure_asset_names` fetches only unknown symbols (MagicMock `get_asset_name` called for CBRZ, not for MSTU nor
   for a symbol already in the map), registers, logs the INFO; a fetch raising → WARNING, the others still registered.
7. Refresh script: mocked `get_all_assets` → file written atomically with the right rows; 4,999 rows → exit 2, existing file
   untouched.
8. Parity integration: `scripts/orb_pick_parity.py` resolves `symbol_family` to the same function object as
   `trading.orb_correlation.symbol_family` (import identity), and with the shared file loaded reports DAMD as a dedup drop for
   the 12/04 field (use its helper that the 11/24 fix added for `dedup_miss`; read it, do not reimplement).

## Run (these files only; the main session runs the full suite post-close — NEVER start it yourself; live service running)
`python3 -m pytest tests/test_orb_wrapper_family_from_name_20261204.py tests/test_orb_dedup_slot_memory_20261124.py
tests/test_orb_correlation*.py tests/test_orb_pick_parity*.py tests/test_eod_sections.py -q -p no:cacheprovider
--ignore=tests/integration` → all green. Then `python3 scripts/orb_pick_parity.py --date 2026-12-04` and `--date 2026-11-24`
and paste the dedup lines (≤ 6 lines) into the Result.

## Rules
Sonnet, ≤ 60 calls. The LIVE service is running: no `git commit`/`git stash`, no service restart, no orders, no writes to
`data/*.db`, `logs/*`, `orb.yaml`, `config.yaml`, `.env`, crontab. Never print secrets. Files you may edit:
`trading/orb_correlation.py`, `trading/orb_engine.py` (the helper + the three call sites only), the new script, the new test
file, `data/research/orb_asset_names.csv` (via the script), and a "Result (2026-12-04)" section appended to THIS file.
Docstrings on every new function. Return ≤ 150 words: files changed with line numbers, failed-before / passed-after counts,
Run-set total, the refresh row count, the two parity outputs' dedup lines, anything you could not do, guesses marked.

## Result (2026-12-04)
* Code: `trading/orb_correlation.py` (name grammar, shared name map, `symbol_family` / `symbol_super_group` name fallback, env
  `ORB_NAME_FAMILIES=0` toggle); `trading/orb_engine.py` (`_ensure_asset_names` + 3 call sites before each `dedup_candidates`);
  `scripts/refresh_asset_names.py`; `tests/test_orb_wrapper_family_from_name_20261204.py` (26 tests; 2 initially failed on test
  mistakes, then green; the engine/refresh/module tests failed on ImportError before the code).
* Refresh run once: 14,458 rows written to `data/research/orb_asset_names.csv` (SDK TXSE enum gap served by the raw-REST fallback).
* Deviation: `tests/conftest.py` gained an autouse fixture setting `ORB_NAME_FAMILIES=0` for every test. With the real 14K-name file
  present, 11 existing tests (11/24 slot memory, 11/13 and 12/01 parity replays) regrouped real symbols (AMDD/NVDQ etc.) and failed;
  the fixture keeps them on the static lists, the new tests opt in with `delenv`.
* Run set: 176 passed (was 11 failed of 176 before the conftest fixture, with the file present).
* Parity 12/04: "BT side unavailable (features CSV has no rows for 2026-12-04) | live final 8" — no dedup lines (BT not built yet).
* Parity 11/24: "matched 7/8 | diffs 3 (slot_displaced 1, unexplained 1, universe_live_only 1)"; CRCD unexplained (the known pre-fix
  case), SKDD slot_displaced, NSLR universe_live_only; no dedup_miss lines.
* Not done: cron line (main session). Full suite not run.

## Review addendum (main session, 2026-12-04 23:1x UTC)
* The 11/12-12/03 parity A/B (name path off vs on) changed no matched / unexplained count on any of the 15 days; only the
  explanation text of two already-explained rows moved (11/13 BTCZ and 12/01 BMNU `slot_displaced` wording; 12/01 MSTU
  `dedup_miss` holder read BOIL/lev_long instead of MSTX/mstr_leveraged).
* That last line exposed a scope error: "ProShares Ultra Bloomberg Natural Gas" (BOIL) was being given the `lev_long`
  super-group. The super-group's mechanism is EQUITY-market direction (3/6/25 UVXY+TSLZ+SMST); a nat-gas / gold / oil /
  treasury / FX / VIX wrapper is not that bet. `_NO_SUPER_GROUP_TOKENS` now withholds the super-group for those names
  (family is still derived, so BOIL vs KOLD dedup as one underlying); static-list members (UVXY, VXX, ...) are unaffected.
  Tests 9 / 9b added (BOIL, KOLD, TMV, UVIX → family, no group; UVXY static lev_short kept). 63 tests green across the
  family / dedup / correlation files.
