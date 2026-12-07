# ORB dedup: ONE rule for BT and live — name-derived FAMILY in both, name-derived SUPER-GROUP in neither by default (2026-12-07)

## The incident (verified read-only: journal 12/07 14:35:25, trading/orb_correlation.py, study_orb_correlation_filter.py)
* Friday's ba841d3 (`docs/orb_wrapper_family_from_name_20261204.md`) made `trading.orb_correlation.symbol_super_group` fall back
  to the fund-name direction (`wrapper_family_from_name(...)[1]`). Every 2026 single-stock inverse wrapper therefore joined the
  `lev_short` super-group, and `orb.yaml dedup.by_super_group: true` keeps ONE name per super-group.
* 12/07 live: MUD (Direxion Daily MU Bear 1X) ranked first → `[ORB] DEDUP ANTQ dropped — super-group lev_short held by MUD`
  for 16 names (ANTQ NVDS ANTZ AMDD ANSS RAMZ ANS SKDD ANTY MUZ ANDD NVDQ ANTD BTCZ NVD DAMD), METU dropped behind ADBG
  (lev_long); then `PDR VETO: MUD … slot left empty (no backfill)` and `PDR VETO: ADBG`. Production book EMPTY; only SECZ
  entered via the add-on pool (time-stop cancelled unfilled). ORB: 0 fills.
* The nightly BT (`study_orb_pipeline_static_lock.py:120` imports `symbol_family`/`symbol_super_group` from
  `study_orb_correlation_filter.py`, which has its OWN copies of FAMILIES / LEVERAGED_SHORT_ALL / LEVERAGED_LONG_ALL — verified
  identical to the live lists today — and NO name path). The BT never had the name rule: live and BT dedup diverged since
  Friday's boot. `scripts/orb_pick_parity.py` imports the LIVE module to explain diffs, so a name-derived drop reads as
  "explained" — Friday's A/B over 11/12–12/03 could not see this.
* Owner's actual ask (12/04 "Fix 3"): never two wrappers on the SAME underlying (AMDD+DAMD, SKHZ+SKDD). That is the FAMILY
  rule. The super-group rule's evidence (3/6, 3/18, 3/19 blow-ups) was built on a short static list of broad / mega-cap
  wrappers; extending it to every single-stock inverse wrapper is a NEW rule with no BT evidence → it must not run live.

## The rule after this change (parity by construction)
1. Family: static `FAMILIES` first, else name-derived (`name:<underlying>`) — in BOTH modules.
2. Super-group: static `LEVERAGED_SHORT_ALL` / `LEVERAGED_LONG_ALL` ONLY, in BOTH modules — unless the name super-group is
   switched on (`orb.yaml dedup.name_super_group: true` for live, env `ORB_NAME_SUPER_GROUP=1` for the BT A/B cell; both
   default OFF). `wrapper_family_from_name` keeps RETURNING the direction (tests 1/9/9b of the 12/04 spec stay valid).
3. One source of truth for the static lists: `study_orb_correlation_filter.py` imports `FAMILIES`, `LEVERAGED_SHORT_ALL`,
   `LEVERAGED_LONG_ALL` from `trading.orb_correlation` (they are identical today — assert that in a test BEFORE deleting the
   copies; if they differ, STOP and report the diff instead of changing the BT).

## The fix (TDD)
A. `trading/orb_correlation.py`
   * `_NAME_SUPER_GROUP = False` (module flag) + `set_name_super_group(flag: bool) -> None` + `name_super_group_on() -> bool`
     = `_NAME_SUPER_GROUP or os.environ.get('ORB_NAME_SUPER_GROUP') == '1'`. Docstring: default OFF, why (this incident).
   * `symbol_super_group`: static sets first; else `wrapper_family_from_name(...)[1]` ONLY when `_name_path_on() and
     name_super_group_on()`; else None. `symbol_family` unchanged.
   * Module docstring: the two-tier rule above, one paragraph.
B. `trading/orb_engine.py` (ONLY the config read near line 490/735): `self.dedup_name_super_group =
   bool(dedup_cfg.get('name_super_group', False))`; call `orb_correlation.set_name_super_group(self.dedup_name_super_group)`
   right there; one INFO at init: `[ORB] dedup rule: by_family={} by_super_group={} name_super_group={} (name-derived
   families ON, name-derived super-group {'ON' if ... else 'OFF — static lists only'})`.
   `orb.yaml.template`: add `name_super_group: false` under `dedup:` with a 3-line comment (12/07 incident; A/B first).
   Do NOT edit orb.yaml (gitignored, live config; default false is the intended state).
C. `study_orb_correlation_filter.py`: replace the three list literals with the imports from `trading.orb_correlation`
   (keep the module-level names `FAMILIES`, `LEVERAGED_SHORT_ALL`, `LEVERAGED_LONG_ALL`, `LEV_SHORT_SET`, `LEV_LONG_SET`,
   `SYM_TO_FAMILY` so every study script keeps working); `symbol_family(symbol)` → own map first, else
   `trading.orb_correlation.symbol_family(symbol)`; `symbol_super_group(symbol)` → own sets first, else
   `trading.orb_correlation.symbol_super_group(symbol)`. Docstrings: "parity by construction with the live engine".
   Note the name file (`data/research/orb_asset_names.csv`) is loaded lazily by the live module; the BT at 21:30 UTC reads
   the file written by the previous evening's refresh (the main session moves that cron before the BT).
D. Log noise `trading/orb_engine.py` `_provisional_standins` (~6038-6043): the INFO `GRACE stand-in {sym} not ranked —
   {klass}` fired 42× on 12/07 (every grace tick). Log it ONCE per symbol per day: a set `self._standin_skip_logged`
   (cleared wherever `self._sweep_classes_today` is reset for the new day); subsequent ticks DEBUG.
E. `scripts/tom_sleeve.py` ~850 (ONLY if calls remain, else say "not done"): the WARNING `{sym} entry owed since … was NOT
   re-entered (entry window gone)` fired at 20:58 on 12/07 in the SAME tick that submitted the override entry for QQQ.
   `_unreentered_entries(...)` must exclude a symbol that has an entry row dated `today` in the ledger (submitted / live /
   filled) — log INFO `owed entry for {sym} satisfied by today's entry` instead. Test: the 12/07 15:58 override rehearsal
   (fixture from `tests/test_tom_sleeve_entry_override_20261204.py`) with an owed-since-11/30 QQQ row → no WARNING.

## Tests — `tests/test_orb_name_dedup_parity_20261207.py` (reuse `tests/test_orb_wrapper_family_from_name_20261204.py`
fixtures; the conftest autouse fixture already isolates `_ASSET_NAMES`; add a fixture that restores `_NAME_SUPER_GROUP`
and unsets `ORB_NAME_SUPER_GROUP`)
1. Static lists: `study_orb_correlation_filter.FAMILIES is trading.orb_correlation.FAMILIES` (and the two ALL lists).
2. Default rule: register MUD "Direxion Shares ETF Trust Direxion Daily MU Bear 1X ETF" → `symbol_family('MUD') == 'name:mu'`,
   `symbol_super_group('MUD') is None` in BOTH modules; `symbol_super_group('NVDQ') == 'lev_short'` (static) in both;
   `wrapper_family_from_name('MUD', name) == ('name:mu', 'lev_short')` (direction still parsed).
3. Switch: `set_name_super_group(True)` → `symbol_super_group('MUD') == 'lev_short'` in both modules; env
   `ORB_NAME_SUPER_GROUP=1` alone → same; reset → None.
4. 12/07 replay: ranked production order [MUD, ANTQ, NVDS, ANTZ, AMDD, ANSS, RAMZ, ANS, SKDD, ANTY, MUZ, ANDD, NVDQ, ANTD,
   BTCZ, NVD, DAMD] with these names registered —
   MUD "Direxion Shares ETF Trust Direxion Daily MU Bear 1X ETF"; ANTQ "Tidal Trust II Defiance 2X ANT Short Daily ETF";
   NVDS "Investment Managers Series Trust II Tradr 1.5X Short NVDA Daily ETF"; ANTZ "Tradr 2X Short Anthropic Daily ETF";
   AMDD "Direxion Shares ETF Trust Direxion Daily AMD Bear 1X ETF"; ANSS "Leverage Shares 1X Short Anthropic Daily ETF";
   RAMZ "T-REX 2X Inverse DRAM Daily Target ETF"; ANS "GraniteShares ETF Trust GraniteShares 2x Short Anthropic Daily ETF";
   SKDD "GraniteShares ETF Trust GraniteShares 2x Short SK Hynix Daily ETF"; ANTY "ProShares Trust ProShares UltraShort
   Anthropic"; MUZ "Defiance Daily Target 2X Short MU ETF"; ANDD "Leverage Shares 2X Short Anthropic Daily ETF";
   NVDQ "T-Rex 2X Inverse NVIDIA Daily Target ETF"; ANTD "Direxion Shares ETF Trust Direxion Daily Anthropic Bear 2X ETF";
   BTCZ "T-Rex 2X Inverse Bitcoin Daily Target ETF"; NVD "GraniteShares ETF Trust GraniteShares 2x Short NVDA Daily ETF";
   DAMD "Defiance Daily Target 2X Short AMD ETF" —
   `dedup_candidates(order, max_keep=8)` under the default keeps 8 names, no two share a family, MUZ / DAMD / the other
   Anthropic wrappers / NVDQ+NVD are the drops (pin the exact kept list you compute, and `dedup_dropped` reasons say
   `family …`, never `super-group …` for the name-only wrappers); with `set_name_super_group(True)` the same order keeps
   exactly [MUD] among the lev-shorts (pins today's collapse as the A/B cell's behaviour). Run the SAME two assertions
   through the BT module's loop shape (seen_fam / seen_sup as in `study_orb_pipeline_static_lock.py` ~1232-1247) and assert
   identical kept lists — that is the parity test.
5. 12/04 field (ANTQ ANTY ANS AXTQ MUZ MUD SKDD SKHZ IREZ CBRZ DAMD AMDD RAMZ BMNZ BMNU, names in
   `docs/orb_wrapper_family_from_name_20261204.md` §Tests 1) → both modules agree on family and super-group for every name.
6. Engine config: constructing the engine with `dedup: {name_super_group: true}` flips the module flag (and the fixture resets
   it); default config leaves it False; the init INFO line is present (caplog).
7. Stand-in INFO once per symbol per day (two `_provisional_standins(log=True)` calls → one INFO, one DEBUG; new day → again).
8. (E) TOM: no "NOT re-entered" WARNING when today's override entry row exists.

## Run (these files only; the main session runs the full suite tonight — NEVER start it yourself)
`python3 -m pytest tests/test_orb_name_dedup_parity_20261207.py tests/test_orb_wrapper_family_from_name_20261204.py
tests/test_orb_correlation.py tests/test_orb_standin_requires_bt_row_20261204.py tests/test_orb_dedup_slot_memory_20261124.py
tests/test_tom_sleeve_entry_override_20261204.py -q -p no:cacheprovider --ignore=tests/integration` → all green.
Then `python3 -c "import study_orb_correlation_filter as B; print(B.symbol_family('AMDD'), B.symbol_super_group('AMDD'))"`
→ `name:amd None` (the real name file; prints the parity you built).

## Rules
Sonnet, ≤ 60 calls. No `git commit`/`git stash`, no service restart (stopped for the night), no orders, no writes to
`data/*.db`, `logs/*`, `orb.yaml`, `config.yaml`, `.env`, crontab. Never print secrets. Files you may edit:
`trading/orb_correlation.py`, `trading/orb_engine.py` (the dedup config read + `_provisional_standins` ONLY),
`study_orb_correlation_filter.py`, `orb.yaml.template`, `scripts/tom_sleeve.py` (E only), the new test file, and a
"Result (2026-12-07)" section appended to THIS file. Docstrings on every changed function. Return ≤ 150 words: files + line
numbers, failed-before / passed-after, Run-set total, the one-liner output, anything not done, guesses marked.

## Result (2026-12-07)
Implemented A-E. Name-derived super-group default OFF (`set_name_super_group` / `name_super_group_on` in trading/orb_correlation.py); engine reads `dedup.name_super_group` + init INFO; BT module imports the static lists from live and falls back to the live helpers; stand-in INFO once per symbol per day (`_standin_skip_logged`, cleared in `_reset_daily_locked`); TOM `_unreentered_entries` skips symbols with a today `entry` row (INFO "satisfied by today's entry") and the call now re-reads the ledger.
* Static lists verified identical before deleting the BT copies.
* 12/07 replay: default keeps 7 (not 8 — only 7 distinct families/static groups exist): MUD ANTQ NVDS AMDD RAMZ SKDD BTCZ; NVDQ/NVD drop by the STATIC lev_short (NVDS); switch ON keeps only MUD among lev-shorts. BT loop shape == live.
* tests/test_orb_wrapper_family_from_name_20261204.py `names` fixture now sets `_NAME_SUPER_GROUP` True (those tests pin the switch-ON rule).
* Run set: 98 passed. One-liner: `name:amd None`.
