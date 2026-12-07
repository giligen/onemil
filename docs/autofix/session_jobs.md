# Session-scheduled jobs (CronCreate, in-memory) — re-arm after any session restart

These jobs live only inside the interactive Claude session (not in crontab, not on disk). They auto-expire 7 days after
creation. After a session restart or on Saturdays, re-create every job below with CronCreate using the exact cron and
prompt, then run CronList and update the "created / expires" lines here. Owner rules: 2026-11-14 "from here, instead of
a cron" (nightly maintenance); 2026-11-16 "monitor telegram during trade hours every 15 min for errors, fix if needed and
report" (trading-hours watch) and "dump all existing monitors to an md file if session restarts" (this file).

Box clock = UTC. ET = UTC−5 (EST, until 2027-03-14).

## 1. GAPSHORT nightly maintenance — id 491e0dda (was 5c10f188, 2b543d5c)
* cron: `7 22 * * 1-5` (22:07 UTC ≈ 17:07 ET, after the 16:35 ET parity and the 16:15 ET score)
* created 2026-11-14 (Sat); 2b543d5c fired through 2026-11-23 and was gone from CronList on 11/24 → re-armed 2026-11-24 05:2x UTC as 5c10f188 (expired after its 12/01 run; the 12/02 check was run by hand 12/03 14:06 UTC) → re-armed 2026-12-03 14:07 UTC as 491e0dda (expires ~2026-12-10; re-arm Saturday 12/05 or as soon as CronList no longer lists it)
* prompt: the text in `docs/autofix/gapshort_autofix_prompt.md` (read today's `[GAPSHORT PARITY]` row and the
  gap_short logs; OK line to `logs/gap_short_autofix.log` or dispatch ONE Sonnet fixer under the allow-list / frozen
  constants in `trading/gap_short_rules.py`; full suite; commit + push; `[GAPSHORT FIX]` Telegram; strategy questions
  go to the owner, never changed)
* fallback when no session is alive: `scripts/gapshort_autofix.sh` (headless `claude -p`), not in crontab by default

## 2. Trading-hours error watch — id 2929de9d (was 54a011fc, ae4a75e5)
* cron: `3,18,33,48 14-21 * * 1-5` (every 15 min 14:03–21:48 UTC = 09:03–16:48 ET; covers the 09:20 pick, 09:25
  locate ledger, 10:30 cover, 10:40 flatten, 16:15 score, 16:35 parity)
* re-armed 2026-11-23 22:2x UTC (Mon, after the 11/16 job fired its last tick at 22:18) → expired after 14:05 UTC 12/01; re-armed 2026-12-01 21:15 UTC as 2929de9d (expires ~2026-12-08; ticks fire late when the session is busy — rescan the uncovered window); re-arm every Saturday together with job 1
* prompt (verbatim):
```
Trading-hours error watch (owner 2026-11-16: "monitor telegram during trade hours every 15 min for errors, fix if
needed and report"). Working dir /home/ec2-user/onemil. Check, for the last 16 minutes only: (1) `journalctl -u
onemil-trader --since "16 minutes ago" --no-pager | grep -E "ERROR|CRITICAL|Traceback"`; (2) every file in logs/*.log
modified in the last 16 minutes (`find logs -name "*.log" -mmin -16`) grepped for "ERROR|CRITICAL" with lines
timestamped inside the window; (3) logs/gap_short_paper.log, logs/gap_short_parity.log, logs/locate_ledger.log,
logs/orb_observer_cron.log for WARNING lines that mean a lost trade (rejected, expired, not submitted, stale,
refusing). If nothing: append one line "<UTC time> OK" to logs/telegram_watch.log and say nothing to the owner (no
message). If something: diagnose from the journal/log context first (read the lines around it, check the broker
state read-only via GET if an order/position is involved; never submit/cancel orders on the LIVE account; cancelling
one of OUR dangling orders on a PAPER account is allowed when the position is flat), then: trivial and safe fix
(classifier/parser/guard, a path, a test) → do it inline with a test, run that test file only, commit + push; engine
or order-path change → write the spec and dispatch one Sonnet agent, review its diff, run the touched test files,
commit + push; strategy or money question → do not change anything, report. Never restart the service during trading
hours. Then report to the owner in ≤ 5 lines: what the error was, root cause, what was changed (commit) or why
nothing was changed, and what to watch next. Also append the summary line to logs/telegram_watch.log. Keep model use
per the user-level cascade policy and end with the Models: line.
```

## Re-arm checklist (Saturday or after a restart)
1. `CronList` — note what is still armed and its expiry.
2. `CronCreate` each missing job with the cron + prompt above (`recurring: true`).
3. Update the "created / expires" lines here, commit.
4. Memory pointer: `project_gapshort_session_maintenance.md` (nightly) and `project_session_jobs_nov2026.md` (this file).

## 3. One-shot: MOM live re-entry — id 00b3ac6f (2026-11-24 14:37 UTC)
* owner 2026-11-24 00:13 ET: "turn back on the sleeve you put down, force it" after the 11/23 drawdown-rail liquidation
* state_live.json re-based (equity_start/peak 10000 → 7058.95, pause cleared), crontab live lines `--equity-start 7059`
* runs `scripts/momentum_sleeve.py --live --submit --skip-fetch --force --equity-start 7059`, reports fills; auto-deletes

## 4. Job history 2026-12-04 .. 2026-12-07
* Watch job re-armed 2026-12-07 21:1x UTC as id 3497f61e (same cron `3,18,33,48 14-21 * * 1-5`, same prompt; expires ~2026-12-14 — re-arm Saturday 12/12).
* GAPSHORT nightly 491e0dda (22:07 UTC weekdays) armed 2026-12-03 — expires ~2026-12-10; re-arm Saturday 12/12 together with the watch.
* One-shots run: 2026-12-04 23:05 UTC post-close (six commits 20fbcf4 ba841d3 872533e 633c5be 59b1e81 464cd1b; full suite 6244); 2026-12-07 21:08 UTC post-close (id a991ea01: ORB name-dedup parity — spec docs/orb_name_dedup_parity_20261207.md).
* Crontab (onemil) 2026-12-07: `scripts/refresh_asset_names.py` moved 22:20 → 21:12 UTC so the 21:30 nightly BT reads today's listings.
