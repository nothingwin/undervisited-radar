# Undervisited Radar v3: dual-estimate growth projection with spike guard, decline cap, launch level cap and week-scaled duration — 13/13 practice cases pass, avg score 0.795

Ranks the Roblox games under 25,000 visits most likely to pass 100,000 visits
within the next 30 days. Reads one snapshot, writes a ranked shortlist.

## Run

Graded mode (as the grader runs it): the snapshot is the single `*.in` file
under `/input`; the answer is written to `/output/<id>.out`.

```sh
python3 main.py
```

Local dev: with no `/input` directory, it reads a snapshot JSON from stdin and
writes `{"ranked": [...]}` to stdout:

```sh
python3 main.py < snapshot.json
```

## How it ranks

Each eligible game (visits < 25,000) gets a projected 30-day visit total,
compared with what it still needs to reach 100,000
(`score = projection / (100,000 - visits)`):

- **Level** — spike-robust recent level: median of the last 3 nonzero days,
  capped at 1.5x the median of the last 7 nonzero days.
- **Growth** — the larger of two daily-growth estimates: the median ratio of
  the last 3 nonzero days to the 3 before them (cube-rooted), and the
  log-linear regression slope over all nonzero days; floored at 0 and capped
  at 18%/day. Taking the max of a robust ratio and a regression slope keeps
  steady climbers that either estimator alone underrates.
- **Spike guard** — if the last-3 median is more than 5x the median of the
  earlier nonzero days, the jump is treated as a one-off spike: the level is
  re-based to at most 2x the earlier median and growth is capped at 3%/day.
- **Launches** — games with fewer than 4 nonzero days are scored off their own
  trajectory: a 3-day launch uses its regression slope capped at 10%/day; a
  launch with at most 2 days gets a flat 2%/day prior (0 if the last day
  already fell).
- **Staying power** — growth lasts `D = (6 + 12q) * drift` days, where `q`
  averages the favorites-share quality (favorites/visits, ref 0.05) and the
  session-length quality (ref 24 min), and `drift` is the platform drift
  below, so viral weeks stretch growth and quiet weeks shrink it; afterwards
  the daily level decays to 88% per day.
- **Consistency** — the share of up-steps among the last 8 nonzero days scales
  the projection (`0.5 + 0.6 * consistency`).

How many picks are listed depends on the week kind, read off the platform
drift — the median last-7/prev-7 daily-visits ratio of the established games
(>= 25,000 visits): nothing weeks (drift < 0.89) list none; quiet weeks
(drift < 0.99) list the top 2; normal weeks (drift < 1.10) list games scoring
at least 0.6, at most 8; viral weeks list the top 10.

## Test

On the kit's 13 public examples the entry passes 13/13 (dev bar 0.4, ex1 bar
1.0) with an average score of 0.795 (v2: 0.791, v1: 0.686), deterministically, in under
0.01 s per case. No network, no randomness, stdlib only.
