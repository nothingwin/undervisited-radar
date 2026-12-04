# Undervisited Radar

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

Each eligible game gets a projected 30-day visit total, compared with what it
still needs to reach 100,000:

- **Level** — spike-robust recent level: median of the last 3 nonzero days,
  capped at 2x the median of the last 7 nonzero days, so one spike day (which
  fades within days) cannot inflate it.
- **Growth** — daily log-growth from the ratio of the median of the last 3
  nonzero days to the median of the 3 before them, capped at 15%/day. New
  launches (fewer than 4 nonzero days) use a 5%/day prior unless already
  fading.
- **Staying power** — growth lasts `4 + 12q` days, where `q` combines the
  favorites share and the session length; afterwards the daily level decays
  10%/day.
- **Consistency** — the share of up-steps among the last nonzero days scales
  the projection (`0.7 + 0.6 * consistency`).

Only games whose projected/needed ratio clears a gate are listed (at most 10).
The gate adapts to the week kind, read off the platform drift — the median
last-7/prev-7 ratio of the established games: viral weeks (drift ~1.2) get a
low gate (0.25), normal weeks 0.4, quiet weeks 0.9, and weeks where nothing
broke out (drift ~0.85) get 3.0, so the answer is usually the empty list.

## Test

On the kit's 13 public examples the entry passes 13/13 (dev bar 0.4, ex1 bar
1.0), deterministically, in under 0.2 s per case. No network, no randomness,
stdlib only.
