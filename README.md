# Undervisited Radar v3 — dual growth estimates, spike guard, decline cap, launch level cap, week-scaled duration · 13/13 practice cases · average 0.795

Undervisited Radar ranks Roblox games that are still under 25,000 visits by how likely they are to pass 100,000 visits within the next 30 days. It reads one snapshot of games and writes back a single ranked shortlist of the most promising ids, best first. The program is deterministic, uses only the Python standard library, and needs no network access and no randomness.

## Run

Graded mode: place a snapshot file whose name ends in `.in` inside `/input`, then run:

```
python3 main.py
```

The answer is written as JSON to `/output/<id>.out`, where `<id>` is the input file's name with the `.in` suffix removed (the `/output` directory is created when needed). The answer object has a single key, `ranked`, holding the chosen game ids.

Local development: with no `/input` directory present, the snapshot JSON is read from standard input and the same answer object is written to standard output:

```
python3 main.py < snapshot.json
```

## How it ranks

Each game's daily visit history is padded on the left with zeros to a full fourteen-day window, and the nonzero days of that window drive the model. The current daily level is the median of the last three nonzero days, capped at one and a half times the median of the last seven nonzero days; a game with fewer than three nonzero days uses its latest nonzero day instead.

Growth is estimated twice and the larger estimate wins. One estimate compares the median of the last three nonzero days against the median of the three nonzero days before them and turns that change into a daily rate with a cube root. The other is the least-squares slope of log daily visits against day index across the whole window. The winning rate is floored at zero and capped at 0.18 per day for established games.

Two guards restrain the projection. The spike guard fires when the last three days exceed five times the earlier median: the level is re-based to at most twice that earlier median and growth is capped at 0.03 per day. The decline cap fires when the last three days fall below 0.8 of the three days before them, likewise capping growth at 0.03 so a long-window slope cannot project a recovery the recent days contradict.

Launch games — at most four nonzero days — get extra care. A level above 1,600 visits per day is capped at 1,600 whenever the platform drift is below 1.10, because a big opening in a non-viral week is front-page placement rather than proven momentum. With at most two nonzero days the growth rate is a 0.02 prior (zero if a two-day game already fell on day two); with exactly three nonzero days it is the regression slope floored at zero and capped at 0.10 per day.

Quality blends the favorites share of visits (against a 0.05 reference) with the average session length (against 24 minutes), each term capped at one. The growth phase lasts (6 + 12 × quality) days scaled by the platform drift — the median, over established games, of last-week mean daily visits divided by the previous week's — after which the daily level decays by 0.88 per day out to day 30. Consistency is the share of rising adjacent pairs among the last eight nonzero days. The final score is:

```
score = projection / (100,000 − visits)
```

multiplied by (0.5 + 0.6 × consistency), where the projection is the summed daily level over the 30-day horizon. The drift also shapes the shortlist: below 0.89 the week is a "nothing" week and the list is empty; below 0.99 it is "quiet" (no gate, at most 2 picks); below 1.10 it is "normal" (score gate 0.6, at most 8 picks); otherwise it is "viral" (no gate, at most 10 picks). Games are ordered by score descending, ties broken by ascending game id.

## Test

On the kit's 13 public examples the entry passes 13/13 (dev bar 0.4, ex1 bar 1.0) with an average score of 0.795 (v2: 0.791, v1: 0.686), deterministically, in under 0.01 s per case; no network, no randomness, stdlib only.
