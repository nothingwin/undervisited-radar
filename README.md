# Undervisited Radar v3 — dual growth estimates, spike guard, decline cap, launch level cap, week-scaled duration — 13/13 practice cases, average 0.795

Undervisited Radar ranks Roblox games that are still under 25,000 visits by how likely they are to pass 100,000 visits within the next 30 days. It reads one snapshot of games and writes back a single ranked shortlist of game ids, best first — no network, no randomness, standard library only, fully deterministic.

## Run

Graded mode: place a snapshot file ending in `.in` in `/input`. The program reads it and writes its answer as JSON to `/output/<id>.out`, where `<id>` is the input file's name without the `.in` suffix (creating `/output` if needed):

```
python3 main.py
```

Local development: with no `/input` directory, the program reads the snapshot JSON from stdin and writes the same `{"ranked": [...]}` answer object to stdout:

```
python3 main.py < snapshot.json
```

Either way, a failure anywhere produces an empty ranked list at the same destination instead of a crash.

## How it ranks

Each game's daily history is padded on the left with zeros to a full 14-day window, and only the nonzero days drive the per-game maths. A game is eligible when it has fewer than 25,000 visits, and the visits it still needs are `100,000 − visits`.

For every eligible game the model builds:

- **Level** — the median of the last 3 nonzero days, capped at 1.5× the median of the last 7 nonzero days; with fewer than 3 nonzero days, simply the last nonzero day.
- **Growth** — two estimates combined by taking their maximum: a ratio estimate (cube root of last-3 median over the preceding-3 median, minus 1) and a regression estimate (least-squares slope of log daily visits against day index). The result is floored at 0 and capped per day.
- **Spike guard** — when the last 3 days exceed 5× the earlier baseline, the level is re-based to at most 2× that baseline and growth is capped at 0.03 per day: a burst is not a trend.
- **Decline cap** — when the last 3 days have already fallen below 0.8× the preceding 3, growth is likewise capped at 0.03 per day, so a strong long-window slope cannot project a recovery out of a falling series.
- **Launch handling** — games with very few nonzero days use a small prior growth rate (zero when a two-day game is already fading), or, with exactly three nonzero days, their regression slope under a lower cap. On top of that, the launch level cap trims the level of a young game (at most 4 nonzero days) with a very large opening level whenever the week is not viral — front-page placement is not proven momentum.
- **Quality and duration** — a quality score averages two capped terms: favourites as a share of visits (reference 0.05) and average session length (reference 24 minutes). The projection grows for a duration of `(6 + 12 × quality)` days, scaled by the platform drift, then decays by 0.88 per day for the rest of the 30-day horizon.
- **Consistency** — the share of rising adjacent pairs among the last 8 nonzero days, feeding a multiplier of `0.5 + 0.6 × consistency`.

The score formula is:

```
score = projection / (100,000 − visits)
```

with the consistency multiplier applied on top, where the projection is the sum of the daily levels over the next 30 days under the growth-then-decay path above.

Established games (25,000 visits or more) set the **platform drift**: the median, over those games, of the last-7-days mean divided by the previous-7-days mean of the padded window (1.0 when no game provides a ratio). The drift scales every duration and decides the week kind. Week kinds at a glance:

- **Nothing** — drift below 0.89: the shortlist is empty, however strong any single game looks.
- **Quiet** — drift below 0.99: at most 2 picks, no score gate.
- **Normal** — drift below 1.10: picks must clear the 0.6 score gate, at most 8 of them.
- **Viral** — drift at or above 1.10: at most 10 picks, no score gate. Only in a viral week does the launch level cap switch off, because a huge opening level can then be genuine momentum.

Picks are ordered by score descending, ties broken by game id ascending.

## Test

On the kit's 13 public examples the entry passes 13/13 (dev bar 0.4, ex1 bar 1.0) with an average score of 0.795 (v2: 0.791, v1: 0.686), deterministically, in under 0.01 s per case. No network, no randomness, stdlib only.
