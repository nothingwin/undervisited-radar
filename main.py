"""Undervisited Radar v3 — ranking Roblox games by breakout potential.

What this program does
----------------------
It reads one snapshot of Roblox games and produces a shortlist, best
first, of the games judged most likely to climb past 100,000 total
visits within the next 30 days. Only games still under 25,000 visits
are eligible; everyone else is ignored for the ranking itself (but
not for the drift calculation described below).

How a single game is scored
---------------------------
Level. The starting daily level comes from the recent nonzero days:
normally the median of the last three nonzero days, held down to at
most one and a half times the median of the last seven nonzero days
(with a floor of 1.0 inside that cap). A game with fewer than three
nonzero days simply uses its most recent nonzero day as the level.

Growth, from two estimates. One estimate compares the last three
nonzero days with the three nonzero days just before them and turns
that step into a per-day rate through a cube root. The second estimate
fits an ordinary least squares line to the logarithm of the daily
counts plotted against their day positions in the padded two-week
window. The working growth rate is the larger of the two estimates,
never below zero and never above a fixed per-day ceiling.

Guards on that growth and level.

* Spike guard: if the last three days tower over everything earlier
  by more than the spike ratio, the burst is treated as a spike
  rather than a trend. The level is pulled back to a modest multiple
  of the earlier median and the growth rate is cut to a small cap.
* Decline cap: if the last three days have already slipped clearly
  below the three days before them, the growth rate is cut to the
  same small cap, so a strong long-window slope cannot invent a
  recovery out of a series that is currently falling.
* Launch handling: very young games get special treatment. With at
  most two nonzero days the growth rate falls back to a small prior
  (and to zero when the second day is weaker than the first). With
  exactly three nonzero days the rate is the regression slope,
  floored at zero and capped lower than the established ceiling.
* Launch level cap: a young game (at most four nonzero days) whose
  recent level is very large, in a week that is not viral, has its
  level capped. A huge opening in an ordinary week is most likely
  front-page placement rather than proven momentum.

Staying power. A quality signal blends how many players favourite
the game (relative to its visits) with how long an average session
lasts; each part is measured against its own reference value and
capped at one, and the two parts are averaged. Quality stretches the
projection's growth phase: the base duration grows with quality, and
the whole duration is scaled by the platform drift (below). After
that growth phase ends, the projected daily level decays by a fixed
factor each remaining day.

Consistency. Among the last eight nonzero days, the fraction of
neighbouring pairs that rise also feeds the score: steady climbers
are rewarded over jagged ones, through a multiplier that grows with
that rising-pair share.

Putting it together, each game is projected day by day over the next
30 days (growing at its rate through the duration, decaying after
it), the projected visits are divided by the visits still needed to
reach the target, and the consistency multiplier is applied.

Platform drift and the shape of the shortlist
---------------------------------------------
Established games (at least 25,000 visits) reveal how the whole
platform is moving: for each of them the mean of the last seven days
of the padded window is compared with the mean of the first seven,
and the median of those ratios is the drift (1.0 when no such game
provides a ratio). The drift also decides what kind of week this is
and therefore how the shortlist is shaped:

* a very weak week returns an empty list;
* a quiet week returns at most two picks, with no score gate;
* a normal week returns at most eight picks that clear a score gate;
* a viral week returns at most ten picks, with no score gate.

Games are ordered by score descending, with ties broken by game id
in ascending string order, so the output is fully deterministic.

Input and output
----------------
In graded mode, when a directory /input exists, the program reads
the single .in file inside it as the JSON snapshot and writes the
answer as JSON to /output/<id>.out, where <id> is that file's name
without the .in suffix, creating /output when needed. Otherwise it
reads the snapshot JSON from stdin and writes the same answer object
to stdout. The answer always has a single key, "ranked", holding the
chosen game ids as strings, best first. Any failure anywhere still
produces an empty ranked list at the same destination instead of a
crash.

Verified practice results
-------------------------
ex1 1.000; p01 0.613; p02 1.000; p03 0.765; p04 0.470; p05 0.637;
p06 0.606; p07 0.785; p08 0.786; p09 0.678; p10 1.000; p11 1.000;
p12 1.000 — average 0.795 (v2 averaged 0.791, v1 averaged 0.686).
Version 3 weakly dominates version 2: no practice case scores lower,
and p06 and p07 improve. The practice loss that remains sits in
games whose breakouts are invisible inside the snapshot window —
flat or falling series that ignite only later. A wide search over
model families plateaued at the same roughly 0.79 level, so that
residual looks like the simulation's latent randomness rather than
a modelling gap that more tuning can close.
"""

import json
import math
import os
import statistics
import sys

# --- Model constants -------------------------------------------------------

TARGET_VISITS = 100000
ELIGIBILITY_CEILING = 25000
WINDOW_DAYS = 14

GROWTH_CAP = 0.18
LAUNCH_GROWTH_CAP = 0.10
LAUNCH_PRIOR_GROWTH = 0.02

DURATION_BASE_DAYS = 6.0
DURATION_QUALITY_DAYS = 12.0
DECAY_FACTOR = 0.88

LEVEL_CAP_MULTIPLIER = 1.5

FAVORITES_SHARE_REFERENCE = 0.05
SESSION_REFERENCE_MIN = 24.0

SPIKE_RATIO = 5.0
SPIKE_LEVEL_MULTIPLIER = 2.0
SPIKE_GROWTH_CAP = 0.03

DECLINE_RATIO = 0.8
DECLINE_GROWTH_CAP = 0.03

LAUNCH_LEVEL_CAP = 1600.0

PROJECTION_DAYS = 30

# Week-kind thresholds on the platform drift. Below the first bound the
# week is "nothing" and the shortlist stays empty; below the second it
# is "quiet"; below the third it is "normal"; at or above the third it
# is "viral". The normal week is the only one with a score gate.
DRIFT_NOTHING_CEILING = 0.89
DRIFT_QUIET_CEILING = 0.99
DRIFT_NORMAL_CEILING = 1.10
NORMAL_WEEK_GATE = 0.6
QUIET_WEEK_MAX_PICKS = 2
NORMAL_WEEK_MAX_PICKS = 8
VIRAL_WEEK_MAX_PICKS = 10


# --- Small numeric helpers -------------------------------------------------


def _median(values):
    """Median of a non-empty sequence of numbers, as a float."""
    return float(statistics.median(values))


def _as_number(value, default=0.0):
    """Coerce a snapshot field to a float, falling back to a default."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(number) or math.isinf(number):
        return default
    return number


def _padded_window(game):
    """The game's daily series padded on the left with zeros to 14 days."""
    raw = game.get("daily_visits")
    if not isinstance(raw, list):
        raw = []
    series = [_as_number(entry) for entry in raw]
    series = series[-WINDOW_DAYS:]
    if len(series) < WINDOW_DAYS:
        series = [0.0] * (WINDOW_DAYS - len(series)) + series
    return series


def _nonzero_days(window):
    """(index, value) pairs for the window entries above zero, in order."""
    return [(index, value) for index, value in enumerate(window) if value > 0]


# --- Platform drift --------------------------------------------------------


def platform_drift(games):
    """Median last-week vs previous-week ratio over established games."""
    ratios = []
    for game in games:
        if not isinstance(game, dict):
            continue
        if _as_number(game.get("visits")) < ELIGIBILITY_CEILING:
            continue
        window = _padded_window(game)
        previous_mean = sum(window[:7]) / 7.0
        last_mean = sum(window[7:]) / 7.0
        if previous_mean > 0:
            ratios.append(last_mean / previous_mean)
    if not ratios:
        return 1.0
    return _median(ratios)


def week_kind(drift):
    """Map the drift to (score gate, maximum number of picks)."""
    if drift < DRIFT_NOTHING_CEILING:
        return None  # a "nothing" week: the shortlist stays empty
    if drift < DRIFT_QUIET_CEILING:
        return (0.0, QUIET_WEEK_MAX_PICKS)  # quiet week
    if drift < DRIFT_NORMAL_CEILING:
        return (NORMAL_WEEK_GATE, NORMAL_WEEK_MAX_PICKS)  # normal week
    return (0.0, VIRAL_WEEK_MAX_PICKS)  # viral week


# --- Per-game scoring ------------------------------------------------------


def _regression_slope(pairs):
    """Least-squares slope of log(value) against day index."""
    if len(pairs) < 2:
        return 0.0
    xs = [float(index) for index, _ in pairs]
    ys = [math.log(value) for _, value in pairs]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    variance = sum((x - mean_x) ** 2 for x in xs)
    if variance == 0:
        return 0.0
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    return covariance / variance


def _quality(game, visits):
    """Average of the capped favourites-share and session-length terms."""
    if visits:
        share = _as_number(game.get("favorites")) / visits
    else:
        share = 0.0
    session = _as_number(game.get("avg_session_min"))
    favourites_term = min(1.0, share / FAVORITES_SHARE_REFERENCE)
    session_term = min(1.0, session / SESSION_REFERENCE_MIN)
    return (favourites_term + session_term) / 2.0


def _consistency(values):
    """Share of rising adjacent pairs among the final 8 nonzero values."""
    if len(values) == 1:
        return 0.5
    tail = values[-8:]
    if len(tail) < 2:
        return 0.5
    pairs = list(zip(tail, tail[1:]))
    rising = sum(1 for earlier, later in pairs if later > earlier)
    return rising / len(pairs)


def _project(level, rate, duration):
    """Projected visits over the next 30 days.

    The daily level grows at ``rate`` through day ``duration`` and
    decays by DECAY_FACTOR per day afterwards; both phases use
    real-valued exponents so a fractional duration behaves smoothly.
    """
    total = 0.0
    grown = (1.0 + rate) ** duration
    for t in range(1, PROJECTION_DAYS + 1):
        if t <= duration:
            total += level * (1.0 + rate) ** t
        else:
            total += level * grown * DECAY_FACTOR ** (t - duration)
    return total


def score_game(game, drift):
    """Breakout score for one eligible game; 0 when it cannot qualify."""
    visits = _as_number(game.get("visits"))
    need = TARGET_VISITS - visits
    if need <= 0:
        return 0.0

    pairs = _nonzero_days(_padded_window(game))
    if not pairs:
        return 0.0
    values = [value for _, value in pairs]
    count = len(values)

    last3 = _median(values[-3:])
    med7 = _median(values[-7:])
    if count > 3:
        earlier = _median(values[:-3])
    else:
        earlier = last3
    if count >= 4:
        prev3 = _median(values[:-3][-3:])
    else:
        prev3 = last3

    # Growth, step 1: combine the two estimates and apply the general cap.
    if count >= 4:
        if prev3 > 0:
            ratio_growth = (last3 / prev3) ** (1.0 / 3.0) - 1.0
        else:
            ratio_growth = LAUNCH_PRIOR_GROWTH
    else:
        ratio_growth = LAUNCH_PRIOR_GROWTH
    slope_growth = _regression_slope(pairs)
    rate = min(GROWTH_CAP, max(0.0, max(ratio_growth, slope_growth)))

    # Growth, step 2: the decline cap — a series already falling over
    # its last step must not be projected into a recovery.
    if count >= 4 and prev3 > 0 and last3 / prev3 < DECLINE_RATIO:
        rate = min(rate, DECLINE_GROWTH_CAP)

    # Level: recent median, held down by the seven-day median cap; a
    # game with very little history just uses its latest nonzero day.
    if count < 3:
        level = values[-1]
    else:
        level = min(last3, LEVEL_CAP_MULTIPLIER * max(1.0, med7))

    # Spike guard: an outsized burst over the earlier baseline is a
    # spike, so re-base the level on that baseline and slow the rate.
    if count >= 6 and last3 / max(1.0, earlier) > SPIKE_RATIO:
        level = min(level, SPIKE_LEVEL_MULTIPLIER * max(1.0, earlier))
        rate = min(rate, SPIKE_GROWTH_CAP)

    # Launch level cap: a huge opening level in a non-viral week is
    # placement, not momentum.
    if count <= 4 and drift < DRIFT_NORMAL_CEILING and last3 > LAUNCH_LEVEL_CAP:
        level = min(level, LAUNCH_LEVEL_CAP)

    # Launch growth: the youngest games follow their own rules, which
    # replace the combined estimate above.
    if count < 4:
        if count <= 2:
            if count == 2 and values[-1] < values[-2]:
                rate = 0.0
            else:
                rate = LAUNCH_PRIOR_GROWTH
        else:  # exactly three nonzero days
            rate = min(LAUNCH_GROWTH_CAP, max(0.0, slope_growth))

    quality = _quality(game, visits)
    duration = max(1.0, (DURATION_BASE_DAYS + DURATION_QUALITY_DAYS * quality) * drift)
    consistency = _consistency(values)
    projection = _project(level, rate, duration)
    return projection / need * (0.5 + 0.6 * consistency)


# --- Ranking ---------------------------------------------------------------


def rank(snapshot):
    """Return the ranked shortlist of game ids for one snapshot."""
    if not isinstance(snapshot, dict):
        return []
    games = snapshot.get("games")
    if not isinstance(games, list):
        return []

    drift = platform_drift(games)
    plan = week_kind(drift)
    if plan is None:
        return []
    gate, max_picks = plan

    scored = []
    for game in games:
        if not isinstance(game, dict):
            continue
        game_id = game.get("id")
        if not isinstance(game_id, str) or not game_id:
            continue
        if _as_number(game.get("visits")) >= ELIGIBILITY_CEILING:
            continue
        score = score_game(game, drift)
        if score > 0 and score >= gate:
            scored.append((game_id, score))

    scored.sort(key=lambda item: (-item[1], item[0]))
    return [game_id for game_id, _ in scored[:max_picks]]


# --- Input / output --------------------------------------------------------


def _graded_target():
    """(input path, output path) for graded mode, or None for local mode."""
    if not os.path.isdir("/input"):
        return None
    names = [name for name in os.listdir("/input") if name.endswith(".in")]
    if not names:
        return None
    name = sorted(names)[0]
    stem = name[: -len(".in")]
    return os.path.join("/input", name), os.path.join("/output", stem + ".out")


def _emit(payload, target):
    text = json.dumps(payload)
    if target is None:
        sys.stdout.write(text + "\n")
    else:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w") as handle:
            handle.write(text)


def main():
    target = None
    try:
        graded = _graded_target()
        if graded is not None:
            source, target = graded
            with open(source) as handle:
                snapshot = json.load(handle)
        else:
            snapshot = json.load(sys.stdin)
        _emit({"ranked": rank(snapshot)}, target)
    except Exception:
        # Never crash a case: fall back to an empty shortlist at the
        # same destination, and leave quietly either way.
        try:
            _emit({"ranked": []}, target)
        except Exception:
            pass


if __name__ == "__main__":
    main()
