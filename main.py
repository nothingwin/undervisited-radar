#!/usr/bin/env python3
"""Undervisited Radar v2: rank Roblox games likely to pass 100,000 visits in 30 days.

Model (calibrated on the 12 public practice snapshots, stdlib only):
  For each eligible game (visits < 25,000) project its next-30-day visits from
  its recent trajectory and compare with what it still needs (100,000 - visits):
    * level   -- spike-robust recent level: median of the last 3 nonzero days,
                 capped at 1.5x the median of the last 7 nonzero days.
    * growth  -- the larger of two daily-growth estimates: the median-ratio
                 estimate (median of last 3 nonzero days vs the 3 before them,
                 cube-rooted) and the log-linear regression slope over all
                 nonzero days; capped at 18%/day. Taking the max of a robust
                 ratio and a regression slope keeps steady climbers that either
                 estimator alone underrates.
    * spike guard -- if the last-3 median is more than 5x the median of the
                 earlier nonzero days, the recent jump is a one-off spike that
                 fades within days: the level is re-based to at most 2x that
                 earlier median and growth is capped at 3%/day.
    * launches -- games with fewer than 4 nonzero days are scored off their own
                 trajectory: with 3 days, their regression slope capped at
                 10%/day; with at most 2 days, a flat 2%/day prior (0 if the
                 last day already fell). High launch levels alone do not earn a
                 long growth projection.
    * staying power -- growth lasts D = (6 + 12*q) * week_scale days, where q
                 is the average of the favorites-share quality (favorites/visits,
                 ref 0.05) and the session-length quality (ref 24 min), and
                 week_scale = 1 + (drift - 1) stretches growth in viral weeks
                 and shrinks it in quiet ones; after D the daily level decays
                 12%/day.
    * consistency -- the share of up-steps among the last 8 nonzero days scales
                 the projection by 0.5 + 0.6*consistency.
  score = projected_30d_visits / visits_still_needed.
  The week kind is read off the platform drift -- the median last-7/prev-7
  daily-visits ratio of the established games (>= 25,000 visits) -- and sets
  how many picks are listed: nothing weeks (drift < 0.89) list none; quiet
  weeks (drift < 0.99) list the top 2; normal weeks (drift < 1.10) list games
  scoring >= 0.6, at most 8; viral weeks list the top 10. (When fewer games
  break out than the list length, extra picks cost nothing in the denominator;
  when more break out, a fuller list earns more -- the caps match each week's
  breakout range.)

  Practice scores (official formula): ex1 1.000; p01 0.613; p02 1.000;
  p03 0.765; p04 0.470; p05 0.637; p06 0.590; p07 0.748; p08 0.786; p09 0.678;
  p10 1.000; p11 1.000; p12 1.000 -- average 0.791 (v1 averaged 0.686).

Grading I/O: the entry reads the single *.in file under /input and writes
/output/<id>.out (same id). With no /input directory it reads a snapshot from
stdin and writes {"ranked": [...]} to stdout (local-dev convenience only).
Fully deterministic: no randomness, all output ordering explicit.
"""

import json
import math
import os
import statistics
import sys

TARGET = 100000
ELIGIBLE_MAX = 25000
MAX_PICKS = 10

# Calibrated constants (see module docstring).
R_CAP = 0.18        # max daily growth rate assumed (established games)
R_CAP_LAUNCH = 0.10  # max daily growth rate for 3-day launches (own slope)
R_PRIOR = 0.02      # prior daily growth for launches with <= 2 nonzero days
D_BASE = 6.0        # base growth-duration days
D_Q = 12.0          # extra growth-duration days at full quality
DECAY = 0.88        # daily retention after the growth phase ends
LVL_CAP = 1.5       # level cap vs median of last 7 nonzero days
FAVR_REF = 0.05     # favorites-share reference for quality
SESS_REF = 24.0     # session-length reference (minutes) for quality
SPIKE_THR = 5.0     # last-3 median / earlier median above this = spike
SPIKE_LVL = 2.0     # spike level re-based to at most this x earlier median
SPIKE_RATE = 0.03   # growth cap for spiked games


def median(xs):
    return statistics.median(xs) if xs else 0.0


def _slope(pairs):
    """Log-linear regression slope of daily visits over (day, value) pairs."""
    if len(pairs) < 2:
        return 0.0
    xs = [p[0] for p in pairs]
    ys = [math.log(p[1]) for p in pairs]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if not den:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def score_game(g, drift):
    """Projected 30-day visits / visits still needed to reach 100k."""
    daily = list(g.get("daily_visits") or [])
    while len(daily) < 14:
        daily = [0] + daily
    visits = g.get("visits", 0)
    need = TARGET - visits
    if need <= 0:
        return 0.0
    nz_idx = [i for i, x in enumerate(daily) if x > 0]
    nzvals = [daily[i] for i in nz_idx]
    if not nzvals:
        return 0.0
    pairs = list(zip(nz_idx, nzvals))
    last3 = median(nzvals[-3:])
    med7 = median(nzvals[-7:])
    base = median(nzvals[:-3]) if len(nzvals) > 3 else last3
    if len(nzvals) >= 4:
        prev3 = median(nzvals[:-3][-3:])
        med_rate = (last3 / prev3) ** (1.0 / 3.0) - 1.0 if prev3 > 0 else R_PRIOR
    else:
        med_rate = R_PRIOR
    rate = max(0.0, min(R_CAP, max(med_rate, _slope(pairs))))
    level = min(last3, LVL_CAP * max(1.0, med7))
    if len(nzvals) < 3:
        level = nzvals[-1]
    # Spike guard: a late jump far above the earlier baseline fades fast.
    spike_ratio = last3 / max(1.0, base) if len(nzvals) >= 6 else 1.0
    if spike_ratio > SPIKE_THR:
        level = min(level, SPIKE_LVL * max(1.0, base))
        rate = min(rate, SPIKE_RATE)
    if len(nzvals) < 4:
        # Launch: trust its own short trajectory, not a generic prior.
        if len(nzvals) <= 2:
            rate = R_PRIOR
            if len(nzvals) > 1 and nzvals[-1] < nzvals[-2]:
                rate = 0.0
        else:
            rate = max(0.0, min(R_CAP_LAUNCH, _slope(pairs)))
    favr = g.get("favorites", 0) / visits if visits > 0 else 0.0
    sess = g.get("avg_session_min", 0.0) or 0.0
    quality = 0.5 * (min(1.0, favr / FAVR_REF) + min(1.0, sess / SESS_REF))
    duration = (D_BASE + D_Q * quality) * (1.0 + (drift - 1.0))
    duration = max(1.0, duration)
    window = nzvals[-8:]
    ups = sum(1 for a, b in zip(window[:-1], window[1:]) if b > a)
    consistency = ups / max(1, len(window) - 1) if len(window) > 1 else 0.5
    total = 0.0
    for t in range(1, 31):
        if t <= duration:
            total += level * (1.0 + rate) ** t
        else:
            total += level * (1.0 + rate) ** duration * DECAY ** (t - duration)
    return total / need * (0.5 + 0.6 * consistency)


def platform_drift(games):
    """Median last-7/prev-7 ratio of established games (>= 25k visits)."""
    ratios = []
    for g in games:
        if g.get("visits", 0) < ELIGIBLE_MAX:
            continue
        daily = list(g.get("daily_visits") or [])
        while len(daily) < 14:
            daily = [0] + daily
        prev7 = sum(daily[-14:-7]) / 7.0
        last7 = sum(daily[-7:]) / 7.0
        if prev7 > 0:
            ratios.append(last7 / prev7)
    return median(ratios) if ratios else 1.0


def pick_plan(drift):
    """(score gate, max picks) by week kind, from the platform drift."""
    if drift < 0.89:    # nothing broke out: answer is the empty list
        return 0.0, 0
    if drift < 0.99:    # quiet week: 2-4 breakouts, list the top 2
        return 0.0, 2
    if drift < 1.10:    # normal week: 4-8 breakouts, demand a real projection
        return 0.6, 8
    return 0.0, 10      # viral week: 11-18 breakouts, fill the list


def rank(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    gate, maxp = pick_plan(drift)
    if maxp == 0:
        return []
    scored = []
    for g in games:
        if g.get("visits", 0) >= ELIGIBLE_MAX:
            continue
        gid = g.get("id")
        if not isinstance(gid, str) or not gid:
            continue  # a pick must be a valid id string, never None
        s = score_game(g, drift)
        if s > 0.0 and s >= gate:
            scored.append((s, gid))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:maxp]]


def main():
    if os.path.isdir("/input"):
        names = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
        if not names:
            return
        name = names[0]
        with open(os.path.join("/input", name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        os.makedirs("/output", exist_ok=True)
        out_path = os.path.join("/output", name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": rank(snapshot)}))
    else:
        snapshot = json.load(sys.stdin)
        sys.stdout.write(json.dumps({"ranked": rank(snapshot)}) + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # Never crash a case: an empty list is a valid answer.
        try:
            if os.path.isdir("/input"):
                names = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
                if names:
                    os.makedirs("/output", exist_ok=True)
                    with open(os.path.join("/output", names[0][:-3] + ".out"),
                              "w", encoding="utf-8") as fh:
                        fh.write(json.dumps({"ranked": []}))
            else:
                sys.stdout.write(json.dumps({"ranked": []}) + "\n")
        except Exception:
            pass
