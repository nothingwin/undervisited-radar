#!/usr/bin/env python3
"""Undervisited Radar: rank Roblox games likely to pass 100,000 visits in 30 days.

Model (calibrated on the 12 public practice snapshots, stdlib only):
  For each eligible game (visits < 25,000) project its next-30-day visits from
  its recent trajectory and compare with what it still needs (100,000 - visits):
    * level   -- spike-robust recent level: median of the last 3 nonzero days,
                 capped at 2x the median of the last 7 nonzero days, so a single
                 spike day (which fades within days) cannot inflate it.
    * growth  -- daily log-growth from the ratio of the median of the last 3
                 nonzero days to the median of the 3 before them (medians, not
                 means, so spikes and launch plateaus do not fake growth),
                 capped at 15%/day. New launches (<4 nonzero days) use a prior
                 5%/day when their last day is not below the previous one.
    * staying power -- growth lasts D = 4 + 12*q days, where q combines the
                 favorites share (favorites/visits, ref 0.08) and the session
                 length (ref 18 min); after D the daily level decays 10%/day.
    * consistency -- the share of up-steps among the last nonzero days scales
                 the projection by 0.7 + 0.6*consistency: steady climbers keep
                 growing, choppy ones do not.
  score = projected_30d_visits / visits_still_needed. Games are ranked by
  score; only games above a gate are listed (at most 10).
  The gate adapts to the week kind, read off the platform drift -- the median
  last-7/prev-7 daily-visits ratio of the established games (>= 25,000 visits):
  viral weeks drift up (~1.2), normal weeks are flat (~1.0), quiet weeks drift
  down (~0.95), nothing-broke-out weeks weaker still (~0.85). In a viral week
  many games legitimately break out, so the gate is low (0.25); in a nothing
  week even strong-looking games do not, so the gate is high (3.0) and the
  answer is usually the empty list. Bands sit at the midpoints between the
  drift clusters seen in the practice data.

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
R_CAP = 0.15        # max daily growth rate assumed
R_PRIOR = 0.05      # prior daily growth for new launches (<4 nonzero days)
D_BASE = 4.0        # base growth-duration days
D_Q = 12.0          # extra growth-duration days at full quality
DECAY = 0.90        # daily retention after the growth phase ends
LVL_CAP = 2.0       # level cap vs median of last 7 nonzero days
FAVR_REF = 0.08     # favorites-share reference for quality
SESS_REF = 18.0     # session-length reference (minutes) for quality


def median(xs):
    return statistics.median(xs) if xs else 0.0


def score_game(g):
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
    favr = g.get("favorites", 0) / visits if visits > 0 else 0.0
    sess = g.get("avg_session_min", 0.0) or 0.0
    quality = min(1.0, favr / FAVR_REF) * min(1.0, sess / SESS_REF)
    duration = D_BASE + D_Q * quality
    if len(nzvals) >= 4:
        last3 = median(nzvals[-3:])
        prev3 = median(nzvals[:-3][-3:])
        gap = nz_idx[-1] - nz_idx[-4]
        growth = (last3 / prev3) ** (1.0 / max(1, gap)) - 1.0 if prev3 > 0 else R_PRIOR
        rate = max(0.0, min(R_CAP, growth))
        level = min(last3, LVL_CAP * max(1.0, median(nzvals[-7:])))
        window = nzvals[-8:]
        ups = sum(1 for a, b in zip(window[:-1], window[1:]) if b > a)
        consistency = ups / max(1, len(window) - 1)
    else:
        # New launch: level is the latest day; growth is a prior unless the
        # last day fell below the previous one (a launch already fading).
        level = nzvals[-1]
        rate = R_PRIOR if len(nzvals) <= 1 or nzvals[-1] >= nzvals[-2] else 0.0
        consistency = 0.5
    total = 0.0
    for t in range(1, 31):
        if t <= duration:
            total += level * (1.0 + rate) ** t
        else:
            total += level * (1.0 + rate) ** duration * DECAY ** (t - duration)
    score = total / need
    return score * (0.7 + 0.6 * consistency)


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


def gate_for(drift):
    """Score gate by week kind (bands at midpoints of the practice clusters)."""
    if drift < 0.89:    # nothing broke out: demand overwhelming evidence
        return 3.0
    if drift < 0.99:    # quiet week: few breakouts
        return 0.9
    if drift < 1.10:    # normal week
        return 0.4
    return 0.25         # viral week: many breakouts, fill the list


def rank(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    gate = gate_for(drift)
    scored = []
    for g in games:
        if g.get("visits", 0) >= ELIGIBLE_MAX:
            continue
        gid = g.get("id")
        if not isinstance(gid, str) or not gid:
            continue  # a pick must be a valid id string, never None
        s = score_game(g)
        if s >= gate:
            scored.append((s, gid))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:MAX_PICKS]]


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
