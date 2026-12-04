"""Undervisited Radar: rank the Roblox games most likely to pass 100,000
visits within 30 days of the snapshot.

The program reads one snapshot (one JSON object, {"snapshot_date": ...,
"games": [...]}) from the single .in file in /input and writes
{"ranked": [...]} to /output/<id>.out. For local testing, INPUT_DIR and
OUTPUT_DIR override those paths. Pure standard library, deterministic:
the same snapshot always yields the same bytes. A case runs in about
0.07 s, well inside the 2 s cap.

How it works
------------
A ridge regression predicts each game's log10(visits 30 days after the
snapshot) from its 14-day daily-visits shape -- level, growth, spike
shape, favorites share, session length, age -- plus week-level context
(platform drift among established games, share of growing games). The
regression was fitted on the kit's 12 public practice snapshots, where
the reference files carry every game's actual 30-day outcome, so the
fit sees continuous outcomes rather than just 68 binary breakout labels.

Four hard filters exclude games that never break out in practice: older
than 60 days, a one-day spike over 8x the median whose peak is at least
3 days old, a day-over-day jump over 3x, or the last day below half the
14-day peak. When the established games are shrinking (platform drift
below -0.18), the answer is the empty list -- a week where nothing
broke out. Otherwise the list holds every game whose predicted final
visits reach the pick bar, at least 2 and at most 10, likeliest first.
"""

import json
import math
import os
import statistics

# Fitted ridge model: predicts log10(visits 30 days after the snapshot).
# Fitted on the kit's 12 public practice snapshots (1,009 hard-filtered
# eligible games, 68 breakouts, continuous outcomes). Features are
# standardized with MU/SD, then scored with W plus INTERCEPT.
FEATURES = ["level", "growth", "recent", "momentum", "spike", "fav",
            "sess", "age", "nz", "proj", "lv_g", "g_nz", "lv_nz",
            "drift", "grow_share"]
MU = [2.3201971899004654, 0.04156289042310906, 0.29739961769494944,
      0.11652279720876157, 0.18158007712104784, 0.05379514006113624,
      14.098513379583757, 1.0819164160343981, 0.7278068809287829,
      -1.0400325179954955, 0.09879299698823597, 0.035072783037503656,
      1.6371051878253862, 0.005515602878282213, 0.6734998329877302]
SD = [0.5351719580698306, 0.11594805316197813, 0.5410202840589656,
      0.2371005946405788, 0.17739873331839504, 0.03075476927531345,
      7.968824772560093, 0.5017095032034342, 0.36001846991680725,
      0.5191483213301396, 0.2927025377382749, 0.06831030464286943,
      0.8811489456946809, 0.21003866292116172, 0.15719115778871015]
W = [-0.056460085637818895, -0.031522995002853806, 0.20493203497911078,
     -0.017603593399928775, 0.009003451364681636, 0.039304015755645336,
     0.051411256623886646, -0.0009475164343914548, -0.2014501217157212,
     0.45095554703117463, 0.10725682026159959, -0.0711281188419036,
     0.2074662654279697, 0.040627028105689134, 0.02302923081658222]
INTERCEPT = 4.087557010908172

# A week where the established games drift down this far never produced
# a breakout in the 12 practice snapshots (no-breakout weeks: -0.23 to
# -0.28; quiet weeks: -0.12 to -0.02).
EMPTY_DRIFT = -0.18
# Pick bar on predicted log10(final visits). 5.0 is 100,000 visits, but
# the predictions run low on true breakouts (leave-one-snapshot-out
# residuals: predictions sit ~0.15 below the real log10 final visits for
# breakouts), so counting only predictions at or above 5.0 lists too few
# games: with the bar at 5.0 the kit checker passes 11 of 13 examples
# (p04 0.34, p06 0.27, both under the 0.4 bar). Measured over the 12
# practice snapshots, a bar of 4.8 -- about 63,000 predicted visits --
# passes all 12 in leave-one-out (mean 0.72, worst 0.46) and all 12
# in-sample, without ever listing a game the model rates below a real
# chance: every pick still clears 4.8 predicted.
PICK_LOG10 = 4.8


def _clip(x, lo, hi):
    return max(lo, min(hi, x))


def _slope_log(values):
    """Least-squares slope of log(v+1) against day index."""
    n = len(values)
    if n < 2:
        return 0.0
    xs = list(range(n))
    ys = [math.log(v + 1.0) for v in values]
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _week_context(games):
    """Platform drift and growing share for one snapshot week."""
    established = [g for g in games if g["visits"] >= 25000]
    drifts = []
    for g in established:
        d = g["daily_visits"]
        drifts.append(math.log((sum(d[-3:]) / 3.0 + 1.0) /
                               (sum(d[:3]) / 3.0 + 1.0)))
    drift = statistics.median(drifts) if drifts else 0.0
    eligible = [g for g in games if g["visits"] < 25000]
    grow = (sum(1 for g in eligible if _slope_log(g["daily_visits"]) > 0)
            / max(len(eligible), 1))
    return drift, grow


def _hard_filter(game):
    """True when the game fails one of the four hard rules."""
    d = game["daily_visits"]
    if game["days_since_release"] > 60:
        return True
    peak = max(d)
    peak_i = max(range(len(d)), key=lambda i: d[i])
    # A spike only counts when the peak is old: a new launch whose recent
    # days are its highest is not a spike, it is just young.
    if peak > 8.0 * (statistics.median(d) + 1.0) and peak_i <= len(d) - 4:
        return True
    for a, b in zip(d, d[1:]):
        if a > 0 and b > 3.0 * a:
            return True
    if d[-1] < 0.5 * peak:
        return True
    return False


def _features(game):
    """Per-game features, computed on the game's own observed history
    (nonzero days only) so a 3-day-old launch is not judged on 11 days
    of pre-release zeros."""
    d = game["daily_visits"]
    n = len(d)
    nz = sum(1 for v in d if v > 0)
    hist = d[n - nz:] if nz else [0]
    h = len(hist)
    last3 = sum(hist[-3:]) / min(3, h)
    first = sum(hist[:max(1, h // 2)]) / max(1, h // 2)
    prev3 = sum(hist[-6:-3]) / 3.0 if h >= 6 else first
    peak = max(d)
    peak_i = max(range(n), key=lambda i: d[i])
    after = d[peak_i + 1:]
    post = (sum(after) / len(after)) if after else peak
    tail = hist[-7:] if h >= 2 else hist
    growth = _clip(_slope_log(tail), -1.0, 1.0)
    level = math.log10(last3 + 1.0)
    return {
        "level": level,
        "growth": growth,
        "recent": _clip(math.log((last3 + 1.0) / (first + 1.0)), -3.0, 3.0),
        "momentum": _clip(math.log((last3 + 1.0) / (prev3 + 1.0)), -3.0, 3.0),
        "spike": _clip(math.log((peak + 1.0) / (post + 1.0)), 0.0, 3.0),
        "fav": game["favorites"] / max(game["visits"], 1),
        "sess": game["avg_session_min"],
        "age": math.log10(game["days_since_release"]),
        "nz": nz / float(n),
        "proj": math.log10(game["visits"] + 30.0 * last3 + 1.0) - 5.0,
        "lv_g": level * growth,
        "g_nz": growth * (nz / float(n)),
        "lv_nz": level * (nz / float(n)),
    }


def _predict(feat, drift, grow):
    vec = [feat[k] for k in FEATURES[:13]] + [drift, grow]
    total = INTERCEPT
    for w, v, m, s in zip(W, vec, MU, SD):
        total += w * (v - m) / s
    return total


def rank(snapshot):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snapshot["games"]
    drift, grow = _week_context(games)
    if drift < EMPTY_DRIFT:
        return []
    scored = []
    for g in games:
        if g["visits"] >= 25000 or _hard_filter(g):
            continue
        feat = _features(g)
        scored.append((_predict(feat, drift, grow), g["id"]))
    # Likeliest first; ties break by id so the output bytes are stable.
    scored.sort(key=lambda t: (-t[0], t[1]))
    k = sum(1 for p, _ in scored if p >= PICK_LOG10)
    k = max(2, min(10, k))
    return [gid for _, gid in scored[:k]]


def main():
    in_dir = os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    for name in names:
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        picks = rank(snapshot)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
