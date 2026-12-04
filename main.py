"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from the single
.in file in the input directory (default /input) and writes
{"ranked": [...]} (at most 10 eligible game ids, likeliest first) to
<id>.out in the output directory (default /output).

Method: a logistic model fitted on the kit's 12 public practice snapshots
(68 breakouts among 1,066 hard-filtered eligible games). Each game gets a
breakout probability from its 14-day daily-visits shape (level, growth,
spike shape, favorites share, session length, age) plus week-level context
(platform drift among established games, share of growing games). Games
that fail a hard filter (age > 60, one-day spike > 8x baseline, an abrupt
day-over-day jump > 3x, or the last day below half the 14-day peak) are
never picked: none of the 68 practice breakouts failed any of them, while
each filter alone removed 200+ games with zero breakouts. When the
established games are shrinking (a week where nothing broke out in all
three practice cases), the answer is the empty list. Otherwise the list
length is the rounded sum of the probabilities (at least 2, at most 10),
since the score's denominator is the larger of the list length and the
number of breakouts. Pure standard library, deterministic: the same
snapshot always yields the same bytes.
"""
import json, math, os, statistics

# Fitted on the 12 public practice snapshots (logistic regression, L2=1).
WEIGHTS = [
    ("log_rec3", 0.42194),
    ("log_last", 0.608754),
    ("log_m14", 0.216514),
    ("log_visits", 0.374794),
    ("slope_nz", 0.545595),
    ("growth", 0.150446),
    ("log_spike", 0.033805),
    ("last_med", 0.384189),
    ("favr_c", 0.417361),
    ("sess_c", 0.51243),
    ("log_age", 0.0556),
    ("nz", -0.167259),
    ("need_ratio", 0.054254),
    ("spike_pos", -0.052549),
    ("young_level", -0.228433),
    ("cv3", 0.629511),
    ("launch", 0.021159),
    ("dod", 0.532655),
    ("lastmx", 0.189004),
    ("rec3_base", 0.119766),
    ("l3slope", -0.374543),
    ("streak", 0.030997),
    ("drift", -0.110747),
    ("log_tot", 0.094367),
    ("pos_share", 0.476137),
    ("n_elig", -0.037969),
    ("est_drift", 0.118338),
    ("est_slope", 0.478504),
]
INTERCEPT = -4.306813
MEANS = {
    "log_rec3": 5.297256,
    "log_last": 5.408966,
    "log_m14": 4.676129,
    "log_visits": 7.599723,
    "slope_nz": 0.030311,
    "growth": 8.377962,
    "log_spike": 0.412901,
    "last_med": 7.667667,
    "favr_c": 0.052734,
    "sess_c": 13.417542,
    "log_age": 2.443614,
    "nz": 9.912758,
    "need_ratio": 45.242965,
    "spike_pos": 0.760139,
    "young_level": 1.914289,
    "cv3": 0.247319,
    "launch": 0.206379,
    "dod": 0.381208,
    "lastmx": 0.833987,
    "rec3_base": 1.231431,
    "l3slope": 0.040126,
    "streak": 0.999062,
    "drift": 0.482359,
    "log_tot": 12.157528,
    "pos_share": 0.197868,
    "n_elig": 194.558161,
    "est_drift": 0.277003,
    "est_slope": 0.002469,
}
SDS = {
    "log_rec3": 1.231881,
    "log_last": 1.233707,
    "log_m14": 1.242508,
    "log_visits": 1.375751,
    "slope_nz": 0.070569,
    "growth": 8.544328,
    "log_spike": 0.338711,
    "last_med": 8.66179,
    "favr_c": 0.028519,
    "sess_c": 6.674684,
    "log_age": 1.142173,
    "nz": 5.042864,
    "need_ratio": 124.217021,
    "spike_pos": 0.299901,
    "young_level": 2.737692,
    "cv3": 0.313436,
    "launch": 0.404706,
    "dod": 0.219842,
    "lastmx": 0.163789,
    "rec3_base": 0.64835,
    "l3slope": 0.155228,
    "streak": 1.1699,
    "drift": 0.484843,
    "log_tot": 0.163051,
    "pos_share": 0.097794,
    "n_elig": 17.456859,
    "est_drift": 0.343539,
    "est_slope": 0.019213,
}


def log_slope(dv):
    xs = []
    ys = []
    for i, v in enumerate(dv):
        if v > 0:
            xs.append(i)
            ys.append(math.log(v))
    if len(xs) < 3:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if not den:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def game_features(g):
    dv = g["daily_visits"]
    n = len(dv)
    nz = [x for x in dv if x > 0]
    med = statistics.median(dv) if dv else 0
    base = statistics.median(nz) if nz else 0
    mx = max(dv) if dv else 0
    rec3 = sum(dv[-3:]) / 3.0 if n >= 3 else (sum(dv) / n if n else 0.0)
    ear = sum(dv[:7]) / 7.0 if n >= 7 else (sum(dv) / n if n else 0.0)
    slope = log_slope(dv)
    last = dv[-1] if dv else 0
    last3 = dv[-3:]
    m3 = sum(last3) / 3.0
    f = {}
    f["log_rec3"] = math.log1p(rec3)
    f["log_last"] = math.log1p(last)
    f["log_m14"] = math.log1p(sum(dv) / max(n, 1))
    f["log_visits"] = math.log1p(g["visits"])
    f["slope_nz"] = slope if len(nz) >= 5 else 0.0
    f["growth"] = min(rec3 / max(ear, 1.0), 20.0)
    spike = mx / max(base, 1.0)
    f["log_spike"] = math.log(spike)
    f["last_med"] = min(last / max(med, 1.0), 20.0)
    f["favr_c"] = min(g["favorites"] / max(g["visits"], 1), 0.12)
    f["sess_c"] = min(g["avg_session_min"], 25.0)
    f["log_age"] = math.log(g["days_since_release"])
    f["nz"] = float(len(nz))
    f["need_ratio"] = (100000 - g["visits"]) / max(rec3 * 30.0, 1.0)
    f["spike_pos"] = (dv.index(mx) / 13.0) if n == 14 else 0.5
    f["young_level"] = f["log_rec3"] if g["days_since_release"] <= 7 else 0.0
    f["cv3"] = (statistics.pstdev(last3) / m3) if m3 > 0 else 0.0
    f["launch"] = 1.0 if len(nz) <= 3 else 0.0
    dod = 1.0
    for a, b in zip(dv, dv[1:]):
        if a > 0 and b > 0:
            dod = max(dod, b / a)
    f["dod"] = math.log(dod)
    f["lastmx"] = (last / mx) if mx else 0.0
    f["rec3_base"] = rec3 / max(base, 1.0)
    l3 = [(i, v) for i, v in enumerate(dv[-3:], start=len(dv) - 3) if v > 0]
    f["l3slope"] = 0.0
    if len(l3) >= 2:
        xs = [i for i, _ in l3]
        ys = [math.log(v) for _, v in l3]
        mx_ = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        den = sum((x - mx_) ** 2 for x in xs)
        if den:
            f["l3slope"] = sum((x - mx_) * (y - my) for x, y in zip(xs, ys)) / den
    streak = 0
    for a, b in zip(reversed(dv[-6:-1]), reversed(dv[-5:])):
        if b > a:
            streak += 1
        else:
            break
    f["streak"] = float(streak)
    return f, spike, dod, (last / mx if mx else 0.0)


def week_features(snap):
    games = snap["games"]
    dmax = max((len(g["daily_visits"]) for g in games), default=0)
    est = [g for g in games if g["days_since_release"] > 60]
    if est:
        tot_e = [sum(g["daily_visits"][d] if d < len(g["daily_visits"]) else 0 for g in est) for d in range(dmax)]
        est_drift = (tot_e[-1] - tot_e[0]) / max(tot_e[0], 1)
        est_slope = statistics.median([log_slope(g["daily_visits"]) for g in est])
    else:
        est_drift = 0.0
        est_slope = 0.0
    tot = [sum(g["daily_visits"][d] if d < len(g["daily_visits"]) else 0 for g in games) for d in range(dmax)]
    elig = [g for g in games if g["visits"] < 25000]
    pos = sum(1 for g in elig if log_slope(g["daily_visits"]) > 0.08) / max(len(elig), 1)
    return {
        "drift": (tot[-1] - tot[0]) / max(tot[0], 1),
        "log_tot": math.log1p(tot[-1]),
        "pos_share": pos,
        "n_elig": float(len(elig)),
        "est_drift": est_drift,
        "est_slope": est_slope,
    }


def hard_ok(g, spike, dod, lastmx):
    return (
        g["days_since_release"] <= 60
        and spike <= 8
        and dod <= 3.0
        and lastmx >= 0.5
    )


def main():
    in_dir = os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("OUTPUT_DIR", "/output")
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not names:
        return
    name = names[0]
    case_id = name[: -len(".in")]
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    wf = week_features(snap)
    scored = []
    for g in snap["games"]:
        if g["visits"] >= 25000:
            continue
        f, spike, dod, lastmx = game_features(g)
        if not hard_ok(g, spike, dod, lastmx):
            continue
        z = INTERCEPT
        for key, w in WEIGHTS:
            v = f[key] if key in f else wf[key]
            z += w * (v - MEANS[key]) / SDS[key]
        z = max(-30.0, min(30.0, z))
        p = 1.0 / (1.0 + math.exp(-z))
        scored.append((p, g["id"]))
    ranked = []
    if not (wf["est_drift"] < -0.05 and wf["est_slope"] < -0.015):
        scored.sort(key=lambda t: (-t[0], t[1]))
        total = sum(p for p, _ in scored)
        k = max(2, min(10, int(round(total))))
        ranked = [gid for _, gid in scored[:k]]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, case_id + ".out"), "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)


if __name__ == "__main__":
    main()
