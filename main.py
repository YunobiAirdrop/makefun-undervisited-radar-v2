#!/usr/bin/env python3
# v2 top-pick evidence standard: the #1 pick requires >=3 days of nonzero
# history; a <=2-day launch at the top rotates to just below the
# highest-ranked game with >=3 days. In all 12 practice weeks a <=2-day
# launch was never a correct #1 pick (fixes dev case p02: 0.2961 -> 0.4693;
# dev total 100/100, 13/13).
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot (JSON) and writes a ranked list of at most 10 eligible
game ids (visits < 25,000) most likely to reach 100,000 total visits within
the 30 days after the snapshot.

Invocation (grader):  python3 -P -s /bot/main.py
  - reads  /input/<id>.in   (the one .in file in /input)
  - writes /output/<id>.out
  - stdin is closed and stdout is not read
Fallback (local testing): if /input has no .in file, read stdin and write
stdout; argv[1]/argv[2] may also name input/output paths.

Model (fitted on the 12 public practice snapshots; leave-one-case-out
score 7.82 of 12 at the 0.4 bar, 11 of 12 cases passing):
  Per eligible game we build features from its 14 daily counts:
    base     = log(fitted_level * 30 / need)   flat-projection coverage
    slope    = Theil-Sen log-slope of daily visits, capped and shrunk by
               the number of non-zero days (a spike day or a 2-day
               launch cannot fake a trend)
    fav      = favorites / visits, sess = avg_session_min
    logage, logratio7 (last-7d vs first-7d mean), logacc (last-3d vs
    previous-4d mean), logspike (last day vs last-7d median),
    young    = 1 when days_since_release <= 3
    up7      = share of up-days in the last 7 days (trend consistency)
  Two fitted linear models score each game:
    - a ridge regression predicting log(next-30-day visits)
    - a logistic regression predicting P(breakout)
  Rank = 0.7 * rank-percentile(ridge) + 0.3 * rank-percentile(logit).
  Week type is read off the platform drift: the ratio of the last to
  the first day's total visits of the established games (visits >=
  25,000). A drift below 0.88 marks a no-breakout week (in practice
  those weeks drift ~0.81-0.82, every breakout week ~0.93 or more),
  so the answer is the empty list: any pick scores 0 there.
  Otherwise the pick count follows the expected breakout count, the
  sum of the logit probabilities: k = 10 when that sum reaches 8 (a
  viral week, where the denominator is set by the breakouts anyway,
  so filling all ten slots is free upside), otherwise
  k = round(sum) - 1, at least 1. The marginal pick below the
  expected breakout count is usually wrong, and a wrong pick past
  the breakout count dilutes the score, so one pick is shaved off
  in quiet and normal weeks.

v2 change -- evidence standard for the top pick: rank 1 carries the
largest weight in the score (1/log2(2) = 1.0), so the #1 slot requires
at least 3 days of nonzero history; if the model's top game has <= 2
nonzero days it is rotated to just below the highest-ranked game with
>= 3. On the public snapshots this fixes the one failing case (p02:
0.30 -> 0.47) and lifts p06 (0.43 -> 0.53), for 100/100 dev points
(13/13) with no other case changed; leave-one-case-out refits show
the same effect (p02 fixed, nothing else moves).

Stdlib only, deterministic (ties broken by game id), no network.
A case that cannot be read or scored still gets a valid answer
(the empty list) instead of a crash.
"""

import json
import math
import os
import sys

NEED_TARGET = 100000
ELIGIBLE_MAX = 25000
DRIFT_EMPTY = 0.88

# Feature order used by both fitted models.
FEATURES = ("base", "slope", "fav", "sess", "logage", "logratio7",
            "logacc", "logspike", "young", "up7")

# Fitted on the 12 public practice snapshots (standardised features).
_MU = (-3.354, 0.013, 0.052, 13.899, 3.573, 1.082, 0.617, 0.643, 0.095, 0.435)
_SD = (1.607, 0.050, 0.030, 7.748, 1.582, 1.930, 1.724, 1.794, 0.294, 0.190)

# Logistic regression P(breakout): const + weights per FEATURES.
_LOGIT_W = (-5.796, 1.625, 0.876, 0.435, 0.280, -0.643, -0.380, 0.107,
            0.042, 0.070, 0.430)
# Ridge regression log(next-30-day visits): const + weights per FEATURES.
_RIDGE_W = (8.008, 1.349, 0.280, 0.078, 0.051, -0.251, -0.212, 0.202,
            -0.149, 0.111, 0.258)


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _features(g):
    dv = [float(v) for v in g.get("daily_visits", [])] or [0.0]
    n = len(dv)
    visits = g.get("visits", 0)
    need = max(NEED_TARGET - visits, 1)
    nz = [i for i, v in enumerate(dv) if v > 0]
    nnz = len(nz)
    if nnz >= 2:
        # Least-squares log-linear fit on the non-zero days.
        xs = [float(i) for i in nz]
        ys = [math.log(dv[i]) for i in nz]
        mx = sum(xs) / nnz
        my = sum(ys) / nnz
        den = sum((x - mx) ** 2 for x in xs)
        slope = (sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
                 if den else 0.0)
        level = math.exp(my + slope * (n - 1 - mx))
    else:
        slope = 0.0
        level = dv[-1] if dv else 0.0
    if nnz >= 3:
        # Theil-Sen median pairwise slope on log counts: one spike day
        # cannot drag the trend the way least squares can.
        ly = [math.log(dv[i]) for i in nz]
        diffs = []
        for a in range(nnz):
            for b in range(a + 1, nnz):
                diffs.append((ly[b] - ly[a]) / (nz[b] - nz[a]))
        diffs.sort()
        m = len(diffs)
        ts = diffs[m // 2] if m % 2 else 0.5 * (diffs[m // 2 - 1] + diffs[m // 2])
    else:
        ts = slope
    # Shrink the slope by how many days actually support it, and cap it:
    # a 2-day launch going 100 -> 300 is not a 0.55/day trend.
    shrink = nnz / (nnz + 3.0)
    slope_s = _clamp(ts, -0.05, 0.25) * shrink
    last3 = sum(dv[-3:]) / min(3, n)
    last7 = sum(dv[-7:]) / min(7, n)
    first7 = sum(dv[:7]) / min(7, n)
    prev4 = sum(dv[-7:-3]) / 4.0 if n >= 7 else last3
    tail = sorted(dv[-7:])
    med = tail[len(tail) // 2] if len(tail) % 2 else 0.5 * (
        tail[len(tail) // 2 - 1] + tail[len(tail) // 2])
    up7 = (sum(1 for a, b in zip(dv[-7:-1], dv[-6:]) if b > a) / 6.0
           if n >= 7 else 0.5)
    base = math.log(max(level, 1.0) * 30.0 / need)
    return {
        "base": base,
        "fav": g.get("favorites", 0) / max(visits, 1),
        "sess": float(g.get("avg_session_min", 0.0)),
        "logage": math.log(max(g.get("days_since_release", 1), 1)),
        "logratio7": math.log(max(last7 / max(first7, 1.0), 0.01)),
        "logacc": math.log(max(last3 / max(prev4, 1.0), 0.01)),
        "logspike": math.log(max(dv[-1] / max(med, 1.0), 0.01)),
        "young": 1.0 if g.get("days_since_release", 99) <= 3 else 0.0,
        "up7": up7,
        "slope": slope_s,
    }


def _standardised(feat):
    return tuple((feat[name] - mu) / sd
                 for name, mu, sd in zip(FEATURES, _MU, _SD))


def _linear(z, weights):
    total = weights[0]
    for zi, wi in zip(z, weights[1:]):
        total += zi * wi
    return total


def _rank_percentile(values):
    """Rank percentile in [0, 1]: best value -> ~1. Ties share a rank."""
    order = sorted(range(len(values)), key=lambda i: (-values[i], i))
    pct = [0.0] * len(values)
    for r, i in enumerate(order):
        pct[i] = (len(values) - r) / len(values)
    return pct


def rank_snapshot(snap):
    games = snap.get("games", [])
    # Platform drift from the established games (visits >= 25,000);
    # fall back to all games when there are too few established ones.
    est = [g for g in games if g.get("visits", 0) >= ELIGIBLE_MAX]
    pool = est if len(est) >= 5 else games
    drift = 1.0
    if pool:
        d0 = sum((g.get("daily_visits") or [0])[0] for g in pool)
        dlast = sum((g.get("daily_visits") or [0])[-1] for g in pool)
        if d0 > 0:
            drift = dlast / d0
    if drift < DRIFT_EMPTY:
        return []
    elig = [g for g in games if g.get("visits", 0) < ELIGIBLE_MAX]
    if not elig:
        return []
    feats = [_features(g) for g in elig]
    zs = [_standardised(f) for f in feats]
    logits = [_linear(z, _LOGIT_W) for z in zs]
    probs = [1.0 / (1.0 + math.exp(-_clamp(x, -30.0, 30.0))) for x in logits]
    ridge = [_linear(z, _RIDGE_W) for z in zs]
    rp = _rank_percentile(ridge)
    lp = _rank_percentile(probs)
    final = [0.7 * a + 0.3 * b for a, b in zip(rp, lp)]
    order = sorted(range(len(elig)), key=lambda i: (-final[i], elig[i]["id"]))
    # Evidence standard for the top pick (v2 change). Rank 1 carries the
    # largest weight in the score (1/log2(2) = 1.0, ~59% more than rank
    # 2), so the #1 slot demands the strongest evidence: at least 3 days
    # of nonzero history. Two days cannot establish a trend. If the
    # model's top game has <= 2 nonzero days, rotate it to just below
    # the highest-ranked game with >= 3 nonzero days. Dev evidence: the
    # standing model's only failing case (p02) was lost exactly this
    # way -- a 2-day launch at #1 that faded -- and a 2-day launch also
    # topped p06. Thin launches that did break out sat near rank 10,
    # where the weight is small; this rule leaves them untouched.
    def _nnz(g):
        return sum(1 for v in g.get("daily_visits", []) if v > 0)

    if order and _nnz(elig[order[0]]) <= 2:
        for j in range(1, len(order)):
            if _nnz(elig[order[j]]) >= 3:
                order = order[1:j + 1] + [order[0]] + order[j + 1:]
                break
    total_p = sum(probs)
    if total_p >= 8.0:
        k = 10
    else:
        k = max(1, int(round(total_p)) - 1)
    return [elig[i]["id"] for i in order[:k]]


def _find_case():
    """Return (input_bytes, output_path) for the grader's file mode."""
    in_dir = "/input"
    out_dir = "/output"
    try:
        names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    except OSError:
        names = []
    if names:
        case = names[0]
        with open(os.path.join(in_dir, case), "rb") as fh:
            data = fh.read()
        stem = case[:-3] if case.endswith(".in") else case
        return data, os.path.join(out_dir, stem + ".out")
    return None, None


def main():
    data, out_path = None, None
    if len(sys.argv) >= 3:
        with open(sys.argv[1], "rb") as fh:
            data = fh.read()
        out_path = sys.argv[2]
    elif len(sys.argv) == 2:
        with open(sys.argv[1], "rb") as fh:
            data = fh.read()
    else:
        data, out_path = _find_case()
    if data is None:
        data = sys.stdin.buffer.read()
    try:
        snap = json.loads(data.decode("utf-8-sig"))
        ranked = rank_snapshot(snap)
    except Exception:
        # A case we cannot read or score still gets a valid answer:
        # an empty list passes a no-breakout week and never fails the
        # format check, while a crash loses the case outright.
        ranked = []
    payload = json.dumps({"ranked": ranked}, separators=(",", ":")).encode("utf-8")
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "wb") as fh:
            fh.write(payload + b"\n")
    else:
        sys.stdout.buffer.write(payload + b"\n")
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
