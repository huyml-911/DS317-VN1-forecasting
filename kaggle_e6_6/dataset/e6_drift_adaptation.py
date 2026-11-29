"""E6.1 adaptive bias correction and E6.2 drift detection plus fallback, on saved group-blend forecasts.

No model is trained. Inputs: saved per-origin blend components (VN1_FINAL_BASELINE_DIR/o<origin>.npz),
the source bundle (VN1_SOURCE_BUNDLE: zip with clean/vn1_long.parquet and mo_hinh/trong_so_tron.json).
Stages (VN1_E6_STAGE):
  select - opens only origins <= 118 (29 selection origins plus the 6 buffer-free earlier files), scores
           all pre-registered variants on selection and old validation, and writes the variant choice.
  final  - scores the chosen variant of each experiment once on all four partitions (the single confirmation look).
Every value used at origin t comes from weeks < t; this is asserted in code and covered by selftest().
"""
from __future__ import annotations

import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

GROUP_NAMES = ("smooth", "erratic", "intermittent", "lumpy", "new")
H = 13
SELECTION_MAX_ORIGIN = 118
PARTITIONS = {
    "old_val": [79, 92, 105, 118],
    "old_test": [131, 144, 157, 170],
    "selection": [66, 68, 70, 72, 74, 76, 78, 79, 81, 83, 85, 87, 89, 91, 92, 94, 96, 98, 100, 102, 104, 105, 107, 109,
                  111, 113, 115, 117, 118],
    "confirmation": [131, 133, 135, 137, 139, 141, 143, 144, 146, 148, 150, 152, 154, 156, 157, 159, 161, 163, 165, 167,
                     169, 170],
}
CLIENT0_TRUST_FROM = 138
REPRO = {"old_val": 58.12, "old_test": 52.14, "selection": 64.05, "confirmation": 50.47}

# Pre-registered variants (fixed before any run; see reports/2026-11-29_e6_drift_adaptation.md).
# E6.1: half-life in target weeks of the exponential recency weights, clip range for the ratio, shrink toward 1.
E61_VARIANTS = {
    "V1": {"halflife": 8.0, "clip": (0.7, 1.4), "shrink": 0.5},
    "V2": {"halflife": 4.0, "clip": (0.7, 1.4), "shrink": 0.5},
    "V3": {"halflife": 8.0, "clip": (0.7, 1.4), "shrink": 1.0},
}
# E6.2: two-sided CUSUM on weekly relative signed bias; k = allowance, h = alarm threshold, both in units of
# the group's mean weekly revenue; window = last 26 known weeks; fallback = median of the last 8 known weeks.
E62_VARIANTS = {
    "V1": {"k": 0.2, "h": 3.0},
    "V2": {"k": 0.2, "h": 1.5},
    "V3": {"k": 0.1, "h": 3.0},
}
CUSUM_WINDOW, CUSUM_MIN_WEEKS, FALLBACK_WEEKS = 26, 8, 8
SELECTION_TOLERANCE_PP = 0.5


def score(pred, actual, valid):
    use = valid.astype(bool)
    den = float(np.where(use, actual, 0.0).sum())
    if den <= 0:
        return None
    err = np.where(use, pred - actual, 0.0)
    mae, bias = float(np.abs(err).sum() / den * 100), float(err.sum() / den * 100)
    return {"mae": mae, "bias": bias, "vn1": mae + abs(bias)}


def blend(saved, weights):
    parts = {"gbm": saved["gbm"].astype(np.float64), "C2": saved["chronos2"].astype(np.float64),
             "naive": saved["naive"].astype(np.float64), "tsb_a0.2": saved["tsb"].astype(np.float64)}
    pred = sum(float(w) * parts[k] for k, w in weights["chung"].items())
    for code, name in enumerate(GROUP_NAMES):
        use = saved["group"] == code
        cand = sum(float(w) * parts[k] for k, w in weights["theo_nhom"][name].items())
        pred[use] = cand[use]
    return pred


# ---------------------------------------------------------------- E6.1 correction (pure function, no lookahead)
def e61_ratios(Sa, Sp, origins, t, halflife, clip, shrink):
    """Per-group multiplicative correction at origin t.

    Sa[o] / Sp[o]: arrays (groups, H) of valid actual / forecast sums of earlier origin o.
    Only cells with target week o + h < t are touched (asserted); recency weight 0.5 ** (age / halflife).
    """
    G = next(iter(Sa.values())).shape[0]
    num, den = np.zeros(G), np.zeros(G)
    for o in origins:
        if o >= t:
            continue
        hmax = min(H, t - o)                      # h < t - o  <=>  o + h < t
        h = np.arange(hmax)
        assert (o + h).max() < t, "lookahead: target week >= origin"
        w = 0.5 ** ((t - 1 - (o + h)) / halflife)
        num += Sa[o][:, :hmax] @ w
        den += Sp[o][:, :hmax] @ w
    ratio = np.where(den > 0, num / np.where(den > 0, den, 1.0), 1.0)
    ratio = np.clip(ratio, clip[0], clip[1])
    return 1.0 + shrink * (ratio - 1.0)


# ---------------------------------------------------------------- E6.2 detector (pure function, no lookahead)
def e62_alarm(Sa, Sp, origins, t, k, h_thr):
    """Boolean alarm per group from a two-sided CUSUM over the last CUSUM_WINDOW known target weeks."""
    G = next(iter(Sa.values())).shape[0]
    origins = sorted(o for o in origins if o < t)
    S_pos, S_neg, n_weeks = np.zeros(G), np.zeros(G), 0
    if not origins:
        return np.zeros(G, dtype=bool)
    weeks = [w for w in range(max(origins[0], t - CUSUM_WINDOW), t)]
    F, A, ok_w = [], [], []
    for w in weeks:
        cands = [o for o in origins if o <= w and w - o < H]
        if not cands:
            continue
        o = cands[-1]                              # latest origin not after the target week: smallest horizon
        assert o + (w - o) == w < t, "lookahead: target week >= origin"
        F.append(Sp[o][:, w - o]); A.append(Sa[o][:, w - o]); ok_w.append(w)
    if len(ok_w) < CUSUM_MIN_WEEKS:
        return np.zeros(G, dtype=bool)
    F, A = np.array(F), np.array(A)               # (weeks, G)
    mean_a = A.mean(axis=0)
    safe = np.where(mean_a > 0, mean_a, 1.0)
    b = np.where(mean_a > 0, (F - A) / safe, 0.0)
    for row in b:
        S_pos = np.maximum(0.0, S_pos + row - k)
        S_neg = np.maximum(0.0, S_neg - row - k)
    return (np.maximum(S_pos, S_neg) > h_thr) & (mean_a > 0)


def fallback_forecast(R, t):
    """Median of the last FALLBACK_WEEKS known weeks (weeks < t), constant over the horizon."""
    assert t >= FALLBACK_WEEKS
    med = np.median(R[:, t - FALLBACK_WEEKS:t], axis=1)
    return np.repeat(med[:, None], H, axis=1)


# ---------------------------------------------------------------- self test (tiny inputs, run before every stage)
def selftest():
    rng = np.random.default_rng(0)
    G, origins, t = 3, [10, 12, 14, 16, 18], 17
    Sa = {o: rng.uniform(1, 5, (G, H)) for o in origins}
    Sp = {o: rng.uniform(1, 5, (G, H)) for o in origins}
    Sa_p = {o: a.copy() for o, a in Sa.items()}
    Sp_p = {o: a.copy() for o, a in Sp.items()}
    for o in origins:                              # poison every cell that is not known at t
        bad = (o + np.arange(H)) >= t
        Sa_p[o][:, bad] = 1e9
        Sp_p[o][:, bad] = 1e9
    a = e61_ratios(Sa, Sp, origins, t, 8.0, (0.7, 1.4), 1.0)
    b = e61_ratios(Sa_p, Sp_p, origins, t, 8.0, (0.7, 1.4), 1.0)
    assert np.allclose(a, b), "E6.1 reads cells at or after the origin"
    # origins at or after t must be ignored
    c = e61_ratios({**Sa_p, 18: Sa_p[18] * 1e6}, {**Sp_p, 18: Sp_p[18]}, origins, t, 8.0, (0.7, 1.4), 1.0)
    assert np.allclose(a, c), "E6.1 reads an origin >= t"
    # detector: needs only weeks < t
    origins2 = list(range(0, 40, 2)); t2 = 37
    Sa2 = {o: rng.uniform(1, 5, (G, H)) for o in origins2}
    Sp2 = {o: Sa2[o] * 1.6 for o in origins2}
    Sa2p = {o: a_.copy() for o, a_ in Sa2.items()}; Sp2p = {o: a_.copy() for o, a_ in Sp2.items()}
    for o in origins2:
        bad = (o + np.arange(H)) >= t2
        Sa2p[o][:, bad] = 1e9; Sp2p[o][:, bad] = -1e9
    x = e62_alarm(Sa2, Sp2, origins2, t2, 0.2, 3.0)
    y = e62_alarm(Sa2p, Sp2p, origins2, t2, 0.2, 3.0)
    assert (x == y).all() and x.all(), "E6.2 detector depends on future cells or misses a constant 60 percent bias"
    z = e62_alarm(Sa2, Sa2, origins2, t2, 0.2, 3.0)
    assert not z.any(), "E6.2 fires on zero bias"
    R = rng.uniform(0, 5, (4, 50)); R2 = R.copy(); R2[:, 30:] = 999.0
    assert np.allclose(fallback_forecast(R, 30), fallback_forecast(R2, 30)), "fallback uses weeks >= t"
    print("selftest ok: no-lookahead checks passed", flush=True)


# ---------------------------------------------------------------- main experiment code
def load_inputs(source_bundle, baseline_dir, max_origin):
    with zipfile.ZipFile(source_bundle) as archive:
        weights = json.loads(archive.read("mo_hinh/trong_so_tron.json"))
        long = pd.read_parquet(io.BytesIO(archive.read("clean/vn1_long.parquet")))
    ids = np.sort(long["unique_id"].unique())
    weeks = pd.DatetimeIndex(sorted(pd.to_datetime(long["week"].unique())))
    meta = long.groupby("unique_id", sort=True).agg(client=("client", "first"), warehouse=("warehouse", "first")).reindex(ids)
    R = (long.pivot(index="unique_id", columns="week", values="revenue").reindex(index=ids, columns=weeks)
         .fillna(0.0).to_numpy(dtype=np.float64))
    client, wh = meta["client"].to_numpy(), meta["warehouse"].to_numpy()
    key = np.where(client == 18, client * 10000 + wh, client * 10000 - 1)
    gid = pd.factorize(key, sort=True)[0]
    files = sorted(int(p.stem[1:]) for p in Path(baseline_dir).glob("o*.npz"))
    origins = [o for o in files if o <= max_origin]
    assert origins and max(origins) <= max_origin
    return weights, R, client, wh, gid, origins, weeks


def run(stage, source_bundle, baseline_dir, out_dir):
    selftest()
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    max_origin = SELECTION_MAX_ORIGIN if stage == "select" else 10 ** 6
    weights, R, client, wh, gid, origins, weeks = load_inputs(source_bundle, baseline_dir, max_origin)
    G = int(gid.max()) + 1
    n = len(gid)
    ext_weeks = pd.date_range(weeks[0], periods=len(weeks) + H, freq="W-MON")
    mondays = pd.date_range(weeks[0] - pd.Timedelta(weeks=20), weeks[-1] + pd.Timedelta(weeks=30), freq="W-MON")
    q_size = pd.Series(mondays.to_period("Q").astype(str)).value_counts().to_dict()
    scopes_static = {"C18": client == 18, "WH177": (client == 18) & (wh == 177), "C14": client == 14}

    pred, actual, valid, c0, Sa, Sp = {}, {}, {}, {}, {}, {}
    for o in origins:
        with np.load(Path(baseline_dir) / f"o{o}.npz") as s:
            pred[o] = blend(s, weights)
            actual[o] = s["actual"].astype(np.float64)
            valid[o] = s["valid"].astype(bool)
            c0[o] = s["client0"].astype(bool)
        assert np.allclose(actual[o], R[:, o:o + H], atol=1e-2)
        va = np.where(valid[o], actual[o], 0.0)
        vp = np.where(valid[o], pred[o], 0.0)
        Sa[o] = np.stack([np.bincount(gid, weights=va[:, h], minlength=G) for h in range(H)], axis=1)
        Sp[o] = np.stack([np.bincount(gid, weights=vp[:, h], minlength=G) for h in range(H)], axis=1)

    def scope_masks(o):
        m = {"full": np.ones(n, bool), "other45": ~c0[o], **scopes_static}
        if o >= CLIENT0_TRUST_FROM:
            m["client0"] = c0[o]
        return m

    def adjust(exp, variant, o):
        p = pred[o]
        if variant is None:
            return p, 0
        if exp == "e61":
            v = E61_VARIANTS[variant]
            c = e61_ratios(Sa, Sp, origins, o, v["halflife"], v["clip"], v["shrink"])
            return p * c[gid][:, None], int((np.abs(c - 1) > 1e-9).sum())
        v = E62_VARIANTS[variant]
        fire = e62_alarm(Sa, Sp, origins, o, v["k"], v["h"])
        q = p.copy()
        rows = fire[gid]
        if rows.any():
            q[rows] = fallback_forecast(R, o)[rows]
        return q, int(fire.sum())

    def score_origin(exp, variant, o, with_quarter=False, with_client=False):
        p, nfire = adjust(exp, variant, o)
        rec = {"origin": o, "fired_groups": nfire}
        for sn, m in scope_masks(o).items():
            sc = score(p[m], actual[o][m], valid[o][m])
            if sc is not None:
                rec[sn] = sc
        extra = {"quarter": [], "client": []}
        if with_quarter:
            qs = [str(ext_weeks[o + h].to_period("Q")) for h in range(H)]
            for q in sorted(set(qs)):
                hs = [h for h in range(H) if qs[h] == q]
                for sn, m in scope_masks(o).items():
                    sc = score(p[m][:, hs], actual[o][m][:, hs], valid[o][m][:, hs])
                    if sc is not None:
                        extra["quarter"].append({"origin": o, "quarter": q, "scope": sn, "weeks": len(hs),
                                                 "partial": len(hs) < q_size[q], **sc})
        if with_client:
            for c in np.unique(client):
                m = client == c
                sc = score(p[m], actual[o][m], valid[o][m])
                if sc is not None:
                    extra["client"].append({"origin": o, "client": int(c), **sc})
        return rec, extra

    def summarize(exp, variant, part, **kw):
        recs, quarter, cl = [], [], []
        for o in PARTITIONS[part]:
            if o not in pred:
                continue
            r, e = score_origin(exp, variant, o, **kw)
            recs.append(r); quarter += e["quarter"]; cl += e["client"]
        res = {}
        for sn in ("full", "other45", "client0", "C18", "WH177", "C14"):
            vals = [r[sn] for r in recs if sn in r]
            if vals:
                res[sn] = {k: float(np.mean([v[k] for v in vals])) for k in ("mae", "bias", "vn1")}
                res[sn]["origins"] = len(vals)
        res["fired_group_origin_mean"] = float(np.mean([r["fired_groups"] for r in recs]))
        res["origin_vn1"] = {r["origin"]: r["full"]["vn1"] for r in recs}
        return res, quarter, cl

    results = {"stage": stage, "origins_loaded": origins}
    parts = ["selection", "old_val"] if stage == "select" else ["selection", "old_val", "confirmation", "old_test"]
    # Control and reproduction check.
    results["control"] = {}
    for part in parts:
        results["control"][part], _, _ = summarize("e61", None, part)
        got = results["control"][part]["full"]["vn1"]
        assert abs(got - REPRO[part]) < 0.01, (part, got, REPRO[part])
    print("control reproduces published full VN1 on", parts, flush=True)

    if stage == "select":
        chosen = {}
        for exp, variants in (("e61", E61_VARIANTS), ("e62", E62_VARIANTS)):
            results[exp] = {}
            for v in variants:
                results[exp][v] = {part: summarize(exp, v, part)[0] for part in parts}
            ctrl = results["control"]
            cands = [v for v in variants if results[exp][v]["selection"]["full"]["vn1"] < ctrl["selection"]["full"]["vn1"]
                     and results[exp][v]["old_val"]["full"]["vn1"] <= ctrl["old_val"]["full"]["vn1"]]
            pool = cands or list(variants)
            best = min(results[exp][v]["selection"]["full"]["vn1"] for v in pool)
            pick = [v for v in variants if v in pool
                    and results[exp][v]["selection"]["full"]["vn1"] <= best + SELECTION_TOLERANCE_PP][0]
            chosen[exp] = {"variant": pick, "passed_selection_gate": bool(cands), "candidates": cands}
        results["chosen"] = chosen
        (out / "select_results.json").write_text(json.dumps(results, indent=1))
        for exp in ("e61", "e62"):
            print(f"== {exp} (selection / old_val full VN1; control "
                  f"{results['control']['selection']['full']['vn1']:.3f} / {results['control']['old_val']['full']['vn1']:.3f})")
            for v, r in results[exp].items():
                print(v, {p: round(r[p]["full"]["vn1"], 3) for p in parts}, "bias",
                      {p: round(r[p]["full"]["bias"], 2) for p in parts},
                      "other45", round(r["selection"]["other45"]["vn1"], 3), "fired", round(r["selection"]["fired_group_origin_mean"], 2))
        print("CHOSEN", json.dumps(chosen), flush=True)
        return

    cfg = json.loads(os.environ["VN1_E6_CHOICE"])
    q_rows, c_rows = [], []
    for exp in ("e61", "e62"):
        v = cfg[exp]
        results[exp] = {"variant": v, "after": {}}
        for part in parts:
            results[exp]["after"][part], q, cl = summarize(exp, v, part, with_quarter=True, with_client=True)
            for r in q:
                q_rows.append({"exp": exp, "arm": "after", "partition": part, **r})
            for r in cl:
                c_rows.append({"exp": exp, "arm": "after", "partition": part, **r})
    for part in parts:
        _, q, cl = summarize("e61", None, part, with_quarter=True, with_client=True)
        q_rows += [{"exp": "control", "arm": "before", "partition": part, **r} for r in q]
        c_rows += [{"exp": "control", "arm": "before", "partition": part, **r} for r in cl]
    pd.DataFrame(q_rows).to_csv(out / "quarter_raw.csv", index=False)
    pd.DataFrame(c_rows).to_csv(out / "client_origin.csv", index=False)
    (out / "final_results.json").write_text(json.dumps(results, indent=1))
    print("final scored once for", cfg, flush=True)
    for exp in ("e61", "e62"):
        for part in parts:
            print(exp, part, "before", round(results["control"][part]["full"]["vn1"], 3), "after",
                  round(results[exp]["after"][part]["full"]["vn1"], 3), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        selftest()
    else:
        run(os.environ["VN1_E6_STAGE"], os.environ["VN1_SOURCE_BUNDLE"], os.environ["VN1_FINAL_BASELINE_DIR"],
            os.environ["VN1_E6_OUT"])
