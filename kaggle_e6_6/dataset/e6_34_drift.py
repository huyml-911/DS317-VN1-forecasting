"""E6.3 selective VN1-optimal correction and E6.4 BOCPD regime detection, on saved group-blend forecasts.

No model is trained. Reuses the loaders, blend and scorer of e6_drift_adaptation.py (E6 code).
Stages (VN1_E6_STAGE):
  select - opens origin files up to 118 and cuts the label matrix to weeks < 131, so no holdout label is readable.
           Scores E6.3 variants and the E6.4 Stage A diagnostic (and Stage B if Stage A passes) on selection and old validation.
  final  - scores the chosen variants once on all four partitions and runs the E6.4 Stage A holdout diagnostic.
Every value used at origin t comes from target weeks < t; asserted in code and covered by selftest().
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e6_drift_adaptation as e6  # noqa: E402
from e6_drift_adaptation import H, PARTITIONS, REPRO, CLIENT0_TRUST_FROM, score, blend, load_inputs  # noqa: E402

SEL_WEEKS = 131                      # selection labels end at week 130 (origin 118 + 12)
SELECTION_TOLERANCE_PP = 0.5
MIN_WEEKS = 8

# ---- Pre-registered variants (see reports/2026-11-29_e6_34_drift.md)
GRID = np.round(np.arange(0.70, 1.4001, 0.05), 2)
E63_VARIANTS = {
    "V1": {"window": 26, "consistency": 0.75},
    "V2": {"window": 13, "consistency": 0.75},
    "V3": {"window": 26, "consistency": 0.60},
}
E64_VARIANTS = {
    "V1": {"hazard": 1 / 50, "m": 4, "thr": 0.5},
    "V2": {"hazard": 1 / 50, "m": 8, "thr": 0.5},
    "V3": {"hazard": 1 / 100, "m": 4, "thr": 0.3},
}
FALLBACK_CLIP = (0.5, 1.5)
NPOST_MIN, NPOST_MAX = 4, 13
STAGE_A_MAX_DELAY = 10               # weeks after the reference change
STAGE_A_MAX_FALSE_RATE = 0.25        # share of origins before the change with an alarm
CP_MIN_SEG, CP_MIN_SHIFT = 13, 1.0   # reference change: best single split, segments >= 13 weeks, shift >= 1 pooled sd
HOLDOUT_CP_START = 110


# ------------------------------------------------------------------ E6.3
def e63_factors(P, A, Sp, Sa, gid, G, origins, t, window, consistency):
    """Per-group factor at origin t. P, A: series-level valid-masked forecast / actual (n, H) per origin."""
    os_ = sorted(o for o in origins if o < t)
    f = np.ones(G)
    signs = []
    for w in range(t - window, t):
        cands = [o for o in os_ if o <= w and w - o < H]
        if not cands:
            continue
        o = cands[-1]
        assert w < t and o + (w - o) == w
        signs.append(Sp[o][:, w - o] - Sa[o][:, w - o])
    if len(signs) < MIN_WEEKS:
        return f
    E = np.array(signs)
    frac = np.maximum((E > 0).mean(0), (E < 0).mean(0))
    ok = frac >= consistency
    cp_, ca_ = [], []
    for o in os_:
        hs = [h for h in range(H) if t - window <= o + h < t]
        if not hs:
            continue
        assert max(o + h for h in hs) < t, "lookahead: target week >= origin"
        cp_.append(P[o][:, hs]); ca_.append(A[o][:, hs])
    PP, AA = np.hstack(cp_), np.hstack(ca_)
    den = np.bincount(gid, weights=AA.sum(1), minlength=G)

    def vn1(c):
        err = c * PP - AA
        sabs = np.bincount(gid, weights=np.abs(err).sum(1), minlength=G)
        ssum = np.bincount(gid, weights=err.sum(1), minlength=G)
        return (sabs + np.abs(ssum)) / np.where(den > 0, den, 1.0)

    best_v = vn1(1.0)
    for c in GRID:
        if abs(c - 1.0) < 1e-9:
            continue
        v = vn1(c)
        better = (v < best_v - 1e-12) & ok & (den > 0)
        f[better] = c
        best_v = np.where(better, v, best_v)
    return f


# ------------------------------------------------------------------ E6.4
def bocpd_posterior(Y, hazard):
    """Adams-MacKay BOCPD, Normal-Gamma prior, Student-t predictive. Y: (G, T). Returns run-length posterior (G, T+1)."""
    G, T = Y.shape
    mu, kappa = np.zeros((G, 1)), np.ones((G, 1))
    alpha, beta = np.ones((G, 1)), np.ones((G, 1))
    rp = np.ones((G, 1))
    for i in range(T):
        x = Y[:, i:i + 1]
        df = 2 * alpha
        s2 = beta * (kappa + 1) / (alpha * kappa)
        logp = gammaln((df + 1) / 2) - gammaln(df / 2) - 0.5 * np.log(df * np.pi * s2) \
            - (df + 1) / 2 * np.log1p((x - mu) ** 2 / (df * s2))
        pred = np.exp(logp)
        growth = rp * pred * (1 - hazard)
        cp = (rp * pred * hazard).sum(1, keepdims=True)
        rp = np.concatenate([cp, growth], axis=1)
        rp /= rp.sum(1, keepdims=True)
        mu_n = (kappa * mu + x) / (kappa + 1)
        beta_n = beta + kappa * (x - mu) ** 2 / (2 * (kappa + 1))
        mu = np.concatenate([np.zeros((G, 1)), mu_n], axis=1)
        kappa = np.concatenate([np.ones((G, 1)), kappa + 1], axis=1)
        alpha = np.concatenate([np.ones((G, 1)), alpha + 0.5], axis=1)
        beta = np.concatenate([np.ones((G, 1)), beta_n], axis=1)
    return rp


def e64_signal(Rg, t, hazard, m, thr):
    """Alarm and MAP run length per group at origin t, from group weekly revenue of weeks < t only."""
    hist = Rg[:, :t]
    assert hist.shape[1] == t
    y = np.log1p(hist)
    sd = y.std(1)
    active = (hist.sum(1) > 0) & (sd > 1e-9) & (t >= 26)
    z = (y - y.mean(1, keepdims=True)) / np.where(sd > 1e-9, sd, 1.0)[:, None]
    rp = bocpd_posterior(z, hazard)
    mass = rp[:, :m + 1].sum(1)
    return (mass >= thr) & active, rp.argmax(1), mass


def e64_factor(Rg, base_level, t, alarm, rhat):
    """Scale the blend to the post-change level: mean actual of the last npost weeks over the blend mean level."""
    G = Rg.shape[0]
    c = np.ones(G)
    for g in np.flatnonzero(alarm):
        npost = int(np.clip(rhat[g], NPOST_MIN, NPOST_MAX))
        L = Rg[g, t - npost:t].mean()
        if base_level[g] > 0:
            c[g] = np.clip(L / base_level[g], *FALLBACK_CLIP)
    return c


def ref_changepoint(Rg_row, start, end):
    """Best single split of log1p weekly revenue over weeks [start, end); None if no split with a shift >= 1 pooled sd."""
    y = np.log1p(Rg_row[start:end])
    n = len(y)
    best = None
    for s in range(CP_MIN_SEG, n - CP_MIN_SEG + 1):
        a, b = y[:s], y[s:]
        sse = ((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, s)
    if best is None:
        return None
    s = best[1]
    a, b = y[:s], y[s:]
    pooled = np.sqrt(best[0] / max(n - 2, 1))
    if pooled <= 1e-9 or abs(b.mean() - a.mean()) / pooled < CP_MIN_SHIFT:
        return None
    return start + s


# ------------------------------------------------------------------ self test
def selftest():
    e6.selftest()
    rng = np.random.default_rng(1)
    n, G, origins, t = 12, 3, [10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34], 35
    gid = np.repeat(np.arange(G), n // G)
    P = {o: rng.uniform(0, 5, (n, H)) for o in origins}
    A = {o: rng.uniform(0, 5, (n, H)) for o in origins}
    def sums(X): return {o: np.stack([np.bincount(gid, weights=X[o][:, h], minlength=G) for h in range(H)], 1) for o in origins}
    Pp = {o: x.copy() for o, x in P.items()}; Ap = {o: x.copy() for o, x in A.items()}
    for o in origins:
        bad = (o + np.arange(H)) >= t
        Pp[o][:, bad] = 1e9; Ap[o][:, bad] = -1e9
    Pp[34] = Pp[34] * 1.0
    a = e63_factors(P, A, sums(P), sums(A), gid, G, origins, t, 26, 0.6)
    b = e63_factors(Pp, Ap, sums(Pp), sums(Ap), gid, G, origins, t, 26, 0.6)
    assert np.allclose(a, b), "E6.3 reads cells at or after the origin"
    # a constant 40 percent overforecast must be corrected, a perfect forecast must not be touched
    Pc = {o: A[o] * 1.4 for o in origins}
    fc = e63_factors(Pc, A, sums(Pc), sums(A), gid, G, origins, t, 26, 0.75)
    assert (fc < 1).all(), fc
    fz = e63_factors(A, A, sums(A), sums(A), gid, G, origins, t, 26, 0.75)
    assert (fz == 1).all(), "E6.3 touches a perfect forecast"
    # BOCPD: future weeks must not change the alarm; a level drop must fire
    Rg = rng.uniform(5, 6, (G, 120)); Rg[:, 80:] *= 0.1
    Rg2 = Rg.copy(); Rg2[:, 100:] = 999.0
    s1 = e64_signal(Rg, 100, 1 / 50, 4, 0.5); s2 = e64_signal(Rg2, 100, 1 / 50, 4, 0.5)
    assert (s1[0] == s2[0]).all() and np.allclose(s1[2], s2[2]), "BOCPD reads weeks >= t"
    s3 = e64_signal(Rg, 85, 1 / 50, 8, 0.5)
    assert s3[0].all(), ("BOCPD misses a 90 percent level drop", s3[2])
    flat = np.full((G, 120), 3.0) + rng.normal(0, 0.01, (G, 120))
    assert not e64_signal(flat, 100, 1 / 50, 4, 0.5)[0].any(), "BOCPD fires on a flat series"
    c1 = e64_factor(Rg, np.full(G, 5.5), 100, np.ones(G, bool), np.full(G, 6))
    c2 = e64_factor(Rg2, np.full(G, 5.5), 100, np.ones(G, bool), np.full(G, 6))
    assert np.allclose(c1, c2) and (c1 == FALLBACK_CLIP[0]).all()
    print("selftest e6_34 ok: no-lookahead checks passed", flush=True)


# ------------------------------------------------------------------ experiment
def run(stage, source_bundle, baseline_dir, out_dir):
    selftest()
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    max_origin = e6.SELECTION_MAX_ORIGIN if stage == "select" else 10 ** 6
    weights, R, client, wh, gid, origins, weeks = load_inputs(source_bundle, baseline_dir, max_origin)
    if stage == "select":
        R = R[:, :SEL_WEEKS].copy()          # structural no-leakage: holdout labels are not in memory
        weeks = weeks[:SEL_WEEKS]
        assert max(origins) + H <= SEL_WEEKS
    T = R.shape[1]
    G = int(gid.max()) + 1
    n = len(gid)
    Rg = np.zeros((G, T)); np.add.at(Rg, gid, R)
    label = {}
    for g in range(G):
        i = int(np.flatnonzero(gid == g)[0])
        label[g] = f"C{int(client[i])}-WH{int(wh[i])}" if client[i] == 18 else f"C{int(client[i])}"
    g_wh177 = next(g for g, l in label.items() if l == "C18-WH177")
    g_c14 = next(g for g, l in label.items() if l == "C14")
    ext_weeks = pd.date_range(weeks[0], periods=len(weeks) + H, freq="W-MON")
    mondays = pd.date_range(weeks[0] - pd.Timedelta(weeks=20), weeks[-1] + pd.Timedelta(weeks=30), freq="W-MON")
    q_size = pd.Series(mondays.to_period("Q").astype(str)).value_counts().to_dict()
    scopes_static = {"C18": client == 18, "WH177": (client == 18) & (wh == 177), "C14": client == 14}

    pred, actual, valid, c0, P, A, Sa, Sp = {}, {}, {}, {}, {}, {}, {}, {}
    for o in origins:
        with np.load(Path(baseline_dir) / f"o{o}.npz") as s:
            pred[o] = blend(s, weights)
            actual[o] = s["actual"].astype(np.float64)
            valid[o] = s["valid"].astype(bool)
            c0[o] = s["client0"].astype(bool)
        assert np.allclose(actual[o], R[:, o:o + H], atol=1e-2)
        P[o] = np.where(valid[o], pred[o], 0.0)
        A[o] = np.where(valid[o], actual[o], 0.0)
        Sa[o] = np.stack([np.bincount(gid, weights=A[o][:, h], minlength=G) for h in range(H)], axis=1)
        Sp[o] = np.stack([np.bincount(gid, weights=P[o][:, h], minlength=G) for h in range(H)], axis=1)

    def scope_masks(o):
        m = {"full": np.ones(n, bool), "other45": ~c0[o], **scopes_static}
        if o >= CLIENT0_TRUST_FROM:
            m["client0"] = c0[o]
        return m

    sig_cache = {}

    def e64_cached(v, o):
        cfg = E64_VARIANTS[v]
        key = (cfg["hazard"], o)
        if key not in sig_cache:
            rp_alarm = e64_signal_full(o, cfg["hazard"])
            sig_cache[key] = rp_alarm
        rp = sig_cache[key]
        mass = rp[0][:, :cfg["m"] + 1].sum(1)
        return (mass >= cfg["thr"]) & rp[1], rp[2]

    def e64_signal_full(o, hazard):
        hist = Rg[:, :o]
        y = np.log1p(hist); sd = y.std(1)
        active = (hist.sum(1) > 0) & (sd > 1e-9) & (o >= 26)
        z = (y - y.mean(1, keepdims=True)) / np.where(sd > 1e-9, sd, 1.0)[:, None]
        rp = bocpd_posterior(z, hazard)
        return rp, active, rp.argmax(1)

    def adjust(exp, variant, o):
        p = pred[o]
        if variant is None:
            return p, 0
        if exp == "e63":
            v = E63_VARIANTS[variant]
            f = e63_factors(P, A, Sp, Sa, gid, G, origins, o, v["window"], v["consistency"])
            return p * f[gid][:, None], int((f != 1).sum())
        alarm, rhat = e64_cached(variant, o)
        base = np.stack([np.bincount(gid, weights=p[:, h], minlength=G) for h in range(H)], 1).mean(1)
        f = e64_factor(Rg, base, o, alarm, rhat)
        return p * f[gid][:, None], int(alarm.sum())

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
        return res, quarter, cl

    def stage_a(era):
        """Diagnostic: alarm per group and origin (uses weeks < origin only); detection of WH177 and Client 14."""
        if era == "selection":
            part_origins = [o for o in PARTITIONS["selection"] if o in pred]; cp_start, cp_end = 0, SEL_WEEKS
        else:
            part_origins = [o for o in PARTITIONS["confirmation"] if o in pred]; cp_start, cp_end = HOLDOUT_CP_START, T
        res = {}
        for v in E64_VARIANTS:
            al = np.array([e64_cached(v, o)[0] for o in part_origins])      # (origins, G)
            rate = al.mean(0)
            r = {"fired_groups_per_origin": float(al.sum(1).mean()), "n_origins": len(part_origins),
                 "group_rate": {label[g]: float(rate[g]) for g in range(G)}, "scopes": {}}
            for name, g in (("WH177", g_wh177), ("C14", g_c14)):
                cp = ref_changepoint(Rg[g], cp_start, cp_end)
                d = {"ref_change_week": None if cp is None else int(cp), "alarm_rate": float(rate[g]),
                     "first_alarm_origin": None, "delay_weeks": None, "false_rate_before": None, "detected": False}
                if cp is not None:
                    after = [(o, al[i, g]) for i, o in enumerate(part_origins) if o > cp]
                    hit = [o for o, a in after if a and o - cp <= STAGE_A_MAX_DELAY]
                    before = [al[i, g] for i, o in enumerate(part_origins) if o <= cp]
                    first = [o for o, a in after if a]
                    d["first_alarm_origin"] = int(first[0]) if first else None
                    d["delay_weeks"] = int(first[0] - cp) if first else None
                    d["false_rate_before"] = float(np.mean(before)) if before else 0.0
                    d["detected"] = bool(hit) and (d["false_rate_before"] <= STAGE_A_MAX_FALSE_RATE)
                r["scopes"][name] = d
            res[v] = r
        return res

    results = {"stage": stage, "origins_loaded": origins, "labels": label}
    parts = ["selection", "old_val"] if stage == "select" else ["selection", "old_val", "confirmation", "old_test"]
    results["control"] = {}
    for part in parts:
        results["control"][part], _, _ = summarize("e63", None, part)
        got = results["control"][part]["full"]["vn1"]
        assert abs(got - REPRO[part]) < 0.01, (part, got, REPRO[part])
    print("control reproduces published full VN1 on", parts, flush=True)

    def pick(exp, variants, pool_variants):
        ctrl = results["control"]
        cands = [v for v in pool_variants if results[exp][v]["selection"]["full"]["vn1"] < ctrl["selection"]["full"]["vn1"]
                 and results[exp][v]["old_val"]["full"]["vn1"] <= ctrl["old_val"]["full"]["vn1"]]
        pool = cands or list(pool_variants)
        best = min(results[exp][v]["selection"]["full"]["vn1"] for v in pool)
        chosen = [v for v in pool_variants if v in pool and results[exp][v]["selection"]["full"]["vn1"] <= best + SELECTION_TOLERANCE_PP][0]
        return {"variant": chosen, "passed_selection_gate": bool(cands), "candidates": cands}

    def show(exp, variants):
        c = results["control"]
        print(f"== {exp} control selection/old_val {c['selection']['full']['vn1']:.3f}/{c['old_val']['full']['vn1']:.3f}")
        for v in variants:
            r = results[exp][v]
            print(v, {p: round(r[p]["full"]["vn1"], 3) for p in parts}, "bias", {p: round(r[p]["full"]["bias"], 2) for p in parts},
                  "other45", round(r["selection"]["other45"]["vn1"], 3), "fired", round(r["selection"]["fired_group_origin_mean"], 2), flush=True)

    if stage == "select":
        chosen = {}
        results["e63"] = {v: {p: summarize("e63", v, p)[0] for p in parts} for v in E63_VARIANTS}
        chosen["e63"] = pick("e63", E63_VARIANTS, list(E63_VARIANTS)); show("e63", E63_VARIANTS)
        results["e64_stage_a_selection"] = stage_a("selection")
        for v, r in results["e64_stage_a_selection"].items():
            print("StageA", v, "fired/origin", round(r["fired_groups_per_origin"], 2),
                  {k: (d["ref_change_week"], d["first_alarm_origin"], d["delay_weeks"], d["false_rate_before"], d["detected"]) for k, d in r["scopes"].items()}, flush=True)
        passing = [v for v, r in results["e64_stage_a_selection"].items() if any(d["detected"] for d in r["scopes"].values())]
        results["e64"] = {}
        force = os.environ.get("VN1_E64_FORCE")      # design revision after the holdout Stage A look (confirmation-informed)
        if force:
            passing = [v for v in force.split(",") if v]
            results["e64_forced_variants"] = passing
        if passing:
            for v in passing:
                results["e64"][v] = {p: summarize("e64", v, p)[0] for p in parts}
            chosen["e64"] = pick("e64", E64_VARIANTS, passing); show("e64", passing)
        else:
            chosen["e64"] = {"variant": None, "passed_selection_gate": False, "candidates": [],
                             "note": "Stage A: no variant detected WH177 or Client 14 within the pre-registered delay on selection"}
        results["chosen"] = chosen
        (out / "select_results.json").write_text(json.dumps(results, indent=1))
        print("CHOSEN", json.dumps(chosen), flush=True)
        return

    cfg = json.loads(os.environ["VN1_E6_CHOICE"])
    results["e64_stage_a_selection"] = stage_a("selection")
    results["e64_stage_a_holdout"] = stage_a("holdout")
    for v, r in results["e64_stage_a_holdout"].items():
        print("StageA-holdout", v, "fired/origin", round(r["fired_groups_per_origin"], 2),
              {k: (d["ref_change_week"], d["first_alarm_origin"], d["delay_weeks"], d["false_rate_before"], d["detected"]) for k, d in r["scopes"].items()}, flush=True)
    q_rows, c_rows = [], []
    for exp in ("e63", "e64"):
        v = cfg.get(exp)
        if v is None:
            results[exp] = {"variant": None}
            continue
        results[exp] = {"variant": v, "after": {}}
        for part in parts:
            results[exp]["after"][part], q, cl = summarize(exp, v, part, with_quarter=True, with_client=True)
            q_rows += [{"exp": exp, "arm": "after", "partition": part, **r} for r in q]
            c_rows += [{"exp": exp, "arm": "after", "partition": part, **r} for r in cl]
    for part in parts:
        _, q, cl = summarize("e63", None, part, with_quarter=True, with_client=True)
        q_rows += [{"exp": "control", "arm": "before", "partition": part, **r} for r in q]
        c_rows += [{"exp": "control", "arm": "before", "partition": part, **r} for r in cl]
    pd.DataFrame(q_rows).to_csv(out / "quarter_raw.csv", index=False)
    pd.DataFrame(c_rows).to_csv(out / "client_origin.csv", index=False)
    (out / "final_results.json").write_text(json.dumps(results, indent=1))
    print("final scored once for", cfg, flush=True)
    for exp in ("e63", "e64"):
        if cfg.get(exp):
            for part in parts:
                print(exp, part, "before", round(results["control"][part]["full"]["vn1"], 3),
                      "after", round(results[exp]["after"][part]["full"]["vn1"], 3), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        selftest()
    else:
        run(os.environ["VN1_E6_STAGE"], os.environ["VN1_SOURCE_BUNDLE"], os.environ["VN1_FINAL_BASELINE_DIR"],
            os.environ["VN1_E6_OUT"])
