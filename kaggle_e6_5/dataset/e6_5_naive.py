"""E6.5 naive forecast replacing the group blend for Client 18 and Client 14, on saved group-blend forecasts.

No model is trained. Reuses the loaders, blend, scorer and BOCPD detector of e6_34_drift.py / e6_drift_adaptation.py (copied unchanged).
Stages (VN1_E6_STAGE):
  select - opens origin files up to 118 and cuts the label matrix to weeks < 131, so no holdout label is readable.
           Scores all 6 pairs (2 rules x 3 naive variants) on selection and old validation.
  final  - scores the variant chosen per rule once on all four partitions (the single confirmation look).
Every value used at origin t comes from target weeks < t; asserted in code and covered by selftest().
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e6_34_drift as d  # noqa: E402
import e6_drift_adaptation as e6  # noqa: E402
from e6_drift_adaptation import H, PARTITIONS, REPRO, CLIENT0_TRUST_FROM, score, blend, load_inputs  # noqa: E402

SEL_WEEKS = d.SEL_WEEKS
SELECTION_TOLERANCE_PP = 0.5

# ---- Pre-registered (see reports/2026-11-29_e6_5_naive_on_drift.md)
VARIANTS = {"N1": ("mean", 13), "N2": ("mean", 8), "N3": ("median", 13)}
RULES = ("R-always", "R-drift")
# R-drift detector per target client: E6.4 settings, no new tuning. Client 18 warehouses use V3, Client 14 uses V2.
DETECTOR = {18: d.E64_VARIANTS["V3"], 14: d.E64_VARIANTS["V2"]}
TARGET_CLIENTS = (18, 14)
SCOPES = ("full", "other45", "client0", "nontarget43", "C18", "WH177", "C18x", "C14", "target")


def naive_forecast(R, t, stat, k):
    """Constant forecast per series: mean or median of the last k known weeks (weeks < t), all H horizons."""
    assert 0 < k <= t
    hist = R[:, t - k:t]
    assert hist.shape[1] == k
    v = hist.mean(1) if stat == "mean" else np.median(hist, axis=1)
    return np.repeat(v[:, None], H, axis=1)


def apply_rule(pred, R, t, use, stat, k):
    out = pred.copy()
    if use.any():
        out[use] = naive_forecast(R, t, stat, k)[use]
    assert np.array_equal(out[~use], pred[~use])
    return out


def selftest():
    d.selftest()
    rng = np.random.default_rng(7)
    n, T, t = 6, 60, 40
    R = rng.uniform(0, 10, (n, T)); R2 = R.copy(); R2[:, t:] = 1e9
    for stat, k in VARIANTS.values():
        a, b = naive_forecast(R, t, stat, k), naive_forecast(R2, t, stat, k)
        assert np.array_equal(a, b), "naive reads weeks >= t"
        assert np.allclose(a[:, 0], (R[:, t - k:t].mean(1) if stat == "mean" else np.median(R[:, t - k:t], 1)))
        assert (a == a[:, :1]).all()
    pred = rng.uniform(0, 5, (n, H)); use = np.array([1, 0, 1, 0, 0, 0], bool)
    out = apply_rule(pred, R, t, use, "mean", 8)
    assert np.array_equal(out[~use], pred[~use]) and not np.array_equal(out[use], pred[use])
    print("selftest e6_5 ok: naive uses weeks < t only, non-target series untouched", flush=True)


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
    gclient = np.array([int(client[np.flatnonzero(gid == g)[0]]) for g in range(G)])
    glabel = {g: (f"C18-WH{int(wh[np.flatnonzero(gid == g)[0]])}" if gclient[g] == 18 else f"C{gclient[g]}") for g in range(G)}
    ext_weeks = pd.date_range(weeks[0], periods=len(weeks) + H, freq="W-MON")
    mondays = pd.date_range(weeks[0] - pd.Timedelta(weeks=20), weeks[-1] + pd.Timedelta(weeks=30), freq="W-MON")
    q_size = pd.Series(mondays.to_period("Q").astype(str)).value_counts().to_dict()
    tmask = np.isin(client, TARGET_CLIENTS)
    static = {"C18": client == 18, "WH177": (client == 18) & (wh == 177), "C18x": (client == 18) & (wh != 177),
              "C14": client == 14, "target": tmask}

    pred, actual, valid, c0 = {}, {}, {}, {}
    for o in origins:
        with np.load(Path(baseline_dir) / f"o{o}.npz") as s:
            pred[o] = blend(s, weights)
            actual[o] = s["actual"].astype(np.float64)
            valid[o] = s["valid"].astype(bool)
            c0[o] = s["client0"].astype(bool)
        assert np.allclose(actual[o], R[:, o:o + H], atol=1e-2)
    assert not c0[origins[-1]][tmask].any(), "target clients overlap Client 0"

    def scope_masks(o):
        m = {"full": np.ones(n, bool), "other45": ~c0[o], "nontarget43": ~c0[o] & ~tmask, **static}
        if o >= CLIENT0_TRUST_FROM:
            m["client0"] = c0[o]
        return m

    alarm_cache = {}

    def alarm(o):
        """Boolean alarm per group at origin o (target groups only; other groups False). Weeks < o only."""
        if o not in alarm_cache:
            a = np.zeros(G, bool)
            for c in TARGET_CLIENTS:
                gs = np.flatnonzero(gclient == c)
                cfg = DETECTOR[c]
                a[gs] = d.e64_signal(Rg[gs], o, cfg["hazard"], cfg["m"], cfg["thr"])[0]
            alarm_cache[o] = a
        return alarm_cache[o]

    def adjust(rule, variant, o):
        p = pred[o]
        if variant is None:
            return p, np.zeros(n, bool)
        stat, k = VARIANTS[variant]
        use = tmask.copy() if rule == "R-always" else alarm(o)[gid] & tmask
        return apply_rule(p, R, o, use, stat, k), use

    def score_origin(rule, variant, o, with_quarter=False, with_client=False):
        p, use = adjust(rule, variant, o)
        rec = {"origin": o}
        for key, m in (("naive_share_C18", static["C18"]), ("naive_share_WH177", static["WH177"]), ("naive_share_C14", static["C14"])):
            rec[key] = float(use[m].mean())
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

    def summarize(rule, variant, part, **kw):
        recs, quarter, cl = [], [], []
        for o in PARTITIONS[part]:
            if o not in pred:
                continue
            r, e = score_origin(rule, variant, o, **kw)
            recs.append(r); quarter += e["quarter"]; cl += e["client"]
        res = {}
        for sn in SCOPES:
            vals = [r[sn] for r in recs if sn in r]
            if vals:
                res[sn] = {k: float(np.mean([v[k] for v in vals])) for k in ("mae", "bias", "vn1")}
                res[sn]["origins"] = len(vals)
        for key in ("naive_share_C18", "naive_share_WH177", "naive_share_C14"):
            res[key] = float(np.mean([r[key] for r in recs]))
        return res, quarter, cl

    results = {"stage": stage, "origins_loaded": origins, "labels": {str(g): l for g, l in glabel.items()}}
    parts = ["selection", "old_val"] if stage == "select" else ["selection", "old_val", "confirmation", "old_test"]
    results["control"] = {}
    for part in parts:
        results["control"][part], _, _ = summarize("R-always", None, part)
        got = results["control"][part]["full"]["vn1"]
        assert abs(got - REPRO[part]) < 0.01, (part, got, REPRO[part])
    print("control reproduces published full VN1 on", parts, flush=True)

    def pick(rule):
        ctrl = results["control"]
        pool_variants = list(VARIANTS)
        cands = [v for v in pool_variants
                 if results[rule][v]["selection"]["target"]["vn1"] < ctrl["selection"]["target"]["vn1"]
                 and results[rule][v]["old_val"]["target"]["vn1"] <= ctrl["old_val"]["target"]["vn1"]]
        pool = cands or pool_variants
        best = min(results[rule][v]["selection"]["target"]["vn1"] for v in pool)
        chosen = [v for v in pool_variants if v in pool and results[rule][v]["selection"]["target"]["vn1"] <= best + SELECTION_TOLERANCE_PP][0]
        return {"variant": chosen, "passed_selection_gate": bool(cands), "candidates": cands}

    if stage == "select":
        c = results["control"]
        print("control target selection/old_val", round(c["selection"]["target"]["vn1"], 3), round(c["old_val"]["target"]["vn1"], 3), flush=True)
        chosen = {}
        for rule in RULES:
            results[rule] = {v: {p: summarize(rule, v, p)[0] for p in parts} for v in VARIANTS}
            chosen[rule] = pick(rule)
            for v in VARIANTS:
                r = results[rule][v]
                print(rule, v, "target VN1", {p: round(r[p]["target"]["vn1"], 3) for p in parts}, "full",
                      {p: round(r[p]["full"]["vn1"], 3) for p in parts},
                      "naive share C18/C14 (sel)", round(r["selection"]["naive_share_C18"], 2), round(r["selection"]["naive_share_C14"], 2), flush=True)
            for p in parts:   # non-target clients must be unchanged
                for v in VARIANTS:
                    assert abs(results[rule][v][p]["nontarget43"]["vn1"] - results["control"][p]["nontarget43"]["vn1"]) < 1e-9
        results["chosen"] = chosen
        (out / "select_results.json").write_text(json.dumps(results, indent=1))
        print("CHOSEN", json.dumps(chosen), flush=True)
        return

    cfg = json.loads(os.environ["VN1_E6_CHOICE"])
    # reproduction check of the E6.4 detector on the confirmation origins (no forecast scored here)
    conf = [o for o in PARTITIONS["confirmation"] if o in pred]
    results["detector_first_alarm"] = {}
    for name, lab in (("WH177 (V3)", "C18-WH177"), ("Client 14 (V2)", "C14")):
        gs = [g for g in range(G) if glabel[g] == lab][0]
        first = [o for o in conf if alarm(o)[gs]]
        print("detector repro", name, "first alarm origin", first[0] if first else None, flush=True)
        results["detector_first_alarm"][name] = first[0] if first else None
    assert results["detector_first_alarm"]["WH177 (V3)"] == 146 and results["detector_first_alarm"]["Client 14 (V2)"] == 154, \
        "detector does not reproduce E6.4 Stage A holdout"
    q_rows, c_rows = [], []
    for rule in RULES:
        v = cfg[rule]
        results[rule] = {"variant": v, "after": {}}
        for part in parts:
            results[rule]["after"][part], q, cl = summarize(rule, v, part, with_quarter=True, with_client=True)
            q_rows += [{"rule": rule, "arm": "after", "partition": part, **r} for r in q]
            c_rows += [{"rule": rule, "arm": "after", "partition": part, **r} for r in cl]
            assert abs(results[rule]["after"][part]["nontarget43"]["vn1"] - results["control"][part]["nontarget43"]["vn1"]) < 1e-9
    for part in parts:
        _, q, cl = summarize("R-always", None, part, with_quarter=True, with_client=True)
        q_rows += [{"rule": "control", "arm": "before", "partition": part, **r} for r in q]
        c_rows += [{"rule": "control", "arm": "before", "partition": part, **r} for r in cl]
    pd.DataFrame(q_rows).to_csv(out / "quarter_raw.csv", index=False)
    pd.DataFrame(c_rows).to_csv(out / "client_origin.csv", index=False)
    (out / "final_results.json").write_text(json.dumps(results, indent=1))
    print("final scored once for", cfg, flush=True)
    for rule in RULES:
        for part in parts:
            print(rule, part, "target before", round(results["control"][part]["target"]["vn1"], 3),
                  "after", round(results[rule]["after"][part]["target"]["vn1"], 3),
                  "full before", round(results["control"][part]["full"]["vn1"], 3),
                  "after", round(results[rule]["after"][part]["full"]["vn1"], 3), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        selftest()
    else:
        run(os.environ["VN1_E6_STAGE"], os.environ["VN1_SOURCE_BUNDLE"], os.environ["VN1_FINAL_BASELINE_DIR"],
            os.environ["VN1_E6_OUT"])
