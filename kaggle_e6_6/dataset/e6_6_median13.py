"""E6.6 Client 14 dedicated median13 on saved group-blend forecasts. No model is trained.

Single variant: for Client 14 series only, the blend forecast is replaced by the median of the last 13 known weekly revenues
(weeks < origin), constant over the 13 horizons. All other series are asserted bit-identical to the saved blend.
Scores all four partitions in one run (single variant, no selection step).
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
from e6_drift_adaptation import H, PARTITIONS, REPRO, CLIENT0_TRUST_FROM, score, blend, load_inputs  # noqa: E402

K = 13
TARGET_CLIENT = 14
SCOPES = ("full", "other45", "client0", "rest", "C14")
PARTS = ["selection", "old_val", "confirmation", "old_test"]


def median13(R, t):
    """Constant forecast per series: median of the last 13 known weeks (weeks < t), all H horizons."""
    assert 0 < K <= t
    hist = R[:, t - K:t]
    assert hist.shape[1] == K
    return np.repeat(np.median(hist, axis=1)[:, None], H, axis=1)


def selftest():
    d.selftest()
    rng = np.random.default_rng(7)
    R = rng.uniform(0, 10, (6, 60)); R2 = R.copy(); t = 40; R2[:, t:] = 1e9
    assert np.array_equal(median13(R, t), median13(R2, t)), "median13 reads weeks >= t"
    assert np.allclose(median13(R, t)[:, 0], np.median(R[:, t - K:t], axis=1))
    print("selftest e6_6 ok: median13 uses weeks < t only", flush=True)


def run(source_bundle, baseline_dir, out_dir):
    selftest()
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    weights, R, client, wh, gid, origins, weeks = load_inputs(source_bundle, baseline_dir, 10 ** 6)
    n = len(gid)
    ext_weeks = pd.date_range(weeks[0], periods=len(weeks) + H, freq="W-MON")
    mondays = pd.date_range(weeks[0] - pd.Timedelta(weeks=20), weeks[-1] + pd.Timedelta(weeks=30), freq="W-MON")
    q_size = pd.Series(mondays.to_period("Q").astype(str)).value_counts().to_dict()
    t14 = client == TARGET_CLIENT
    assert t14.sum() > 0
    pred, actual, valid, c0 = {}, {}, {}, {}
    for o in origins:
        with np.load(Path(baseline_dir) / f"o{o}.npz") as s:
            pred[o] = blend(s, weights); actual[o] = s["actual"].astype(np.float64)
            valid[o] = s["valid"].astype(bool); c0[o] = s["client0"].astype(bool)
        assert np.allclose(actual[o], R[:, o:o + H], atol=1e-2)
    assert not c0[origins[-1]][t14].any()

    def masks(o):
        m = {"full": np.ones(n, bool), "other45": ~c0[o], "rest": ~t14, "C14": t14}
        if o >= CLIENT0_TRUST_FROM:
            m["client0"] = c0[o]
        return m

    def forecast(o, after):
        p = pred[o]
        if not after:
            return p
        out_p = p.copy(); out_p[t14] = median13(R, o)[t14]
        assert np.array_equal(out_p[~t14], p[~t14]), "non-Client-14 series changed"
        return out_p

    res = {"origins_loaded": origins}
    qrows = []
    for arm in ("before", "after"):
        res[arm] = {}
        for part in PARTS:
            recs = []
            for o in PARTITIONS[part]:
                p = forecast(o, arm == "after")
                rec = {sn: score(p[m], actual[o][m], valid[o][m]) for sn, m in masks(o).items()}
                recs.append(rec)
                qs = [str(ext_weeks[o + h].to_period("Q")) for h in range(H)]
                for q in sorted(set(qs)):
                    hs = [h for h in range(H) if qs[h] == q]
                    for sn in ("C14", "full"):
                        m = masks(o)[sn]
                        sc = score(p[m][:, hs], actual[o][m][:, hs], valid[o][m][:, hs])
                        if sc:
                            qrows.append({"arm": arm, "partition": part, "origin": o, "quarter": q, "scope": sn,
                                          "weeks": len(hs), "partial": len(hs) < q_size[q], **sc})
            res[arm][part] = {}
            for sn in SCOPES:
                v = [r[sn] for r in recs if sn in r and r[sn]]
                if v:
                    res[arm][part][sn] = {k: float(np.mean([x[k] for x in v])) for k in ("mae", "bias", "vn1")}
                    res[arm][part][sn]["origins"] = len(v)
            if arm == "before":
                got = res[arm][part]["full"]["vn1"]
                assert abs(got - REPRO[part]) < 0.01, (part, got, REPRO[part])
    print("control reproduces published full VN1 on all four partitions", flush=True)
    gate = {}
    for part in PARTS:
        b, a = res["before"][part], res["after"][part]
        assert abs(a["rest"]["vn1"] - b["rest"]["vn1"]) < 1e-9, "non-Client-14 clients changed"
        gate[part] = {"c14_improves": bool(a["C14"]["vn1"] < b["C14"]["vn1"]),
                      "full_not_worse": bool(a["full"]["vn1"] <= b["full"]["vn1"] + 0.01)}
        print(part, "C14 VN1", round(b["C14"]["vn1"], 3), "->", round(a["C14"]["vn1"], 3), "full", round(b["full"]["vn1"], 3), "->",
              round(a["full"]["vn1"], 3), gate[part], flush=True)
    res["gate"] = gate
    res["gate_pass"] = all(v["c14_improves"] and v["full_not_worse"] for v in gate.values())
    print("GATE PASS", res["gate_pass"], flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    pd.DataFrame(qrows).to_csv(out / "quarter_raw.csv", index=False)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        selftest()
    else:
        run(os.environ["VN1_SOURCE_BUNDLE"], os.environ["VN1_FINAL_BASELINE_DIR"], os.environ["VN1_E6_OUT"])
