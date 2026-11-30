"""E11 supplementary tables (read-only, train side only): per-rung metric tables with metrics as rows, horizon buckets per rung,
quarter and year tables for both splits, per-client DL against GBM for every rung, and the R4 seed spread.
Reuses the frozen loader and scorer of scripts/e11_dl_v2.py (class Rep); no definition, test or threshold is changed.

Usage: .venv/Scripts/python.exe -I scripts/e11_extra_tables.py --pulled <e11 dir> --e9 <e9_1 dir> --out <md> --json-out <json>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e11_dl_v2", HERE / "e11_dl_v2.py")
E = importlib.util.module_from_spec(spec)
sys.modules["e11_dl_v2"] = E
spec.loader.exec_module(E)


def f2(x):
    return "n/a" if x is None else f"{x:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pulled", type=Path, required=True)
    ap.add_argument("--e9", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--json-out", type=Path, required=True)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    R = E.Rep(a.pulled, a.e9)
    assert set(R.origins) == set(E.SELECT), "not every selection origin has a reference file"
    splits = {"old validation": E.OLD_VAL, "selection": R.origins}
    md, res = [], {}

    # 1. metrics as rows, variants as columns, one table per model and split
    for kind in E.MODELS:
        cols = [("GBM", "GBM"), ("Blend", "BLEND")] + [(r, f"{kind}|{r}") for r in E.RUNGS]
        for sname, orgs in splits.items():
            rows = []
            for scope in ["Full", "Other 45 clients", "Top 10 pooled", "Rest (not top 10, not Client 0)"] + \
                         [f"Client {c}" for c in R.top] + ["Client 18 WH177", "Client 18 other warehouses", "Client 0 (labels not trusted)"]:
                tail = scope.split()[-1]
                c = int(tail) if scope.startswith("Client ") and tail.isdigit() else None
                name = scope + (f" ({R.share[c]:.1f}%)" if c in R.share else "")
                aggs = [R.agg(v, orgs, R.scopes[scope]) if R.has(v, orgs) else None for _, v in cols]
                for m in ("vn1", "mae", "bias"):
                    if m != "vn1" and scope not in ("Full", "Other 45 clients", "Top 10 pooled", "Client 18 WH177", "Client 18 other warehouses"):
                        continue
                    rows.append([f"{name} {m.upper() if m != 'bias' else 'bias'}"] + [f2(x[m]) if x else "n/a" for x in aggs])
                res[f"rows|{kind}|{sname}|{scope}"] = {lab: x for (lab, _), x in zip(cols, aggs)}
            md.append(f"\n### {kind}, {sname} ({len(orgs)} origins)\n\nPercent of actual revenue, per origin then averaged. VN1 = MAE + |bias|.\n\n" +
                      E.md_table(["Metric"] + [lab for lab, _ in cols], rows))

    # 2. horizon buckets per rung, full scope
    for sname, orgs in splits.items():
        rows = []
        for b_, hcols in E.BUCKETS.items():
            row = [b_]
            for v in ["GBM", "BLEND"] + [f"{k}|{r}" for k in E.MODELS for r in E.RUNGS]:
                x = R.agg(v, orgs, R.scopes["Full"], hcols)
                res[f"bucket|{sname}|{b_}|{v}"] = x
                row.append(f2(x["vn1"]) if x else "n/a")
            rows.append(row)
        hdr = ["Bucket", "GBM", "Blend"] + [f"{'MTCN' if k == 'moderntcn' else 'TX'} {r}" for k in E.MODELS for r in E.RUNGS]
        md.append(f"\n### Full VN1 by horizon bucket, {sname}\n\n" + E.md_table(hdr, rows))

    # 3. quarters and years for both splits (key variants)
    key = ["GBM", "BLEND"] + [f"{k}|{r}" for k in E.MODELS for r in ("R0", "R1b", "R3")]
    for sname, orgs in splits.items():
        for label, keyfn, namefn in (("quarter", lambda d: (d.year, d.quarter), lambda p: f"{p[0]}Q{p[1]}"),
                                     ("year", lambda d: d.year, lambda p: str(p))):
            groups = {}
            for o in orgs:
                for p in sorted({keyfn(d) for d in R.cells(o)}):
                    groups.setdefault(p, []).append(o)
            rows = []
            for p, os_ in sorted(groups.items()):
                wm = lambda o, p=p: np.array([keyfn(d) == p for d in R.cells(o)])
                partial = sum(1 for o in os_ if wm(o).sum() < E.H)
                for sc in ("Full", "Other 45 clients"):
                    row = [namefn(p), sc, f"{len(os_)}" + (" (<3)" if len(os_) < 3 else ""), partial]
                    for v in key:
                        x = R.agg(v, os_, R.scopes[sc], None, wm)
                        res[f"{label}|{sname}|{namefn(p)}|{sc}|{v}"] = x
                        row.append(f"{x['vn1']:.1f} / {x['mae']:.1f} / {x['bias']:+.1f}" if x else "n/a")
                    rows.append(row)
            hdr = ["Period", "Scope", "Origins", "Partial"] + [v.replace("moderntcn|", "MTCN ").replace("timexer|", "TX ") for v in key]
            md.append(f"\n### By target calendar {label}, {sname}\n\nCell: VN1 / MAE / bias. Partial counts origins whose 13-week horizon only partly falls in the period.\n\n" +
                      E.md_table(hdr, rows))

    # 4. per-client DL minus GBM and DL minus blend, every rung, selection (clients with at least 0.5 percent revenue)
    rows = []
    for c in np.unique(R.client):
        if R.revc[c] < 0.005 * R.revc.sum():
            continue
        sc = R.client == c
        g, b = R.agg("GBM", R.origins, sc), R.agg("BLEND", R.origins, sc)
        if not (g and b):
            continue
        row = [f"Client {c}" + (" (untrusted)" if c == 0 else ""), f"{100 * R.revc[c] / R.revc.sum():.1f}%", f"{g['vn1']:.1f} ({g['bias']:+.1f})", f"{b['vn1']:.1f} ({b['bias']:+.1f})"]
        for k in E.MODELS:
            for r in ("R0", "R1b", "R3"):
                x = R.agg(f"{k}|{r}", R.origins, sc)
                res[f"client|{c}|{k}|{r}"] = x
                row.append(f"{x['vn1'] - g['vn1']:+.1f} ({x['bias']:+.1f})")
        res[f"client|{c}|GBM"], res[f"client|{c}|BLEND"] = g, b
        rows.append(row)
    rows.sort(key=lambda r: -float(r[1][:-1]))
    md.append("\n### Per client, selection (29 origins): DL minus GBM VN1, DL bias in brackets\n\nClients with at least 0.5 percent of revenue up to week 130, sorted by share.\n\n" +
              E.md_table(["Client", "Share", "GBM VN1 (bias)", "Blend VN1 (bias)"] + [f"{'MTCN' if k == 'moderntcn' else 'TX'} {r}" for k in E.MODELS for r in ("R0", "R1b", "R3")], rows))

    # 5. R4 per-seed spread on the subset (empirical single-seed noise)
    sub = E.SUBSET
    rows = []
    for arm in E.ARMS:
        per = [R.agg(f"{arm}|R4|s{s}", sub, R.scopes["Full"]) for s in (0, 1, 2) if R.has(f"{arm}|R4|s{s}", sub)]
        v = [x["vn1"] for x in per]
        res[f"r4seed|{arm}"] = v
        rows.append([arm, len(v), ", ".join(f"{x:.2f}" for x in v), f"{max(v) - min(v):.2f}", f"{np.std(v, ddof=1):.2f}"])
    md.append("\n### Rung 4 seed spread (subset origins 66, 79, 92, 105, 118; full VN1)\n\n" + E.md_table(["Arm", "Seeds", "Per seed", "Range (pp)", "SD (pp)"], rows))

    # 6. ladder on the subset, seed 0 (to compare with the R4 arms on the same origins)
    rows = []
    for v in ["GBM", "BLEND"] + [f"{k}|{r}" for k in E.MODELS for r in E.RUNGS] + [f"{arm}|R4|s0" for arm in E.ARMS]:
        x, y = R.agg(v, sub, R.scopes["Full"]), R.agg(v, sub, R.scopes["Other 45 clients"])
        res[f"subset|{v}"] = {"full": x, "other45": y}
        rows.append([v, f2(x["vn1"]), f2(x["mae"]), f2(x["bias"]), f2(y["vn1"])])
    md.append("\n### Subset origins (66, 79, 92, 105, 118), seed 0\n\n" + E.md_table(["Variant", "Full VN1", "Full MAE", "Full bias", "Other 45 VN1"], rows))

    a.out.write_text("\n".join(md) + "\n", encoding="utf-8")
    a.json_out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(f"Đã ghi {a.out} và {a.json_out}")


if __name__ == "__main__":
    main()
