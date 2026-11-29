"""Render Markdown tables for reports/2026-11-29_e6_drift_adaptation.md from pulled Kaggle outputs."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
D = Path(__file__).resolve().parents[1] / "kaggle_e6_drift"
res = json.loads((D / "pulled-final/e6_final/final_results.json").read_text())
sel = json.loads((D / "pulled-select/e6_select/select_results.json").read_text())
q = pd.read_csv(D / "pulled-final/e6_final/quarter_raw.csv")
co = pd.read_csv(D / "pulled-final/e6_final/client_origin.csv")
SC = [("full", "Full VN1"), ("client0", "Client 0 VN1"), ("other45", "Other 45 clients VN1"), ("C18", "Client 18 VN1"),
      ("WH177", "WH177 VN1"), ("C14", "Client 14 VN1")]
SPLITS = {"Old split": ("old_val", "old_test"), "New split": ("selection", "confirmation")}
NAMES = {"old_val": "validation", "old_test": "test", "selection": "selection", "confirmation": "confirmation"}


def cell(r, sc, k="vn1"):
    return f"{r[sc][k]:.2f}" if sc in r else "n/a"


def pair_table(exp):
    for split, parts in SPLITS.items():
        print(f"\n{split}\n\n| Metric | " + " | ".join(f"{NAMES[p]} Before | {NAMES[p]} After" for p in parts) + " |")
        print("| --- | " + " | ".join("---: | ---:" for _ in parts) + " |")
        rows = [(f"{lab}", sc, "vn1") for sc, lab in SC] + [("Full signed bias (pp)", "full", "bias"), ("Full MAE (pp)", "full", "mae")]
        for lab, sc, k in rows:
            cs = []
            for p in parts:
                b, a = res["control"][p], res[exp]["after"][p]
                cs += [cell(b, sc, k), cell(a, sc, k)]
            print(f"| {lab} | " + " | ".join(cs) + " |")


def quarter_table(exp):
    for split, parts in SPLITS.items():
        print(f"\n{split}, full scope, all origins of both partitions pooled by target quarter\n")
        print("| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |\n| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |")
        sub = q[(q.scope == "full") & q.partition.isin(parts)]
        keyb = sub[sub.arm == "before"].drop_duplicates(["partition", "origin", "quarter"])
        keya = sub[sub.exp == exp]
        for quarter in sorted(keyb.quarter.unique()):
            b, a = keyb[keyb.quarter == quarter], keya[keya.quarter == quarter]
            n = b.origin.nunique() if False else len(b)
            print(f"| {quarter} | {n} | {int(b.partial.sum())} | {'<3 origins' if n < 3 else ''} | {b.mae.mean():.2f} | {a.mae.mean():.2f} | {b.vn1.mean():.2f} | {a.vn1.mean():.2f} |")


def client_table(exp):
    print("\nPer-client VN1 change on confirmation (After minus Before, mean over origins; 3 largest gains and 3 largest losses)\n")
    p = co[co.partition == "confirmation"]
    b = p[p.arm == "before"].groupby("client").vn1.mean()
    a = p[p.exp == exp].groupby("client").vn1.mean()
    d = (a - b).dropna().sort_values()
    sel_ = pd.concat([d.head(3), d.tail(3)])
    print("| Client | Before | After | Delta |\n| ---: | ---: | ---: | ---: |")
    for c, v in sel_.items():
        print(f"| {int(c)} | {b[c]:.2f} | {a[c]:.2f} | {v:+.2f} |")
    print(f"\nClients improved: {(d < 0).sum()} of {len(d)}.")


print("SELECTION STAGE")
for e in ("e61", "e62"):
    print(e, sel["chosen"][e])
    print("| Variant | Selection full VN1 | Old validation full VN1 | Selection bias | Selection other 45 |\n| --- | ---: | ---: | ---: | ---: |")
    c = sel["control"]
    print(f"| Control | {c['selection']['full']['vn1']:.2f} | {c['old_val']['full']['vn1']:.2f} | {c['selection']['full']['bias']:+.2f} | {c['selection']['other45']['vn1']:.2f} |")
    for v, r in sel[e].items():
        print(f"| {v} | {r['selection']['full']['vn1']:.2f} | {r['old_val']['full']['vn1']:.2f} | {r['selection']['full']['bias']:+.2f} | {r['selection']['other45']['vn1']:.2f} |")
for e in ("e61", "e62"):
    print(f"\n##### {e} RESULTS")
    pair_table(e)
    quarter_table(e)
    client_table(e)
    print("fired group-origin mean (confirmation):", res[e]["after"]["confirmation"]["fired_group_origin_mean"])
