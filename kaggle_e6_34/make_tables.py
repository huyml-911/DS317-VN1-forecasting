"""Format pulled E6.3/E6.4 outputs as Markdown tables (read-only, no scoring)."""
import json, sys
import numpy as np, pandas as pd

def load(d, sub):
    return json.load(open(f"{d}/{sub}/final_results.json")), pd.read_csv(f"{d}/{sub}/quarter_raw.csv"), pd.read_csv(f"{d}/{sub}/client_origin.csv")

ROWS = [("Full VN1", "full", "vn1"), ("Client 0 VN1", "client0", "vn1"), ("Other 45 clients VN1", "other45", "vn1"),
        ("Client 18 VN1", "C18", "vn1"), ("WH177 VN1", "WH177", "vn1"), ("Client 14 VN1", "C14", "vn1"),
        ("Full signed bias (pp)", "full", "bias"), ("Full MAE (pp)", "full", "mae")]

def f(x): return "n/a" if x is None else f"{x:.2f}"

def before_after(res, exp):
    out = []
    for title, parts in (("old split", ["old_val", "old_test"]), ("new split", ["selection", "confirmation"])):
        names = {"old_val": "validation", "old_test": "test", "selection": "selection", "confirmation": "confirmation"}
        out.append(f"#### Before and After, {title}\n")
        head = "| Metric | " + " | ".join(f"{names[p]} Before | {names[p]} After" for p in parts) + " |"
        out += [head, "| --- | " + " | ".join("---: | ---:" for _ in parts) + " |"]
        for lab, sc, k in ROWS:
            cells = []
            for p in parts:
                b = res["control"][p].get(sc); a = res[exp]["after"][p].get(sc)
                cells += [f(b[k] if b else None), f(a[k] if a else None)]
            out.append(f"| {lab} | " + " | ".join(cells) + " |")
        out.append("")
    return out

def quarterly(q, exp):
    out = []
    for title, parts in (("old split", ["old_val", "old_test"]), ("new split", ["selection", "confirmation"])):
        d = q[(q.scope == "full") & q.partition.isin(parts)]
        out += [f"#### Quarterly, {title} (full scope; each row pools origin-quarter scores of both partitions of that split)\n",
                "| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |", "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |"]
        b = d[d.arm == "before"]; a = d[(d.arm == "after") & (d.exp == exp)]
        for qq in sorted(b.quarter.unique()):
            bb, aa = b[b.quarter == qq], a[a.quarter == qq]
            n = len(bb); part = int(bb.partial.sum())
            out.append(f"| {qq} | {n} | {part} | {'<3 origins' if n < 3 else ''} | {bb.mae.mean():.2f} | {aa.mae.mean():.2f} | {bb.vn1.mean():.2f} | {aa.vn1.mean():.2f} |")
        out.append("")
    return out

def clients(c, exp):
    d = c[c.partition == "confirmation"]
    b = d[d.arm == "before"].groupby("client").vn1.mean(); a = d[(d.arm == "after") & (d.exp == exp)].groupby("client").vn1.mean()
    delta = (a - b).dropna().sort_values()
    sel = pd.concat([delta.head(3), delta.tail(3)])
    out = ["#### Per-client effects\n", "Confirmation, After minus Before, mean over origins (3 largest gains and 3 largest losses).\n",
           "| Client | Before | After | Delta |", "| ---: | ---: | ---: | ---: |"]
    for cl, dv in sel.items():
        out.append(f"| {cl} | {b[cl]:.2f} | {a[cl]:.2f} | {dv:+.2f} |")
    out += ["", f"Clients improved: {(delta < -1e-9).sum()} of {len(delta)}; unchanged: {(delta.abs() <= 1e-9).sum()}.", ""]
    return out

if __name__ == "__main__":
    d = sys.argv[1]
    exp, sub = sys.argv[2], sys.argv[3]
    res, q, c = load(d, sub)
    print("\n".join(before_after(res, exp) + quarterly(q, exp) + clients(c, exp)))
    print("fired group-origin mean:", {p: round(res[exp]["after"][p]["fired_group_origin_mean"], 2) for p in res[exp]["after"]})
    g = {p: {s: (round(res[exp]["after"][p][s]["vn1"] - res["control"][p][s]["vn1"], 2)) for s in ("full", "other45") if s in res[exp]["after"][p]} for p in res[exp]["after"]}
    print("delta", g)
