"""Format pulled E6.6 outputs as Markdown tables (read-only, no scoring)."""
import json
import sys
import pandas as pd

PARTS = [("selection", "selection"), ("old_val", "old val"), ("old_test", "old test"), ("confirmation", "confirmation")]
f = lambda x: "n/a" if x is None else f"{x:.2f}"


def table(res, scope, rows):
    out = ["| Metric | " + " | ".join(f"{n} Before | {n} After" for _, n in PARTS) + " |",
           "| --- | " + " | ".join("---: | ---:" for _ in PARTS) + " |"]
    for lab, sc, k in rows:
        cells = []
        for p, _ in PARTS:
            b, a = res["before"][p].get(sc), res["after"][p].get(sc)
            cells += [f(b[k] if b else None), f(a[k] if a else None)]
        out.append(f"| {lab} | " + " | ".join(cells) + " |")
    return out


def quarterly(q, scope, part):
    d = q[(q.scope == scope) & (q.partition == part)]
    b, a = d[d.arm == "before"], d[d.arm == "after"]
    out = ["| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |", "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |"]
    for qq in sorted(b.quarter.unique()):
        bb, aa = b[b.quarter == qq], a[a.quarter == qq]
        out.append(f"| {qq} | {len(bb)} | {int(bb.partial.sum())} | {'<3 origins' if len(bb) < 3 else ''} | {bb.mae.mean():.2f} | {aa.mae.mean():.2f} | {bb.vn1.mean():.2f} | {aa.vn1.mean():.2f} |")
    return out


if __name__ == "__main__":
    d = sys.argv[1]
    res = json.load(open(f"{d}/results.json")); q = pd.read_csv(f"{d}/quarter_raw.csv")
    print("#### Client 14\n"); print("\n".join(table(res, "C14", [("MAE (pp)", "C14", "mae"), ("Signed bias (pp)", "C14", "bias"), ("VN1 (pp)", "C14", "vn1")])))
    print("\n#### Full VN1 and other clients\n")
    print("\n".join(table(res, "full", [("Full VN1", "full", "vn1"), ("Full MAE", "full", "mae"), ("Full signed bias", "full", "bias"),
                                         ("Clients other than 14 VN1 (unchanged)", "rest", "vn1"), ("Client 0 VN1 (trusted origins only)", "client0", "vn1")])))
    for part in ("selection", "confirmation"):
        for sc, name in (("C14", "Client 14"), ("full", "Full")):
            print(f"\n#### Quarterly {part}, {name}\n"); print("\n".join(quarterly(q, sc, part)))
    print("\ngate", json.dumps(res["gate"]), res["gate_pass"])
