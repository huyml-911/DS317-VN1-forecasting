"""Format pulled E6.5 outputs as Markdown tables (read-only, no scoring)."""
import json
import sys
import pandas as pd

PARTS = [("confirmation", "confirmation"), ("selection", "selection"), ("old_val", "old val"), ("old_test", "old test")]
SCOPE_NAMES = [("C18", "Client 18"), ("WH177", "WH177"), ("C18x", "Client 18 excluding WH177"), ("C14", "Client 14"), ("target", "Target scope (Client 18 + Client 14)")]
f = lambda x: "n/a" if x is None else f"{x:.2f}"


def scope_table(res, rule, scope):
    head = "| Metric | " + " | ".join(f"{n} Before | {n} After" for _, n in PARTS) + " |"
    out = [head, "| --- | " + " | ".join("---: | ---:" for _ in PARTS) + " |"]
    for lab, k in (("MAE (pp)", "mae"), ("Signed bias (pp)", "bias"), ("VN1 (pp)", "vn1")):
        cells = []
        for p, _ in PARTS:
            b, a = res["control"][p].get(scope), res[rule]["after"][p].get(scope)
            cells += [f(b[k] if b else None), f(a[k] if a else None)]
        out.append(f"| {lab} | " + " | ".join(cells) + " |")
    return out


def effect_table(res, rule):
    head = "| Metric | " + " | ".join(f"{n} Before | {n} After" for _, n in PARTS) + " |"
    out = [head, "| --- | " + " | ".join("---: | ---:" for _ in PARTS) + " |"]
    for lab, sc, k in (("Full VN1", "full", "vn1"), ("Full MAE", "full", "mae"), ("Full signed bias", "full", "bias"),
                       ("Other 45 clients VN1 (includes Clients 14 and 18)", "other45", "vn1"),
                       ("Non-target 43 clients VN1", "nontarget43", "vn1"), ("Client 0 VN1", "client0", "vn1")):
        cells = []
        for p, _ in PARTS:
            b, a = res["control"][p].get(sc), res[rule]["after"][p].get(sc)
            cells += [f(b[k] if b else None), f(a[k] if a else None)]
        out.append(f"| {lab} | " + " | ".join(cells) + " |")
    share = ["Share of series using the naive forecast (mean over origins): " + "; ".join(
        f"{n} " + "/".join(f"{res[rule]['after'][p]['naive_share_' + key]:.2f}" for p, _ in PARTS)
        for key, n in (("C18", "Client 18"), ("WH177", "WH177"), ("C14", "Client 14"))) + " (order: confirmation/selection/old val/old test)."]
    return out + [""] + share


def quarterly(q, rule, scope):
    d = q[(q.scope == scope) & (q.partition == "confirmation")]
    b, a = d[d.rule == "control"], d[d.rule == rule]
    out = ["| Quarter | Origins | Partial | Flag | MAE Before | MAE After | VN1 Before | VN1 After |", "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |"]
    for qq in sorted(b.quarter.unique()):
        bb, aa = b[b.quarter == qq], a[a.quarter == qq]
        out.append(f"| {qq} | {len(bb)} | {int(bb.partial.sum())} | {'<3 origins' if len(bb) < 3 else ''} | {bb.mae.mean():.2f} | {aa.mae.mean():.2f} | {bb.vn1.mean():.2f} | {aa.vn1.mean():.2f} |")
    return out


def verdict(res, rule):
    t = {p: (res["control"][p]["target"]["vn1"], res[rule]["after"][p]["target"]["vn1"]) for p, _ in PARTS}
    fu = {p: (res["control"][p]["full"]["vn1"], res[rule]["after"][p]["full"]["vn1"]) for p, _ in PARTS}
    return t, fu


if __name__ == "__main__":
    d = sys.argv[1]
    res = json.load(open(f"{d}/final_results.json")); q = pd.read_csv(f"{d}/quarter_raw.csv")
    for rule in ("R-always", "R-drift"):
        print(f"\n### PAIR {rule} {res[rule]['variant']}\n")
        for sc, name in SCOPE_NAMES:
            print(f"#### {name}\n"); print("\n".join(scope_table(res, rule, sc))); print()
        print("#### Effect on full VN1 and other clients\n"); print("\n".join(effect_table(res, rule))); print()
        for sc, name in SCOPE_NAMES[:4] + [("full", "Full")]:
            print(f"#### Quarterly confirmation, {name}\n"); print("\n".join(quarterly(q, rule, sc))); print()
        t, fu = verdict(res, rule)
        print("target", {k: (round(a, 2), round(b, 2), round(b - a, 2)) for k, (a, b) in t.items()})
        print("full", {k: (round(a, 2), round(b, 2), round(b - a, 2)) for k, (a, b) in fu.items()})
