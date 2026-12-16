"""Build per-column JSONs and the markdown report for the V2-row subset rescore from the scorer outputs in results/quyen_v2_subset_rescore/."""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results", "quyen_v2_subset_rescore")
S3 = os.path.join(ROOT, "results", "quyen_tweediegp_paper_scope")
# team sheet V2 row, "test (val)"
SHEET = {"NAIVE": (65.38, 68.62), "TSB": (70.32, 77.52), "GBM": (57.58, 57.85), "C2": (55.16, 63.22),
         "TIREX": (55.86, 64.15), "MOIRAI": (58.96, 67.24), "TRON": (52.54, 57.85)}
LABEL = {"NAIVE": "Naive", "TSB": "TSB", "GBM": "GBM", "C2": "Chronos-2", "TIREX": "TiRex", "MOIRAI": "Moirai FT", "TRON": "Trộn"}
# columns scored from teammate files: row -> file suffix; the scorer wrote them under the row name "V2"
EXTERNAL = {"TIREX": "tirex", "MOIRAI": "moirai"}
ORIGIN_QUARTER = {"79": "2022Q1", "92": "2022Q2", "105": "2022Q3", "118": "2022Q4", "131": "2023Q1", "144": "2023Q2", "157": "2023Q3", "170": "2023Q4"}
TOL = 0.02


def load(name, root=None):
    with open(os.path.join(root or R, name), encoding="utf-8") as f:
        return json.load(f)


def per_origin_mean(po, row, group):
    """Average the per-origin VN1 over the seeds that exist for this row."""
    keys = [k for k in po if k.rsplit("_", 1)[0] == row]
    out = {}
    for o in po[keys[0]]:
        vals = [po[k][o][group][2] for k in keys if po[k][o][group] is not None]
        out[o] = float(np.mean(vals)) if vals else None
    return out


def comma(x, nd=2):
    return f"{x:.{nd}f}".replace(".", ",")


def main():
    full = {s: load(f"full_{s}.json") for s in ("val", "test")}
    sub = {s: load(f"subset_{s}.json") for s in ("val", "test")}
    sub_po = {s: load(f"subset_{s}_per_origin.json") for s in ("val", "test")}
    s3 = {s: load(f"score_{s}_s3_seed0.json", S3)["S3"] for s in ("val", "test")}
    s3_po = {s: load(f"score_{s}_s3_seed0_per_origin.json", S3)["S3_0"] for s in ("val", "test")}
    for row, suf in EXTERNAL.items():
        for s in ("val", "test"):
            full[s][row] = load(f"full_{s}_{suf}.json")["V2"]
            sub[s][row] = load(f"subset_{s}_{suf}.json")["V2"]
            sub_po[s][f"{row}_0"] = load(f"subset_{s}_{suf}_per_origin.json")["V2_0"]
    rows, notes = {}, []
    for row in SHEET:
        rec = {"column": LABEL[row], "sheet_test_val": SHEET[row]}
        rec["full_set"] = {s: full[s][row]["groups"]["full"]["vn1"] for s in ("test", "val")}
        rec["full_set_per_seed"] = {s: full[s][row]["groups"]["full"]["per_seed_vn1"] for s in ("test", "val")}
        rec["diff_vs_sheet"] = {"test": rec["full_set"]["test"] - SHEET[row][0], "val": rec["full_set"]["val"] - SHEET[row][1]}
        rec["pass"] = all(abs(d) <= TOL for d in rec["diff_vs_sheet"].values())
        rec["subset"] = {}
        for s in ("val", "test"):
            e = sub[s][row]
            po = sub_po[s]
            rec["subset"][s] = {
                "seeds": e["seeds"],
                "groups": {g: {k: e["groups"][g][k] for k in ("mae", "bias", "vn1")} for g in ("full", "client0", "other")},
                "per_seed_full_vn1": e["groups"]["full"]["per_seed_vn1"],
                "per_origin_vn1_full": per_origin_mean(po, row, "full"),
                "per_origin_vn1_client0": per_origin_mean(po, row, "client0"),
                "per_origin_vn1_other": per_origin_mean(po, row, "other"),
                "calendar_quarters": e["quarters"],
            }
        c0 = rec["subset"]["val"]["per_origin_vn1_client0"]
        rec["subset"]["val"]["client0_trusted_origin118_vn1"] = c0["118"]
        rows[row] = rec
        with open(os.path.join(R, f"V2_{row}.json"), "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1, ensure_ascii=False)
    ref = {s: {"full": s3[s]["groups"]["full"]["vn1"], "client0": s3[s]["groups"]["client0"]["vn1"], "other": s3[s]["groups"]["other"]["vn1"],
               "per_origin": {o: v["full"][2] for o, v in s3_po[s].items()}} for s in ("val", "test")}
    with open(os.path.join(R, "S3_reference.json"), "w", encoding="utf-8") as f:
        json.dump(ref, f, indent=1)
    p = lambda x: "n/a" if x is None else f"{x:.2f}"
    md = []
    md.append("| Column | Sheet test (val) | Recomputed test (val) | Diff test / val | Verdict |\n| --- | ---: | ---: | ---: | --- |")
    for row, r in rows.items():
        md.append(f"| {r['column']} | {r['sheet_test_val'][0]:.2f} ({r['sheet_test_val'][1]:.2f}) | {r['full_set']['test']:.3f} ({r['full_set']['val']:.3f}) | "
                  f"{r['diff_vs_sheet']['test']:+.3f} / {r['diff_vs_sheet']['val']:+.3f} | {'PASS' if r['pass'] else 'FAIL'} |")
    md.append("\n")
    for s in ("test", "val"):
        md.append(f"Subset, {s} ({'2023 holdout' if s == 'test' else '2022 validation'}):\n")
        md.append("| Column | Full subset | Client 0 | Other 45 | " + " | ".join(f"o{o}" for o in sub_po[s]["NAIVE_0"]) + " |\n| --- | ---: | ---: | ---: | " + " | ".join("---:" for _ in sub_po[s]["NAIVE_0"]) + " |")
        for row, r in rows.items():
            g = r["subset"][s]["groups"]
            md.append(f"| {r['column']} | {p(g['full']['vn1'])} | {p(g['client0']['vn1'])} | {p(g['other']['vn1'])} | " + " | ".join(p(v) for v in r["subset"][s]["per_origin_vn1_full"].values()) + " |")
        g = ref[s]
        md.append(f"| TweedieGP S3 (seed 0) | {p(g['full'])} | {p(g['client0'])} | {p(g['other'])} | " + " | ".join(p(v) for v in g["per_origin"].values()) + " |")
        md.append("")
    md.append("Ghi chú cho Sheet:\n")
    for row, r in rows.items():
        t, v = r["subset"]["test"], r["subset"]["val"]
        qt = "; ".join(f"{ORIGIN_QUARTER[o]}: {comma(x)}" for o, x in t["per_origin_vn1_full"].items())
        qv = "; ".join(f"{ORIGIN_QUARTER[o]}: {comma(x)}" for o, x in v["per_origin_vn1_full"].items())
        md.append(f"- {r['column']}: V2 chấm trên tập con †: {comma(t['groups']['full']['vn1'])} ({comma(v['groups']['full']['vn1'])}). Theo quý (mốc cắt) test: {qt}. Theo quý (mốc cắt) val: {qv}.")
    with open(os.path.join(R, "tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
