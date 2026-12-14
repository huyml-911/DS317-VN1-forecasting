"""Per-origin MAE%, Bias%, VN1 for team-format TweedieGP forecasts (reuses quyen_score_subset.run). Same holdout guard."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quyen_score_subset as q

ap = argparse.ArgumentParser()
ap.add_argument("forecast_dir")
ap.add_argument("--split", choices=("val", "test"), default="val")
ap.add_argument("--i-understand-holdout", action="store_true")
ap.add_argument("--json-out", required=True)
a = ap.parse_args()
if a.split == "test" and not a.i_understand_holdout:
    sys.exit("Refusing to score test without --i-understand-holdout.")
origins, per = q.run(a.forecast_dir, a.split, os.path.join(q.ROOT, "results", "quyen_tweediegp_subset", "t2_eligible_by_origin.csv"),
                     os.path.join(q.ROOT, "clean", "vn1_long.parquet"))
out = {f"{r}_{s}": {str(o): {g: m for g, m in v.items()} for o, v in d["origin"].items()} for (r, s), d in per.items()}
json.dump(out, open(a.json_out, "w"), indent=1)
for k, v in out.items():
    for o, g in sorted(v.items()):
        print(k, o, {n: (None if m is None else [round(x, 2) for x in m]) for n, m in g.items()})
