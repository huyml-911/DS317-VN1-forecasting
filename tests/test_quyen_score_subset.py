"""Synthetic tests of the subset scorer, the checkpoint assembler and the holdout guard. No real forecasts or labels are read."""
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "kaggle_tweediegp" / "runner"))
import assemble  # noqa: E402
import quyen_score_subset as qs  # noqa: E402

N_WEEKS = 140
IDS = ["0_1_1", "0_1_2", "5_1_3", "7_2_4"]


def make_world(tmp):
    rng = np.random.default_rng(0)
    weeks = pd.date_range("2020-07-06", periods=N_WEEKS, freq="7D")
    rev = rng.integers(0, 50, size=(len(IDS), N_WEEKS)).astype(float)
    flat = rng.random((len(IDS), N_WEEKS)) < 0.1
    rows = [(u, w, rev[i, j], bool(flat[i, j])) for i, u in enumerate(IDS) for j, w in enumerate(weeks)]
    long_path = os.path.join(tmp, "long.parquet")
    pd.DataFrame(rows, columns=["unique_id", "week", "revenue", "is_flat_period"]).to_parquet(long_path)
    manifest = os.path.join(tmp, "manifest.csv")
    with open(manifest, "w") as f:
        f.write("protocol,origin_index,origin_date,unique_id\n")
        for u in IDS[:3]:
            f.write(f"old_validation,79,{weeks[79].date()},{u}\n")
        for u in IDS[1:]:
            f.write(f"old_validation,92,{weeks[92].date()},{u}\n")
    return weeks, rev, flat, long_path, manifest


class ScorerTests(unittest.TestCase):
    def test_metrics_and_groups_match_manual_and_base_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            weeks, rev, flat, long_path, manifest = make_world(tmp)
            rng = np.random.default_rng(1)
            fc = {o: {u: rng.integers(0, 60, H).astype(float) for u in IDS} for o in (79, 92) for H in [13]}
            os.makedirs(os.path.join(tmp, "f"))
            for o, q in ((79, "2022Q1"), (92, "2022Q2")):
                with open(os.path.join(tmp, "f", f"S3_TweedieGP_{q}_0.csv"), "w") as f:
                    f.write("id,origin,week,yhat\n")
                    for u, v in fc[o].items():
                        for d, y in zip(weeks[o:o + 13], v):
                            f.write(f"{u},{o},{d.date()},{y:.4f}\n")
            origins, per = qs.run(os.path.join(tmp, "f"), "val", manifest, long_path)
            summary = qs.summarize(origins, per)["S3"]
            man = qs.load_manifest(manifest, "old_validation")
            vals, c0 = [], []
            for o in (79, 92):
                for sel, bucket in ((man[o], vals), ([u for u in man[o] if u.startswith("0_")], c0)):
                    ae = e = a = 0.0
                    for u in sel:
                        i = IDS.index(u)
                        valid = ~flat[i, o:o + 13]
                        err = np.where(valid, fc[o][u] - rev[i, o:o + 13], 0.0)
                        ae += abs(err).sum(); e += err.sum(); a += np.where(valid, rev[i, o:o + 13], 0.0).sum()
                    bucket.append(100 * ae / a + abs(100 * e / a))
            self.assertAlmostEqual(summary["groups"]["full"]["vn1"], np.mean(vals), places=9)
            self.assertAlmostEqual(summary["groups"]["client0"]["vn1"], np.mean(c0), places=9)
            # Origin 79 crosses the Q1/Q2 boundary, so it is a partial horizon in both quarters.
            q1, q2 = summary["quarters"]["2022Q1/full"], summary["quarters"]["2022Q2/full"]
            self.assertEqual((q1["n_origins"], q1["n_partial"], q1["low_n_flag"]), (1, 1, True))
            self.assertEqual(q2["n_origins"], 2)
            self.assertEqual(q2["n_partial"], 2)  # origin 92 also ends on 2022-07-04 (Q3)
            # Cross-check against base.score of scripts/06_forecast.py (pooled per origin).
            try:
                spec = importlib.util.spec_from_file_location("base06", ROOT / "scripts" / "06_forecast.py")
                base = importlib.util.module_from_spec(spec); spec.loader.exec_module(base)
            except Exception as exc:  # optional heavy dependencies
                self.skipTest(f"cannot import 06_forecast: {exc}")
            ref = []
            for o in (79, 92):
                ids = man[o]
                rows = [IDS.index(u) for u in ids]
                store = {o: {"valid": ~flat[rows, o:o + 13], "actual": rev[rows, o:o + 13], "scale": np.ones(len(ids)),
                             "weight": np.ones(len(ids))}}
                s = base.score(store, [o], lambda _o: np.array([fc[o][u] for u in ids]))
                ref.append(100 * (s["wmape"] + abs(s["bias"])))
            self.assertAlmostEqual(summary["groups"]["full"]["vn1"], np.mean(ref), places=6)

    def test_no_subset_scores_all_series_and_custom_model_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            weeks, rev, flat, long_path, manifest = make_world(tmp)
            rng = np.random.default_rng(2)
            fc = {u: rng.integers(0, 60, 13).astype(float) for u in IDS}
            os.makedirs(os.path.join(tmp, "f"))
            o = 79
            with open(os.path.join(tmp, "f", "GBM_V2_2022Q1_0.csv"), "w") as f:
                f.write("id,origin,week,yhat\n")
                for u, v in fc.items():
                    for d, y in zip(weeks[o:o + 13], v):
                        f.write(f"{u},{o},{d.date()},{y:.4f}\n")
            # The default model token must not match this file.
            self.assertEqual(qs.run(os.path.join(tmp, "f"), "val", manifest, long_path)[1], {})
            origins, per = qs.run(os.path.join(tmp, "f"), "val", manifest, long_path, model="V2", no_subset=True)
            self.assertEqual(list(per), [("GBM", 0)])
            ae = e = a = 0.0
            for u in IDS:  # the manifest of origin 79 holds only 3 of the 4 series; no_subset must use all 4
                i = IDS.index(u)
                valid = ~flat[i, o:o + 13]
                err = np.where(valid, fc[u] - rev[i, o:o + 13], 0.0)
                ae += abs(err).sum(); e += err.sum(); a += np.where(valid, rev[i, o:o + 13], 0.0).sum()
            got = per[("GBM", 0)]["origin"][o]["full"]
            self.assertAlmostEqual(got[2], 100 * ae / a + abs(100 * e / a), places=9)

    def test_val_mode_never_loads_test_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            weeks, _rev, _flat, long_path, _m = make_world(tmp)
            keep, *_ = qs.load_actuals(long_path, 118 + 13 - 1)
            self.assertEqual(len(keep), 131)

    def test_test_split_requires_flag(self):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "quyen_score_subset.py"), "nonexistent", "--split", "test"],
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--i-understand-holdout", r.stderr)


class AssembleTests(unittest.TestCase):
    def test_assemble_roundtrip_and_incomplete_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "root"); os.makedirs(os.path.join(root, "data"))
            weeks = [str(d.date()) for d in pd.date_range("2020-07-06", periods=170, freq="7D")]
            np.savez(os.path.join(root, "data", "vn1_arrays.npz"), ids=np.array(IDS), weeks=np.array(weeks),
                     sales=np.zeros((4, 170), np.int32), price_raw=np.ones((4, 170)), history_start=np.zeros(4, np.int32))
            with open(os.path.join(root, "data", "subset_old.csv"), "w") as f:
                f.write("protocol,origin_index,origin_date,unique_id\n")
                for u in IDS:
                    f.write(f"old_test,170,{weeks[169]},{u}\n")
                    f.write(f"old_validation,79,{weeks[79]},{u}\n")
            ck = os.path.join(tmp, "ckpt"); os.makedirs(ck)
            for o in (79, 170):
                np.savez(os.path.join(ck, assemble.ckpt_name("S3", o, 0, 0)), rev=np.arange(52.0).reshape(4, 13),
                         status=np.array(["ok", "ok", "no_preorigin_price", "fit_failed_fallback"]), secs=np.ones(4))
            written, inc = assemble.assemble(root, ck, tmp, ["S3", "V2"], [0], [79, 170])
            names = sorted(os.path.basename(p) for p in written)
            self.assertEqual(names, ["S3_TweedieGP_2022Q1_0.csv", "S3_TweedieGP_2023Q4_0.csv"])
            self.assertEqual(len(inc), 2)  # V2 groups have no checkpoints
            df = pd.read_csv(os.path.join(tmp, "du_bao", "S3_TweedieGP_2023Q4_0.csv"))
            self.assertEqual(list(df.columns), ["id", "origin", "week", "yhat"])
            self.assertEqual(len(df), 4 * 13)
            self.assertEqual(df["week"].iloc[0], "2023-10-09")  # origin 170 = first week after the last observed 2023-10-02
            counts = pd.read_csv(os.path.join(tmp, "status_counts.csv"))
            self.assertEqual(int(counts[counts.status == "fit_failed_fallback"]["count"].sum()), 2)


if __name__ == "__main__":
    unittest.main()
