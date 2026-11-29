import glob
import os
import runpy
import subprocess
import sys

os.environ["CLIENT18_METHOD"] = "client18_direct_wh177_horizon_feature"
wheel_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
wheels = [p for p in glob.glob("/kaggle/input/**/*.whl", recursive=True)
          if "scikit_learn-1.8.0-" in os.path.basename(p) and wheel_tag in os.path.basename(p)]
assert len(wheels) == 1, f"Expected one official scikit-learn 1.8.0 wheel, found {wheels}"
subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", wheels[0]], check=True)
import sklearn
assert sklearn.__version__ == "1.8.0", sklearn.__version__
scripts = sorted(set(glob.glob("/kaggle/input/**/client18_experiments.py", recursive=True)))
assert len(scripts) == 1, f"Expected one experiment script, found {scripts}"
runpy.run_path(scripts[0], run_name="__main__")
