"""
Runs the whole project from start to finish, in the right order.

  1. scripts/preprocess.py    clean the data
  2. scripts/rq1_analysis.py  RQ1 analysis
  3. scripts/rq2_analysis.py  RQ2 analysis
  4. scripts/rq3_models.py    RQ3 models (saves models/credit_model.joblib)
  5. scripts/predict.py       pilot: one example borrower and the Kaggle test file

Run with:  python run_all.py
It takes about 1 minute.
"""

import subprocess
import sys
import time
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
SCRIPTS = PROJECT_DIR / "scripts"

STEPS = [
    ["preprocess.py"],
    ["rq1_analysis.py"],
    ["rq2_analysis.py"],
    ["rq3_models.py"],
    # One example borrower
    ["predict.py", "--utilization", "0.8", "--age", "35", "--late-30-59", "2",
     "--late-60-89", "0", "--late-90", "0", "--debt-ratio", "0.4", "--income", "4000",
     "--open-lines", "6", "--real-estate", "1", "--dependents", "2"],
    # All borrowers in the Kaggle test file (it has no answers, so we only predict)
    ["predict.py", "--csv", str(PROJECT_DIR / "data" / "raw" / "cs-test.csv")],
]


def main():
    start = time.time()
    for step in STEPS:
        print("\n" + "=" * 70)
        print("Running:", " ".join(step))
        print("=" * 70)
        # sys.executable = the same Python that is running this file (the venv)
        finished = subprocess.run([sys.executable, str(SCRIPTS / step[0])] + step[1:],
                                  cwd=PROJECT_DIR)
        if finished.returncode != 0:
            print(f"\n{step[0]} failed, stopping here.")
            sys.exit(1)
    print(f"\nAll steps finished in {time.time() - start:.0f} seconds.")


if __name__ == "__main__":
    main()
