"""Run the complete AI-ML-081 pipeline: preprocess -> EDA -> train & evaluate."""

import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    scripts = ["preprocess.py", "eda.py", "train_models.py"]
    for script in scripts:
        print(f"\n>>> Running {script} ...")
        result = subprocess.run([sys.executable, str(BASE_DIR / script)], check=False)
        if result.returncode != 0:
            raise SystemExit(f"{script} failed with exit code {result.returncode}")
    print("\nPipeline complete! Start web UI with: python Source_Code/app.py")


if __name__ == "__main__":
    main()
