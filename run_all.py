"""Run the full pipeline end-to-end. Use --offline to skip the download and reuse data/raw."""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
STEPS = ["01_download.py", "02_clean.py", "03_merge.py", "04_figures.py", "05_analysis.py",
         "06_ml.py", "07_forecast.py", "08_cluster.py", "09_dashboard.py", "10_map.py", "11_spatial.py"]

if __name__ == "__main__":
    steps = STEPS[1:] if "--offline" in sys.argv else STEPS
    for s in steps:
        print(f"\n=== {s} ===", flush=True)
        subprocess.run([sys.executable, s], cwd=SRC, check=True)
    print("\nБүх алхам амжилттай дууслаа.")
