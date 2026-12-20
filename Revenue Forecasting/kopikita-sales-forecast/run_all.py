"""Run the full pipeline end-to-end:  python run_all.py"""
import runpy
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))

STEPS = [
    "01_generate_data.py",
    "02_clean_data.py",
    "03_eda.py",
    "04_modeling.py",
    "05_build_report.py",
]

if __name__ == "__main__":
    t0 = time.time()
    for step in STEPS:
        print(f"\n{'=' * 70}\n>>> {step}\n{'=' * 70}")
        runpy.run_path(str(SRC / step), run_name="__main__")
    print(f"\nPipeline finished in {time.time() - t0:.0f}s. "
          f"Open reports/KopiKita_Sales_Forecast_Report.pdf")
