"""Run the live device PCC tests (test_pcc_device.py -m device) and write pytest's JUnit XML to --out.
  python code/scripts/run_device_tests.py --out eval/sim/device_tests.xml"""

import argparse
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
sys.exit(pytest.main([str(ROOT / "code/tt_medgemma/tests/test_pcc_device.py"), "-m", "device", "-v", "-p", "no:cacheprovider",
                      f"--junitxml={a.out}"]))
