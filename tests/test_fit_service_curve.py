import json
from pathlib import Path
import subprocess
import sys

import pytest


CLI = Path(__file__).resolve().parents[1] / "scripts" / "kernel_opt.py"


@pytest.mark.parametrize(
    ("samples", "expected"),
    [
        # A single outlier can move a draw, but rarely moves a seven-sample median.
        ([15] * 6 + [1015], (10, 10, 10)),
        # With two observations the bootstrap interval should still have width.
        ([15, 35], (20, 10, 30)),
    ],
)
def test_bootstrap_slope_of_group_medians(tmp_path, samples, expected):
    source = tmp_path / "samples.csv"
    source.write_text("repeat,gpu_us\n0,5\n" + "".join(f"1,{y}\n" for y in samples))
    output = tmp_path / "fit.json"
    subprocess.run(
        [sys.executable, str(CLI), "service-curve-fit", "--input", str(source),
         "--output", str(output), "--bootstrap", "2000"],
        check=True, capture_output=True, timeout=15,
    )
    fit = json.loads(output.read_text())["fit"]
    assert (fit["beta"], fit["beta_p025"], fit["beta_p975"]) == expected
