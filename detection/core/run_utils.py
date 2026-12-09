# Small helpers shared by the three run scripts and the analysis scripts:
# the results folder, package versions for the run logs, a progress line,
# and the Wilson score interval.

import platform
import time
from pathlib import Path

import numpy as np

RESULTS_DIR = Path(__file__).resolve().parents[2] / "data" / "02_detection_results"


def package_versions():
    import numpy, pandas, scipy, sklearn
    return {"python": platform.python_version(), "numpy": numpy.__version__, "pandas": pandas.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__}


def progress(label, i, n, started, every=10):
    if (i + 1) % every == 0 or i + 1 == n:
        elapsed = time.perf_counter() - started
        print(f"  {label} {i + 1}/{n}  ({elapsed:.0f} s, ~{elapsed / (i + 1) * (n - i - 1):.0f} s left)")


def wilson(k, n, z=1.96):
    """Wilson 95 % score interval for the share k / n."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(centre - half), float(centre + half)]
