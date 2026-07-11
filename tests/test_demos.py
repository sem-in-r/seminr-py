"""Run every demo script end-to-end and assert it produces the expected output.

Each demo under ``demos/`` is executed as a subprocess (``python demos/<name>.py``)
so the test exercises exactly what a user running the demo would see: a clean
exit, no traceback on stderr, and the marker strings each demo is meant to print.
nboot is kept small in the demos so this stays fast.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMOS_DIR = REPO_ROOT / "demos"

# (script, marker substrings that must appear in stdout)
DEMOS: list[tuple[str, list[str]]] = [
    (
        "pls-ecsi.py",
        [
            "Estimated the ECSI model",
            "Path coefficients",
            "R-squared",
            "Outer loadings",
            "Bootstrapped paths (200 replications, parallel)",
            "T Stat.",
        ],
    ),
    (
        "plsc-ecsi.py",
        [
            "Consistent PLS (PLSc)",
            "rho_A",
            "Path coefficients (PLSc-corrected)",
        ],
    ),
    (
        "pls-interaction.py",
        [
            "Interaction via product_indicator",
            "Interaction via orthogonal",
            "Interaction via two_stage",
            "Image*Expectation  ->  Satisfaction",
        ],
    ),
    (
        "pls-higher-order.py",
        [
            "higher-order construct model",
            "First-stage path coefficients",
            "Path coefficients (stage two)",
        ],
    ),
    (
        "alternative-models.py",
        [
            "Alternative 1",
            "Alternative 2",
            "R-squared",
        ],
    ),
    (
        "cbsem-cfa-ecsi.py",
        [
            "Confirmatory Factor Analysis",
            "Factor loadings",
            "CBSEM with Image x Expectation interaction",
            "cfi",
            "Robust (MLR) standard errors",
        ],
    ),
    (
        "pls-mga.py",
        [
            "PLS-MGA results",
            "group1",
            "group2",
        ],
    ),
    (
        "pls-predict.py",
        [
            "PLSpredict",
            "PLS out-of-sample metrics",
            "LM out-of-sample metrics",
            "Construct-level metrics",
        ],
    ),
    (
        "plot-ecsi.py",
        [
            "Plotting the ECSI model",
            "DOT source",
            "digraph G {",
            "Saved estimated-model diagram",
            "Saved bootstrapped plot",
            "Saved HTMT plot",
            "Saved CBSEM diagram",
            "Statistical plots (matplotlib)",
            "Saved slope analysis",
            "Saved predictive-error density",
        ],
    ),
]


@pytest.mark.parametrize("script,markers", DEMOS, ids=[d[0] for d in DEMOS])
def test_demo_runs(script: str, markers: list[str]) -> None:
    demo_path = DEMOS_DIR / script
    assert demo_path.exists(), f"missing demo script {demo_path}"

    result = subprocess.run(
        [sys.executable, str(demo_path)],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=300,
    )

    assert result.returncode == 0, (
        f"{script} exited {result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    # A demo must never surface a traceback; warnings (e.g. degenerate-HTMT
    # RuntimeWarnings during resampling) are tolerated.
    assert "Traceback" not in result.stderr, f"{script} raised:\n{result.stderr}"
    for marker in markers:
        assert marker in result.stdout, (
            f"{script} missing marker {marker!r}\nstdout:\n{result.stdout}"
        )
