"""Verify that torch_brain.data, torch_brain.pipeline, and the CLI do not require torch."""

import subprocess
import sys

SCRIPT = """
import sys

class _BlockTorch:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError(f"No module named {fullname!r}")
        return None

sys.meta_path.insert(0, _BlockTorch())

import numpy as np
import torch_brain
import torch_brain.data as tb_data
import torch_brain.pipeline as tb_pipeline
import torch_brain.pipeline.openneuro  # noqa: F401
import torch_brain.pipeline.runner  # noqa: F401
from click.testing import CliRunner
from torch_brain.pipeline._cli.cli import cli

assert "torch" not in sys.modules

data = tb_data.Data(
    signal=tb_data.RegularTimeSeries(
        raw=np.zeros((10, 2), dtype=np.float32),
        sampling_rate=10.0,
    ),
    domain=tb_data.Interval(0.0, 1.0),
)
assert data.slice(0.0, 0.5).signal.raw.shape == (5, 2)
assert hasattr(tb_pipeline, "BrainsetPipeline")

result = CliRunner().invoke(cli, ["skill", "list"])
assert result.exit_code == 0, result.output
assert "write-brainsets-plugin" in result.output
"""


def test_data_pipeline_and_cli_import_without_torch():
    proc = subprocess.run(
        [sys.executable, "-c", SCRIPT],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"torch-free import check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
