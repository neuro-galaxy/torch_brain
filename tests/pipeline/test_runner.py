"""Black-box tests for ``torch_brain.pipeline.runner``.

Each test runs the real runner in a subprocess on a toy pipeline, and only checks
the exit code, the files written and a few output substrings.
"""

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

TOY_PIPELINE = Path(__file__).parent / "toy_pipeline" / "pipeline.py"
TIMEOUT = 120  # the runner's failure mode is to hang


@dataclass
class RunResult:
    returncode: int
    stdout: str
    stderr: str
    raw_dir: Path
    processed_dir: Path

    def events(self, stage):
        paths = sorted((self.raw_dir / "_events").glob("*.json"))
        events = [json.loads(p.read_text()) for p in paths]
        return [e for e in events if e["stage"] == stage]

    def processed(self):
        return sorted(p.stem for p in self.processed_dir.glob("*.h5"))

    def log(self, id, stream):
        return (self.processed_dir / "pipeline_logs" / f"{id}.{stream}").read_text()


def run_runner(tmp_dir, *args):
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch_brain.pipeline.runner",
            str(TOY_PIPELINE),
            f"--raw-dir={tmp_dir / 'raw'}",
            f"--processed-dir={tmp_dir / 'processed'}",
            *args,
        ],
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
    )
    return RunResult(
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        raw_dir=tmp_dir / "raw" / "toy",
        processed_dir=tmp_dir / "processed" / "toy",
    )


@pytest.fixture
def run(tmp_path):
    return lambda *args: run_runner(tmp_path, *args)


def test_list(run):
    r = run("--list")
    assert r.returncode == 0
    assert "item2" in r.stdout
    assert r.events("download") == []
    assert not r.processed_dir.exists()


def test_single(run):
    r = run("-s", "item1")
    assert r.returncode == 0
    assert r.processed() == ["item1"]
    assert "hello from item1" in r.stdout
    assert not (r.processed_dir / "pipeline_logs").exists()


def test_single_unknown_id(run):
    r = run("-s", "nope")
    assert r.returncode != 0
    assert r.events("download") == []


def test_single_failure(run):
    r = run("-s", "item1", "--fail", "item1")
    assert r.returncode != 0
    assert "RuntimeError: boom item1" in r.stderr


def test_single_download_only(run):
    r = run("-s", "item1", "--download-only")
    assert r.returncode == 0
    assert [e["id"] for e in r.events("download")] == ["item1"]
    assert r.events("process") == []
    assert r.processed() == []


def test_unknown_pipeline_arg(run):
    r = run("--bogus")
    assert r.returncode == 2
    assert r.events("manifest") == []


@pytest.fixture(scope="module")
def parallel_run_with_failure(tmp_path_factory):
    return run_runner(tmp_path_factory.mktemp("runner"), "-c", "2", "--fail", "item1")


@pytest.mark.ray
def test_parallel_failure_exit_code(parallel_run_with_failure):
    assert parallel_run_with_failure.returncode == 1


@pytest.mark.ray
def test_parallel_failure_is_isolated(parallel_run_with_failure):
    r = parallel_run_with_failure
    assert r.processed() == ["item0", "item2"]
    assert "RuntimeError: boom item1" in r.log("item1", "err")


@pytest.mark.ray
def test_parallel_logs(parallel_run_with_failure):
    r = parallel_run_with_failure
    for id in ["item0", "item1", "item2"]:
        assert f"hello from {id}" in r.log(id, "out")
        assert f"hello from {id}" not in r.stdout
        assert f"hello from {id}" not in r.stderr


@pytest.mark.ray
def test_parallel_processes(parallel_run_with_failure):
    r = parallel_run_with_failure
    (manifest,) = r.events("manifest")
    worker_pids = {e["pid"] for e in r.events("process")}
    assert len(worker_pids) > 1
    assert manifest["pid"] not in worker_pids


@pytest.mark.ray
def test_parallel_success(tmp_path):
    r = run_runner(tmp_path, "-c", "2")
    assert r.returncode == 0
    assert r.processed() == ["item0", "item1", "item2"]
