"""Black-box tests for running a pipeline with ``brainsets prepare``.

Each test runs the real ``brainsets`` CLI in a subprocess on a toy pipeline, in the
active environment and with ``HOME`` set to a tmp dir. It only checks the exit
code, the files written and a few output substrings.
"""

import json
import os
import signal
import subprocess
import sysconfig
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

BRAINSETS = Path(sysconfig.get_path("scripts")) / "brainsets"
TOY_PIPELINE_DIR = Path(__file__).parent / "toy_pipeline"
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

    def downloaded(self):
        return sorted(p.stem for p in self.raw_dir.glob("*.raw"))

    def processed(self):
        return sorted(p.stem for p in self.processed_dir.glob("*.h5"))

    def log(self, id, stream):
        return (self.processed_dir / "pipeline_logs" / f"{id}.{stream}").read_text()


def run_prepare(tmp_dir, *args, dir_flags=True):
    """Run ``brainsets prepare`` on the toy pipeline.

    ``HOME`` is set to ``tmp_dir/home``, so the CLI's config and state files stay
    in the tmp dir rather than the user's home.

    ``args`` are extra CLI flags. With ``dir_flags=False``, ``--raw-dir`` and
    ``--processed-dir`` are left out, so the CLI reads them from
    ``tmp_dir/home/.brainsets.yaml`` instead.
    """
    home = tmp_dir / "home"
    home.mkdir(exist_ok=True)
    env = {**os.environ, "HOME": str(home)}
    env.pop("XDG_CONFIG_HOME", None)  # else the CLI's state dir ignores HOME

    dirs = [f"--raw-dir={tmp_dir / 'raw'}", f"--processed-dir={tmp_dir / 'processed'}"]
    command = [
        BRAINSETS,
        "prepare",
        TOY_PIPELINE_DIR,
        "--local",
        "--use-active-env",
        *(dirs if dir_flags else []),
        *args,
    ]
    # New session, so that on timeout we can kill the runner (a grandchild) too
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    ) as proc:
        try:
            stdout, stderr = proc.communicate(timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            raise

    return RunResult(
        returncode=proc.returncode,
        stdout=stdout,
        stderr=stderr,
        raw_dir=tmp_dir / "raw" / "toy",
        processed_dir=tmp_dir / "processed" / "toy",
    )


@pytest.fixture
def run(tmp_path):
    return lambda *args: run_prepare(tmp_path, *args)


def test_list(run):
    r = run("--list")
    assert r.returncode == 0
    for id in ["item0", "item1", "item2"]:
        assert id in r.stdout
    assert r.downloaded() == []
    assert not r.processed_dir.exists()


class TestSingle:
    def test_success(self, run):
        r = run("-s", "item1")
        assert r.returncode == 0
        assert r.downloaded() == ["item1"]
        assert r.processed() == ["item1"]
        assert "hello from item1" in r.stdout
        assert not (r.processed_dir / "pipeline_logs").exists()

    def test_unknown_id(self, run):
        r = run("-s", "nope")
        assert r.returncode != 0
        assert r.downloaded() == []

    def test_failure(self, run):
        r = run("-s", "item1", "--fail", "item1")
        assert r.returncode != 0
        assert "RuntimeError: boom item1" in r.stderr

    def test_download_only(self, run):
        r = run("-s", "item1", "--download-only")
        assert r.returncode == 0
        assert r.downloaded() == ["item1"]
        assert r.events("process") == []
        assert r.processed() == []


def test_unknown_pipeline_arg(run):
    r = run("--bogus")
    assert r.returncode == 2
    assert r.events("manifest") == []


def test_dirs_from_config(tmp_path):
    config = {
        "raw_dir": str(tmp_path / "raw"),
        "processed_dir": str(tmp_path / "processed"),
    }
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / ".brainsets.yaml").write_text(yaml.safe_dump(config))
    r = run_prepare(tmp_path, "-s", "item1", dir_flags=False)
    assert r.returncode == 0
    assert r.processed() == ["item1"]


@pytest.fixture(scope="module")
def parallel_run_with_failure(tmp_path_factory):
    return run_prepare(tmp_path_factory.mktemp("prepare"), "-c", "2", "--fail", "item1")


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
    r = run_prepare(tmp_path, "-c", "2")
    assert r.returncode == 0
    assert r.processed() == ["item0", "item1", "item2"]
