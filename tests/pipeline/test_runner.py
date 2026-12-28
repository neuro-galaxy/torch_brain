"""Black-box tests for running a pipeline with ``brainsets prepare``.

Each test runs the real ``brainsets`` CLI in a subprocess on a toy pipeline, in the
active environment and with ``HOME`` set to a tmp dir. It only checks the exit
code, the files written and a few output substrings.

All tests use ``--use-active-env``, so they don't cover running the pipeline in its
own isolated ``uv`` environment.
"""

import json
import os
import signal
import subprocess
import sysconfig
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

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

    def log(self, id, stream: Literal["out", "err"]):
        return (self.processed_dir / "pipeline_logs" / f"{id}.{stream}").read_text()


def run_prepare(tmp_dir, *args, dir_flags=True, env_on_path=True) -> RunResult:
    """Run ``brainsets prepare`` on the toy pipeline with ``args`` CLI arguments.

    Args:
        tmp_dir: Directory for the run. ``HOME`` is set to ``tmp_dir/home``,
            and data goes to ``tmp_dir/raw`` and ``tmp_dir/processed``.
        *args: Extra CLI arguments, e.g. ``"-s", "item1"``. Arguments the CLI
            doesn't know (e.g. ``--fail``) are passed on to the toy pipeline.
        dir_flags: If ``False``, ``--raw-dir`` and ``--processed-dir`` are left
            out, so the CLI reads them from ``tmp_dir/home/.brainsets.yaml``.
            Default: ``True``.
        env_on_path: If ``False``, ``PATH`` is an empty directory, so nothing
            (including the environment's scripts) can be found on it, as when
            ``brainsets`` is called by path without activating its environment.
            Default: ``True``.

    Returns:
        The exit code, captured output and data dirs of the run.
    """

    # $HOME is set to tmp_dir/home, so the CLI's config and state files stay
    # in the tmp dir rather than the user's home.
    home = tmp_dir / "home"
    home.mkdir(exist_ok=True)
    env = {**os.environ, "HOME": str(home)}
    env.pop("XDG_CONFIG_HOME", None)  # else the CLI's state dir ignores HOME
    if not env_on_path:
        empty_bin = tmp_dir / "empty_bin"
        empty_bin.mkdir()
        env["PATH"] = str(empty_bin)

    dirs = [f"--raw-dir={tmp_dir / 'raw'}", f"--processed-dir={tmp_dir / 'processed'}"]
    command = [
        BRAINSETS,
        "prepare",
        "--local",
        TOY_PIPELINE_DIR,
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


def test_list(tmp_path):
    r = run_prepare(tmp_path, "--list")
    assert r.returncode == 0
    for id in ["item0", "item1", "item2"]:
        assert id in r.stdout
    assert r.downloaded() == []
    assert not r.processed_dir.exists()


def test_unknown_pipeline_arg(tmp_path):
    # Unknown extra args should error-out the pipeline run.
    r = run_prepare(tmp_path, "--bogus")
    assert r.returncode == 2
    assert r.events("manifest") == []


def test_duplicate_ids(tmp_path):
    # Should fail before running any items
    r = run_prepare(tmp_path, "--duplicate-id")
    assert r.returncode != 0
    assert "Duplicated ids: ['item0']" in r.stderr
    assert r.downloaded() == []


def test_dirs_from_config(tmp_path):
    # Confirm that brainsets picks up raw/processed dirs from config.
    config = {
        "raw_dir": str(tmp_path / "raw"),
        "processed_dir": str(tmp_path / "processed"),
    }
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / ".brainsets.yaml").write_text(yaml.safe_dump(config))
    r = run_prepare(tmp_path, "-s", "item1", dir_flags=False)
    assert r.returncode == 0
    assert r.downloaded() == ["item1"]
    assert r.processed() == ["item1"]


def test_env_not_on_path(tmp_path):
    r = run_prepare(tmp_path, "-s", "item1", env_on_path=False)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.processed() == ["item1"]


class TestSingle:
    """Runs of a single manifest item with ``-s``/``--single``."""

    def test_success(self, tmp_path):
        r = run_prepare(tmp_path, "-s", "item1")
        assert r.returncode == 0
        assert r.downloaded() == ["item1"]
        assert r.processed() == ["item1"]
        assert "hello from item1" in r.stdout
        assert "log from item1" in r.stderr
        assert not (r.processed_dir / "pipeline_logs").exists()

    def test_unknown_id(self, tmp_path):
        r = run_prepare(tmp_path, "-s", "nope")
        assert r.returncode != 0
        assert r.downloaded() == []

    def test_failure(self, tmp_path):
        r = run_prepare(tmp_path, "-s", "item1", "--fail", "item1")
        assert r.returncode != 0
        assert "RuntimeError: boom item1" in r.stderr

    def test_download_only(self, tmp_path):
        r = run_prepare(tmp_path, "-s", "item1", "--download-only")
        assert r.returncode == 0
        assert r.downloaded() == ["item1"]
        assert r.events("process") == []
        assert r.processed() == []


class TestParallel:
    """Runs of the whole manifest in parallel."""

    def test_success(self, tmp_path):
        r = run_prepare(tmp_path, "-c", "2")

        # All items are processed
        assert r.returncode == 0
        assert r.processed() == ["item0", "item1", "item2"]

        # The runner prints a summary
        assert "Summary: 3 DONE" in r.stdout
        assert "All manifest items processed" in r.stdout

        # Each item's output goes to its own log file, not the console
        for id in ["item0", "item1", "item2"]:
            assert f"hello from {id}" in r.log(id, "out")
            assert f"subprocess of {id}" in r.log(id, "out")
            assert f"log from {id}" in r.log(id, "err")
            assert f"from {id}" not in r.stdout + r.stderr
            assert f"subprocess of {id}" not in r.stdout + r.stderr

        # Each worker imports the pipeline file too, but only the main process shows it
        assert r.stdout.count("importing the toy pipeline") == 1

        # Items run in more than one worker process, none of them the main one
        (manifest,) = r.events("manifest")
        worker_pids = {e["pid"] for e in r.events("process")}
        assert len(worker_pids) > 1
        assert manifest["pid"] not in worker_pids

    def test_failure(self, tmp_path):
        r = run_prepare(tmp_path, "-c", "2", "--fail", "item1")
        assert r.returncode == 1
        assert r.processed() == ["item0", "item2"]
        assert "RuntimeError: boom item1" in r.log("item1", "err")

    def test_killed_worker(self, tmp_path):
        # e.g. by the OOM killer. Only the item it was running should fail.
        # One worker, so that the remaining items need a replacement for it.
        r = run_prepare(tmp_path, "-c", "1", "--kill", "item1")
        assert r.returncode == 1
        assert r.processed() == ["item0", "item2"]
        assert "1 manifest items failed" in r.stdout

    def test_killed_worker_with_subprocess(self, tmp_path):
        # The subprocess outlives the worker and keeps its pipes open. The runner should
        # still notice that the worker died, and move on to the next item.
        r = run_prepare(tmp_path, "-c", "1", "--kill", "item1", "--leave-subprocess")
        assert r.returncode == 1
        assert r.processed() == ["item0", "item2"]
        assert "1 manifest items failed" in r.stdout

    @pytest.mark.parametrize("signal_name", ["SIGINT", "SIGTERM"])
    def test_interrupt(self, tmp_path, signal_name):
        # Should stop the running item and not start the remaining ones
        r = run_prepare(tmp_path, "-c", "1", "--signal-runner", signal_name)
        assert r.returncode != 0
        assert "KeyboardInterrupt" in r.stderr
        assert r.downloaded() == ["item0"]
        assert r.processed() == []

    def test_ctrl_c(self, tmp_path):
        # Ctrl-C also kills the workers. Their items shouldn't be reported as failed
        r = run_prepare(tmp_path, "-c", "1", "--ctrl-c")
        assert r.returncode != 0
        assert r.downloaded() == ["item0"]
        assert r.processed() == []
        assert "worker process died" not in r.stdout
        assert "manifest items failed" not in r.stdout

    def test_worker_killed_during_startup(self, tmp_path):
        # Only the item meant for that worker should fail
        r = run_prepare(tmp_path, "-c", "1", "--kill-starting-worker")
        assert r.returncode == 1
        assert r.processed() == ["item1", "item2"]
        assert "1 manifest items failed" in r.stdout

    def test_pipeline_types_in_manifest(self, tmp_path):
        # Workers should be able to load objects of classes defined in the pipeline file
        r = run_prepare(tmp_path, "-c", "2", "--typed-manifest")
        assert r.returncode == 0
        assert r.processed() == ["item0", "item1", "item2"]
