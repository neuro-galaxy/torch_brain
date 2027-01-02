"""Toy pipeline for testing the runner. Needs no network.

Each call to ``get_manifest()``, ``download()`` and ``process()`` is recorded as a
file under ``<raw_dir>/_events/``, so tests can see what ran in which process.
"""

import json
import logging
import multiprocessing.util
import os
import signal
import subprocess
import time
from argparse import ArgumentParser
from typing import NamedTuple

import pandas as pd

from torch_brain.pipeline import BrainsetPipeline

logging.basicConfig(level=logging.INFO)
print("importing the toy pipeline")

parser = ArgumentParser()
parser.add_argument("--n", type=int, default=3)
parser.add_argument("--fail", nargs="*", default=[])  # ids whose process() raises
parser.add_argument("--kill", nargs="*", default=[])  # ids that kill their worker
# Killed workers leave behind a subprocess, which only exits once item2 is processed
parser.add_argument("--leave-subprocess", action="store_true")
# Kill the first worker as soon as it is spawned, i.e. before it reads the manifest
parser.add_argument("--kill-starting-worker", action="store_true")
# Repeat the first id in the manifest
parser.add_argument("--duplicate-id", action="store_true")
# Add a manifest column with instances of a class defined in this file
parser.add_argument("--typed-manifest", action="store_true")
# Simulates `kill <runner pid>`, many times in a row: items send this signal (e.g.
# SIGTERM) to the runner only
parser.add_argument("--signal-runner")
# Simulates Ctrl-C in a terminal: items send SIGINT to every process of the run
parser.add_argument("--ctrl-c", action="store_true")


def record(raw_dir, stage, id=None):
    events_dir = raw_dir / "_events"
    events_dir.mkdir(parents=True, exist_ok=True)
    event = {"stage": stage, "id": id, "pid": os.getpid()}
    (events_dir / f"{time.time_ns()}-{os.getpid()}.json").write_text(json.dumps(event))


def kill_starting_worker():
    """Kill the runner's first worker process as soon as it is created."""
    spawn = multiprocessing.util.spawnv_passfds
    num_spawned = 0

    def spawn_and_kill(path, args, fds):
        nonlocal num_spawned
        pid = spawn(path, args, fds)
        num_spawned += "--multiprocessing-fork" in args
        if num_spawned == 2:  # the first one is the status manager
            os.kill(pid, signal.SIGKILL)
        return pid

    multiprocessing.util.spawnv_passfds = spawn_and_kill


class Source(NamedTuple):
    name: str


class Pipeline(BrainsetPipeline):
    brainset_id = "toy"
    parser = parser

    @classmethod
    def get_manifest(cls, raw_dir, args):
        record(raw_dir, "manifest")
        ids = [f"item{i}" for i in range(args.n)]
        if args.duplicate_id:
            ids.append(ids[0])
        manifest = pd.DataFrame({"id": ids}).set_index("id")
        if args.kill_starting_worker:
            kill_starting_worker()
            # Too large for the buffer of a pipe, so sending it needs a live reader
            manifest["blob"] = "x" * 1_000_000
        if args.typed_manifest:
            manifest["source"] = [Source(id) for id in ids]
        return manifest

    def download(self, item):
        record(self.raw_dir, "download", item.Index)
        if self.args.typed_manifest:
            assert isinstance(item.source, Source)
        path = self.raw_dir / f"{item.Index}.raw"
        path.write_text("raw")
        return path

    def process(self, path):
        id = path.stem
        record(self.raw_dir, "process", id)
        print(f"hello from {id}")
        logging.info(f"log from {id}")
        subprocess.run(f"echo subprocess of {id}", shell=True, check=True)
        if id in self.args.kill:
            if self.args.leave_subprocess:
                item2_path = self.processed_dir / "item2.h5"
                # Unlike `subprocess`, `os.system` lets it inherit the worker's pipes
                os.system(f"while [ ! -e '{item2_path}' ]; do sleep 0.1; done &")
            os.kill(os.getpid(), signal.SIGKILL)
        if self.args.signal_runner:
            runner_pid = os.getppid()
            # A burst, so that some arrive while the runner is still handling another
            for _ in range(1000):
                os.kill(runner_pid, signal.Signals[self.args.signal_runner])
            time.sleep(60)  # the runner should kill us before this ends
        if self.args.ctrl_c:
            os.killpg(0, signal.SIGINT)
            time.sleep(60)  # in case the signal didn't stop us
        if id in self.args.fail:
            raise RuntimeError(f"boom {id}")
        (self.processed_dir / f"{id}.h5").write_text("ok")
