"""Script that runs a pipeline on its manifest. Called by ``brainsets prepare``.

Implementation of parallel processing over ``cores`` worker processes::

    runner process
    ├─ main thread: shows progress, handles signals, cleans up
    ├─ thread 1 ──► worker process: item0, item3, item5, ...
    ├─ thread 2 ──► worker process: item1 (dies) ──► new worker process: item4, ...
    └─ thread 3 ──► worker process: item2, item6, ...

- Main thread launches supervisor threads.
- Each supervisor thread runs one worker process at a time, giving it work items from
  a queue shared by all threads. If the worker dies (e.g. OOM), only that item fails, and
  the thread starts a new worker.
- On Ctrl-C, ``kill``, or unexpected errors: main thread tells the supervisor threads to
  ``stop``, and kills the workers.

With ``--single``, the item is run directly in the runner process instead.
"""

import logging
import multiprocessing as mp
import os
import pickle
import queue
import signal
import sys
from argparse import ArgumentParser
from collections import defaultdict
from collections.abc import Callable, MutableMapping
from concurrent.futures import ThreadPoolExecutor, wait
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import pandas as pd
from rich.console import Console
from rich.live import Live

from .pipeline import BrainsetPipeline, _redirect_stdio


def import_pipeline_cls_from_file(pipeline_filepath: Path) -> type[BrainsetPipeline]:
    import importlib.util

    spec = importlib.util.spec_from_file_location("pipeline_module", pipeline_filepath)
    pipeline_module = importlib.util.module_from_spec(spec)
    # Lets pickle find classes defined in the pipeline file
    sys.modules[spec.name] = pipeline_module
    spec.loader.exec_module(pipeline_module)
    return pipeline_module.Pipeline


def get_style(status: str) -> str:
    if "DONE" in status:
        return "green"
    elif "FAILED" in status:
        return "red"
    elif "DOWNLOADING" in status:
        return "blue"
    else:
        return "yellow"


def generate_status_table(status_dict: dict[Any, str]) -> str:
    # Sort files for a consistent display
    sorted_files = sorted(status_dict.keys())

    ans = ""
    for file_id in sorted_files:
        status = status_dict[file_id]
        if status == "DONE":
            continue
        status_style = get_style(status)
        ans += f"{file_id}: [{status_style}]{status}[/]\n"

    summary_dict = defaultdict(int)
    for v in status_dict.values():
        summary_dict[v] += 1

    summary_list = [f"{v} [{get_style(k)}]{k}[/]" for k, v in summary_dict.items()]
    ans += "Summary: " + " | ".join(summary_list)
    return ans


def _run_worker(
    conn: Connection,
    pipeline_file: Path,
    statuses: MutableMapping[Any, str],
):
    """Run the items requested by the supervisor thread, until it closes ``conn``.

    Meant to be run in a separate process. It has a pipe to talk with the supervisor
    thread. The supervisor first sends it the pickled manifest and constructor arguments.
    Then it sends the item index to work on next, and the worker sends back ``None`` when
    it's done with that item.

    Args:
        conn: A pipe to talk with the supervisor thread.
        pipeline_file: Path to the ``pipeline.py`` file.
        statuses: Status of each item by its id, shared between all processes.
    """
    # Die on Ctrl-C right away without a trace print to keep console clean.
    signal.signal(signal.SIGINT, signal.SIG_DFL)

    # Receive before importing: the import could start a subprocess that inherits the pipe,
    # and if this worker then died, the supervisor would be stuck sending.
    init_data = conn.recv_bytes()
    # Default level, set before the import so that the pipeline can change it
    logging.getLogger().setLevel(logging.INFO)
    # Import before unpickling: the manifest can have objects of classes defined there.
    # Why redirect stdio: Avoid repeated prints to console. Main process has already shown
    # anything this prints.
    with _redirect_stdio(os.devnull, os.devnull):
        pipeline_cls = import_pipeline_cls_from_file(pipeline_file)
    logging.basicConfig()  # no-op if the pipeline already set up its own logging
    manifest, kwargs = pickle.loads(init_data)
    pipeline = pipeline_cls(**kwargs)
    pipeline._statuses = statuses
    items = list(manifest.itertuples())

    while True:
        try:
            i = conn.recv()
        except EOFError:
            break

        pipeline._run_item_on_parallel_worker(items[i])
        # Tell the supervisor you're done with this item.
        conn.send(None)


def _supervise_worker(
    work: queue.SimpleQueue[tuple[int, Any]],
    is_stopping: Callable[[], bool],
    console: Console,
    pipeline_file: Path,
    init_data: bytes,
    statuses: MutableMapping[Any, str],
):
    """Run items from ``work`` on one worker process at a time, until none are left.

    - Runs in a thread of the main process.
    - A worker (process) is reused for many items and is only replaced if it dies.
    - If the worker dies, its item is marked as ``FAILED`` and a new worker takes over.

    Args:
        work: Items left to run, as (row number, id) pairs. Shared by all threads.
        is_stopping: Once it returns ``True``, no more items are started.
        console: Where to print why a worker failed.
        pipeline_file: Path to the ``pipeline.py`` file.
        init_data: Pickled ``(manifest, kwargs)``, where ``kwargs`` are the arguments for
            the pipeline's constructor. Sent to each new worker.
        statuses: Status of each item by its id, shared between all processes.
    """
    ctx = mp.get_context("spawn")
    worker = None

    while not is_stopping():
        try:
            i, id = work.get_nowait()
        except queue.Empty:
            break

        is_new_worker = worker is None
        if is_new_worker:
            conn, worker_conn = ctx.Pipe()
            worker = ctx.Process(
                target=_run_worker,
                args=(worker_conn, pipeline_file, statuses),
            )
            worker.start()
            worker_conn.close()  # else we won't notice when the worker dies

        try:
            if is_new_worker:
                conn.send_bytes(init_data)
            conn.send(i)
            # Block until work `i` is done or the worker dies.
            while not conn.poll(timeout=0.1):
                if not worker.is_alive() and not conn.poll():
                    raise EOFError
            conn.recv()
        except (EOFError, OSError):  # the worker died.
            if is_stopping():  # we're shutting down, not a real failure.
                break
            conn.close()
            worker.join()
            statuses[id] = "FAILED"
            console.print(
                f"{id}: worker process died (exit code {worker.exitcode})", markup=False
            )
            worker = None

    if worker is not None:
        conn.close()
        worker.join()


def run_parallel(
    pipeline_file: Path, manifest: pd.DataFrame, cores: int, **kwargs
) -> bool:
    """Run all manifest items on ``cores`` worker processes, showing live progress.

    Args:
        pipeline_file: Path to the ``pipeline.py`` file.
        manifest: Manifest returned by the pipeline's ``get_manifest()``.
        cores: Number of worker processes.
        **kwargs: Passed to the pipeline's constructor in each worker.

    Returns:
        ``True`` if all items succeeded, ``False`` if any failed.
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    stopping = False

    def stop(*_):
        # Why not just let it raise: it could interrupt the cleanup and leave workers running.
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)

    # Pickle before starting any workers, so that a failure here can't leave them waiting.
    init_data = pickle.dumps((manifest, kwargs))

    work = queue.SimpleQueue()
    for item in enumerate(manifest.index):
        work.put(item)

    console = Console()

    with mp.get_context("spawn").Manager() as status_manager:
        statuses = status_manager.dict()

        with (
            ThreadPoolExecutor(max_workers=cores) as threads,
            Live(console=console, refresh_per_second=10) as live,
        ):
            pending = set()

            try:
                for _ in range(cores):
                    pending.add(
                        threads.submit(
                            _supervise_worker,
                            work,
                            lambda: stopping,
                            console,
                            pipeline_file,
                            init_data,
                            statuses,
                        )
                    )

                while pending:
                    done, pending = wait(pending, timeout=0.1)

                    if stopping:
                        raise KeyboardInterrupt

                    # Make main thread raise if a supervisor thread raised.
                    for future in done:
                        future.result()

                    live.update(generate_status_table(statuses.copy()))

            except BaseException:
                # Possible exception sources: (1) KeyboardInterrupt above, (2) crash in a
                # supervisor thread, or failure to start one, (3) crash in the status manager.
                stop()
                while pending:
                    for process in mp.active_children():
                        process.kill()
                    _, pending = wait(pending, timeout=0.1)
                raise

        final_statuses = statuses.copy()

    num_failed = len(manifest) - sum(s == "DONE" for s in final_statuses.values())
    if num_failed:
        console.print(f"\n[bold red]{num_failed} manifest items failed[/]")
        return False

    console.print("\n[bold green]All manifest items processed[/]")
    return True


def run():
    parser = ArgumentParser()
    parser.add_argument("pipeline_file", type=Path)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("-s", "--single", default=None, type=str)
    parser.add_argument("-c", "--cores", default=4, type=int)
    parser.add_argument("--list", action="store_true", help="List manifest and exit")
    parser.add_argument(
        "--download-only", action="store_true", help="Download raw data and exit"
    )
    args, remaining_args = parser.parse_known_args()

    # Default level, set before the import so that the pipeline can change it
    logging.getLogger().setLevel(logging.INFO)
    pipeline_cls = import_pipeline_cls_from_file(args.pipeline_file)
    logging.basicConfig()  # no-op if the pipeline already set up its own logging

    # Parse pipeline specific arguments
    pipeline_args = None
    if pipeline_cls.parser is not None:
        pipeline_args = pipeline_cls.parser.parse_args(remaining_args)

    raw_dir = args.raw_dir / pipeline_cls.brainset_id
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = pipeline_cls.get_manifest(
        raw_dir=raw_dir,
        args=pipeline_args,
    )
    if not manifest.index.is_unique:
        duplicates = manifest.index[manifest.index.duplicated()].unique().tolist()
        raise ValueError(f"Manifest index must be unique. Duplicated ids: {duplicates}")
    print(f"Discovered {len(manifest)} manifest items.")

    if args.list:
        with pd.option_context("display.max_rows", None):
            print(manifest)
        sys.exit(0)

    processed_dir = args.processed_dir / pipeline_cls.brainset_id
    processed_dir.mkdir(parents=True, exist_ok=True)
    if args.single is None:
        success = run_parallel(
            args.pipeline_file,
            manifest,
            args.cores,
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            args=pipeline_args,
            download_only=args.download_only,
        )
        if not success:
            sys.exit(1)
    else:
        # Single run
        manifest_item = manifest.loc[args.single]
        manifest_item.Index = args.single
        pipeline = pipeline_cls(
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            args=pipeline_args,
            download_only=args.download_only,
        )
        pipeline._run_item(manifest_item)


if __name__ == "__main__":
    run()
