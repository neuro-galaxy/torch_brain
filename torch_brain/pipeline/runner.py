"""Script that runs a pipeline on its manifest. Called by ``brainsets prepare``.

Implementation of parallel processing over ``cores`` worker processes::

    runner process
    ├─ main thread: shows progress, handles signals, cleans up
    ├─ thread 1 ──► worker process: item0, item3, item5, ...
    ├─ thread 2 ──► worker process: item1 (dies) ──► new worker process: item4, ...
    └─ thread 3 ──► worker process: item2, item6, ...

- Main thread launches supervisor threads.
- Each supervisor thread runs one worker process at a time, giving it work items from
  a queue shared by all threads. We don't use a single pool of ``cores`` processes, because
  one dying worker (e.g. OOM) would break the whole pool.
- On Ctrl-C, ``kill``, or unexpected errors: main thread tells the supervisor threads to
  ``stop``, and kills the workers.

With ``--single``, the item is run directly in the runner process instead.
"""

import multiprocessing as mp
import os
import queue
import signal
import sys
import threading
from argparse import ArgumentParser
from collections import defaultdict
from collections.abc import Callable, MutableMapping
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import pandas as pd
from rich.console import Console
from rich.live import Live

from .pipeline import BrainsetPipeline


def import_pipeline_cls_from_file(pipeline_filepath: Path) -> type[BrainsetPipeline]:
    import importlib.util

    spec = importlib.util.spec_from_file_location("pipeline_module", pipeline_filepath)
    pipeline_module = importlib.util.module_from_spec(spec)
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


def _init_worker(
    pipeline_file: Path,
    manifest: pd.DataFrame,
    statuses: MutableMapping[Any, str],
    kwargs: dict[str, Any],
):
    """Set up a worker process: create its pipeline, reused for all its items.

    Args:
        pipeline_file: Path to the ``pipeline.py`` file.
        manifest: Manifest returned by the pipeline's ``get_manifest()``.
        statuses: Status of each item by its id, shared between all processes.
        kwargs: Arguments for the pipeline's constructor.
    """
    # Die on Ctrl-C right away, rather than report it as a failed item
    signal.signal(signal.SIGINT, signal.SIG_DFL)

    global _pipeline, _items
    _pipeline = import_pipeline_cls_from_file(pipeline_file)(**kwargs)
    _pipeline._statuses = statuses
    _items = list(manifest.itertuples())


def _run_item(i: int):
    """Download and process one manifest item. Runs in a worker process.

    Args:
        i: Row number of the item in the manifest.
    """
    _pipeline._run_item_on_parallel_worker(_items[i])


def _supervise_worker(
    work: queue.SimpleQueue[tuple[int, Any]],
    stop: threading.Event,
    statuses: MutableMapping[Any, str],
    start_worker: Callable[[], ProcessPoolExecutor],
    console: Console,
):
    """Run items from ``work`` on one worker process at a time, until none are left.

    - Runs in a thread of the main process.
    - A worker (process) is reused for many items and is only replaced if it dies.
    - If the worker dies, its item is marked as ``FAILED`` and a new worker takes over.

    Args:
        work: Items left to run, as (row number, id) pairs. Shared by all threads.
        stop: When set, no more items are started.
        statuses: Status of each item by its id, shared between all processes.
        start_worker: Returns a new pool with a single worker process.
        console: Where to print why a worker failed.
    """
    worker = start_worker()

    while not stop.is_set():
        try:
            i, id = work.get_nowait()
        except queue.Empty:
            break

        try:
            worker.submit(_run_item, i).result()
        except BaseException as e:  # includes a worker's SystemExit
            if stop.is_set():
                break

            statuses[id] = "FAILED"
            console.print(f"{id}: {e!r}", markup=False)

            worker.shutdown()
            worker = start_worker()

    worker.shutdown()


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
    # Workers inherit this. Else each one starts a thread per CPU core
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    interrupted = threading.Event()
    stop = threading.Event()

    def on_signal(*_):
        # Don't raise here: it could interrupt the cleanup and leave workers running
        interrupted.set()
        stop.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, on_signal)

    work = queue.SimpleQueue()
    for item in enumerate(manifest.index):
        work.put(item)

    ctx = mp.get_context("spawn")
    console = Console()

    with ctx.Manager() as manager:
        statuses = manager.dict()

        def start_worker():
            return ProcessPoolExecutor(
                max_workers=1,
                mp_context=ctx,
                initializer=_init_worker,
                initargs=(pipeline_file, manifest, statuses, kwargs),
            )

        with (
            ThreadPoolExecutor(max_workers=cores) as threads,
            Live(console=console, refresh_per_second=10) as live,
        ):
            pending = {
                threads.submit(
                    _supervise_worker, work, stop, statuses, start_worker, console
                )
                for _ in range(cores)
            }

            try:
                while pending:
                    done, pending = wait(pending, timeout=0.1)

                    if interrupted.is_set():
                        raise KeyboardInterrupt

                    # Make main thread raise if a supervisor thread raised.
                    for future in done:
                        future.result()

                    final = statuses.copy()
                    live.update(generate_status_table(final))

            except BaseException:
                # Possible exception sources:
                # - The KeyboardInterrupt above.
                # - A crash in a supervisor thread.
                # - A crash in the status manager.
                #
                # Kill the workers, else we would wait for their current items to finish
                stop.set()
                while wait(pending, timeout=0.1).not_done:
                    for process in mp.active_children():
                        process.kill()
                raise

    num_failed = len(manifest) - sum(s == "DONE" for s in final.values())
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

    pipeline_cls = import_pipeline_cls_from_file(args.pipeline_file)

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
