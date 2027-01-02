"""Check processed brainsets for event times that are not registered as timekeys.

These are not shifted when slicing, so they are silently wrong.

Usage: python scripts/check_timekeys.py <processed_dir>
"""

import sys
from pathlib import Path

import h5py
import numpy as np

MIN_INTERVALS = 5


def holds_times(x: np.ndarray, start: np.ndarray, end: np.ndarray) -> bool:
    """Whether the values of ``x`` follow the intervals: most are in or next to their
    own interval, but not in or next to the interval of another row."""
    if x.dtype.kind != "f" or len(x) < MIN_INTERVALS:
        return False
    x = x.reshape(len(x), -1)
    valid = np.isfinite(x)
    if valid.any(axis=1).sum() < MIN_INTERVALS:
        return False

    # events can be slightly outside, e.g. a cue before the start of the trial
    margin = np.median(end - start)

    def fraction_inside(shift):
        lo = np.roll(start, shift)[:, None] - margin
        hi = np.roll(end, shift)[:, None] + margin
        return ((x >= lo) & (x <= hi))[valid].mean()

    return fraction_inside(0) > 0.8 and fraction_inside(len(x) // 2) < 0.5


def find_missing_timekeys(path: Path) -> list[str]:
    missing = []

    def visit(name, group):
        if group.attrs.get("object") != "Interval":
            return
        timekeys = group.attrs["timekeys"].astype(str)
        start, end = group["start"][:], group["end"][:]
        for key, column in group.items():
            if key not in timekeys and holds_times(column[:], start, end):
                missing.append(f"{name}.{key}")

    with h5py.File(path, "r") as file:
        file.visititems(visit)
    return missing


def main(processed_dir: str) -> int:
    paths = sorted(Path(processed_dir).rglob("*.h5"))
    if not paths:
        print(f"No .h5 files found in {processed_dir}")
        return 1

    num_failed = 0
    for path in paths:
        if missing := find_missing_timekeys(path):
            num_failed += 1
            print(f"{path.relative_to(processed_dir)}: {', '.join(missing)}")

    if num_failed:
        print(
            f"\n{num_failed} of {len(paths)} files have columns that look like times but "
            "are not timekeys. Register them with `timekeys` when creating the Interval."
        )
        return 1
    print(f"Checked {len(paths)} files, no missing timekeys detected.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
