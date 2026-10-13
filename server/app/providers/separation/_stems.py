"""Publish a validated separation result without leaving partially copied stems."""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path


def publish_stems(pairs: list[tuple[Path, Path]]) -> None:
    """Stage complete files on their destination filesystems, then replace with rollback.

    A disk-full copy cannot truncate an existing stem. Individual replacements are atomic;
    the pair is rolled back on a publication error (not a transaction across process crashes).
    """
    if len({destination.resolve() for _, destination in pairs}) != len(pairs):
        raise ValueError("Separation output paths must be distinct")
    staged: list[tuple[Path, Path, Path | None]] = []
    committed: list[tuple[Path, Path, Path | None]] = []
    directories: list[Path] = []
    retained: set[Path] = set()
    try:
        for source, destination in pairs:
            destination.parent.mkdir(parents=True, exist_ok=True)
            directory = Path(tempfile.mkdtemp(prefix=".separation-publish-", dir=destination.parent))
            directories.append(directory)
            ready = directory / "ready.wav"
            shutil.copyfile(source, ready)
            previous = None
            if destination.exists():
                previous = directory / "previous.wav"
                try:
                    os.link(destination, previous)
                except OSError:
                    shutil.copyfile(destination, previous)
            staged.append((ready, destination, previous))
        for entry in staged:
            ready, destination, _ = entry
            ready.replace(destination)
            committed.append(entry)
    except BaseException as exc:
        for ready, destination, previous in reversed(committed):
            try:
                if previous is None:
                    destination.unlink(missing_ok=True)
                else:
                    previous.replace(destination)
            except OSError:
                # Keep the recovery copy if the filesystem itself prevents rollback.
                retained.add(ready.parent)
                exc.add_note(f"Could not restore {destination}; recovery files: {ready.parent}")
        raise
    finally:
        for directory in directories:
            if directory not in retained:
                shutil.rmtree(directory, ignore_errors=True)
