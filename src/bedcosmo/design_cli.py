"""Startup feedback and output handling for design-pool commands."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from typing import Callable

import numpy as np

from bedcosmo.artifacts import (
    DESIGN_PLOT_FILENAME,
    DESIGN_PROVENANCE_FILENAME,
    DESIGNS_FILENAME,
    write_design_dir,
)


def print_design_arguments(settings: dict, *, mode: str | None = None) -> None:
    heading = f"Design arguments ({mode})" if mode else "Design arguments"
    lines = [f"  --{key.replace('_', '-')} = {value}" for key, value in settings.items()]
    print("\n".join([heading, *lines]), flush=True)


def _replace_design_dir(design_dir: Path, replacement: Path, original: os.stat_result) -> None:
    backup_dir = Path(mkdtemp(prefix=f".{design_dir.name}-backup-", dir=design_dir.parent))
    previous = backup_dir / design_dir.name
    try:
        design_dir.rename(previous)
        try:
            current = previous.lstat()
            if not os.path.samestat(current, original) or current.st_mtime_ns != original.st_mtime_ns:
                raise FileExistsError(
                    f"Design directory changed while preparing the replacement at {design_dir}. "
                    "Rerun to review it."
                )
            replacement.rename(design_dir)
        except (OSError, KeyboardInterrupt):
            if not os.path.lexists(design_dir):
                previous.rename(design_dir)
            raise
        shutil.rmtree(previous)
    finally:
        if previous.exists():
            print(f"Previous design directory saved at {previous}", file=sys.stderr)
        else:
            backup_dir.rmdir()


def write_design_pool(
    parser: argparse.ArgumentParser,
    designs_dir: str,
    name: str,
    designs: np.ndarray,
    provenance: dict,
    *,
    plot: Callable[[Path], None] | None = None,
) -> Path | None:
    """Write a CLI design pool, returning None when the user declines replacement."""
    design_dir = Path(designs_dir).expanduser().resolve() / name

    def write_pool(parent: Path) -> Path:
        output = write_design_dir(parent, design_dir.name, designs, provenance)
        if plot is not None:
            plot(output / DESIGN_PLOT_FILENAME)
        return output

    if os.path.lexists(design_dir):
        pool_files = {DESIGNS_FILENAME, DESIGN_PLOT_FILENAME, DESIGN_PROVENANCE_FILENAME}
        if design_dir.is_symlink() or not design_dir.is_dir() or any(
            entry.name not in pool_files or entry.is_symlink() or not entry.is_file()
            for entry in design_dir.iterdir()
        ):
            parser.error(
                f"{design_dir} contains other files or is not a regular design directory. "
                "Choose another --name."
            )
        original = design_dir.stat()
        if not sys.stdin.isatty():
            parser.error(
                f"Design directory already exists at {design_dir}. "
                "Choose another --name or rerun in a terminal to confirm replacement."
            )
        try:
            answer = input(f"Overwrite the existing design pool at {design_dir}? [y/N] ")
        except EOFError:
            answer = ""
        if answer.strip().lower() not in {"y", "yes"}:
            print(f"Keeping the existing design pool at {design_dir}.", file=sys.stderr)
            return None

        with TemporaryDirectory(prefix=f".{design_dir.name}-new-", dir=design_dir.parent) as staging:
            replacement = write_pool(Path(staging))
            try:
                _replace_design_dir(design_dir, replacement, original)
            except (FileExistsError, FileNotFoundError) as error:
                parser.error(str(error))
    else:
        try:
            write_pool(design_dir.parent)
        except FileExistsError:
            parser.error(f"Design directory already exists at {design_dir}. Rerun to review it.")
    return design_dir
