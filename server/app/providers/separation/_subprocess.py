"""Run an external separation runner, relaying its `OPENDUB_PROGRESS <fraction> <message>` lines."""
from __future__ import annotations

import asyncio
import contextlib
import math
from pathlib import Path

from ..base import ProgressFn


async def run_streaming(cmd: list[str], cwd: Path, progress: ProgressFn) -> tuple[int, list[str]]:
    """Return (exit code, last output lines); the child is killed and reaped on cancellation."""
    proc = await asyncio.create_subprocess_exec(
        *cmd, cwd=str(cwd), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )
    assert proc.stdout is not None
    tail: list[str] = []
    fraction = 0.0

    def consume(raw: bytes) -> None:
        nonlocal fraction
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            return
        tail.append(line[-2000:])
        del tail[:-20]
        if line.startswith("OPENDUB_PROGRESS "):
            _, _, remaining = line.partition(" ")
            value, _, message = remaining.partition(" ")
            try:
                number = float(value)
                if math.isfinite(number):
                    fraction = max(fraction, min(0.99, max(0.0, number)))
            except ValueError:
                pass
            progress(fraction, message)
        else:
            progress(fraction, line[-2000:])

    buffer = b""
    try:
        while block := await proc.stdout.read(4096):
            buffer += block
            while b"\n" in buffer or b"\r" in buffer:
                indexes = [i for i in (buffer.find(b"\n"), buffer.find(b"\r")) if i >= 0]
                end = min(indexes)
                consume(buffer[:end])
                buffer = buffer[end + 1:]
            # A verbose dependency must not grow memory without a newline.
            if len(buffer) > 8192:
                consume(buffer[:8192])
                buffer = buffer[8192:]
        consume(buffer)
        return await proc.wait(), tail
    finally:
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
