"""One model/environment per process. Run with python -m bench.suite.worker REQUEST OUTPUT."""
from __future__ import annotations

import json
import os
import random
import resource
import sys
import time
from pathlib import Path

from .adapters import Adapter, execute
from .schema import ModelSpec, digest
from .scoring import validate_prediction


def redact(message: str) -> str:
    for key, value in os.environ.items():
        if len(value) >= 4 and any(tag in key.upper() for tag in ("TOKEN", "SECRET", "API_KEY")):
            message = message.replace(value, "[redacted]")
    return message[:2000]


def seed_everything(seed: int, ml: bool) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed % 2 ** 32)
    except ImportError:
        pass
    if ml:
        try:
            import torch
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except ImportError:
            pass


def synchronize() -> None:
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


def main() -> int:
    request_path, output_path = map(Path, sys.argv[1:])
    request = json.loads(request_path.read_text())
    model = ModelSpec.model_validate(request["model"])
    seed_everything(request["seed"], model.adapter not in ("baseline", "pipeline")
                    and model.category != "translation")
    adapter = Adapter(model, request["task"], request.get("self_hosted_hosts", []))
    work = Path(request["workdir"])
    failed = False
    with output_path.open("w") as stream:
        for i, row in enumerate(request["examples"]):
            # The seed follows the example ID, independent of skipping/resuming other examples.
            seed = int(digest([request["seed"], row["id"]])[:8], 16)
            random.seed(seed)
            if "numpy" in sys.modules:
                sys.modules["numpy"].random.seed(seed)
            if "torch" in sys.modules:
                sys.modules["torch"].manual_seed(seed)
            directory = work / "artifacts" / digest(row["id"])[:16]
            directory.mkdir(parents=True, exist_ok=True)
            started = time.perf_counter()
            result = {"id": row["id"], "seed": seed, "status": "ok",
                      "timing_kind": "first_call" if i == 0 else "subsequent_call"}
            try:
                synchronize()
                result["prediction"] = execute(adapter, row, directory)
                synchronize()
                validate_prediction(request["task"], result["prediction"])
            except Exception as exc:
                result.update(status="failed", reason=redact(f"{type(exc).__name__}: {exc}"))
                failed = True
            result["seconds"] = time.perf_counter() - started
            result["peak_process_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            if result["status"] == "failed" and "out of memory" in result["reason"].lower():
                return 3
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
