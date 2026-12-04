"""Export local FP32 PyTorch Whisper model to FP32 ONNX graphs via Optimum."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
from typing import Any

from optimum.exporters.onnx import main_export
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def inventory_directory(directory: Path) -> dict[str, dict[str, Any]]:
    files: dict[str, dict[str, Any]] = {}
    for item in sorted(directory.rglob("*")):
        if item.is_file():
            rel = item.relative_to(directory).as_posix()
            files[rel] = {
                "size_bytes": item.stat().st_size,
                "sha256": sha256_file(item),
            }
    return files


def get_exporter_versions() -> dict[str, str | None]:
    pkgs = ["torch", "transformers", "optimum", "optimum-onnx", "onnx", "onnxruntime", "numpy"]
    out: dict[str, str | None] = {}
    for pkg in pkgs:
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export FP32 Whisper model to ONNX.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/onnx_export.yaml")
    parser.add_argument("--source", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--opset", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["export"]

    source_dir = args.source or (REPO_ROOT / cfg["source_model_dir"])
    output_dir = args.output or (REPO_ROOT / cfg["output_dir"])
    if not source_dir.is_absolute():
        source_dir = REPO_ROOT / source_dir
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir

    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source model directory not found: {source_dir}")

    opset = args.opset if args.opset is not None else cfg.get("opset")
    output_dir.mkdir(parents=True, exist_ok=True)

    export_kwargs = {
        "model_name_or_path": str(source_dir),
        "output": output_dir,
        "task": cfg["task"],
        "opset": opset,
        "device": cfg["device"],
        "dtype": cfg["dtype"],
        "optimize": cfg.get("optimize"),
        "monolith": bool(cfg.get("monolith", False)),
        "no_post_process": bool(cfg.get("no_post_process", True)),
        "framework": cfg.get("framework", "pt"),
        "atol": cfg.get("atol"),
        "local_files_only": True,
        "do_validation": True,
        "slim": bool(cfg.get("slim", False)),
    }

    print(f"Exporting {source_dir} -> {output_dir}")
    print(f"Task={export_kwargs['task']}, dtype={export_kwargs['dtype']}, no_post_process={export_kwargs['no_post_process']}")

    main_export(**export_kwargs)

    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_model_dir": str(source_dir),
        "output_model_dir": str(output_dir),
        "export_config": {k: (str(v) if isinstance(v, Path) else v) for k, v in export_kwargs.items()},
        "versions": get_exporter_versions(),
        "source_artifacts": inventory_directory(source_dir),
        "exported_artifacts": inventory_directory(output_dir),
    }

    meta_out = REPO_ROOT / "results/onnx_fp32/export_metadata.json"
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    with meta_out.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nExport complete! Metadata written to {meta_out}")
    for name, info in metadata["exported_artifacts"].items():
        print(f"  {name}: {info['size_bytes']:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
