# SPDX-License-Identifier: Apache-2.0
"""MIVFP4 / MIVFP4e Native M5 Ultra Quantization & Lossless Transcode Manager."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Callable, Optional
import uuid

from .oq_manager import (
    HAS_MLX,
    QuantStatus,
    QuantTask,
    _ACTIVE_STATUSES,
    _QuantCancelled,
    _dir_size,
    _format_size,
    _safetensors_size,
    _source_model_names,
)

logger = logging.getLogger(__name__)


def _ensure_miv_tools_importable() -> tuple[Any, Any]:
    """Locate bundled (`ModelTools/miv_tools`) or monorepo (`packer/` + `encoder/`) MIVFP4 tools."""
    here = Path(__file__).resolve()
    single_dirs = [
        here.parents[2] / "miv_tools",  # MIV.app bundled ModelTools/miv_tools
    ]
    for cand in single_dirs:
        if (cand / "m5_artifact.py").is_file() and (cand / "m5_mivfp4_quantize.py").is_file():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            import m5_artifact as ma  # type: ignore
            import m5_mivfp4_quantize as mq  # type: ignore

            return ma, mq

    repo_roots = [
        here.parents[4] if len(here.parents) > 4 else here.parents[-1],  # miv-app/ModelTools/Snapshot/omlx/admin -> repo root
        here.parents[3],  # omlx/omlx/admin -> repo root
        here.parents[5] if len(here.parents) > 5 else here.parents[-1],
    ]
    for root in repo_roots:
        packer_dir = root / "packer"
        encoder_dir = root / "encoder"
        if (packer_dir / "m5_artifact.py").is_file() and (encoder_dir / "m5_mivfp4_quantize.py").is_file():
            for d in (str(encoder_dir), str(packer_dir)):
                if d not in sys.path:
                    sys.path.insert(0, d)
            import m5_artifact as ma  # type: ignore
            import m5_mivfp4_quantize as mq  # type: ignore

            return ma, mq
        legacy = root / "miv" / "tools"
        if (legacy / "m5_artifact.py").is_file() and (legacy / "m5_mivfp4_quantize.py").is_file():
            if str(legacy) not in sys.path:
                sys.path.insert(0, str(legacy))
            import m5_artifact as ma  # type: ignore
            import m5_mivfp4_quantize as mq  # type: ignore

            return ma, mq
    raise RuntimeError("MIVFP4 quantizer tools (m5_artifact.py / m5_mivfp4_quantize.py) not found")


def classify_source_for_ui(model_path: str | Path) -> dict[str, Any]:
    """Return UI-ready MIVFP4 source classification dict for a model directory."""
    try:
        _, mq = _ensure_miv_tools_importable()
        cls = mq.classify_mivfp4_source(model_path)
        return {
            "mivfp4_source_kind": cls.kind,
            "mivfp4_recommended_tier": cls.recommended_tier,
            "mivfp4_allow_quantize": cls.allow_mivfp4,
            "mivfp4_allow_transcode": cls.allow_transcode,
            "mivfp4_reason": cls.reason,
        }
    except Exception as exc:
        return {
            "mivfp4_source_kind": "unsupported",
            "mivfp4_recommended_tier": "blocked",
            "mivfp4_allow_quantize": False,
            "mivfp4_allow_transcode": False,
            "mivfp4_reason": str(exc),
        }


def find_companion_dflash2_dir(source_dir: Path, model_dirs: list[Path], config: dict[str, Any]) -> str:
    """Auto-discover a matching DFlash2 draft model directory across configured model roots."""
    tc = config.get("text_config") or {}
    target_h = int(tc.get("hidden_size") or config.get("hidden_size") or 0)
    if target_h <= 0:
        return ""
    for root in model_dirs:
        if not root.is_dir():
            continue
        try:
            entries = list(root.iterdir())
        except OSError:
            continue
        for sub in entries:
            if not sub.is_dir() or sub == source_dir or sub.name.startswith("."):
                continue
            cfg_p = sub / "config.json"
            if not cfg_p.is_file():
                continue
            try:
                dcfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                archs = dcfg.get("architectures") or []
                is_df = "dflash_config" in dcfg or any("DFlash" in str(a) for a in archs)
                if is_df and int(dcfg.get("hidden_size") or 0) == target_h:
                    if any(sub.glob("*.safetensors")):
                        return str(sub)
            except Exception:
                continue
    return ""


class MIVFP4Manager:
    """Manages MIVFP4 / MIVFP4e quantization and MXFP4/NVFP4 lossless transcoding jobs."""

    def __init__(
        self,
        model_dirs: list[str],
        shared_sem: Optional[asyncio.Semaphore] = None,
        on_complete: Optional[Callable] = None,
    ):
        self._model_dirs = [Path(d) for d in model_dirs]
        self._output_dir = self._model_dirs[0] if self._model_dirs else Path(".")
        self._tasks: dict[str, QuantTask] = {}
        self._active_tasks: dict[str, asyncio.Task] = {}
        self._cancelled: set[str] = set()
        self._quant_sem = shared_sem or asyncio.Semaphore(1)
        self._on_complete = on_complete

    def update_model_dirs(self, model_dirs: list[str]) -> None:
        self._model_dirs = [Path(d) for d in model_dirs]
        if self._model_dirs:
            self._output_dir = self._model_dirs[0]

    def estimate(
        self,
        model_path: str,
        tier: str = "mivfp4e",
        closed_loop: bool = True,
        preserve_mtp: bool = False,
        sensitivity_model_path: str = "",
    ) -> dict[str, Any]:
        _, mq = _ensure_miv_tools_importable()
        return mq.estimate_mivfp4_job(
            model_path,
            tier=tier,
            closed_loop=closed_loop,
            preserve_mtp=preserve_mtp,
            sensitivity_model_path=sensitivity_model_path,
        )

    async def start_job(
        self,
        model_path: str,
        tier: str = "mivfp4e",
        closed_loop: bool = True,
        preserve_mtp: bool = False,
        sensitivity_model_path: str = "",
        dflash2_model_path: str = "",
    ) -> QuantTask:
        _, mq = _ensure_miv_tools_importable()
        source = Path(model_path).expanduser()
        if not source.is_dir() or not (source / "config.json").is_file():
            raise ValueError(f"Model not found: {model_path}")

        cls = mq.classify_mivfp4_source(source)
        if cls.kind == "oq_affine":
            raise ValueError(cls.reason)
        if cls.kind not in ("full_precision", "fp8", "mxfp4", "nvfp4", "mxfp4_fp8", "nvfp4_fp8"):
            raise ValueError(cls.reason or f"Unsupported source checkpoint: {model_path}")

        is_transcode_src = cls.kind in ("mxfp4", "nvfp4", "mxfp4_fp8", "nvfp4_fp8")
        eff_tier = "transcode" if is_transcode_src else tier
        if eff_tier == "transcode" and not is_transcode_src:
            raise ValueError("快速无损转码仅适用于 MXFP4 / NVFP4（含 +FP8 混合）源模型；全精度或纯 FP8 模型请选择 MIVFP4e 或 MIVFP4。")
        if eff_tier in ("mivfp4e", "mivfp4") and is_transcode_src:
            eff_tier = "transcode"

        source_size = _safetensors_size(source)
        if source_size == 0:
            raise ValueError(f"No .safetensors files found in {model_path}")

        with (source / "config.json").open("r", encoding="utf-8") as fh:
            cfg = json.load(fh)

        model_name, output_base = _source_model_names(source)
        suffix = "-mivfp4e" if (eff_tier == "mivfp4e" or cls.kind.endswith("_fp8")) else "-mivfp4"
        if preserve_mtp:
            suffix += "-mtp"
        output_name = f"{output_base}{suffix}"
        output_path = self._output_dir / output_name
        if output_path.exists():
            raise ValueError(
                f"Output directory already exists: {output_path}. Delete it first via the Models tab."
            )

        for existing in self._tasks.values():
            if existing.output_path == str(output_path) and existing.status in _ACTIVE_STATUSES:
                raise ValueError(f"Another quantization is already writing to {output_path}")

        eff_dflash2 = dflash2_model_path.strip() if dflash2_model_path else ""
        if closed_loop and eff_tier != "transcode" and not eff_dflash2:
            eff_dflash2 = find_companion_dflash2_dir(source, self._model_dirs, cfg)

        task_id = f"mivfp4-{uuid.uuid4()}"
        bpw_level = 4.7 if eff_tier == "mivfp4e" else 4.5
        task = QuantTask(
            task_id=task_id,
            model_name=model_name,
            model_path=str(source),
            oq_level=bpw_level,
            output_name=output_name,
            output_path=str(output_path),
            source_size=source_size,
            sensitivity_model_path=sensitivity_model_path,
            preserve_mtp=preserve_mtp,
            enhanced=closed_loop,
            hadamard=True,
        )
        task.progress_meta = {
            "engine": "mivfp4",
            "tier": eff_tier,
            "closed_loop": bool(closed_loop),
            "dflash2_model_path": eff_dflash2,
            "source_repo": model_name,
        }
        self._tasks[task_id] = task
        self._active_tasks[task_id] = asyncio.create_task(self._run_job(task_id))
        return task

    async def _run_job(self, task_id: str) -> None:
        task = self._tasks[task_id]
        meta = dict(task.progress_meta or {})
        eff_tier = str(meta.get("tier") or "mivfp4e")
        closed_loop = bool(meta.get("closed_loop", True))
        dflash2_path = str(meta.get("dflash2_model_path") or "")
        source_repo = str(meta.get("source_repo") or task.model_name)

        try:
            async with self._quant_sem:
                if task_id in self._cancelled:
                    return
                _, mq = _ensure_miv_tools_importable()
                task.status = QuantStatus.LOADING
                task.started_at = time.time()
                task.phase = f"Preparing {eff_tier.upper()}..."
                task.progress = 5.0

                def _cb(
                    phase: str,
                    pct: float,
                    detail: str = "",
                    cb_meta: dict[str, Any] | None = None,
                ) -> None:
                    if task_id in self._cancelled:
                        raise _QuantCancelled(f"Task {task_id} cancelled")
                    if phase == "saving":
                        task.status = QuantStatus.SAVING
                    elif phase in ("quantizing", "imatrix"):
                        task.status = QuantStatus.QUANTIZING
                    else:
                        task.status = QuantStatus.LOADING
                    task.phase = detail or phase
                    task.progress_detail = detail
                    if cb_meta:
                        task.progress_meta = {**meta, **cb_meta}
                    task.progress = float(pct)

                await asyncio.to_thread(
                    mq.quantize_to_mivfp4,
                    task.model_path,
                    task.output_path,
                    source_repo,
                    tier=eff_tier,
                    closed_loop=closed_loop,
                    preserve_mtp=task.preserve_mtp,
                    sensitivity_model_path=task.sensitivity_model_path or None,
                    dflash2_dir=dflash2_path or None,
                    progress_cb=_cb,
                )

                if task_id in self._cancelled:
                    return
                task.status = QuantStatus.COMPLETED
                task.progress = 100.0
                task.phase = "Completed"
                task.progress_detail = ""
                task.completed_at = time.time()
                task.output_size = _dir_size(Path(task.output_path))
                if self._on_complete:
                    res = self._on_complete()
                    if asyncio.iscoroutine(res):
                        await res
        except (asyncio.CancelledError, _QuantCancelled):
            task.status = QuantStatus.CANCELLED
            shutil.rmtree(Path(task.output_path), ignore_errors=True)
        except Exception as exc:
            if task_id not in self._cancelled:
                task.status = QuantStatus.FAILED
                task.error = str(exc)
                task.completed_at = time.time()
                logger.exception("MIVFP4 job failed: %s -> %s", task.model_name, exc)
                shutil.rmtree(Path(task.output_path), ignore_errors=True)
        finally:
            self._active_tasks.pop(task_id, None)

    async def cancel_job(self, task_id: str) -> bool:
        task = self._tasks.get(task_id)
        if task is None or task.status not in _ACTIVE_STATUSES:
            return False
        self._cancelled.add(task_id)
        task.status = QuantStatus.CANCELLED
        active = self._active_tasks.pop(task_id, None)
        if active and not active.done():
            try:
                await asyncio.wait_for(asyncio.shield(active), timeout=20.0)
            except Exception:
                active.cancel()
        shutil.rmtree(Path(task.output_path), ignore_errors=True)
        if HAS_MLX:
            try:
                import mlx.core as mx

                mx.synchronize()
                mx.clear_cache()
            except Exception:
                pass
        return True

    def remove_task(self, task_id: str) -> bool:
        task = self._tasks.get(task_id)
        if task is None or task.status in _ACTIVE_STATUSES:
            return False
        del self._tasks[task_id]
        self._cancelled.discard(task_id)
        return True

    def get_tasks(self) -> list[dict[str, Any]]:
        return [t.to_dict() for t in self._tasks.values()]

    def has_task(self, task_id: str) -> bool:
        return task_id in self._tasks

    async def shutdown(self) -> None:
        for tid in list(self._active_tasks):
            await self.cancel_job(tid)
