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

_DFLASH2_QUANT_MODES = ("q8", "mivfp4", "bf16")
_DEFAULT_DFLASH2_QUANT = "q8"
_DEFAULT_ENGRAM_FORMAT = "fp8"


def _normalize_engram_format(value: str | None) -> str:
    norm = str(value or "").strip().lower()
    if norm in ("fp8", "q6"):
        return norm
    return _DEFAULT_ENGRAM_FORMAT


def _is_deepseek_v41_config(cfg: dict[str, Any]) -> bool:
    if not isinstance(cfg, dict):
        return False
    tc = cfg.get("text_config") or cfg
    mt = str(tc.get("model_type") or cfg.get("model_type") or "").lower()
    archs = " ".join(str(a).lower() for a in (cfg.get("architectures") or []))
    if "deepseek_v41" in mt or "deepseek_v4" in mt or "deepseekv41" in archs or "deepseekv4" in archs:
        return True
    return bool(tc.get("kv_source_layer_ids") and (tc.get("engram_vocab_size") or tc.get("engram_num_layers")))


def _host_physical_ram_bytes() -> int:
    try:
        import os

        return int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except Exception:
        return 0


def _ensure_mivt_tools_importable() -> Any:
    """Locate bundled (`ModelTools/miv_tools`) or monorepo (`encoder/` + `packer/`) MIVT quantizer."""
    here = Path(__file__).resolve()
    single_dirs = [here.parents[2] / "miv_tools"]
    for cand in single_dirs:
        if (cand / "m5_artifact.py").is_file() and (cand / "m5_mivt_quantize.py").is_file():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            import m5_mivt_quantize as mvt  # type: ignore

            return mvt

    repo_roots = [
        here.parents[4] if len(here.parents) > 4 else here.parents[-1],
        here.parents[3],
        here.parents[5] if len(here.parents) > 5 else here.parents[-1],
    ]
    for root in repo_roots:
        packer_dir = root / "packer"
        encoder_dir = root / "encoder"
        if (packer_dir / "m5_artifact.py").is_file() and (encoder_dir / "m5_mivt_quantize.py").is_file():
            for d in (str(encoder_dir), str(packer_dir)):
                if d not in sys.path:
                    sys.path.insert(0, d)
            import m5_mivt_quantize as mvt  # type: ignore

            return mvt
    raise RuntimeError("MIVT quantizer tool (m5_mivt_quantize.py) not found")


def _normalize_dflash2_quant(value: str | None) -> str:
    raw = str(value or "").strip().lower()
    if not raw:
        return _DEFAULT_DFLASH2_QUANT
    if raw.startswith("dflash2_"):
        raw = raw[len("dflash2_") :]
    if raw not in _DFLASH2_QUANT_MODES:
        raise ValueError(
            f"Unsupported DFlash2 precision {value!r}; expected one of {_DFLASH2_QUANT_MODES}"
        )
    return raw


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
    """Return UI-ready MIVFP4/MIVT2.5e source classification dict for a model directory."""
    try:
        _, mq = _ensure_miv_tools_importable()
        cls = mq.classify_mivfp4_source(model_path)
        cfg_path = Path(model_path).expanduser() / "config.json"
        is_dsv41 = False
        if cfg_path.is_file():
            try:
                is_dsv41 = _is_deepseek_v41_config(json.loads(cfg_path.read_text(encoding="utf-8")))
            except Exception:
                is_dsv41 = False
        rec_tier = cls.recommended_tier
        if is_dsv41 and cls.kind != "oq_affine":
            ram_b = _host_physical_ram_bytes()
            rec_tier = "mivt25e" if (ram_b <= 0 or ram_b <= 272 * (1 << 30)) else "mivfp4e"
        return {
            "mivfp4_source_kind": cls.kind,
            "mivfp4_recommended_tier": rec_tier,
            "mivfp4_allow_quantize": cls.allow_mivfp4 or is_dsv41,
            "mivfp4_allow_transcode": cls.allow_transcode,
            "mivfp4_reason": cls.reason,
            "is_deepseek_v41": is_dsv41,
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


def inspect_model_capability(model_path: str) -> dict[str, Any]:
    """O(1) capability classification for Models and Quantization screens."""
    source = Path(model_path).expanduser()
    out: dict[str, Any] = {
        "path": str(source),
        "status": "unsupported",  # ready | needs_repack | needs_quantize | unsupported
        "is_draft": False,
        "format_label": "",
        "source_kind": "unknown",
        "can_quantize": False,
        "can_repack": False,
        "has_miv": False,
        "reason": "",
    }
    if not source.is_dir():
        out["reason"] = "目录不存在"
        return out

    cfg_path = source / "config.json"
    cfg: dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}

    archs = [str(a) for a in (cfg.get("architectures") or [])]
    is_draft = bool(cfg.get("dflash_config") or "DFlash2DraftModel" in archs)
    is_dsv41 = _is_deepseek_v41_config(cfg)
    out["is_draft"] = is_draft
    out["is_deepseek_v41"] = is_dsv41

    # Check for existing native .miv / .omlxm5 artifact
    miv_files = [
        p for p in source.iterdir()
        if p.is_file() and not p.name.startswith(".")
        and p.suffix.lower() in (".miv", ".omlxm5")
        and p.name.lower() not in ("mtp.miv", "mtp.omlxm5")
    ]
    has_miv = bool(miv_files)
    out["has_miv"] = has_miv

    # Detect format label from model_pack.json / config.json
    pack_meta_path = source / "model_pack.json"
    pack_meta: dict[str, Any] = {}
    pack_tier = ""
    if pack_meta_path.is_file():
        try:
            parsed = json.loads(pack_meta_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                pack_meta = parsed
                pack_tier = str(parsed.get("tier") or "")
        except Exception:
            pass

    qcfg = cfg.get("quantization") or cfg.get("quantization_config") or {}
    q_bits = qcfg.get("bits")
    q_gs = qcfg.get("group_size")
    dtype_str = str(cfg.get("torch_dtype") or cfg.get("dtype") or "").lower()

    has_safetensors = any(p.is_file() and p.suffix == ".safetensors" for p in source.iterdir())
    has_gguf = any(p.is_file() and p.suffix.lower() == ".gguf" for p in source.iterdir())
    if has_gguf and not has_miv and not has_safetensors:
        out["format_label"] = "GGUF"
        out["source_kind"] = "gguf"
        out["reason"] = "MIV 引擎不支持 GGUF 格式"
        return out

    try:
        ma, mq = _ensure_miv_tools_importable()
    except Exception as exc:
        if has_miv:
            out["status"] = "ready"
            out["format_label"] = pack_tier.upper() if pack_tier else ".miv"
            out["source_kind"] = "dflash2" if is_draft else "miv"
        else:
            out["reason"] = str(exc)
        return out

    if has_miv:
        out["status"] = "ready"
        if is_draft:
            df_q = str(pack_meta.get("dflash2_quant") or "").strip().lower()
            if not df_q and pack_tier.lower().startswith("dflash2_"):
                df_q = pack_tier.lower()[len("dflash2_") :]
            out["format_label"] = f"DFlash2 {df_q.upper()} (.miv)" if df_q else "DFlash2 (.miv)"
            out["source_kind"] = "dflash2"
            if has_safetensors:
                out["can_repack"] = True
        elif pack_tier.lower() in ("mivt25e", "mivt2.5e"):
            out["format_label"] = "MIVT2.5e"
            out["source_kind"] = "mivt25e"
        elif pack_tier.lower() == "mivfp4e":
            out["format_label"] = "MIVFP4e"
            out["source_kind"] = "mivfp4e"
        elif pack_tier.lower() == "mivfp4":
            out["format_label"] = "MIVFP4"
            out["source_kind"] = "mivfp4"
        elif q_bits and q_gs:
            out["format_label"] = f"oQ{q_bits}-g{q_gs} (.miv)"
            out["source_kind"] = "oq_affine"
        else:
            out["format_label"] = ".miv"
            out["source_kind"] = "miv"
        # Also report if raw BF16/FP16/FP8 safetensors exist for quantization screen
        if has_safetensors and not is_draft:
            try:
                cls = mq.classify_mivfp4_source(source)
                if cls.kind in ("full_precision", "fp8"):
                    out["can_quantize"] = True
                elif cls.kind in ("mxfp4", "nvfp4", "mxfp4_fp8", "nvfp4_fp8", "oq_affine"):
                    out["source_kind"] = cls.kind
                    out["can_repack"] = True
            except Exception:
                pass
        return out

    if not cfg_path.is_file() or not has_safetensors:
        out["reason"] = "缺少 config.json 或 safetensors 权重文件"
        return out

    try:
        cls = mq.classify_mivfp4_source(source)
    except Exception as exc:
        out["reason"] = str(exc)
        return out

    out["source_kind"] = cls.kind

    # Run fast packer capability gate
    try:
        allow_pad = cls.kind in ("mxfp4", "nvfp4", "mxfp4_fp8", "nvfp4_fp8")
        inspect_res = ma.inspect_source_checkpoint(
            source,
            nax_pretile=True,
            artifact_version=ma.VERSION_V2,
            allow_canonical_pad64=allow_pad,
        )
        eligible = bool(inspect_res.get("eligible", False))
        blocker_reason = str(inspect_res.get("reason") or "")
        blocker_code = str(inspect_res.get("blocker_code") or "")
    except Exception as exc:
        eligible = False
        blocker_reason = str(exc)
        blocker_code = "inspect_error"

    if is_draft:
        out["source_kind"] = "dflash2"
        out["format_label"] = "DFlash2 草稿"
        if eligible:
            out["status"] = "needs_repack"
            out["can_repack"] = True
            out["reason"] = "支持打包为 .miv（默认 Q8 省显存提速，可在转换页切换 Q8 / MIVFP4 / BF16）"
        else:
            out["status"] = "unsupported"
            out["reason"] = blocker_reason or "不支持该草稿模型格式"
        return out

    if cls.kind == "oq_affine":
        bits_lbl = f"oQ{q_bits}" if q_bits else "oQ"
        gs_lbl = f"g{q_gs}" if q_gs else "g64/128"
        out["format_label"] = f"{bits_lbl} ({gs_lbl})"
        if eligible:
            out["status"] = "needs_repack"
            out["can_repack"] = True
            out["reason"] = "点击运行将自动 NAX 预排布打包为 .miv（不改量化权重）"
        else:
            out["status"] = "unsupported"
            out["reason"] = blocker_reason or "不支持该 oQ 分组或架构"
        return out

    if cls.kind in ("mxfp4", "mxfp4_fp8"):
        out["format_label"] = "MXFP4+FP8" if cls.kind == "mxfp4_fp8" else "MXFP4"
        if eligible:
            out["status"] = "needs_repack"
            out["can_repack"] = True
            out["reason"] = "点击运行将自动打包重排为 .miv"
        else:
            out["status"] = "unsupported"
            out["reason"] = blocker_reason or "不支持该 MXFP4 模型架构"
        return out

    if cls.kind in ("nvfp4", "nvfp4_fp8"):
        out["format_label"] = "NVFP4+FP8" if cls.kind == "nvfp4_fp8" else "NVFP4"
        if eligible:
            out["status"] = "needs_repack"
            out["can_repack"] = True
            out["reason"] = "点击运行将自动无损转码并重排为 .miv"
        else:
            out["status"] = "unsupported"
            out["reason"] = blocker_reason or "不支持该 NVFP4 模型架构"
        return out

    if cls.kind == "full_precision":
        out["format_label"] = "FP16" if "16" in dtype_str and "bfloat" not in dtype_str else "BF16"
        out["can_quantize"] = True
        if eligible:
            out["status"] = "needs_repack"
            out["can_repack"] = True
            out["reason"] = "可直接重排打包运行，或前往量化模块量化为 MIVFP4 / MIVFP4e"
        else:
            # Unquantized MoE or unsupported direct BF16 -> can quantize if arch supported
            if blocker_code in ("unsupported_model_type", "unsupported_architecture"):
                out["status"] = "unsupported"
                out["can_quantize"] = False
                out["reason"] = blocker_reason or "不支持的模型架构"
            else:
                out["status"] = "needs_quantize"
                out["reason"] = "该全精度模型需先量化为 MIVFP4 / MIVFP4e 后运行"
        return out

    if cls.kind == "fp8":
        out["format_label"] = "FP8"
        if is_dsv41:
            out["status"] = "needs_quantize"
            out["can_quantize"] = True
            out["reason"] = "DeepSeek-V4.1 支持量化为 MIVT2.5e (256 GiB 档 · <= 205 GB) 或 MIVFP4e (512 GiB 档)"
        elif blocker_code in ("unsupported_model_type", "unsupported_architecture"):
            out["status"] = "unsupported"
            out["can_quantize"] = False
            out["reason"] = blocker_reason or "不支持的模型架构"
        else:
            out["status"] = "needs_quantize"
            out["can_quantize"] = True
            out["reason"] = "FP8 模型无法直接运行，请前往量化模块量化为 MIVFP4 / MIVFP4e"
        return out

    out["format_label"] = cls.kind.upper() if cls.kind else "未知"
    out["status"] = "unsupported"
    out["reason"] = cls.reason or blocker_reason or "不支持的模型格式"
    return out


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
        dflash2_quant: str = _DEFAULT_DFLASH2_QUANT,
        quantize_qwen4_hc: str = "auto",
        keep_mtp_hc_q8: bool = True,
        engram_format: str = _DEFAULT_ENGRAM_FORMAT,
        resume: bool = False,
    ) -> dict[str, Any]:
        _, mq = _ensure_miv_tools_importable()
        norm_tier = str(tier or "mivfp4e").strip().lower()
        eff_engram = _normalize_engram_format(engram_format)
        cfg: dict[str, Any] = {}
        cfg_p = Path(model_path).expanduser() / "config.json"
        if cfg_p.is_file():
            try:
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            except Exception:
                cfg = {}
        is_dsv41 = _is_deepseek_v41_config(cfg)
        if norm_tier in ("mivt25e", "mivt2.5e", "t2p5") or (is_dsv41 and norm_tier in ("mivfp4e", "mivt25e")):
            mvt = _ensure_mivt_tools_importable()
            mivt_tier = "A" if norm_tier in ("mivt25e", "mivt2.5e", "t2p5") else "B"
            est = mvt.estimate_mivt_job(
                model_path,
                tier=mivt_tier,
                engram_format=eff_engram,
                with_mtp=True,
            )
            res_b = int(est["total_resident_bytes"])
            disk_b = int(est["total_disk_bytes"])
            return {
                "source_kind": "fp8",
                "recommended_tier": str(est.get("recommended_tier") or "mivt25e"),
                "effective_tier": "mivt25e" if mivt_tier == "A" else "mivfp4e",
                "effective_bpw": float(est.get("effective_bpw") or 2.55),
                "output_size_bytes": disk_b,
                "output_size_formatted": f"{disk_b / 1e9:.1f} GB",
                "memory_streaming_bytes": res_b,
                "memory_streaming_formatted": f"{res_b / (1 << 30):.1f} GiB",
                "dflash2_quant": _normalize_dflash2_quant(dflash2_quant),
                "engram_format": eff_engram,
                "model_miv_bytes": int(est["model_miv_bytes"]),
                "mtp_miv_bytes": int(est["mtp_miv_bytes"]),
                "engram_miv_bytes": int(est["engram_miv_bytes"]),
                "t3_ratio_pct": float(est["t3_ratio_pct"]),
                "t2p5_ratio_pct": float(est["t2p5_ratio_pct"]),
                "is_deepseek_v41": True,
            }

        eff_df_q = _normalize_dflash2_quant(dflash2_quant)
        est = mq.estimate_mivfp4_job(
            model_path,
            tier=tier,
            closed_loop=closed_loop,
            preserve_mtp=preserve_mtp,
            sensitivity_model_path=sensitivity_model_path,
            dflash2_quant=eff_df_q,
            quantize_qwen4_hc=quantize_qwen4_hc,
            keep_mtp_hc_q8=keep_mtp_hc_q8,
        )
        if isinstance(est, dict) and "dflash2_quant" not in est:
            est = {**est, "dflash2_quant": eff_df_q}
        return est

    async def start_job(
        self,
        model_path: str,
        tier: str = "mivfp4e",
        closed_loop: bool = True,
        fwht64: Optional[bool] = None,
        preserve_mtp: bool = False,
        sensitivity_model_path: str = "",
        dflash2_model_path: str = "",
        dflash2_quant: str = _DEFAULT_DFLASH2_QUANT,
        quantize_qwen4_hc: str = "auto",
        keep_mtp_hc_q8: bool = True,
        hc_snr_fallback_db: float = 18.0,
        colocate_moe_gate_up: Optional[bool] = None,
        engram_format: str = _DEFAULT_ENGRAM_FORMAT,
        resume: bool = False,
    ) -> QuantTask:
        _, mq = _ensure_miv_tools_importable()
        source = Path(model_path).expanduser()
        if not source.is_dir() or not (source / "config.json").is_file():
            raise ValueError(f"Model not found: {model_path}")

        with (source / "config.json").open("r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        is_dsv41 = _is_deepseek_v41_config(cfg)
        eff_df_q = _normalize_dflash2_quant(dflash2_quant)
        eff_engram = _normalize_engram_format(engram_format)
        cls = mq.classify_mivfp4_source(source)
        if cls.kind == "oq_affine":
            raise ValueError(cls.reason)
        if not is_dsv41 and cls.kind not in (
            "full_precision",
            "fp8",
            "mxfp4",
            "nvfp4",
            "mxfp4_fp8",
            "nvfp4_fp8",
            "dflash2",
        ):
            raise ValueError(cls.reason or f"Unsupported source checkpoint: {model_path}")

        is_dflash2_src = cls.kind == "dflash2"
        is_transcode_src = (not is_dsv41) and cls.kind in ("mxfp4", "nvfp4", "mxfp4_fp8", "nvfp4_fp8")
        norm_tier = str(tier or "mivfp4e").strip().lower()
        is_mivt_job = (not is_dflash2_src) and (norm_tier in ("mivt25e", "mivt2.5e", "t2p5") or (is_dsv41 and norm_tier in ("mivfp4e", "mivt25e")))
        if is_dflash2_src:
            eff_tier = f"dflash2_{eff_df_q}"
        elif is_mivt_job:
            eff_tier = "mivt25e" if norm_tier in ("mivt25e", "mivt2.5e", "t2p5") else "mivfp4e"
        else:
            eff_tier = "transcode" if is_transcode_src else tier
        if eff_tier == "transcode" and not is_transcode_src:
            raise ValueError("快速无损转码仅适用于 MXFP4 / NVFP4（含 +FP8 混合）源模型；全精度或纯 FP8 模型请选择 MIVFP4e 或 MIVFP4。")
        if not is_mivt_job and eff_tier in ("mivfp4e", "mivfp4") and is_transcode_src:
            eff_tier = "transcode"

        source_size = _safetensors_size(source)
        if source_size == 0:
            raise ValueError(f"No .safetensors files found in {model_path}")

        model_name, output_base = _source_model_names(source)
        if is_dflash2_src:
            suffix = f"-{eff_df_q}"
        elif is_mivt_job:
            suffix = "-MIVT2.5e" if eff_tier == "mivt25e" else "-mivfp4e"
        else:
            suffix = "-mivfp4e" if (eff_tier == "mivfp4e" or cls.kind.endswith("_fp8")) else "-mivfp4"
            if preserve_mtp:
                suffix += "-mtp"
        output_name = f"{output_base}{suffix}"
        output_path = self._output_dir / output_name
        resume_stage_exists = (output_path / ".mivt_resume").is_dir() and not (output_path / "model.miv").is_file()
        if output_path.exists() and not (is_mivt_job and resume and resume_stage_exists):
            raise ValueError(
                f"Output directory already exists: {output_path}. Delete it first via the Models tab."
            )

        for existing in self._tasks.values():
            if existing.output_path == str(output_path) and existing.status in _ACTIVE_STATUSES:
                raise ValueError(f"Another quantization is already writing to {output_path}")

        raw_dflash2 = (dflash2_model_path or "").strip()
        if raw_dflash2.lower() == "none":
            eff_dflash2 = ""
        else:
            eff_dflash2 = raw_dflash2
            if closed_loop and not is_dflash2_src and eff_tier != "transcode" and not eff_dflash2:
                eff_dflash2 = find_companion_dflash2_dir(source, self._model_dirs, cfg)

        task_id = f"mivfp4-{uuid.uuid4()}"
        if is_dflash2_src:
            bpw_level = 16.0 if eff_df_q == "bf16" else (8.5 if eff_df_q == "q8" else 4.5)
        elif is_mivt_job and eff_tier == "mivt25e":
            bpw_level = 2.55
        else:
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
            enhanced=closed_loop and not is_dflash2_src,
            hadamard=(True if fwht64 is None else bool(fwht64)),
        )
        task.progress_meta = {
            "engine": "mivt" if is_mivt_job else "mivfp4",
            "tier": eff_tier,
            "closed_loop": bool(closed_loop and not is_dflash2_src),
            "fwht64": fwht64,
            "quantize_qwen4_hc": str(quantize_qwen4_hc or "auto"),
            "keep_mtp_hc_q8": bool(keep_mtp_hc_q8),
            "hc_snr_fallback_db": float(hc_snr_fallback_db),
            "colocate_moe_gate_up": colocate_moe_gate_up,
            "dflash2_model_path": eff_dflash2,
            "dflash2_quant": eff_df_q,
            "engram_format": eff_engram,
            "resume": bool(resume),
            "is_mivt": bool(is_mivt_job),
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
        fwht64 = meta.get("fwht64", None)
        quantize_qwen4_hc = str(meta.get("quantize_qwen4_hc") or "auto")
        keep_mtp_hc_q8 = bool(meta.get("keep_mtp_hc_q8", True))
        hc_snr_fallback_db = float(meta.get("hc_snr_fallback_db", 18.0))
        colocate_moe_gate_up = meta.get("colocate_moe_gate_up", None)
        dflash2_path = str(meta.get("dflash2_model_path") or "")
        dflash2_quant = _normalize_dflash2_quant(meta.get("dflash2_quant"))
        is_mivt_job = bool(meta.get("is_mivt", False))
        engram_format = _normalize_engram_format(meta.get("engram_format"))
        resume_job = bool(meta.get("resume", False))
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

                if is_mivt_job:
                    mvt = _ensure_mivt_tools_importable()
                    mivt_tier = "A" if eff_tier == "mivt25e" else "B"

                    def _mivt_cb(payload: dict[str, Any]) -> None:
                        done_n = int(payload.get("completed_objects") or 0)
                        tot_n = max(1, int(payload.get("total_objects") or 1))
                        cur_obj = str(payload.get("current_object") or "")
                        eta_s = float(payload.get("eta_s") or 0.0)
                        detail = f"Tile Beam {done_n}/{tot_n}"
                        if cur_obj:
                            detail += f" · {cur_obj}"
                        if eta_s > 0.0:
                            detail += f" (ETA {int(eta_s)}s)"
                        _cb("quantizing", float(payload.get("progress") or 5.0), detail, payload)

                    try:
                        await asyncio.to_thread(
                            mvt.quantize_deepseek_v41_to_mivt,
                            task.model_path,
                            task.output_path,
                            tier=mivt_tier,
                            engram_format=engram_format,
                            resume=resume_job,
                            progress_cb=_mivt_cb,
                            cancel_check=lambda: task_id in self._cancelled,
                        )
                    except mvt.MivtCancelledError as exc:
                        raise _QuantCancelled(str(exc)) from exc
                else:
                    await asyncio.to_thread(
                        mq.quantize_to_mivfp4,
                        task.model_path,
                        task.output_path,
                        source_repo,
                        tier=eff_tier,
                        closed_loop=closed_loop,
                        fwht64=fwht64,
                        quantize_qwen4_hc=quantize_qwen4_hc,
                        keep_mtp_hc_q8=keep_mtp_hc_q8,
                        hc_snr_fallback_db=hc_snr_fallback_db,
                        colocate_moe_gate_up=colocate_moe_gate_up,
                        preserve_mtp=task.preserve_mtp,
                        sensitivity_model_path=task.sensitivity_model_path or None,
                        dflash2_dir=dflash2_path or None,
                        dflash2_quant=dflash2_quant,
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
            if not is_mivt_job and not resume_job:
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

    async def start_pack_job(
        self,
        model_path: str,
        target_format: str = "nax_pretile",
        dflash2_quant: str = _DEFAULT_DFLASH2_QUANT,
    ) -> QuantTask:
        """Pack an existing model checkpoint into a native .miv v2 container (lossless repack, or DFlash2 Q8/MIVFP4/BF16)."""
        ma, mq = _ensure_miv_tools_importable()
        source = Path(model_path).expanduser()
        if not source.is_dir() or not (source / "config.json").is_file():
            raise ValueError(f"Model not found: {model_path}")

        if target_format == "mivfp4_transcode":
            return await self.start_job(
                model_path=str(source),
                tier="transcode",
                closed_loop=False,
                fwht64=False,
            )

        cls = mq.classify_mivfp4_source(source)
        is_dflash2 = cls.kind == "dflash2"
        eff_df_q = _normalize_dflash2_quant(dflash2_quant) if is_dflash2 else "bf16"
        use_transcode_inplace = cls.kind in ("nvfp4", "nvfp4_fp8")

        source_size = _safetensors_size(source)
        if source_size == 0:
            raise ValueError(f"No .safetensors files found in {model_path}")

        model_name, output_base = _source_model_names(source)
        output_file = source / "model.miv"
        for existing in self._tasks.values():
            if existing.output_path == str(output_file) and existing.status in _ACTIVE_STATUSES:
                raise ValueError(f"Another packing job is already writing to {output_file}")

        task_id = f"mivfp4-pack-{uuid.uuid4()}"
        nax_pretile = target_format != "standard"
        if is_dflash2:
            out_label = f"{output_base} (DFlash2 {eff_df_q.upper()} .miv)"
        else:
            out_label = f"{output_base} (.miv {'NAX' if nax_pretile else 'v2'})"
        task = QuantTask(
            task_id=task_id,
            model_name=model_name,
            model_path=str(source),
            oq_level=0.0,
            output_name=out_label,
            output_path=str(output_file),
            source_size=source_size,
        )
        task.progress_meta = {
            "engine": "mivpack",
            "target_format": target_format,
            "nax_pretile": nax_pretile,
            "use_transcode_inplace": use_transcode_inplace,
            "is_dflash2": is_dflash2,
            "dflash2_quant": eff_df_q,
            "source_repo": model_name,
        }
        self._tasks[task_id] = task
        self._active_tasks[task_id] = asyncio.create_task(self._run_pack_job(task_id))
        return task

    async def _run_pack_job(self, task_id: str) -> None:
        task = self._tasks[task_id]
        meta = dict(task.progress_meta or {})
        nax_pretile = bool(meta.get("nax_pretile", True))
        use_transcode_inplace = bool(meta.get("use_transcode_inplace", False))
        is_dflash2 = bool(meta.get("is_dflash2", False))
        dflash2_quant = _normalize_dflash2_quant(meta.get("dflash2_quant")) if is_dflash2 else "bf16"
        source_repo = str(meta.get("source_repo") or task.model_name)

        try:
            async with self._quant_sem:
                if task_id in self._cancelled:
                    return
                ma, _ = _ensure_miv_tools_importable()
                task.status = QuantStatus.LOADING
                task.started_at = time.time()
                if is_dflash2:
                    task.phase = f"正在读取 DFlash2 权重并构建 {dflash2_quant.upper()} .miv…"
                else:
                    task.phase = "正在读取模型权重并规划 NAX 预排布…" if nax_pretile else "正在读取模型权重并规划标准 .miv v2…"
                task.progress = 5.0

                def _cb(
                    phase: str,
                    pct: float,
                    detail: str = "",
                    cb_meta: dict[str, Any] | None = None,
                ) -> None:
                    if task_id in self._cancelled:
                        raise _QuantCancelled(f"Task {task_id} cancelled")
                    task.status = QuantStatus.SAVING if phase == "saving" else QuantStatus.QUANTIZING
                    task.phase = detail or phase
                    task.progress_detail = detail
                    if cb_meta:
                        task.progress_meta = {**meta, **cb_meta}
                    task.progress = float(pct)

                def _is_cancelled() -> bool:
                    return task_id in self._cancelled

                def _pack() -> None:
                    if use_transcode_inplace:
                        ma.transcode_to_mivfp4(
                            Path(task.model_path),
                            Path(task.output_path),
                            source_repo,
                            nax_pretile=nax_pretile,
                            fwht64=False,
                            progress_cb=_cb,
                            cancel_check=_is_cancelled,
                        )
                        return
                    src = ma.SafeTensorSource(Path(task.model_path), None)
                    try:
                        task.status = QuantStatus.SAVING
                        task.progress = 10.0
                        if is_dflash2:
                            ma.write_dflash2_artifact(
                                src,
                                Path(task.output_path),
                                source_repo,
                                dflash2_quant=dflash2_quant,
                                nax_pretile=nax_pretile,
                                r1_f32=None,
                                progress_cb=_cb,
                                cancel_check=_is_cancelled,
                            )
                            pack_meta = {
                                "schema": "miv-pack-v1",
                                "tier": f"dflash2_{dflash2_quant}",
                                "dflash2_quant": dflash2_quant,
                                "nax_pretile": nax_pretile,
                                "r1_rotated": False,
                                "artifact": "model.miv",
                            }
                            (Path(task.model_path) / "model_pack.json").write_text(
                                json.dumps(pack_meta, indent=2, sort_keys=True) + "\n",
                                encoding="utf-8",
                            )
                            return
                        ma.write_artifact(
                            src,
                            Path(task.output_path),
                            source_repo,
                            "auto",
                            artifact_version=ma.VERSION_V2,
                            nax_pretile=nax_pretile,
                            fwht64=False,
                            progress_cb=_cb,
                            cancel_check=_is_cancelled,
                        )
                    finally:
                        src.close()

                await asyncio.to_thread(_pack)
                if task_id in self._cancelled:
                    return
                task.status = QuantStatus.COMPLETED
                task.progress = 100.0
                task.phase = "重排打包完成"
                task.progress_detail = ""
                task.completed_at = time.time()
                out_p = Path(task.output_path)
                task.output_size = out_p.stat().st_size if out_p.is_file() else 0
                if self._on_complete:
                    res = self._on_complete()
                    if asyncio.iscoroutine(res):
                        await res
        except (asyncio.CancelledError, _QuantCancelled, InterruptedError):
            task.status = QuantStatus.CANCELLED
            Path(task.output_path).unlink(missing_ok=True)
        except Exception as exc:
            if task_id not in self._cancelled:
                task.status = QuantStatus.FAILED
                task.error = str(exc)
                task.completed_at = time.time()
                logger.exception("MIV pack job failed: %s -> %s", task.model_name, exc)
                Path(task.output_path).unlink(missing_ok=True)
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
        out_p = Path(task.output_path)
        if out_p.is_file():
            out_p.unlink(missing_ok=True)
        else:
            shutil.rmtree(out_p, ignore_errors=True)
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
