"""MIV model tools. Requests and responses travel over the parent app's pipes."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.parse

# Model tools can write progress to stdout. Reserve the original descriptor
# for JSON so Python and native extension diagnostics cannot corrupt a response.
wire = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
from omlx.admin.hf_downloader import HFDownloader
from omlx.admin.ms_downloader import MSDownloader, MS_SDK_AVAILABLE
from omlx.settings import get_system_memory


def _parse_server_endpoint(address: str) -> tuple[str, int]:
    raw = (address or "").strip()
    if not raw:
        return ("127.0.0.1", 8080)
    if "://" not in raw:
        raw = "http://" + raw
    parsed = urllib.parse.urlparse(raw)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 8080)
    return (host, int(port))


def _build_models_status_map(params: dict, selected_model: str) -> dict[str, dict]:
    status_map: dict[str, dict] = {}
    raw_meta = params.get("models_metadata")
    if isinstance(raw_meta, list):
        for item in raw_meta:
            if not isinstance(item, dict):
                continue
            mid = str(item.get("id") or "").strip()
            if not mid:
                continue
            entry: dict = {
                "id": mid,
                "model_type": item.get("model_type") or "llm",
            }
            ctx = item.get("max_context_window") or item.get("context_window")
            if isinstance(ctx, int) and ctx > 0:
                entry["max_context_window"] = ctx
            max_tok = item.get("max_tokens") or item.get("max_output_tokens")
            if isinstance(max_tok, int) and max_tok > 0:
                entry["max_tokens"] = max_tok
            levels = item.get("reasoning_levels") or item.get("reasoning_efforts")
            if isinstance(levels, list):
                entry["reasoning_levels"] = [str(x) for x in levels if str(x)]
            if "reasoning" in item and item["reasoning"] is not None:
                entry["reasoning"] = bool(item["reasoning"])
            elif entry.get("reasoning_levels"):
                entry["reasoning"] = True
            status_map[mid] = entry

    catalog = params.get("catalog") or [selected_model]
    for name in catalog:
        mid = str(name or "").strip()
        if not mid or mid in status_map:
            continue
        entry = {"id": mid, "model_type": params.get("model_type") or "llm"}
        if mid == selected_model:
            if isinstance(params.get("context_window"), int) and params["context_window"] > 0:
                entry["max_context_window"] = params["context_window"]
            if isinstance(params.get("max_tokens"), int) and params["max_tokens"] > 0:
                entry["max_tokens"] = params["max_tokens"]
            if isinstance(params.get("reasoning_levels"), list):
                entry["reasoning_levels"] = [str(x) for x in params["reasoning_levels"] if str(x)]
            if params.get("reasoning") is not None:
                entry["reasoning"] = bool(params["reasoning"])
        status_map[mid] = entry

    return status_map


class Workspace:
    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        support = Path.home() / "Library/Application Support/MIV/ToolJobs"
        jobs = support / hashlib.sha256(str(self.root).encode()).hexdigest()[:24]
        jobs.mkdir(parents=True, exist_ok=True)
        self.hf = HFDownloader(str(self.root), tasks_file=jobs / "hf.json")
        self.ms = MSDownloader(str(self.root), tasks_file=jobs / "ms.json")
        self.roots = [str(self.root)]
        self.quantizer = None
        self.uploader = None
        self.profiles = tempfile.TemporaryDirectory(prefix="miv-connections-")

    async def call(self, action, params):
        group, op, *tail = action.strip("/").split("/")
        if group == "integrations" and op == "availability":
            from omlx.integrations import INTEGRATIONS
            return {key: {"installed": value.is_installed(), "hint": value.install_hint}
                    for key, value in INTEGRATIONS.items()}
        if group == "integrations" and op == "prepare":
            from omlx.integrations import get_integration
            tool, model = params["tool"], params["model"]
            if get_integration(tool) is None or not model:
                raise ValueError("请选择客户端和模型。")
            host, port = _parse_server_endpoint(params.get("address", ""))
            api_key = params.get("api_key") or ""
            status_map = _build_models_status_map(params, model)

            identity_payload = {
                k: v for k, v in params.items() if k != "api_key"
            }
            identity = hashlib.sha256(
                (f"{host}:{port}:" + json.dumps(identity_payload, sort_keys=True)).encode()
            ).hexdigest()[:16]
            profile = Path(self.profiles.name) / (tool + "-" + identity + ".json")

            allowed_keys = {
                "tools_profile",
                "context_window",
                "max_tokens",
                "model_type",
                "reasoning",
                "opus_model",
                "sonnet_model",
                "haiku_model",
                "cross_session",
            }
            fields = {k: v for k, v in params.items() if k in allowed_keys and v is not None and v != ""}
            extra_args = params.get("extra_args")
            if isinstance(extra_args, list) and extra_args:
                fields["extra_args"] = [str(x) for x in extra_args]
            fields["models_status_map"] = status_map
            fields.update(
                tool=tool,
                host=host,
                port=port,
                api_key=api_key,
                model=model,
                default_model=model,
            )
            fd, scratch = tempfile.mkstemp(dir=self.profiles.name)
            with os.fdopen(fd, "w") as out:
                json.dump(fields, out)
            os.replace(scratch, profile)
            return {"profile": str(profile)}
        if group in {"hf", "ms"}:
            manager = self.hf if group == "hf" else self.ms
            if op == "status":
                return {"available": MS_SDK_AVAILABLE}
            if op == "recommended":
                flags = ({"model_format": params.get("model_format", "mlx")} if group == "hf"
                         else {"mlx_only": params.get("mlx_only", "true") == "true"})
                return await manager.get_recommended_models(max_memory_bytes=get_system_memory(), result_limit=50, **flags)
            if op == "search":
                flags = ({"model_format": params.get("model_format", "mlx")} if group == "hf"
                         else {"mlx_only": params.get("mlx_only", "true") == "true"})
                return await manager.search_models(query=params["q"], sort=params.get("sort","trending"),
                                                   limit=int(params.get("limit",20)), **flags)
            if op == "model-info":
                if group == "ms":
                    return await manager.get_model_info(params["model_id"])
                repo = params["repo_id"]
                local = (self.root / repo).resolve()
                if not local.is_relative_to(self.root):
                    raise ValueError("无效仓库名称")
                info = await manager.get_model_info(repo, local_dir=local)
                info["disk_free"] = shutil.disk_usage(self.root).free
                if manager.has_unfinished_download(repo):
                    info["update_files"] = []
                return info
            if op == "download":
                task = await manager.start_download(**params)
                return {"success": True, "task": task.to_dict()}
            if op == "retry":
                task = await manager.retry_download(tail[0])
                if not task:
                    raise ValueError("此任务无法重试")
                return {"success": True, "task": task.to_dict()}
            if op == "cancel" and await manager.cancel_download(tail[0]):
                return {"success": True}
        elif group == "oq":
            if self.quantizer is None:
                from omlx.admin.oq_manager import OQManager
                self.quantizer = OQManager(self.roots)
            manager = self.quantizer
            if op == "models":
                models, all_models = await manager.list_quantizable_models()
                return {"models": models, "all_models": all_models}
            if op == "estimate":
                from omlx.oq import estimate_bpw_and_size
                for key in ("preserve_mtp", "preserve_ngram_table", "text_only"):
                    params[key] = params.get(key) == "true"
                params["oq_level"] = float(params["oq_level"])
                return await asyncio.to_thread(estimate_bpw_and_size, **params)
            if op == "start":
                task = await manager.start_quantization(**params)
                return {"success": True, "task": task.to_dict()}
            if op == "cancel" and await manager.cancel_quantization(tail[0]):
                return {"success": True}
        elif group == "mivfp4":
            if self.quantizer is None:
                from omlx.admin.oq_manager import OQManager
                self.quantizer = OQManager(self.roots)
            manager = self.quantizer
            if op == "estimate":
                return await asyncio.to_thread(
                    manager.estimate_mivfp4,
                    model_path=params["model_path"],
                    tier=params.get("tier", "mivfp4e"),
                    closed_loop=str(params.get("closed_loop", "true")).lower() != "false",
                    preserve_mtp=str(params.get("preserve_mtp", "false")).lower() == "true",
                    sensitivity_model_path=params.get("sensitivity_model_path", ""),
                    dflash2_quant=params.get("dflash2_quant", "q8"),
                    engram_format=params.get("engram_format", "fp8"),
                    resume=str(params.get("resume", "false")).lower() == "true",
                )
            if op == "start":
                raw_fwht = params.get("fwht64", None)
                fwht_val = None if raw_fwht is None else bool(raw_fwht)
                task = await manager.start_mivfp4_quantization(
                    model_path=params["model_path"],
                    tier=params.get("tier", "mivfp4e"),
                    closed_loop=bool(params.get("closed_loop", True)),
                    fwht64=fwht_val,
                    preserve_mtp=bool(params.get("preserve_mtp", False)),
                    sensitivity_model_path=params.get("sensitivity_model_path", ""),
                    dflash2_model_path=params.get("dflash2_model_path", ""),
                    dflash2_quant=str(params.get("dflash2_quant") or "q8"),
                    engram_format=str(params.get("engram_format") or "fp8"),
                    resume=bool(params.get("resume", False)),
                )
                return {"success": True, "task": task.to_dict()}
            if op == "cancel" and await manager.cancel_quantization(tail[0]):
                return {"success": True}
        elif group == "mivpack":
            if self.quantizer is None:
                from omlx.admin.oq_manager import OQManager
                self.quantizer = OQManager(self.roots)
            manager = self.quantizer
            if op == "start":
                task = await manager._mivfp4_mgr().start_pack_job(
                    model_path=params["model_path"],
                    target_format=params.get("target_format", "nax_pretile"),
                    dflash2_quant=str(params.get("dflash2_quant") or "q8"),
                )
                return {"success": True, "task": task.to_dict()}
            if op == "cancel" and await manager.cancel_quantization(tail[0]):
                return {"success": True}
        elif group == "miv":
            if op == "inspect-models":
                from omlx.admin.mivfp4_manager import inspect_model_capability
                paths = params.get("paths") or []
                def _inspect_all():
                    return {str(p): inspect_model_capability(str(p)) for p in paths}
                result = await asyncio.to_thread(_inspect_all)
                return {"models": result}
        elif group == "upload":
            if self.uploader is None:
                from omlx.admin.hf_uploader import HFUploader
                self.uploader = HFUploader(self.roots)
            manager = self.uploader
            if op == "validate-token":
                return await manager.validate_token(params["hf_token"])
            if op == "oq-models":
                return {"oq_models": await manager.list_oq_models(), "all_models": await manager.list_all_models()}
            if op == "start":
                params["token"] = params.pop("hf_token")
                task = await manager.start_upload(**params)
                return {"success": True, "task": task.to_dict()}
            if op == "cancel" and await manager.cancel_upload(tail[0]):
                return {"success": True}
        else:
            raise ValueError("未知模型工具")
        if op == "tasks":
            return {"tasks": manager.get_tasks()}
        if op == "task" and manager.remove_task(tail[0]):
            return {"success": True}
        raise ValueError("任务不存在或当前状态不允许此操作。")

    async def close(self):
        self.profiles.cleanup()
        await asyncio.gather(*(m.shutdown() for m in (self.hf,self.ms,self.quantizer,self.uploader) if m),
                             return_exceptions=True)


async def main():
    workspace = Workspace(sys.argv[1])
    await workspace.hf.restore_tasks()
    await workspace.ms.restore_tasks()
    tasks = set()
    reader = asyncio.StreamReader(limit=4 * 1024 * 1024)
    await asyncio.get_running_loop().connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)

    async def handle(request):
        rid = request["id"]
        try:
            managed = {"http_proxy","https_proxy","all_proxy","no_proxy","hf_endpoint","modelscope_domain","hf_token","modelscope_api_token","ssl_cert_file","requests_ca_bundle","curl_ca_bundle"}
            network = {k: v for k,v in request.get("network", {}).items() if k.lower() in managed}
            changed = any(os.environ.get(k) != v for k,v in network.items())
            for key in list(os.environ):
                if key.lower() in managed and key not in network:
                    del os.environ[key]
                    changed = True
            if changed:
                os.environ.update(network)
                from huggingface_hub.utils import close_session
                close_session()
            roots = list(dict.fromkeys([str(workspace.root), *request.get("roots", [])]))
            if roots != workspace.roots:
                workspace.roots = roots
                for manager in (workspace.quantizer,workspace.uploader):
                    if manager is not None: manager.update_model_dirs(roots)
            result = await workspace.call(request["path"], request.get("params", {}))
            response = {"id": rid, "result": result}
        except Exception as exc:
            message = str(exc) or type(exc).__name__
            for key in ("hf_token", "ms_token", "token"):
                token = request.get("params", {}).get(key)
                if token: message = message.replace(token, "***")
            response = {"id": rid, "error": message}
        wire.write(json.dumps(response, ensure_ascii=True) + "\n")
    try:
        while line := await reader.readline():
            task = asyncio.create_task(handle(json.loads(line)))
            tasks.add(task)
            task.add_done_callback(tasks.discard)
    finally:
        for task in tasks: task.cancel()
        await workspace.close()

if __name__ == "__main__":
    asyncio.run(main())
