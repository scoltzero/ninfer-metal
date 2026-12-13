"""MIV Auxiliary Loopback Service.

Provides single-port oMLX-compatible capabilities behind ninfer-metal-serve:
  - Audio upload & inference (/v1/audio/transcriptions, /translations, /speech, /process, /voices)
  - Embeddings with length-sorted batching (/v1/embeddings)
  - MarkItDown document-to-Markdown preprocessing & virtual MarkItDown model
  - Web Search (AnySearch, DDGS, DuckDuckGo, Brave, SearXNG) + SSRF-safe Fetch + Anthropic web_search
  - MCP client manager (stdio / SSE / streamable-http) reading mcp_config_path
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import ipaddress
import json
import logging
import math
import os
import re
import secrets
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

from aiohttp import web
import httpx

logger = logging.getLogger("miv.aux")

_VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".m4v", ".webm", ".avi"}
_MARKITDOWN_TEXT_EXTS = {".txt", ".md", ".markdown"}
_MARKITDOWN_DOC_EXTS = {".pdf", ".docx", ".pptx"}
_MARKITDOWN_BLOCKED_EXTS = {".xls", ".xlsx"}
_MAX_REF_AUDIO_BYTES = 20 * 1024 * 1024
_MAX_FETCH_BYTES = 2 * 1024 * 1024
_ANYSEARCH_CLIENT_HEADER = "skill/3.1.1"


def _default_config() -> dict[str, Any]:
    return {
        "model_dirs": [],
        "max_audio_upload_mb": 100,
        "embedding_batch_size": 32,
        "markitdown_enabled": True,
        "markitdown_expose_model": False,
        "markitdown_max_file_size_mb": 25,
        "markitdown_max_files_per_request": 5,
        "markitdown_pdf_processing_engine": "markitdown",
        "web_search_provider": "ddgs",
        "web_search_anysearch_api_key": "",
        "web_search_anysearch_base_url": "https://api.anysearch.com",
        "web_search_brave_api_key": "",
        "web_search_searxng_url": "",
        "web_search_ddgs_backends": [],
        "web_search_max_results": 3,
        "web_search_content_mode": "snippet",
        "web_search_content_truncate": True,
        "web_search_content_max_chars": 20000,
        "mcp_config_path": "",
        "mcp_expose_tools": True,
    }


def _openai_error(status: int, message: str, err_type: str = "invalid_request_error", code: str | None = None) -> web.Response:
    body: dict[str, Any] = {"error": {"message": message, "type": err_type, "param": None, "code": code}}
    return web.json_response(body, status=status)


def _strip_data_uri(b64_text: str) -> bytes:
    raw = b64_text.strip()
    if raw.startswith("data:") and "," in raw:
        raw = raw.split(",", 1)[1]
    return base64.b64decode(raw, validate=False)


def _resolve_model_path(model_name: str, model_dirs: list[str]) -> str:
    p = Path(model_name).expanduser()
    if p.is_dir():
        return str(p)
    for root in model_dirs:
        base = Path(root).expanduser()
        cand = base / model_name
        if cand.is_dir():
            return str(cand)
        # Also check 1-level subdirectories (e.g. org/model)
        if base.is_dir():
            for child in base.iterdir():
                if child.is_dir() and child.name == model_name:
                    return str(child)
    return model_name


# ---------------------------------------------------------------------------
# MarkItDown engine
# ---------------------------------------------------------------------------
class MarkItDownService:
    def __init__(self) -> None:
        self._md = None

    def _converter(self):
        if self._md is None:
            from markitdown import MarkItDown
            self._md = MarkItDown()
        return self._md

    def convert_bytes(self, filename: str, data: bytes) -> str:
        ext = Path(filename or "file.txt").suffix.lower()
        if ext in _MARKITDOWN_BLOCKED_EXTS:
            raise ValueError(f"Unsupported spreadsheet format: {ext}")
        if ext in _MARKITDOWN_TEXT_EXTS:
            return data.decode("utf-8", errors="replace")
        if ext not in _MARKITDOWN_DOC_EXTS and ext != ".html" and ext != ".htm":
            raise ValueError(f"Unsupported MarkItDown file format: {ext or '(none)'}")
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
            tf.write(data)
            tmp_path = tf.name
        try:
            res = self._converter().convert(tmp_path)
            text = getattr(res, "text_content", None) or getattr(res, "markdown", None) or str(res or "")
            return text.strip()
        finally:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)

    def convert_html(self, html_text: str) -> str:
        try:
            return self.convert_bytes("page.html", html_text.encode("utf-8", errors="replace"))
        except Exception:
            # Lightweight strip fallback
            cleaned = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", "", html_text)
            cleaned = re.sub(r"(?s)<[^>]+>", " ", cleaned)
            cleaned = re.sub(r"\s+", " ", cleaned).strip()
            return cleaned

    def preprocess_messages(self, messages: list[dict[str, Any]], cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], int, str | None]:
        if not cfg.get("markitdown_enabled", True):
            return messages, 400, "MarkItDown document processing is disabled in Integrations settings."
        max_files = max(1, int(cfg.get("markitdown_max_files_per_request", 5)))
        max_mb = max(1, int(cfg.get("markitdown_max_file_size_mb", 25)))
        max_bytes = max_mb * 1024 * 1024
        file_count = 0
        out_messages: list[dict[str, Any]] = []
        for msg in messages:
            content = msg.get("content")
            if not isinstance(content, list):
                out_messages.append(msg)
                continue
            new_parts: list[dict[str, Any]] = []
            for part in content:
                if not isinstance(part, dict) or part.get("type") != "file":
                    new_parts.append(part)
                    continue
                file_count += 1
                if file_count > max_files:
                    return messages, 400, f"Too many files in request (maximum {max_files})."
                fobj = part.get("file") or {}
                if fobj.get("file_id"):
                    return messages, 400, "file_id is not supported; supply inline base64 file_data."
                filename = str(fobj.get("filename") or "document.pdf")
                file_data = fobj.get("file_data")
                if not isinstance(file_data, str) or not file_data.strip():
                    return messages, 400, f"Missing file_data for '{filename}'."
                try:
                    raw = _strip_data_uri(file_data)
                except Exception as exc:
                    return messages, 400, f"Invalid base64 file_data for '{filename}': {exc}"
                if len(raw) > max_bytes:
                    return messages, 413, f"File '{filename}' exceeds MarkItDown limit ({max_mb} MB)."
                try:
                    markdown = self.convert_bytes(filename, raw)
                except ValueError as exc:
                    return messages, 400, str(exc)
                except Exception as exc:
                    return messages, 500, f"MarkItDown conversion failed for '{filename}': {exc}"
                new_parts.append({
                    "type": "text",
                    "text": f"<!-- File: {filename} -->\n{markdown}",
                })
            copied = dict(msg)
            copied["content"] = new_parts
            out_messages.append(copied)
        return out_messages, 200, None


# ---------------------------------------------------------------------------
# Web Search + AnySearch + SSRF-guarded Fetch
# ---------------------------------------------------------------------------
def _assert_public_host(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Only http and https URLs are allowed.")
    host = parsed.hostname
    if not host:
        raise ValueError("URL is missing a hostname.")
    if host.lower() in ("localhost", "localhost.localdomain"):
        raise ValueError("Localhost URLs are blocked.")
    infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
    fake_ip_net = ipaddress.ip_network("198.18.0.0/15")
    for _, _, _, _, sockaddr in infos:
        ip = ipaddress.ip_address(sockaddr[0])
        if ip in fake_ip_net:
            continue
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
            raise ValueError(f"Blocked non-public address: {ip}")


def _anysearch_env_fallback() -> str:
    env_key = os.environ.get("ANYSEARCH_API_KEY", "").strip()
    if env_key:
        return env_key
    # Check user's installed anysearch skill .env if present
    skill_env = Path.home() / ".agents" / "skills" / "anysearch" / ".env"
    if skill_env.is_file():
        with contextlib.suppress(OSError):
            for line in skill_env.read_text(encoding="utf-8-sig").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, _, v = line.partition("=")
                if k.strip() == "ANYSEARCH_API_KEY":
                    val = v.strip().strip("\"'").strip()
                    if val:
                        return val
    return ""


async def _fetch_url_markdown(url: str, md_service: MarkItDownService, truncate: bool = True, max_chars: int = 20000) -> dict[str, Any]:
    current = url.strip()
    async with httpx.AsyncClient(follow_redirects=False, timeout=httpx.Timeout(20.0)) as client:
        for _ in range(4):
            await asyncio.to_thread(_assert_public_host, current)
            async with client.stream("GET", current, headers={"User-Agent": "MIV/1.0 (+https://github.com/scoltzero/ninfer-metal)"}) as resp:
                if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
                    current = urllib.parse.urljoin(current, resp.headers["location"])
                    continue
                resp.raise_for_status()
                chunks: list[bytes] = []
                total = 0
                async for chunk in resp.aiter_bytes(65536):
                    total += len(chunk)
                    if total > _MAX_FETCH_BYTES:
                        break
                    chunks.append(chunk)
                raw = b"".join(chunks)
                ct = (resp.headers.get("content-type") or "").lower()
                text = raw.decode("utf-8", errors="replace")
                if "html" in ct or "<html" in text[:1000].lower():
                    content = await asyncio.to_thread(md_service.convert_html, text)
                else:
                    content = text
                if truncate and max_chars > 0 and len(content) > max_chars:
                    content = content[:max_chars] + "\n…(truncated)"
                return {"ok": True, "url": current, "content": content}
    raise ValueError("Too many redirects while fetching URL.")


async def _run_anysearch(query: str, max_results: int, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    base_url = (cfg.get("web_search_anysearch_base_url") or os.environ.get("ANYSEARCH_API_BASE_URL") or "https://api.anysearch.com").rstrip("/")
    api_key = (cfg.get("web_search_anysearch_api_key") or "").strip() or _anysearch_env_fallback()
    headers = {
        "Content-Type": "application/json",
        "X-Anysearch-Client": _ANYSEARCH_CLIENT_HEADER,
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload: dict[str, Any] = {
        "query": query,
        "max_results": max(1, min(int(max_results), 10)),
    }
    async with httpx.AsyncClient(timeout=httpx.Timeout(30.0)) as client:
        resp = await client.post(f"{base_url}/v1/search", json=payload, headers=headers)
        data = resp.json()
        if resp.status_code >= 400 or data.get("code", 0) != 0:
            raise RuntimeError(data.get("message") or f"AnySearch HTTP {resp.status_code}")
        items = (data.get("data") or {}).get("results") or []
        results = []
        for item in items[:max_results]:
            results.append({
                "title": item.get("title") or "",
                "url": item.get("url") or "",
                "snippet": item.get("content") or item.get("snippet") or "",
            })
        return results


async def _anysearch_extract(url: str, cfg: dict[str, Any], truncate: bool, max_chars: int) -> str:
    base_url = (cfg.get("web_search_anysearch_base_url") or os.environ.get("ANYSEARCH_API_BASE_URL") or "https://api.anysearch.com").rstrip("/")
    api_key = (cfg.get("web_search_anysearch_api_key") or "").strip() or _anysearch_env_fallback()
    headers = {
        "Content-Type": "application/json",
        "X-Anysearch-Client": _ANYSEARCH_CLIENT_HEADER,
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    async with httpx.AsyncClient(timeout=httpx.Timeout(30.0)) as client:
        resp = await client.post(f"{base_url}/v1/extract", json={"url": url}, headers=headers)
        data = resp.json()
        if resp.status_code >= 400 or data.get("code", 0) != 0:
            raise RuntimeError(data.get("message") or f"AnySearch extract HTTP {resp.status_code}")
        content = ((data.get("data") or {}).get("content")) or ""
        if truncate and max_chars > 0 and len(content) > max_chars:
            content = content[:max_chars] + "\n…(truncated)"
        return content


async def _run_web_search(query: str, cfg: dict[str, Any], md_service: MarkItDownService, *, force_snippet: bool = False) -> dict[str, Any]:
    provider = (cfg.get("web_search_provider") or "ddgs").strip().lower()
    max_results = max(1, min(int(cfg.get("web_search_max_results", 3)), 10))
    content_mode = "snippet" if force_snippet else (cfg.get("web_search_content_mode") or "snippet").strip().lower()
    truncate = bool(cfg.get("web_search_content_truncate", True))
    max_chars = int(cfg.get("web_search_content_max_chars", 20000))

    try:
        if provider == "anysearch":
            results = await _run_anysearch(query, max_results, cfg)
        elif provider == "brave":
            api_key = (cfg.get("web_search_brave_api_key") or "").strip()
            if not api_key:
                return {"ok": False, "provider": provider, "error": {"code": "missing_api_key", "message": "Brave Search API key is required.", "user_action_required": True}}
            async with httpx.AsyncClient(timeout=httpx.Timeout(20.0)) as client:
                resp = await client.get(
                    "https://api.search.brave.com/res/v1/web/search",
                    params={"q": query, "count": max_results},
                    headers={"Accept": "application/json", "X-Subscription-Token": api_key},
                )
                resp.raise_for_status()
                items = ((resp.json().get("web") or {}).get("results")) or []
                results = [
                    {"title": it.get("title") or "", "url": it.get("url") or "", "snippet": it.get("description") or ""}
                    for it in items[:max_results]
                ]
        elif provider == "searxng":
            base = (cfg.get("web_search_searxng_url") or "").strip().rstrip("/")
            if not base:
                return {"ok": False, "provider": provider, "error": {"code": "missing_url", "message": "SearXNG base URL is required.", "user_action_required": True}}
            async with httpx.AsyncClient(timeout=httpx.Timeout(20.0)) as client:
                resp = await client.get(f"{base}/search", params={"q": query, "format": "json"})
                resp.raise_for_status()
                items = resp.json().get("results") or []
                results = [
                    {"title": it.get("title") or "", "url": it.get("url") or "", "snippet": it.get("content") or ""}
                    for it in items[:max_results]
                ]
        else:
            # ddgs / ddgs_custom / duckduckgo
            def _ddgs_sync() -> list[dict[str, Any]]:
                from ddgs import DDGS
                backend = "auto"
                if provider == "duckduckgo":
                    backend = "duckduckgo"
                elif provider == "ddgs_custom":
                    backends = [b for b in (cfg.get("web_search_ddgs_backends") or []) if b]
                    if backends:
                        backend = ",".join(backends)
                raw_items = DDGS().text(query, max_results=max_results, backend=backend) or []
                return [
                    {
                        "title": it.get("title") or "",
                        "url": it.get("href") or it.get("url") or "",
                        "snippet": it.get("body") or it.get("snippet") or "",
                    }
                    for it in raw_items[:max_results]
                ]
            results = await asyncio.to_thread(_ddgs_sync)

        if content_mode == "full" and results:
            async def _enrich(item: dict[str, Any]) -> None:
                u = item.get("url") or ""
                if not u:
                    return
                try:
                    if provider == "anysearch":
                        item["content"] = await _anysearch_extract(u, cfg, truncate, max_chars)
                    else:
                        fetched = await _fetch_url_markdown(u, md_service, truncate=truncate, max_chars=max_chars)
                        item["content"] = fetched.get("content", "")
                except Exception:
                    pass
            await asyncio.gather(*(_enrich(r) for r in results))

        return {"ok": True, "provider": provider, "results": results}
    except Exception as exc:
        return {"ok": False, "provider": provider, "error": {"code": "search_failed", "message": str(exc), "user_action_required": False}}


# ---------------------------------------------------------------------------
# MCP Client Manager
# ---------------------------------------------------------------------------
class MCPService:
    def __init__(self) -> None:
        self._stack: contextlib.AsyncExitStack | None = None
        self._sessions: dict[str, Any] = {}
        self._server_info: list[dict[str, Any]] = []
        self._tools: list[dict[str, Any]] = []
        self._tool_map: dict[str, tuple[str, str]] = {}
        self._config_path: str = ""
        self._lock = asyncio.Lock()

    async def close(self) -> None:
        if self._stack is not None:
            with contextlib.suppress(Exception):
                await self._stack.aclose()
            self._stack = None
        self._sessions.clear()
        self._server_info.clear()
        self._tools.clear()
        self._tool_map.clear()

    def _parse_config(self, path_str: str) -> dict[str, Any]:
        p = Path(path_str).expanduser()
        if not p.is_file():
            return {}
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() in (".yaml", ".yml"):
            import yaml
            doc = yaml.safe_load(text) or {}
        else:
            doc = json.loads(text)
        if not isinstance(doc, dict):
            return {}
        servers = doc.get("servers") or doc.get("mcpServers") or {}
        return servers if isinstance(servers, dict) else {}

    async def reload(self, config_path: str) -> None:
        async with self._lock:
            norm = str(Path(config_path).expanduser()) if config_path.strip() else ""
            if norm == self._config_path and (self._stack is not None or not norm):
                return
            await self.close()
            self._config_path = norm
            if not norm:
                return
            try:
                servers = self._parse_config(norm)
            except Exception as exc:
                self._server_info = [{"name": "(config)", "status": "error", "error": str(exc), "tool_count": 0}]
                return
            if not servers:
                return
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client

            self._stack = contextlib.AsyncExitStack()
            await self._stack.__aenter__()

            for name, scfg in servers.items():
                if not isinstance(scfg, dict):
                    continue
                if scfg.get("enabled", True) is False:
                    self._server_info.append({"name": name, "transport": scfg.get("transport", "stdio"), "status": "disabled", "tool_count": 0})
                    continue
                transport = str(scfg.get("transport") or ("sse" if scfg.get("url") else "stdio")).lower()
                timeout_s = float(scfg.get("timeout", 20.0))
                try:
                    if transport == "stdio":
                        cmd = scfg.get("command")
                        if not cmd:
                            raise ValueError("Missing 'command' for stdio MCP server")
                        env = dict(os.environ)
                        if isinstance(scfg.get("env"), dict):
                            env.update({str(k): str(v) for k, v in scfg["env"].items()})
                        params = StdioServerParameters(
                            command=str(cmd),
                            args=[str(a) for a in (scfg.get("args") or [])],
                            env=env,
                            cwd=scfg.get("cwd"),
                        )
                        read_s, write_s = await asyncio.wait_for(
                            self._stack.enter_async_context(stdio_client(params)),
                            timeout=timeout_s,
                        )
                    elif transport == "sse":
                        from mcp.client.sse import sse_client
                        read_s, write_s = await asyncio.wait_for(
                            self._stack.enter_async_context(sse_client(scfg["url"], headers=scfg.get("headers") or {})),
                            timeout=timeout_s,
                        )
                    elif transport in ("streamable-http", "streamable_http", "http"):
                        from mcp.client.streamable_http import streamablehttp_client
                        read_s, write_s, _ = await asyncio.wait_for(
                            self._stack.enter_async_context(streamablehttp_client(scfg["url"], headers=scfg.get("headers") or {})),
                            timeout=timeout_s,
                        )
                    else:
                        raise ValueError(f"Unsupported MCP transport: {transport}")

                    session = await self._stack.enter_async_context(ClientSession(read_s, write_s))
                    await asyncio.wait_for(session.initialize(), timeout=timeout_s)
                    listed = await asyncio.wait_for(session.list_tools(), timeout=timeout_s)
                    self._sessions[name] = session
                    server_tools = getattr(listed, "tools", []) or []
                    for t in server_tools:
                        tname = getattr(t, "name", "")
                        if not tname:
                            continue
                        namespaced = f"{name}__{tname}"
                        schema = getattr(t, "inputSchema", None) or {"type": "object", "properties": {}}
                        desc = getattr(t, "description", "") or ""
                        self._tool_map[namespaced] = (name, tname)
                        self._tools.append({
                            "name": namespaced,
                            "server": name,
                            "original_name": tname,
                            "description": desc,
                            "input_schema": schema,
                        })
                    self._server_info.append({
                        "name": name,
                        "transport": transport,
                        "status": "connected",
                        "tool_count": len(server_tools),
                    })
                except Exception as exc:
                    logger.warning("MCP server '%s' failed to connect: %s", name, exc)
                    self._server_info.append({
                        "name": name,
                        "transport": transport,
                        "status": "error",
                        "error": str(exc),
                        "tool_count": 0,
                    })

    def list_servers(self) -> list[dict[str, Any]]:
        return list(self._server_info)

    def list_tools(self) -> list[dict[str, Any]]:
        return list(self._tools)

    def openai_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["input_schema"],
                },
            }
            for t in self._tools
        ]

    async def execute(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        target = self._tool_map.get(tool_name)
        if not target:
            raise KeyError(f"Unknown MCP tool: {tool_name}")
        server_name, orig_name = target
        session = self._sessions.get(server_name)
        if session is None:
            raise RuntimeError(f"MCP server '{server_name}' is not connected.")
        res = await session.call_tool(orig_name, arguments or {})
        parts = []
        for blk in getattr(res, "content", []) or []:
            text = getattr(blk, "text", None)
            if text is not None:
                parts.append(text)
            else:
                parts.append(str(blk))
        return {
            "tool_name": tool_name,
            "is_error": bool(getattr(res, "isError", False)),
            "content": "\n".join(parts),
        }


# ---------------------------------------------------------------------------
# Audio & Embeddings Engines (lazy MLX)
# ---------------------------------------------------------------------------
class MLXAuxModels:
    def __init__(self) -> None:
        self._mlx_lock = threading.Lock()
        self._embed_cache: dict[str, tuple[Any, Any]] = {}
        self._rerank_cache: dict[str, dict[str, Any]] = {}
        self._stt_cache: dict[str, Any] = {}
        self._tts_cache: dict[str, Any] = {}

    @staticmethod
    def _l2_normalize_row(vec: list[float], dimensions: int | None = None) -> list[float]:
        if dimensions is not None and dimensions > 0:
            vec = vec[:dimensions]
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [float(v / norm) for v in vec]

    def _embed_locked(
        self,
        model_path: str,
        inputs: list[str] | list[list[int]],
        batch_size: int,
        *,
        dimensions: int | None = None,
        is_token_ids: bool = False,
    ) -> tuple[list[list[float]], int]:
        import mlx.core as mx
        import numpy as np
        from mlx_embeddings.utils import load as load_embed

        if model_path not in self._embed_cache:
            self._embed_cache[model_path] = load_embed(model_path)
        model, tokenizer = self._embed_cache[model_path]

        if not inputs:
            return [], 0

        indexed = sorted(enumerate(inputs), key=lambda pair: len(pair[1]))
        vectors: list[list[float] | None] = [None] * len(inputs)
        total_tokens = 0
        bs = max(1, int(batch_size))
        hf_tok = getattr(tokenizer, "_tokenizer", tokenizer)

        for start in range(0, len(indexed), bs):
            chunk = indexed[start : start + bs]
            if is_token_ids:
                chunk_seqs = [seq for _, seq in chunk]
                pad_id = getattr(hf_tok, "pad_token_id", None)
                if pad_id is None:
                    pad_id = 0
                max_len = max((len(s) for s in chunk_seqs), default=1)
                max_len = max(1, max_len)
                ids_np = np.full((len(chunk_seqs), max_len), int(pad_id), dtype=np.int64)
                mask_np = np.zeros((len(chunk_seqs), max_len), dtype=np.int64)
                for row_i, seq in enumerate(chunk_seqs):
                    if seq:
                        ids_np[row_i, : len(seq)] = seq
                        mask_np[row_i, : len(seq)] = 1
                        total_tokens += len(seq)
                input_ids = mx.array(ids_np)
                attn_mask = mx.array(mask_np)
            else:
                chunk_texts = [t for _, t in chunk]
                encoded = hf_tok(chunk_texts, return_tensors="np", padding=True, truncation=True)
                input_ids = mx.array(encoded["input_ids"])
                attn_mask = mx.array(encoded["attention_mask"]) if "attention_mask" in encoded else None
                total_tokens += int(encoded["attention_mask"].sum()) if "attention_mask" in encoded else int(encoded["input_ids"].size)
            out = model(input_ids, attention_mask=attn_mask)
            emb = getattr(out, "text_embeds", None)
            if emb is None:
                emb = getattr(out, "pooler_output", None)
            if emb is None:
                emb = out[0] if isinstance(out, (tuple, list)) else out
                if emb.ndim == 3:
                    emb = emb.mean(axis=1)
            mx.eval(emb)
            rows = emb.tolist()
            for (orig_idx, _), vec in zip(chunk, rows):
                vectors[orig_idx] = self._l2_normalize_row(vec, dimensions=dimensions)

        return [v if v is not None else [] for v in vectors], total_tokens

    def embed(
        self,
        model_path: str,
        inputs: list[str] | list[list[int]],
        batch_size: int,
        *,
        dimensions: int | None = None,
        is_token_ids: bool = False,
    ) -> tuple[list[list[float]], int]:
        with self._mlx_lock:
            return self._embed_locked(
                model_path,
                inputs,
                batch_size,
                dimensions=dimensions,
                is_token_ids=is_token_ids,
            )

    def _load_reranker_locked(self, model_path: str) -> dict[str, Any]:
        if model_path in self._rerank_cache:
            return self._rerank_cache[model_path]

        import mlx.core as mx

        mp = Path(model_path)
        cfg_path = mp / "config.json"
        cfg: dict[str, Any] = {}
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        archs = [str(a) for a in (cfg.get("architectures") or [])]
        model_type = str(cfg.get("model_type") or "").lower()

        is_seq_cls = any("ForSequenceClassification" in a for a in archs)
        is_causal_reranker = (
            not is_seq_cls
            and (
                any("ForCausalLM" in a for a in archs)
                or model_type in ("qwen3", "qwen2")
            )
        )

        sf_files = sorted(mp.glob("*.safetensors"))
        if is_seq_cls or (sf_files and model_type in ("xlm-roberta", "roberta", "bert")):
            weights: dict[str, Any] = {}
            for sf in sf_files:
                loaded = mx.load(str(sf))
                if isinstance(loaded, dict):
                    weights.update(loaded)
            has_cls_head = any(
                k.startswith(("classifier.", "score.")) for k in weights
            )
            if is_seq_cls or has_cls_head:
                from transformers import AutoTokenizer

                hf_tok = AutoTokenizer.from_pretrained(model_path)
                if model_type in ("xlm-roberta", "roberta"):
                    from mlx_embeddings.models import xlm_roberta

                    has_pooler = any(
                        k.startswith(("roberta.pooler.", "pooler.")) for k in weights
                    )
                    cfg_dict = dict(cfg)
                    cfg_dict["add_pooling_layer"] = has_pooler
                    args = xlm_roberta.ModelArgs.from_dict(cfg_dict)
                    backbone = xlm_roberta.Model(args)
                    backbone_weights = []
                    for k, v in weights.items():
                        if "position_ids" in k or k.startswith(("classifier.", "score.")):
                            continue
                        nk = k[8:] if k.startswith("roberta.") else k
                        backbone_weights.append((nk, v))
                    backbone.load_weights(backbone_weights, strict=False)
                elif model_type == "bert":
                    from mlx_embeddings.models import bert

                    args = bert.ModelArgs.from_dict(cfg)
                    backbone = bert.Model(args)
                    backbone_weights = []
                    for k, v in weights.items():
                        if "position_ids" in k or k.startswith(("classifier.", "score.")):
                            continue
                        nk = k[5:] if k.startswith("bert.") else k
                        backbone_weights.append((nk, v))
                    backbone.load_weights(backbone_weights, strict=False)
                    has_pooler = any(
                        k.startswith(("bert.pooler.", "pooler.")) for k in weights
                    )
                else:
                    has_pooler = False
                    backbone = None

                if backbone is not None:
                    head = {k: v for k, v in weights.items() if k.startswith(("classifier.", "score."))}
                    entry = {
                        "kind": "seq_cls",
                        "model_type": model_type,
                        "backbone": backbone,
                        "tokenizer": hf_tok,
                        "head": head,
                        "has_pooler": has_pooler,
                    }
                    self._rerank_cache[model_path] = entry
                    return entry

        if is_causal_reranker:
            from mlx_lm import load as load_lm

            model, tokenizer = load_lm(model_path)
            hf_tok = getattr(tokenizer, "_tokenizer", tokenizer)
            yes_ids = hf_tok.encode("yes", add_special_tokens=False)
            no_ids = hf_tok.encode("no", add_special_tokens=False)
            if yes_ids and no_ids:
                entry = {
                    "kind": "causal_yesno",
                    "model": model,
                    "tokenizer": hf_tok,
                    "yes_id": int(yes_ids[-1]),
                    "no_id": int(no_ids[-1]),
                }
                self._rerank_cache[model_path] = entry
                return entry

        entry = {"kind": "cosine_embedding"}
        self._rerank_cache[model_path] = entry
        return entry

    def rerank(
        self,
        model_path: str,
        query: str,
        documents: list[str],
        batch_size: int,
        instruct: str | None = None,
    ) -> tuple[list[float], int]:
        with self._mlx_lock:
            import mlx.core as mx
            import numpy as np

            if not documents:
                return [], 0
            spec = self._load_reranker_locked(model_path)
            kind = spec["kind"]
            bs = max(1, int(batch_size))

            if kind == "cosine_embedding":
                vecs, total_tokens = self._embed_locked(
                    model_path, [query] + documents, bs
                )
                q_vec = vecs[0]
                scores = [
                    float(sum(q * d for q, d in zip(q_vec, d_vec)))
                    for d_vec in vecs[1:]
                ]
                return scores, total_tokens

            if kind == "causal_yesno":
                model = spec["model"]
                tok = spec["tokenizer"]
                yes_id = spec["yes_id"]
                no_id = spec["no_id"]
                inst = instruct or "Given a web search query, retrieve relevant passages that answer the query"
                scores: list[float] = []
                total_tokens = 0
                for doc in documents:
                    prompt = (
                        "<|im_start|>system\n"
                        "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
                        "Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
                        "<|im_start|>user\n"
                        f"<Instruct>: {inst}\n"
                        f"<Query>: {query}\n"
                        f"<Document>: {doc}<|im_end|>\n"
                        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                    )
                    ids = tok.encode(prompt, add_special_tokens=False)
                    total_tokens += len(ids)
                    logits = model(mx.array([ids]))[:, -1, :]
                    mx.eval(logits)
                    l_yes = float(logits[0, yes_id].item())
                    l_no = float(logits[0, no_id].item())
                    m = max(l_yes, l_no)
                    e_yes = math.exp(l_yes - m)
                    e_no = math.exp(l_no - m)
                    scores.append(float(e_yes / (e_yes + e_no)))
                return scores, total_tokens

            # SequenceClassification cross-encoder (xlm-roberta / roberta / bert)
            backbone = spec["backbone"]
            tok = spec["tokenizer"]
            head = spec["head"]
            has_pooler = spec["has_pooler"]
            model_type = spec["model_type"]
            scores = []
            total_tokens = 0

            for start in range(0, len(documents), bs):
                chunk_docs = documents[start : start + bs]
                encoded = tok(
                    [(query, d) for d in chunk_docs],
                    padding=True,
                    truncation=True,
                    return_tensors="np",
                )
                input_ids = mx.array(encoded["input_ids"])
                attn_mask = mx.array(encoded["attention_mask"]) if "attention_mask" in encoded else None
                total_tokens += (
                    int(encoded["attention_mask"].sum())
                    if "attention_mask" in encoded
                    else int(encoded["input_ids"].size)
                )
                out = backbone(input_ids, attention_mask=attn_mask)
                if "classifier.dense.weight" in head and "classifier.out_proj.weight" in head:
                    cls_hidden = out.last_hidden_state[:, 0, :]
                    proj = cls_hidden @ head["classifier.dense.weight"].T
                    if "classifier.dense.bias" in head:
                        proj = proj + head["classifier.dense.bias"]
                    proj = mx.tanh(proj)
                    logits = proj @ head["classifier.out_proj.weight"].T
                    if "classifier.out_proj.bias" in head:
                        logits = logits + head["classifier.out_proj.bias"]
                else:
                    if model_type == "bert" and has_pooler and out.pooler_output is not None:
                        feats = out.pooler_output
                    elif out.pooler_output is not None and has_pooler:
                        feats = out.pooler_output
                    else:
                        feats = out.last_hidden_state[:, 0, :]
                    w_key = "classifier.weight" if "classifier.weight" in head else "score.weight"
                    b_key = "classifier.bias" if "classifier.bias" in head else "score.bias"
                    if w_key not in head:
                        raise RuntimeError("Missing sequence-classification head weights.")
                    logits = feats @ head[w_key].T
                    if b_key in head:
                        logits = logits + head[b_key]

                if logits.ndim == 1 or logits.shape[-1] == 1:
                    batch_scores = mx.sigmoid(logits.reshape(-1))
                else:
                    batch_scores = mx.softmax(logits, axis=-1)[:, -1]
                mx.eval(batch_scores)
                scores.extend(float(x) for x in batch_scores.tolist())
            return scores, total_tokens

    def transcribe(self, model_path: str, audio_file: str, language: str | None, prompt: str | None) -> dict[str, Any]:
        with self._mlx_lock:
            from mlx_audio.stt.utils import load_model as load_stt

            if model_path not in self._stt_cache:
                self._stt_cache[model_path] = load_stt(model_path)
            model = self._stt_cache[model_path]
            kwargs: dict[str, Any] = {}
            if language:
                kwargs["language"] = language
            if prompt:
                kwargs["initial_prompt"] = prompt
            result = model.generate(audio_file, **kwargs)
            if isinstance(result, str):
                return {"text": result}
            text = getattr(result, "text", None)
            if text is None and isinstance(result, dict):
                text = result.get("text", "")
            return {
                "text": text or "",
                "language": getattr(result, "language", language) if not isinstance(result, dict) else result.get("language", language),
                "segments": getattr(result, "segments", None) if not isinstance(result, dict) else result.get("segments"),
            }

    def speech_macos_say(self, text: str, voice: str | None, speed: float, fmt: str) -> tuple[bytes, str]:
        say_bin = shutil.which("say") or "/usr/bin/say"
        if not os.path.isfile(say_bin):
            raise RuntimeError("macOS 'say' binary not available.")
        with tempfile.TemporaryDirectory() as td:
            aiff = os.path.join(td, "speech.aiff")
            wav = os.path.join(td, "speech.wav")
            cmd = [say_bin, "-o", aiff]
            if voice and voice not in ("alloy", "default"):
                cmd.extend(["-v", voice])
            rate = max(80, min(400, int(185 * (speed or 1.0))))
            cmd.extend(["-r", str(rate), text])
            subprocess.run(cmd, check=True, capture_output=True)
            afconvert = shutil.which("afconvert") or "/usr/bin/afconvert"
            subprocess.run([afconvert, "-f", "WAVE", "-d", "LEI16@24000", aiff, wav], check=True, capture_output=True)
            if fmt == "wav":
                return Path(wav).read_bytes(), "audio/wav"
            import soundfile as sf
            import io
            data, sr = sf.read(wav, dtype="int16")
            if fmt == "pcm":
                return data.tobytes(), "audio/pcm"
            buf = io.BytesIO()
            sf_fmt = {"flac": "FLAC", "opus": "OGG", "mp3": "MP3"}.get(fmt, "WAV")
            sf.write(buf, data, sr, format=sf_fmt)
            mime = {"flac": "audio/flac", "opus": "audio/opus", "mp3": "audio/mpeg"}.get(fmt, "audio/wav")
            return buf.getvalue(), mime

    def speech_mlx(self, model_path: str, text: str, voice: str | None, speed: float, fmt: str) -> tuple[bytes, str]:
        import io
        import numpy as np
        import soundfile as sf
        from mlx_audio.tts.utils import load_model as load_tts

        with self._mlx_lock:
            if model_path not in self._tts_cache:
                self._tts_cache[model_path] = load_tts(model_path)
            model = self._tts_cache[model_path]
            chunks = []
            sr = getattr(model, "sample_rate", 24000)
            for res in model.generate(text=text, voice=voice, speed=speed or 1.0):
                audio = getattr(res, "audio", res)
                chunks.append(np.asarray(audio, dtype=np.float32))
                sr = getattr(res, "sample_rate", sr)
            if not chunks:
                raise RuntimeError("TTS model produced empty audio.")
            wav_arr = np.concatenate(chunks)
        if fmt == "pcm":
            pcm16 = (np.clip(wav_arr, -1.0, 1.0) * 32767.0).astype(np.int16)
            return pcm16.tobytes(), "audio/pcm"
        buf = io.BytesIO()
        sf_fmt = {"wav": "WAV", "flac": "FLAC", "opus": "OGG", "mp3": "MP3"}.get(fmt, "WAV")
        sf.write(buf, wav_arr, int(sr), format=sf_fmt)
        mime = {"wav": "audio/wav", "flac": "audio/flac", "opus": "audio/opus", "mp3": "audio/mpeg"}.get(fmt, "audio/wav")
        return buf.getvalue(), mime


# ---------------------------------------------------------------------------
# HTTP Application
# ---------------------------------------------------------------------------
class AuxServer:
    def __init__(self, token: str, config_file: str | None) -> None:
        self.token = token
        self.config_file = config_file
        self.config: dict[str, Any] = _default_config()
        self.md = MarkItDownService()
        self.mcp = MCPService()
        self.mlx = MLXAuxModels()
        self._load_config_file()

    def _load_config_file(self) -> None:
        if self.config_file and Path(self.config_file).is_file():
            try:
                loaded = json.loads(Path(self.config_file).read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.config.update(loaded)
            except Exception as exc:
                logger.warning("Failed to read aux config %s: %s", self.config_file, exc)

    def _check_auth(self, req: web.Request) -> None:
        if not self.token:
            return
        got = req.headers.get("X-MIV-Aux-Token", "")
        if not secrets.compare_digest(got.encode(), self.token.encode()):
            raise web.HTTPUnauthorized(text=json.dumps({"error": {"message": "Invalid aux token"}}), content_type="application/json")

    async def handle_health(self, req: web.Request) -> web.Response:
        self._check_auth(req)
        return web.json_response({"status": "ok", "mcp_servers": len(self.mcp.list_servers())})

    async def handle_config_update(self, req: web.Request) -> web.Response:
        self._check_auth(req)
        body = await req.json()
        if isinstance(body, dict):
            self.config.update(body)
            if "mcp_config_path" in body:
                asyncio.create_task(self.mcp.reload(str(self.config.get("mcp_config_path") or "")))
        return web.json_response({"ok": True})

    async def handle_internal_models(self, req: web.Request) -> web.Response:
        self._check_auth(req)
        data: list[dict[str, Any]] = []
        if self.config.get("markitdown_enabled", True) and self.config.get("markitdown_expose_model", False):
            data.append({
                "id": "MarkItDown",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "miv",
                "model_type": "markitdown",
            })
        return web.json_response({"object": "list", "data": data})

    async def handle_markitdown_preprocess(self, req: web.Request) -> web.Response:
        self._check_auth(req)
        body = await req.json()
        messages = body.get("messages") or []
        processed, status, err = await asyncio.to_thread(self.md.preprocess_messages, messages, self.config)
        if err is not None:
            return _openai_error(status, err)
        return web.json_response({"messages": processed})

    async def handle_markitdown_chat(self, req: web.Request) -> web.StreamResponse:
        self._check_auth(req)
        if not self.config.get("markitdown_enabled", True):
            return _openai_error(400, "MarkItDown is disabled.")
        body = await req.json()
        messages = body.get("messages") or []
        stream = bool(body.get("stream", False))
        # Convert last user message files
        last_user = [m for m in messages if isinstance(m, dict) and m.get("role") == "user"]
        target_msgs = last_user[-1:] if last_user else messages[-1:]
        processed, status, err = await asyncio.to_thread(self.md.preprocess_messages, target_msgs, self.config)
        if err is not None:
            return _openai_error(status, err)
        texts: list[str] = []
        for m in processed:
            c = m.get("content")
            if isinstance(c, str):
                texts.append(c)
            elif isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and part.get("type") == "text":
                        texts.append(str(part.get("text") or ""))
        markdown = "\n\n".join(t for t in texts if t).strip()
        cid = f"chatcmpl-md-{uuid.uuid4().hex[:12]}"
        now = int(time.time())
        if not stream:
            return web.json_response({
                "id": cid,
                "object": "chat.completion",
                "created": now,
                "model": "MarkItDown",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": markdown}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            })
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream; charset=utf-8", "Cache-Control": "no-cache"})
        await resp.prepare(req)
        chunk1 = {"id": cid, "object": "chat.completion.chunk", "created": now, "model": "MarkItDown",
                  "choices": [{"index": 0, "delta": {"role": "assistant", "content": markdown}, "finish_reason": None}]}
        chunk2 = {"id": cid, "object": "chat.completion.chunk", "created": now, "model": "MarkItDown",
                  "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        await resp.write(f"data: {json.dumps(chunk1, ensure_ascii=False)}\n\n".encode("utf-8"))
        await resp.write(f"data: {json.dumps(chunk2, ensure_ascii=False)}\n\n".encode("utf-8"))
        await resp.write(b"data: [DONE]\n\n")
        return resp

    async def handle_audio_transcriptions(self, req: web.Request) -> web.StreamResponse:
        self._check_auth(req)
        max_mb = int(req.headers.get("X-MIV-Max-Audio-MB") or self.config.get("max_audio_upload_mb", 100))
        max_bytes = max(1, max_mb) * 1024 * 1024
        if not req.content_type.startswith("multipart/"):
            return _openai_error(400, "Expected multipart/form-data upload with 'file' field.")
        reader = await req.multipart()
        fields: dict[str, str] = {}
        tmp_file: str | None = None
        orig_filename = "audio.wav"
        try:
            while True:
                part = await reader.next()
                if part is None:
                    break
                if part.name == "file":
                    orig_filename = part.filename or "audio.wav"
                    ext = Path(orig_filename).suffix.lower() or ".wav"
                    if ext in _VIDEO_EXTS:
                        ext = ".m4a"
                    total = 0
                    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
                        tmp_file = tf.name
                        while True:
                            chunk = await part.read_chunk(1024 * 1024)
                            if not chunk:
                                break
                            total += len(chunk)
                            if total > max_bytes:
                                return _openai_error(413, f"Audio upload exceeds maximum allowed size of {max_mb} MB.", code="payload_too_large")
                            tf.write(chunk)
                else:
                    fields[part.name or ""] = (await part.text()).strip()
            if not tmp_file:
                return _openai_error(400, "Missing required multipart field 'file'.")
            model_name = fields.get("model") or ""
            if not model_name:
                return _openai_error(400, "Missing required field 'model'.")
            model_path = _resolve_model_path(model_name, self.config.get("model_dirs") or [])
            language = fields.get("language") or None
            prompt = fields.get("prompt") or None
            response_format = (fields.get("response_format") or "json").lower()
            stream = fields.get("stream", "").lower() in ("true", "1", "yes")
            try:
                out = await asyncio.to_thread(self.mlx.transcribe, model_path, tmp_file, language, prompt)
            except Exception as exc:
                return _openai_error(500, f"Audio transcription failed: {exc}", err_type="server_error")
            if stream:
                resp = web.StreamResponse(headers={"Content-Type": "text/event-stream; charset=utf-8", "Cache-Control": "no-cache"})
                await resp.prepare(req)
                delta_ev = {"type": "transcript.text.delta", "delta": out.get("text", "")}
                done_ev = {"type": "transcript.text.done", "text": out.get("text", "")}
                await resp.write(f"data: {json.dumps(delta_ev, ensure_ascii=False)}\n\n".encode("utf-8"))
                await resp.write(f"data: {json.dumps(done_ev, ensure_ascii=False)}\n\n".encode("utf-8"))
                return resp
            if response_format == "text":
                return web.Response(text=out.get("text", ""), content_type="text/plain; charset=utf-8")
            return web.json_response(out)
        finally:
            if tmp_file:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_file)

    async def handle_audio_speech(self, req: web.Request) -> web.Response:
        self._check_auth(req)
        try:
            body = await req.json()
        except Exception as exc:
            return _openai_error(400, f"Invalid JSON body: {exc}")
        model_name = str(body.get("model") or "macos_say")
        text = str(body.get("input") or "").strip()
        if not text:
            return _openai_error(400, "Missing required field 'input'.")
        voice = body.get("voice")
        speed = float(body.get("speed") or 1.0)
        fmt = str(body.get("response_format") or "wav").lower()
        ref_audio = body.get("ref_audio")
        if isinstance(ref_audio, str) and len(ref_audio.encode("utf-8")) > _MAX_REF_AUDIO_BYTES:
            return _openai_error(413, "ref_audio exceeds 20 MB limit.", code="payload_too_large")
        try:
            if model_name.lower() in ("macos_say", "say", "tts-1"):
                audio_bytes, mime = await asyncio.to_thread(self.mlx.speech_macos_say, text, voice, speed, fmt)
            else:
                model_path = _resolve_model_path(model_name, self.config.get("model_dirs") or [])
                audio_bytes, mime = await asyncio.to_thread(self.mlx.speech_mlx, model_path, text, voice, speed, fmt)
            return web.Response(body=audio_bytes, content_type=mime)
        except Exception as exc:
            return _openai_error(500, f"Speech synthesis failed: {exc}", err_type="server_error")

    async def handle_audio_process(self, req: web.Request) -> web.Response:
        self._check_auth(req)
        max_mb = int(req.headers.get("X-MIV-Max-Audio-MB") or self.config.get("max_audio_upload_mb", 100))
        max_bytes = max(1, max_mb) * 1024 * 1024
        if not req.content_type.startswith("multipart/"):
            return _openai_error(400, "Expected multipart/form-data upload.")
        reader = await req.multipart()
        total = 0
        while True:
            part = await reader.next()
            if part is None:
                break
            while True:
                chunk = await part.read_chunk(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    return _openai_error(413, f"Audio upload exceeds maximum allowed size of {max_mb} MB.", code="payload_too_large")
        return _openai_error(501, "No STS audio enhancement model is loaded in Model Directories.", err_type="server_error")

    async def handle_audio_voices(self, req: web.Request) -> web.Response:
        self._check_auth(req)
        voices: list[dict[str, str]] = []
        say_bin = shutil.which("say") or "/usr/bin/say"
        if os.path.isfile(say_bin):
            with contextlib.suppress(Exception):
                out = subprocess.check_output([say_bin, "-v", "?"], text=True, timeout=5)
                for line in out.splitlines():
                    parts = line.split()
                    if len(parts) >= 2:
                        voices.append({"id": parts[0], "locale": parts[1], "provider": "macos_say"})
        return web.json_response({"voices": voices})

    async def handle_embeddings(self, req: web.Request) -> web.Response:
        self._check_auth(req)
        try:
            body = await req.json()
        except Exception as exc:
            return _openai_error(400, f"Invalid JSON body: {exc}")
        model_name = str(body.get("model") or "")
        raw_input = body.get("input")
        if not model_name:
            return _openai_error(400, "Missing required field 'model'.")

        is_token_ids = False
        if isinstance(raw_input, str):
            inputs: list[str] | list[list[int]] = [raw_input]
        elif isinstance(raw_input, list) and all(isinstance(x, str) for x in raw_input):
            inputs = raw_input
        elif isinstance(raw_input, list) and raw_input and all(isinstance(x, int) and not isinstance(x, bool) for x in raw_input):
            inputs = [raw_input]
            is_token_ids = True
        elif (
            isinstance(raw_input, list)
            and all(
                isinstance(seq, list)
                and all(isinstance(x, int) and not isinstance(x, bool) for x in seq)
                for seq in raw_input
            )
        ):
            inputs = raw_input
            is_token_ids = True
        else:
            return _openai_error(
                400,
                "'input' must be a string, list of strings, token-ID list, or list of token-ID lists.",
            )

        enc_fmt = str(body.get("encoding_format") or "float").strip().lower()
        if enc_fmt not in ("float", "base64"):
            return _openai_error(400, f"Unsupported encoding_format '{enc_fmt}'. Expected 'float' or 'base64'.")

        dimensions = body.get("dimensions")
        if dimensions is not None:
            if not isinstance(dimensions, int) or isinstance(dimensions, bool) or dimensions <= 0:
                return _openai_error(400, "'dimensions' must be a positive integer.")

        batch_size = int(req.headers.get("X-MIV-Embedding-Batch-Size") or self.config.get("embedding_batch_size", 32))
        model_path = _resolve_model_path(model_name, self.config.get("model_dirs") or [])
        try:
            vectors, total_tokens = await asyncio.to_thread(
                lambda: self.mlx.embed(
                    model_path,
                    inputs,
                    batch_size,
                    dimensions=dimensions,
                    is_token_ids=is_token_ids,
                )
            )
        except Exception as exc:
            return _openai_error(500, f"Embedding failed for '{model_name}': {exc}", err_type="server_error")

        data = []
        for i, vec in enumerate(vectors):
            emb_val: Any = (
                base64.b64encode(struct.pack(f"<{len(vec)}f", *vec)).decode("ascii")
                if enc_fmt == "base64"
                else vec
            )
            data.append({"object": "embedding", "index": i, "embedding": emb_val})
        return web.json_response({
            "object": "list",
            "data": data,
            "model": model_name,
            "usage": {"prompt_tokens": total_tokens, "total_tokens": total_tokens},
        })

    async def handle_rerank(self, req: web.Request) -> web.Response:
        self._check_auth(req)
        try:
            body = await req.json()
        except Exception as exc:
            return _openai_error(400, f"Invalid JSON body: {exc}")
        model_name = str(body.get("model") or "")
        if not model_name:
            return _openai_error(400, "Missing required field 'model'.")
        query = body.get("query")
        if not isinstance(query, str):
            return _openai_error(400, "'query' must be a string.")
        raw_docs = body.get("documents")
        if not isinstance(raw_docs, list) or not raw_docs:
            return _openai_error(400, "'documents' must be a non-empty list.")
        doc_texts: list[str] = []
        for item in raw_docs:
            if isinstance(item, str):
                doc_texts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                doc_texts.append(item["text"])
            elif isinstance(item, dict) and isinstance(item.get("content"), str):
                doc_texts.append(item["content"])
            else:
                return _openai_error(400, "Each element of 'documents' must be a string or an object with 'text'.")

        top_n = body.get("top_n")
        if top_n is not None:
            if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 0:
                return _openai_error(400, "'top_n' must be a non-negative integer.")
        return_documents = bool(body.get("return_documents", False))
        instruct = body.get("instruct")
        if instruct is not None and not isinstance(instruct, str):
            return _openai_error(400, "'instruct' must be a string.")

        batch_size = int(req.headers.get("X-MIV-Embedding-Batch-Size") or self.config.get("embedding_batch_size", 32))
        model_path = _resolve_model_path(model_name, self.config.get("model_dirs") or [])
        try:
            scores, total_tokens = await asyncio.to_thread(
                lambda: self.mlx.rerank(
                    model_path,
                    query,
                    doc_texts,
                    batch_size,
                    instruct=instruct,
                )
            )
        except Exception as exc:
            return _openai_error(500, f"Rerank failed for '{model_name}': {exc}", err_type="server_error")

        ranked = sorted(
            enumerate(scores),
            key=lambda pair: pair[1],
            reverse=True,
        )
        if top_n is not None:
            ranked = ranked[:top_n]
        results = []
        for idx, score in ranked:
            entry: dict[str, Any] = {
                "index": idx,
                "relevance_score": float(score),
            }
            if return_documents:
                entry["document"] = {"text": doc_texts[idx]}
            results.append(entry)
        return web.json_response({
            "model": model_name,
            "results": results,
            "usage": {"prompt_tokens": total_tokens, "total_tokens": total_tokens},
        })

    async def handle_web_search(self, req: web.Request) -> web.Response:
        self._check_auth(req)
        body = await req.json()
        query = str(body.get("query") or "").strip()
        if not query:
            return web.json_response({"ok": False, "error": {"code": "missing_query", "message": "query is required", "user_action_required": False}})
        res = await _run_web_search(query, self.config, self.md)
        return web.json_response(res)

    async def handle_web_search_test(self, req: web.Request) -> web.Response:
        self._check_auth(req)
        body = await req.json()
        query = str(body.get("query") or "Apple Silicon M5").strip()
        merged = dict(self.config)
        for k, v in body.items():
            if k != "query" and v is not None:
                merged[k] = v
        res = await _run_web_search(query, merged, self.md, force_snippet=True)
        return web.json_response(res)

    async def handle_web_fetch(self, req: web.Request) -> web.Response:
        self._check_auth(req)
        body = await req.json()
        url = str(body.get("url") or "").strip()
        if not url:
            return _openai_error(400, "url is required")
        try:
            res = await _fetch_url_markdown(
                url,
                self.md,
                truncate=bool(self.config.get("web_search_content_truncate", True)),
                max_chars=int(self.config.get("web_search_content_max_chars", 20000)),
            )
            return web.json_response(res)
        except Exception as exc:
            return web.json_response({"ok": False, "error": {"code": "fetch_failed", "message": str(exc)}}, status=400)

    async def handle_anthropic_web_search(self, req: web.Request) -> web.StreamResponse:
        self._check_auth(req)
        body = await req.json()
        query = ""
        for m in reversed(body.get("messages") or []):
            if not isinstance(m, dict) or m.get("role") != "user":
                continue
            c = m.get("content")
            txt = c if isinstance(c, str) else " ".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")
            match = re.search(r"Perform a web search for the query:\s*(.+)", txt, re.DOTALL)
            if match:
                query = match.group(1).strip().splitlines()[0].strip()
                break
        if not query:
            return web.json_response({"skipped": True}, status=204)
        search_res = await _run_web_search(query, self.config, self.md)
        results = search_res.get("results") or []
        tool_use_id = f"srvtoolu_{uuid.uuid4().hex[:16]}"
        result_blocks = [
            {"type": "web_search_result", "url": r.get("url", ""), "title": r.get("title", ""), "encrypted_content": "", "page_age": ""}
            for r in results
        ]
        summary_lines = [f"- [{r.get('title', '')}]({r.get('url', '')}): {r.get('snippet', '')}" for r in results]
        summary_text = "\n".join(summary_lines) if summary_lines else "No search results found."
        msg_id = f"msg_ws_{uuid.uuid4().hex[:12]}"
        model = str(body.get("model") or "miv")
        content = [
            {"type": "server_tool_use", "id": tool_use_id, "name": "web_search", "input": {"query": query}},
            {"type": "web_search_tool_result", "tool_use_id": tool_use_id, "content": result_blocks},
            {"type": "text", "text": summary_text},
        ]
        if not body.get("stream"):
            return web.json_response({
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": content,
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            })
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream; charset=utf-8", "Cache-Control": "no-cache"})
        await resp.prepare(req)
        async def emit(ev: str, payload: dict[str, Any]) -> None:
            await resp.write(f"event: {ev}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8"))
        await emit("message_start", {"type": "message_start", "message": {"id": msg_id, "type": "message", "role": "assistant", "model": model, "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}})
        for idx, blk in enumerate(content):
            await emit("content_block_start", {"type": "content_block_start", "index": idx, "content_block": blk if blk["type"] != "text" else {"type": "text", "text": ""}})
            if blk["type"] == "text":
                await emit("content_block_delta", {"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": summary_text}})
            await emit("content_block_stop", {"type": "content_block_stop", "index": idx})
        await emit("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 0}})
        await emit("message_stop", {"type": "message_stop"})
        return resp

    async def handle_mcp_servers(self, req: web.Request) -> web.Response:
        self._check_auth(req)
        return web.json_response({"servers": self.mcp.list_servers(), "config_path": self.config.get("mcp_config_path") or ""})

    async def handle_mcp_tools(self, req: web.Request) -> web.Response:
        self._check_auth(req)
        return web.json_response({"tools": self.mcp.list_tools(), "expose_tools": bool(self.config.get("mcp_expose_tools", True))})

    async def handle_internal_mcp_tools(self, req: web.Request) -> web.Response:
        self._check_auth(req)
        return web.json_response({
            "expose_tools": bool(self.config.get("mcp_expose_tools", True)),
            "tools": self.mcp.openai_tools(),
        })

    async def handle_mcp_execute(self, req: web.Request) -> web.Response:
        self._check_auth(req)
        body = await req.json()
        tool_name = str(body.get("tool_name") or "")
        arguments = body.get("arguments") or {}
        if not tool_name:
            return _openai_error(400, "tool_name is required")
        try:
            res = await self.mcp.execute(tool_name, arguments)
            return web.json_response(res)
        except KeyError as exc:
            return _openai_error(404, str(exc))
        except Exception as exc:
            return _openai_error(500, f"MCP tool execution failed: {exc}", err_type="server_error")

    async def handle_mcp_reload(self, req: web.Request) -> web.Response:
        self._check_auth(req)
        body = await req.json() if req.can_read_body else {}
        if isinstance(body, dict) and "mcp_config_path" in body:
            self.config["mcp_config_path"] = body["mcp_config_path"]
        await self.mcp.reload(str(self.config.get("mcp_config_path") or ""))
        return web.json_response({"servers": self.mcp.list_servers(), "tools": self.mcp.list_tools()})


async def _run(args: argparse.Namespace, handshake_fd: int | None = None) -> None:
    srv = AuxServer(token=args.token or "", config_file=args.config_file)
    app = web.Application(client_max_size=1024 * 1024 * 1024)  # 1 GiB transport ceiling; per-route caps enforced
    app.router.add_get("/internal/health", srv.handle_health)
    app.router.add_post("/internal/config", srv.handle_config_update)
    app.router.add_get("/internal/models", srv.handle_internal_models)
    app.router.add_post("/internal/markitdown/preprocess", srv.handle_markitdown_preprocess)
    app.router.add_post("/internal/web-search/test", srv.handle_web_search_test)
    app.router.add_post("/internal/anthropic/web_search", srv.handle_anthropic_web_search)
    app.router.add_get("/internal/mcp/tools", srv.handle_internal_mcp_tools)
    app.router.add_post("/internal/mcp/reload", srv.handle_mcp_reload)

    app.router.add_post("/v1/chat/completions", srv.handle_markitdown_chat)
    app.router.add_post("/v1/audio/transcriptions", srv.handle_audio_transcriptions)
    app.router.add_post("/v1/audio/translations", srv.handle_audio_transcriptions)
    app.router.add_post("/v1/audio/speech", srv.handle_audio_speech)
    app.router.add_post("/v1/audio/process", srv.handle_audio_process)
    app.router.add_get("/v1/audio/voices", srv.handle_audio_voices)
    app.router.add_post("/v1/embeddings", srv.handle_embeddings)
    app.router.add_post("/v1/rerank", srv.handle_rerank)
    app.router.add_post("/rerank", srv.handle_rerank)
    app.router.add_post("/v1/web/search", srv.handle_web_search)
    app.router.add_post("/v1/web/fetch", srv.handle_web_fetch)
    app.router.add_get("/v1/mcp/servers", srv.handle_mcp_servers)
    app.router.add_get("/v1/mcp/tools", srv.handle_mcp_tools)
    app.router.add_post("/v1/mcp/execute", srv.handle_mcp_execute)

    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", args.port)
    await site.start()
    bound_port = site._server.sockets[0].getsockname()[1]

    if srv.config.get("mcp_config_path"):
        asyncio.create_task(srv.mcp.reload(str(srv.config["mcp_config_path"])))

    handshake_payload = (json.dumps({"port": bound_port}) + "\n").encode("utf-8")
    if handshake_fd is not None:
        os.write(handshake_fd, handshake_payload)
        os.close(handshake_fd)
    else:
        sys.stdout.buffer.write(handshake_payload)
        sys.stdout.buffer.flush()

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(os.sys.modules.get("signal") or __import__("signal"), sig_name, None)
        if sig is not None:
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, stop_event.set)
    try:
        await stop_event.wait()
    finally:
        await srv.mcp.close()
        await runner.cleanup()


def _isolate_stdout_for_handshake() -> int:
    """Duplicates FD 1 for the readiness JSON line and redirects FD 1 / sys.stdout
    to /dev/null so noisy third-party libraries cannot corrupt the handshake."""
    sys.stdout.flush()
    handshake_fd = os.dup(1)
    os.set_inheritable(handshake_fd, False)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull_fd, 1)
    finally:
        os.close(devnull_fd)
    sys.stdout = open(os.devnull, "w", encoding="utf-8", buffering=1)
    return handshake_fd


def main() -> None:
    handshake_fd = _isolate_stdout_for_handshake()
    parser = argparse.ArgumentParser(description="MIV Auxiliary Loopback Service")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--token", default=os.environ.get("MIV_AUX_SERVICE_TOKEN", ""))
    parser.add_argument("--config-file", default="")
    args = parser.parse_args()
    asyncio.run(_run(args, handshake_fd=handshake_fd))


if __name__ == "__main__":
    main()
