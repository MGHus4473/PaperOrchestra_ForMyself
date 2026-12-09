# Copyright 2026 Google LLC
# Modifications Copyright 2026 MGHus4473
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# NOTICE: This file is an addition of the PaperOrchestra_ForMyself fork and is
# not part of the upstream google-research/paper-orchestra repository.

"""Agent backends: run PaperOrchestra LLM calls through local coding agents.

Instead of calling the Gemini / OpenAI SDKs with an API key, a model name with
one of the prefixes below sends the request to an agent that is already logged
in on this machine, so no LLM API key is required:

  codexhost:<harness>[?model=<id>&thinking=<option>]
      Starts an independent CodexHost child Thread with
      `codexhost delegate start --harness <harness> --task-file ...` and waits
      for the final reply. Uses the Harness defaults configured in CodexHost
      unless model/thinking are given. Examples: codexhost:codex,
      codexhost:antigravity, codexhost:claude-code, codexhost:pi,
      codexhost:deepseek-harness.

  cli:codex[?model=<id>]
      Runs `codex exec` directly with the local Codex login (no CodexHost needed).

Environment variables:
  PO_MODEL_OVERRIDE         Route every non-prefixed model name (e.g. the
                            hard-coded "gemini-3-flash-preview") to this backend.
  PO_FAST_MODEL             Backend used for lightweight/flash text steps
                            (literature search discovery, few-shot example
                            selection, citation parsing, text-only captioning).
  PO_VISION_MODEL           Backend used for calls that carry images
                            (useful when the main harness cannot view images).
  PO_AGENT_IO_DIR           Where prompts, attachments, replies and calls.jsonl
                            are stored.
  PO_CODEXHOST_WORKSPACE    Dedicated --cwd project directory shared by all
                            CodexHost child threads so daily workspaces stay
                            clean and Prompt Caching stays warm (default:
                            ~/.paper-orchestra/codexhost_workspace).
  PO_PARENT_THREAD          Parent thread ID passed as --parent-thread so all
                            child threads of a run fold under one root thread.
  PO_AGENT_MAX_CONCURRENCY  Max simultaneous agent calls (default 4).
  PO_AGENT_TIMEOUT_SEC      Max seconds per call (default 1800).
  PO_AGENT_MAX_RETRIES      Retries per call when the reply cannot be parsed (default 3).
  PO_IMAGE_MODEL            Backend used for diagram drawing (default: PO_MODEL_OVERRIDE).

Every call leaves task.md, attachments, reply.md and meta.json in its own
folder under PO_AGENT_IO_DIR; CodexHost child Threads stay in its history.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import itertools
import json
import os
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

AGENT_PREFIXES = ("codexhost:", "cli:")
TASK_FILE_LIMIT_BYTES = 240_000  # codexhost --task-file accepts up to 256 KiB
INLINE_PDF_TEXT_LIMIT = 120_000

_call_counter = itertools.count(1)
_counter_lock = threading.Lock()
_ledger_lock = threading.Lock()
_semaphore: Optional[threading.BoundedSemaphore] = None
_semaphore_lock = threading.Lock()
_VECTOR_REGISTRY: Dict[str, List[str]] = {}

# Lightweight auxiliary steps that benefit from a lower-latency / lower-thinking backend.
FAST_CALL_FUNCTIONS = (
    "_discover_candidates",
    "_discover_candidates_batch",
    "_retrieve_paperbanana_examples",
    "_select_examples_with_llm",
    "extract_paper_title_from_citation",
    "extract_reference_from_pdf_text",
    "generate_figure_caption",
)


def register_vector_artifacts(image_bytes: bytes, paths: List[str]) -> None:
    """Associate vector source/PDF files with an image payload for PlottingAgent."""
    existing = [p for p in paths if p and os.path.exists(p)]
    if not existing:
        return
    with _counter_lock:
        _VECTOR_REGISTRY[hashlib.sha1(image_bytes).hexdigest()] = existing


def vector_artifacts_for(base64_png: Optional[str]) -> List[str]:
    """Vector source/PDF files produced together with a generated PNG."""
    if not base64_png:
        return []
    try:
        digest = hashlib.sha1(base64.b64decode(base64_png)).hexdigest()
    except Exception:
        return []
    return [p for p in _VECTOR_REGISTRY.get(digest, []) if os.path.exists(p)]


class AgentBackendError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Model routing
# ---------------------------------------------------------------------------


def is_agent_backend(model_name: Optional[str]) -> bool:
    return bool(model_name) and str(model_name).startswith(AGENT_PREFIXES)


def is_fast_call(model_name: Optional[str], label: str = "") -> bool:
    """True when upstream requested a flash model or a lightweight helper step."""
    if model_name and "flash" in str(model_name).lower():
        return True
    if not label:
        return False
    func = label.rsplit(".", 1)[-1]
    return func in FAST_CALL_FUNCTIONS


def resolve_model(
    model_name: Optional[str], has_images: bool = False, label: str = ""
) -> str:
    """Apply PO_VISION_MODEL / PO_FAST_MODEL / PO_MODEL_OVERRIDE routing rules."""
    vision = os.getenv("PO_VISION_MODEL", "").strip()
    if has_images and vision:
        return vision
    fast = os.getenv("PO_FAST_MODEL", "").strip()
    if fast and not has_images and is_fast_call(model_name, label):
        return fast
    if is_agent_backend(model_name):
        return model_name
    override = os.getenv("PO_MODEL_OVERRIDE", "").strip()
    if override:
        return override
    return model_name


def resolve_image_model(model_name: Optional[str]) -> str:
    """Image generation routing: PO_IMAGE_MODEL, then PO_MODEL_OVERRIDE."""
    if is_agent_backend(model_name):
        return model_name
    image_override = os.getenv("PO_IMAGE_MODEL", "").strip()
    if image_override:
        return image_override
    return resolve_model(model_name)


def caller_label() -> str:
    """Name of the PaperOrchestra function that triggered the LLM call."""
    import inspect

    skip = ("gemini_utils", "llm_backend_utils", "agent_backends", "openai_utils")
    for frame in inspect.stack()[1:12]:
        module = os.path.splitext(os.path.basename(frame.filename))[0]
        if module in skip:
            continue
        func = frame.function
        return f"{module}.{func}" if func != "<module>" else module
    return "llm-call"


def parse_backend(model_name: str) -> Tuple[str, str, Dict[str, str]]:
    """'codexhost:codex?model=x&thinking=high' -> ('codexhost', 'codex', {...})."""
    kind, _, rest = model_name.partition(":")
    target, _, query = rest.partition("?")
    params = {k: v[-1] for k, v in parse_qs(query).items()} if query else {}
    if not target:
        raise AgentBackendError(f"Missing target in backend spec '{model_name}'")
    return kind, target, params


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------


def _io_root() -> str:
    root = os.getenv("PO_AGENT_IO_DIR")
    if not root:
        root = os.path.join(
            os.path.expanduser("~"),
            ".paper-orchestra",
            "agent_io",
            datetime.datetime.now().strftime("%Y%m%d"),
        )
    os.makedirs(root, exist_ok=True)
    return os.path.abspath(root)


def get_codexhost_workspace() -> str:
    """Single dedicated --cwd directory for CodexHost sidebar grouping & Prompt Caching."""
    ws = os.getenv("PO_CODEXHOST_WORKSPACE", "").strip()
    if not ws:
        ws = os.path.join(
            os.path.expanduser("~"), ".paper-orchestra", "codexhost_workspace"
        )
    os.makedirs(ws, exist_ok=True)
    return os.path.abspath(ws)


def _new_call_dir(label: str) -> str:
    with _counter_lock:
        n = next(_call_counter)
    stamp = datetime.datetime.now().strftime("%H%M%S")
    safe = re.sub(r"[^A-Za-z0-9_-]+", "-", label)[:40] or "call"
    path = os.path.join(_io_root(), f"{stamp}_{os.getpid()}_{n:04d}_{safe}")
    os.makedirs(path, exist_ok=True)
    return path


def _get_semaphore() -> threading.BoundedSemaphore:
    global _semaphore
    if _semaphore is None:
        with _semaphore_lock:
            if _semaphore is None:
                n = int(os.getenv("PO_AGENT_MAX_CONCURRENCY", "4"))
                _semaphore = threading.BoundedSemaphore(max(1, n))
    return _semaphore


def _sniff_ext(data: bytes, mime: str) -> str:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:4] == b"%PDF":
        return ".pdf"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    mapping = {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/webp": ".webp",
        "application/pdf": ".pdf",
    }
    return mapping.get((mime or "").lower(), ".bin")


def _pdf_to_text(pdf_path: str) -> str:
    try:
        import pymupdf  # type: ignore

        with pymupdf.open(pdf_path) as doc:
            return "\n".join(page.get_text() for page in doc)
    except Exception as e:  # pragma: no cover - best effort
        return f"[PDF text extraction failed: {e}]"


def flatten_contents(contents: Any, call_dir: str) -> Tuple[str, List[Dict[str, str]]]:
    """Convert Gemini-style contents into prompt text plus saved attachments."""
    texts: List[str] = []
    attachments: List[Dict[str, str]] = []

    def add(item: Any):
        if item is None:
            return
        if isinstance(item, (list, tuple)):
            for sub in item:
                add(sub)
            return
        if isinstance(item, str):
            texts.append(item)
            return
        if isinstance(item, dict):
            if "text" in item:
                texts.append(str(item["text"]))
            elif "parts" in item:
                add(item["parts"])
            else:
                texts.append(json.dumps(item, ensure_ascii=False))
            return
        parts = getattr(item, "parts", None)
        if parts is not None and getattr(item, "text", None) is None:
            add(parts)
            return
        text = getattr(item, "text", None)
        if text is not None:
            texts.append(text)
            return
        inline = getattr(item, "inline_data", None)
        if inline is not None and getattr(inline, "data", None) is not None:
            data = inline.data
            if isinstance(data, str):
                data = base64.b64decode(data)
            ext = _sniff_ext(data, getattr(inline, "mime_type", ""))
            idx = len(attachments) + 1
            path = os.path.join(call_dir, f"attachment_{idx:02d}{ext}")
            with open(path, "wb") as fh:
                fh.write(data)
            att = {"path": path, "kind": "pdf" if ext == ".pdf" else "image"}
            if ext == ".pdf":
                txt_path = path[:-4] + ".txt"
                pdf_text = _pdf_to_text(path)
                with open(txt_path, "w", encoding="utf-8") as fh:
                    fh.write(pdf_text)
                att["text_path"] = txt_path
                att["text"] = pdf_text
            attachments.append(att)
            texts.append(f"[Attachment {idx}: {os.path.basename(path)}]")
            return
        file_data = getattr(item, "file_data", None)
        if file_data is not None:
            texts.append(f"[File reference: {getattr(file_data, 'file_uri', file_data)}]")
            return
        texts.append(str(item))

    add(contents)
    return "\n\n".join(texts), attachments


def _uses_web_search(generation_configs: Optional[dict]) -> bool:
    for tool in (generation_configs or {}).get("tools", []) or []:
        if getattr(tool, "google_search", None) is not None:
            return True
        if isinstance(tool, dict) and "google_search" in tool:
            return True
        if "google_search" in str(tool).lower():
            return True
    return False


def build_task(
    prompt_text: str,
    attachments: List[Dict[str, str]],
    system_instruction: Optional[str],
    call_dir: str,
    web_search: bool,
    writable_outputs: Optional[List[str]] = None,
    inline_attachment_text: bool = True,
) -> str:
    rules = [
        "You are the text-generation backend of PaperOrchestra, an automated "
        "academic paper-writing pipeline. A program sends you one request and "
        "parses your final reply.",
        "Do not ask questions or wait for confirmation; make reasonable "
        "assumptions and answer.",
        "Put the complete answer in your FINAL reply, in exactly the format the "
        "request asks for (for example ```json``` or ```latex``` fenced blocks). "
        "Do not summarise, shorten, or omit parts of a requested document.",
    ]
    if writable_outputs:
        rules.append(
            "You may create files ONLY inside this directory: "
            f"{call_dir}. Do not modify anything else on disk."
        )
    else:
        rules.append(
            "Do not create, modify, or delete any files and do not run builds. "
            "Reading the attachment files listed below is allowed."
        )
    if web_search:
        rules.append(
            "This request needs web search. Use your web search / browsing tools "
            "to find REAL papers and verify exact titles and years. Never invent "
            "papers. If you cannot search the web, return only papers you are "
            "certain exist."
        )
    else:
        rules.append("Do not browse the web unless the request explicitly asks for it.")

    sections = ["# Backend rules", "\n".join(f"- {r}" for r in rules)]

    if attachments:
        lines = []
        for i, att in enumerate(attachments, 1):
            if att["kind"] == "image":
                lines.append(
                    f"{i}. Image: {att['path']} (open it with your image-viewing tool)"
                )
            else:
                lines.append(
                    f"{i}. PDF: {att['path']} (plain-text extraction: {att['text_path']})"
                )
        sections += ["# Attachments", "\n".join(lines)]

    if system_instruction:
        sections += ["# System instruction", system_instruction]

    sections += ["# Request", prompt_text]

    # Avoid duplicating 40K-60K chars of extracted PDF text when the prompt
    # already carries the full LaTeX source (e.g. ContentRefinementAgent).
    already_has_paper = (
        "\\begin{document}" in prompt_text or "\\documentclass" in prompt_text
    )
    if inline_attachment_text and not already_has_paper:
        budget = INLINE_PDF_TEXT_LIMIT
        for i, att in enumerate(attachments, 1):
            if att["kind"] == "pdf" and att.get("text"):
                chunk = att["text"]
                if len(chunk) > budget:
                    continue
                budget -= len(chunk)
                sections += [f"# Attachment {i} text (extracted from PDF)", chunk]

    return "\n\n".join(sections)


def _spill_if_too_large(task: str, call_dir: str) -> str:
    if len(task.encode("utf-8")) <= TASK_FILE_LIMIT_BYTES:
        return task
    body_path = os.path.join(call_dir, "full_request.md")
    with open(body_path, "w", encoding="utf-8") as fh:
        fh.write(task)
    return (
        "# Backend rules\n"
        "- The full request is too large to send inline. Read the ENTIRE file "
        f"below (page through it in chunks until the end) before answering:\n  {body_path}\n"
        "- Then follow every instruction in that file exactly, including the "
        "required output format. Do not modify any files.\n"
    )


# ---------------------------------------------------------------------------
# Executors
# ---------------------------------------------------------------------------


def _codexhost_cli() -> List[str]:
    explicit = os.getenv("CODEXHOST_CLI_PATH")
    if explicit and os.path.exists(explicit):
        return [explicit]
    found = shutil.which("codexhost")
    if not found:
        raise AgentBackendError(
            "codexhost CLI not found. Install CodexHost or set CODEXHOST_CLI_PATH."
        )
    return [found]


def _run_json(cmd: List[str], timeout: int = 120) -> Dict[str, Any]:
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise AgentBackendError(
            f"Command failed ({proc.returncode}): {' '.join(cmd[:4])} ...\n{proc.stderr.strip() or proc.stdout.strip()}"
        )
    out = proc.stdout.strip()
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        start, end = out.find("{"), out.rfind("}")
        if start != -1 and end > start:
            return json.loads(out[start : end + 1])
        raise AgentBackendError(f"Unexpected non-JSON output: {out[:500]}")


def _run_codexhost(
    harness: str,
    params: Dict[str, str],
    task: str,
    call_dir: str,
    label: str,
    writable: bool = False,
    parent_thread: Optional[str] = None,
) -> str:
    cli = _codexhost_cli()
    task_path = os.path.join(call_dir, "task.md")
    with open(task_path, "w", encoding="utf-8") as fh:
        fh.write(task)

    # Use one dedicated project directory as --cwd so CodexHost folds all
    # automated runs into a single sidebar project and keeps prefixes identical.
    work_dir = get_codexhost_workspace()

    cmd = cli + [
        "delegate",
        "start",
        "--harness",
        harness,
        "--task-file",
        task_path,
        "--task-name",
        f"PaperOrchestra: {label}"[:120],
        "--cwd",
        work_dir,
        "--format",
        "json",
    ]
    resolved_parent = (
        parent_thread
        if parent_thread is not None
        else os.getenv("PO_PARENT_THREAD", "").strip()
    )
    if resolved_parent:
        cmd += ["--parent-thread", resolved_parent]
    if params.get("model"):
        cmd += ["--model", params["model"]]
    if params.get("thinking"):
        cmd += ["--thinking", params["thinking"]]

    started = _run_json(cmd)
    thread_id = started.get("threadId")
    if not thread_id:
        raise AgentBackendError(f"delegate start returned no threadId: {started}")
    _write_meta(call_dir, {"backend": "codexhost", "harness": harness, "thread": started})

    deadline = time.time() + int(os.getenv("PO_AGENT_TIMEOUT_SEC", "1800"))
    try:
        while True:
            snap = _run_json(
                cli
                + [
                    "thread",
                    "wait",
                    thread_id,
                    "--timeout-ms",
                    "60000",
                    "--format",
                    "json",
                ],
                timeout=180,
            )
            if snap.get("pendingQuestions"):
                raise AgentBackendError(
                    f"Child thread {thread_id} asked a question; backend calls must not "
                    "need input. Check the harness permission settings."
                )
            if snap.get("timedOut"):
                if time.time() > deadline:
                    raise AgentBackendError(f"Timed out waiting for thread {thread_id}")
                continue
            status = snap.get("status")
            result = snap.get("result") or {}
            text = result.get("text")
            _write_meta(call_dir, {"final_status": status, "result_availability": result.get("availability")})
            if status == "completed" and text:
                return text
            raise AgentBackendError(
                f"Thread {thread_id} ended with status={status}, result={result.get('availability')}"
            )
    except BaseException:
        try:
            subprocess.run(
                cli + ["thread", "cancel", thread_id],
                capture_output=True,
                timeout=60,
            )
        except Exception:
            pass
        raise


def _parse_codex_jsonl_usage(stdout: str) -> Optional[Dict[str, Any]]:
    usage = None
    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if ev.get("type") == "turn.completed" and isinstance(ev.get("usage"), dict):
            usage = ev["usage"]
    return usage


def _run_codex_cli(
    params: Dict[str, str],
    task: str,
    call_dir: str,
    images: List[str],
    writable: bool,
) -> Tuple[str, Optional[Dict[str, Any]]]:
    exe = shutil.which("codex")
    if not exe:
        raise AgentBackendError("codex CLI not found on PATH.")
    out_path = os.path.join(call_dir, "last_message.txt")
    work_dir = get_codexhost_workspace()
    lean = params.get("full") != "1" and os.getenv("PO_CODEX_LEAN", "1") != "0"
    cmd = [
        exe,
        "exec",
        "--skip-git-repo-check",
        "--ephemeral",
        "-s",
        "workspace-write" if writable else "read-only",
        "-C",
        work_dir,
        "-o",
        out_path,
        "--json",
        "--color",
        "never",
    ]
    if lean:
        # Skip user config.toml (MCP servers, heavy tool schemas) and rules while
        # still reusing CODEX_HOME login auth. Cuts ~80%+ overhead per call.
        cmd += ["--ignore-user-config", "--ignore-rules"]
    if params.get("model"):
        cmd += ["-m", params["model"]]
    if params.get("thinking"):
        cmd += ["-c", f'model_reasoning_effort="{params["thinking"]}"']
    for img in images:
        cmd += ["-i", img]
    cmd.append("-")
    with open(os.path.join(call_dir, "task.md"), "w", encoding="utf-8") as fh:
        fh.write(task)
    proc = subprocess.run(
        cmd,
        input=task,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=int(os.getenv("PO_AGENT_TIMEOUT_SEC", "1800")),
    )
    usage = _parse_codex_jsonl_usage(proc.stdout)
    _write_meta(
        call_dir,
        {"backend": "cli:codex", "lean": lean, "returncode": proc.returncode, "usage": usage},
    )
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read().strip()
        if text:
            return text, usage
    raise AgentBackendError(
        f"codex exec failed ({proc.returncode}): {proc.stderr.strip()[-2000:]}"
    )


def _write_meta(call_dir: str, data: Dict[str, Any]):
    path = os.path.join(call_dir, "meta.json")
    meta: Dict[str, Any] = {}
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
        except Exception:
            meta = {}
    meta.update(data)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False, default=str)


def _append_call_ledger(entry: Dict[str, Any]) -> None:
    path = os.path.join(_io_root(), "calls.jsonl")
    line = json.dumps(entry, ensure_ascii=False)
    with _ledger_lock:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def summarize_calls(io_dir: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Aggregate call count, elapsed wall time and byte totals from calls.jsonl."""
    root = os.path.abspath(io_dir) if io_dir else _io_root()
    path = os.path.join(root, "calls.jsonl")
    if not os.path.exists(path):
        return None
    by_backend: Dict[str, Dict[str, Any]] = {}
    total_calls = 0
    total_sec = 0.0
    total_in = 0
    total_out = 0
    total_in_tok = 0
    total_cached_tok = 0
    total_out_tok = 0
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            total_calls += 1
            sec = float(rec.get("elapsed_sec", 0.0))
            in_b = int(rec.get("prompt_bytes", 0))
            out_b = int(rec.get("reply_bytes", 0))
            total_sec += sec
            total_in += in_b
            total_out += out_b
            u = rec.get("usage") or {}
            total_in_tok += int(u.get("input_tokens", 0) or 0)
            total_cached_tok += int(u.get("cached_input_tokens", 0) or 0)
            total_out_tok += int(u.get("output_tokens", 0) or 0)
            b = rec.get("backend", "unknown")
            slot = by_backend.setdefault(b, {"calls": 0, "elapsed_sec": 0.0})
            slot["calls"] += 1
            slot["elapsed_sec"] = round(slot["elapsed_sec"] + sec, 2)
    out = {
        "calls": total_calls,
        "sum_elapsed_sec": round(total_sec, 2),
        "prompt_kb": round(total_in / 1024, 1),
        "reply_kb": round(total_out / 1024, 1),
        "by_backend": by_backend,
    }
    if total_in_tok:
        out["usage"] = {
            "input_tokens": total_in_tok,
            "cached_input_tokens": total_cached_tok,
            "output_tokens": total_out_tok,
        }
    return out


def _execute(
    model_name: str,
    task: str,
    call_dir: str,
    label: str,
    images: List[str],
    writable: bool = False,
) -> str:
    kind, target, params = parse_backend(model_name)
    t0 = time.time()
    usage = None
    with _get_semaphore():
        if kind == "codexhost":
            text = _run_codexhost(target, params, task, call_dir, label, writable=writable)
        elif kind == "cli" and target == "codex":
            text, usage = _run_codex_cli(params, task, call_dir, images, writable)
        else:
            raise AgentBackendError(f"Unsupported agent backend '{model_name}'")
    elapsed = round(time.time() - t0, 2)
    with open(os.path.join(call_dir, "reply.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    entry = {
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        "label": label,
        "backend": model_name,
        "elapsed_sec": elapsed,
        "prompt_bytes": len(task.encode("utf-8")),
        "reply_bytes": len(text.encode("utf-8")),
        "images": len(images),
        "writable": writable,
        "cwd": get_codexhost_workspace(),
        "parent_thread": os.getenv("PO_PARENT_THREAD", "").strip() or None,
    }
    if usage:
        entry["usage"] = usage
    _write_meta(call_dir, {"timing": entry})
    _append_call_ledger(entry)
    return text


def ensure_run_parent_thread(
    run_name: str,
    backend_spec: str,
    group_run: bool = True,
) -> Optional[str]:
    """Ensure a root parent Thread exists for grouping a multi-step CodexHost run.

    If PO_PARENT_THREAD is already set (e.g. via --parent-thread), reuses it.
    Otherwise, when group_run is True and backend_spec uses codexhost:, creates
    one lightweight root Thread in the dedicated workspace and exports its ID
    in PO_PARENT_THREAD so every subsequent child Thread folds underneath it.
    """
    existing = os.getenv("PO_PARENT_THREAD", "").strip()
    if existing:
        return existing
    if not group_run or not is_agent_backend(backend_spec):
        return None
    kind, harness, params = parse_backend(backend_spec)
    if kind != "codexhost":
        return None

    call_dir = _new_call_dir("run-root")
    cli = _codexhost_cli()
    task_path = os.path.join(call_dir, "task.md")
    with open(task_path, "w", encoding="utf-8") as fh:
        fh.write(
            f"You are the root grouping thread for PaperOrchestra run '{run_name}'.\n"
            "Do not edit files, browse the web, or run commands. Reply with exactly: OK\n"
        )
    cmd = cli + [
        "delegate",
        "start",
        "--harness",
        harness,
        "--task-file",
        task_path,
        "--task-name",
        f"PaperOrchestra Run: {run_name}"[:120],
        "--cwd",
        get_codexhost_workspace(),
        "--format",
        "json",
    ]
    if params.get("model"):
        cmd += ["--model", params["model"]]
    if params.get("thinking"):
        cmd += ["--thinking", params["thinking"]]

    started = _run_json(cmd)
    thread_id = started.get("threadId")
    if not thread_id:
        raise AgentBackendError(f"Failed to create run root thread: {started}")
    _write_meta(call_dir, {"backend": "codexhost", "role": "run-root", "thread": started})

    # Wait briefly for the trivial root Turn to complete so children attach cleanly.
    deadline = time.time() + 180
    while True:
        snap = _run_json(
            cli + ["thread", "wait", thread_id, "--timeout-ms", "60000", "--format", "json"],
            timeout=120,
        )
        if not snap.get("timedOut") or time.time() > deadline:
            break

    os.environ["PO_PARENT_THREAD"] = thread_id
    print(f"[codexhost] grouped run under parent thread: {thread_id} (cwd={get_codexhost_workspace()})")
    return thread_id


# ---------------------------------------------------------------------------
# Public API used by utils/gemini_utils.py
# ---------------------------------------------------------------------------


def generate_text(
    model_name: str,
    contents: Any,
    generation_configs: Optional[dict] = None,
    label: str = "llm-call",
) -> str:
    generation_configs = generation_configs or {}
    call_dir = _new_call_dir(label)
    prompt_text, attachments = flatten_contents(contents, call_dir)
    system_instruction = generation_configs.get("system_instruction")
    if system_instruction is not None and not isinstance(system_instruction, str):
        system_instruction, _ = flatten_contents(system_instruction, call_dir)
    task = build_task(
        prompt_text=prompt_text,
        attachments=attachments,
        system_instruction=system_instruction,
        call_dir=call_dir,
        web_search=_uses_web_search(generation_configs),
    )
    task = _spill_if_too_large(task, call_dir)
    images = [a["path"] for a in attachments if a["kind"] == "image"]
    return _execute(model_name, task, call_dir, label, images)


def generate_image(
    model_name: str,
    prompt: str,
    aspect_ratio: str = "16:9",
    system_instruction: Optional[str] = None,
    save_path: Optional[str] = None,
    label: str = "diagram",
) -> Optional[str]:
    """Ask an agent to draw a vector diagram and render it to PNG.

    Returns base64 PNG data (same contract as generate_image_with_gemini).
    The vector source and PDF stay in the call directory and are listed in
    meta.json so they can be reused in the paper.
    """
    call_dir = _new_call_dir(label)
    # Keep writable diagram scratch inside the dedicated workspace (--cwd) so
    # workspace-write sandboxes succeed without creating extra sidebar projects.
    work_sub = os.path.join(
        get_codexhost_workspace(), "diagrams", os.path.basename(call_dir)
    )
    os.makedirs(work_sub, exist_ok=True)
    png_path = os.path.join(work_sub, "figure.png")
    request = f"""Draw the academic diagram described below as a VECTOR figure.

1. Write the figure source into {work_sub}: preferably a standalone TikZ file
   `figure.tex` (\\documentclass[tikz,border=4pt]{{standalone}}), otherwise
   `figure.svg` or a Python matplotlib script `figure.py`.
2. Compile/render it inside {work_sub}:
   - TikZ: run `pdflatex -interaction=nonstopmode figure.tex` to get `figure.pdf`.
   - Convert to `figure.png` (at least 1800 px wide). If no converter is
     available, run `uv run --with pymupdf python -c "import pymupdf; d=pymupdf.open('figure.pdf'); d[0].get_pixmap(dpi=300).save('figure.png')"`.
   - matplotlib: `uv run --with matplotlib python figure.py`, saving both
     figure.pdf and figure.png.
3. Target aspect ratio: {aspect_ratio}. White background, no figure title,
   no "Figure N" caption inside the image, readable font sizes.
4. Your final reply must be the absolute path of figure.png and nothing else.

Diagram description:
{prompt}
"""
    task = build_task(
        prompt_text=request,
        attachments=[],
        system_instruction=system_instruction,
        call_dir=work_sub,
        web_search=False,
        writable_outputs=["figure.png"],
    )
    try:
        _execute(model_name, task, call_dir, label, images=[], writable=True)
    except AgentBackendError as e:
        print(f"Warning: agent diagram generation failed: {e}")
        return None
    if not os.path.exists(png_path):
        candidates = [f for f in os.listdir(work_sub) if f.lower().endswith(".png")]
        if not candidates:
            print(f"Warning: agent did not produce a PNG in {work_sub}")
            return None
        png_path = os.path.join(work_sub, candidates[0])
    with open(png_path, "rb") as fh:
        data = fh.read()
    # Mirror produced artifacts into call_dir for complete _agent_io auditing.
    shutil.copy2(png_path, os.path.join(call_dir, "figure.png"))
    vector = []
    for f in os.listdir(work_sub):
        if f.lower().endswith((".pdf", ".svg", ".tex", ".py")) and f != "task.md":
            dst = os.path.join(call_dir, f)
            shutil.copy2(os.path.join(work_sub, f), dst)
            vector.append(dst)
    _write_meta(call_dir, {"png": os.path.join(call_dir, "figure.png"), "work_sub": work_sub, "vector_artifacts": vector})
    with _counter_lock:
        _VECTOR_REGISTRY[hashlib.sha1(data).hexdigest()] = vector
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        with open(save_path, "wb") as fh:
            fh.write(data)
    return base64.b64encode(data).decode("utf-8")


def contents_have_images(contents: Any) -> bool:
    def walk(item: Any) -> bool:
        if isinstance(item, (list, tuple)):
            return any(walk(x) for x in item)
        inline = getattr(item, "inline_data", None)
        if inline is not None:
            mime = (getattr(inline, "mime_type", "") or "").lower()
            return mime.startswith("image/")
        parts = getattr(item, "parts", None)
        if parts is not None:
            return walk(parts)
        return False

    return walk(contents)
