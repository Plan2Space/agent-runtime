"""Chat-only mode of the local loop: a local model answers on the CPU, with no engine tools and no GPU lease.

Why a separate mode: the chat has to answer even while the GPU is busy (a build, a render, a gate), so it never asks
the GPU arbiter and never touches the GPU. ``local_tool_loop`` stays the mode for engine work, with one lease per turn.

Guards:
- (a) no tool schema is ever sent, a message that carries tools never reaches the model, and a ``tool_call`` in the
  answer is refused (``CHAT_TOOL_CALL_REFUSED``);
- (b) the request asks for ``options.num_gpu = 0`` and ``/api/ps`` must then show ``size_vram`` 0 for the model; anything
  else is ``CHAT_NOT_ON_CPU``, with no retry and no unload (the copy on the GPU may not be ours to remove);
- (c) the same model already on the GPU (another owner's) is refused before the chat (``CHAT_MODEL_ON_GPU``): asking it
  with other options would make Ollama reload it and take the GPU from its owner. Nothing here ever unloads a model;
  another model that disappears from ``/api/ps`` during the chat is reported (``OTHER_MODEL_EVICTED``), not hidden;
- (d) LOCAL_ONLY: a literal loopback endpoint, a tagged non-cloud model name, ``/api/show`` with no remote host.

Not guarded (declared): between the ``/api/ps`` check and the chat another owner can still load the same model on the
GPU; Ollama then decides. The after-check reports it, but it cannot be undone from here.
"""
from __future__ import annotations

import http.client
import json
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .durable_file import write_durable
from .local_tool_loop import _ID, LocalOnlyError, check_endpoint, check_model_name

SCHEMA = "p2s.local_chat.v1"
_ROLES = frozenset({"system", "user", "assistant"})


def _check_messages(messages: Any) -> list[dict]:
    if not isinstance(messages, (list, tuple)) or not messages:
        raise LocalOnlyError("INVALID_MESSAGES", "messages must be a non-empty list")
    out = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or set(m) != {"role", "content"}:
            raise LocalOnlyError("INVALID_MESSAGES", f"message {i}: only 'role' and 'content' are accepted")
        if m["role"] not in _ROLES or not isinstance(m["content"], str):
            raise LocalOnlyError("INVALID_MESSAGES", f"message {i}: role must be one of {sorted(_ROLES)} and "
                                                     "content a string")
        out.append({"role": m["role"], "content": m["content"]})
    return out


def _vram(models: dict) -> dict[str, int]:
    return {str(m.get("name") or m.get("model")): int(m.get("size_vram") or 0) for m in models.get("models") or []}


class LocalChat:
    def __init__(self, *, ollama: Any, model: str, num_ctx: int, record_dir: Path, keep_alive: str = "10m",
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)):
        check_model_name(model)
        check_endpoint(f"http://{getattr(ollama, 'endpoint', '')}")
        if isinstance(num_ctx, bool) or not isinstance(num_ctx, int) or num_ctx <= 0:
            raise ValueError(f"num_ctx must be a positive integer, got {num_ctx!r}")
        self.ollama, self.model, self.num_ctx, self.keep_alive = ollama, model, num_ctx, keep_alive
        self.record_dir = Path(record_dir)
        self._now = now

    def _call(self, fn: Callable[..., Any], *args: Any) -> Any:
        try:
            return fn(*args)
        except LocalOnlyError:
            raise
        except (OSError, ValueError, http.client.HTTPException) as exc:
            raise LocalOnlyError("OLLAMA_UNAVAILABLE", f"{exc.__class__.__name__}: {exc}") from exc

    def reply(self, session_id: str, messages: Sequence[dict]) -> dict:
        """One answer to ``messages``. Synchronous; the record is returned and written to
        ``<record_dir>/<session_id>/chat-outcome.json`` (overwritten by the next answer of the same session)."""
        if not isinstance(session_id, str) or not _ID.match(session_id):
            raise ValueError(f"session id outside [A-Za-z0-9._-]{{1,80}}: {session_id!r}")
        rec: dict[str, Any] = {
            "schema": SCHEMA, "mode": "chat_cpu", "session_id": session_id, "status": "RUNNING", "error": None,
            "started_at": self._now().isoformat(), "finished_at": None, "gpu_lease": None,
            "model": {"name": self.model, "digest": None, "num_ctx": self.num_ctx, "context_length": None,
                      "size_vram": None},
            "endpoints_called": [getattr(self.ollama, "endpoint", "?")], "others_before": None, "others_after": None,
            "reply": None, "local_only": {"fallback": None, "tools_sent": False}}
        try:
            self._reply(rec, messages)
            rec["status"] = "COMPLETED"
        except LocalOnlyError as exc:
            rec["status"], rec["error"] = "FAILED", {"code": exc.code, "message": exc.message}
        except Exception as exc:
            rec["status"], rec["error"] = "FAILED", {"code": "INTERNAL_ERROR", "message": exc.__class__.__name__}
            raise
        finally:
            rec["finished_at"] = self._now().isoformat()
            out = self.record_dir / session_id / "chat-outcome.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            write_durable(out, json.dumps(rec, indent=2, ensure_ascii=False, sort_keys=True))
        return rec

    def _reply(self, rec: dict, messages: Sequence[dict]) -> None:
        msgs = _check_messages(messages)
        show = self._call(self.ollama.show, self.model) or {}
        if show.get("remote_host") or show.get("remote_model"):
            raise LocalOnlyError("CLOUD_MODEL_REFUSED", f"Ollama serves {self.model} from a remote host")
        before = _vram(self._call(self.ollama.ps) or {})
        if before.get(self.model, 0) > 0:
            raise LocalOnlyError("CHAT_MODEL_ON_GPU", f"{self.model} is on the GPU (another owner); asking it on the "
                                                      "CPU would reload it and take the GPU from its owner")
        rec["others_before"] = {k: v for k, v in before.items() if k != self.model}
        answer = self._call(self.ollama.chat, {
            "model": self.model, "stream": False, "messages": msgs, "keep_alive": self.keep_alive,
            "options": {"num_ctx": self.num_ctx, "num_gpu": 0}}) or {}
        after_doc = self._call(self.ollama.ps) or {}
        after = _vram(after_doc)
        rec["others_after"] = {k: v for k, v in after.items() if k != self.model}
        mine = next((m for m in after_doc.get("models") or [] if self.model in (m.get("name"), m.get("model"))), None)
        if mine is None:
            raise LocalOnlyError("MODEL_NOT_LOADED", f"{self.model} is not in /api/ps after the chat")
        rec["model"].update(digest=mine.get("digest"), context_length=mine.get("context_length"),
                            size_vram=int(mine.get("size_vram") or 0))
        if rec["model"]["size_vram"] != 0:
            raise LocalOnlyError("CHAT_NOT_ON_CPU", f"{self.model} holds {rec['model']['size_vram']} B of VRAM after a "
                                                    "num_gpu=0 chat; not unloaded (it may not be ours), no GPU retry")
        if rec["model"]["context_length"] != self.num_ctx:
            raise LocalOnlyError("CONTEXT_MISMATCH", f"asked num_ctx {self.num_ctx}, /api/ps shows "
                                                     f"{rec['model']['context_length']}")
        gone = sorted(set(rec["others_before"]) - set(rec["others_after"]))
        if gone:
            raise LocalOnlyError("OTHER_MODEL_EVICTED", f"left /api/ps during the chat: {gone}")
        message = answer.get("message") or {}
        if message.get("tool_calls"):
            raise LocalOnlyError("CHAT_TOOL_CALL_REFUSED", "the chat mode has no tools; the model called one")
        rec["reply"] = {"role": "assistant", "content": str(message.get("content") or "")}
