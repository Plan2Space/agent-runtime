"""Cliente do Ollama que só usa o processador (SPEC 5, "Processador de verdade").

Toda chamada leva `num_gpu=0`, e o `/api/ps` é conferido antes e depois: modelo com `size_vram` diferente de zero
aborta a medição. Um modelo que outro programa já pôs na placa não é recarregado nem descarregado.
"""
from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable

BASE = "http://127.0.0.1:11434"


class NotCpu(RuntimeError):
    """O modelo está (ou ficou) na placa de vídeo: nada do que foi medido vale."""


def http(path: str, body: dict | None = None, timeout: float = 1800) -> dict:
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))       # nunca por proxy
    with opener.open(request, timeout=timeout) as response:
        return json.loads(response.read())


def _name(model: str) -> str:
    return model if ":" in model else f"{model}:latest"


class CpuOllama:
    def __init__(self, send: Callable[[str, dict | None], dict] = http):
        self._send = send
        self.loaded: set[str] = set()
        self.ram_bytes: dict[str, int] = {}

    def _entry(self, model: str) -> dict | None:
        running = self._send("/api/ps", None).get("models") or []
        return next((m for m in running if _name(m.get("name", "")) == _name(model)), None)

    def _guard(self, model: str) -> dict | None:
        entry = self._entry(model)
        if entry is not None and entry.get("size_vram") != 0:
            raise NotCpu(f"{model} está na placa (size_vram={entry.get('size_vram')})")
        return entry

    def _call(self, path: str, body: dict) -> dict:
        model = body["model"]
        self._guard(model)
        body = {**body, "keep_alive": "10m", "options": {**body.get("options", {}), "num_gpu": 0}}
        self.loaded.add(model)
        answer = self._send(path, body)
        entry = self._guard(model)
        if entry is None:
            raise NotCpu(f"{model} não apareceu no /api/ps: não dá para confirmar o dispositivo")
        self.ram_bytes[model] = max(self.ram_bytes.get(model, 0), int(entry.get("size") or 0))
        return answer

    def chat(self, model: str, messages: list[dict], **extra) -> dict:
        return self._call("/api/chat", {"model": model, "messages": messages, "stream": False, **extra})

    def embed(self, model: str, texts: list[str], **options) -> list[list[float]]:
        return self._call("/api/embed", {"model": model, "input": texts, "options": options})["embeddings"]

    def release(self) -> None:
        """Descarrega só o que esta instância pôs para rodar, e só se continuar no processador."""
        for model in sorted(self.loaded):
            entry = self._entry(model)
            if entry is not None and entry.get("size_vram") == 0:
                self._send("/api/generate", {"model": model, "keep_alive": 0})
        self.loaded.clear()
