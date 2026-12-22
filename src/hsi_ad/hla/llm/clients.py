"""LLM back-ends. Every prompt and reply is stored as prompt_<n>.md and reply_<n>.md.

A prompt whose reply is already stored is not sent again, so an interrupted search can continue.

* ``manual``    waits for reply_<n>.md, written by a new LLM session that is given only the prompt
                (the mode used in the thesis)
* ``anthropic`` Anthropic Messages API (ANTHROPIC_API_KEY)
* ``openai``    OpenAI Chat Completions API (OPENAI_API_KEY)
* ``ollama``    a local model through Ollama (OLLAMA_URL)
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional


class LLMClient:
    def __init__(self, log_dir, model: Optional[str] = None):
        self.log_dir, self.model, self.n = Path(log_dir), model, 0
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def _ask(self, prompt: str, reply_path: Path) -> str:
        raise NotImplementedError

    def complete(self, prompt: str) -> str:
        self.n += 1
        p, r = (self.log_dir / f"{kind}_{self.n:03d}.md" for kind in ("prompt", "reply"))
        if p.exists() and r.exists():
            if p.read_text(encoding="utf-8") != prompt:
                raise RuntimeError(f"{p} holds a different prompt: use a new log directory")
            return r.read_text(encoding="utf-8")
        p.write_text(prompt, encoding="utf-8")
        reply = self._ask(prompt, r)
        r.write_text(reply, encoding="utf-8")
        return reply


class ManualClient(LLMClient):
    poll_seconds = 5.0

    def _ask(self, prompt: str, reply_path: Path) -> str:
        print(f"waiting for {reply_path}: give prompt_{self.n:03d}.md to a new LLM session", flush=True)
        while not reply_path.exists():
            time.sleep(self.poll_seconds)
        return reply_path.read_text(encoding="utf-8")


class AnthropicClient(LLMClient):
    def _ask(self, prompt: str, reply_path: Path) -> str:
        import anthropic
        msg = anthropic.Anthropic().messages.create(model=self.model, max_tokens=16000,
                                                    messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in msg.content if b.type == "text")


class OpenAIClient(LLMClient):
    def _ask(self, prompt: str, reply_path: Path) -> str:
        from openai import OpenAI
        r = OpenAI().chat.completions.create(model=self.model, messages=[{"role": "user", "content": prompt}])
        return r.choices[0].message.content


class OllamaClient(LLMClient):
    def _ask(self, prompt: str, reply_path: Path) -> str:
        import requests
        url = os.environ.get("OLLAMA_URL", "http://localhost:11434") + "/api/generate"
        r = requests.post(url, json={"model": self.model, "prompt": prompt, "stream": False}, timeout=1800)
        r.raise_for_status()
        return r.json()["response"]


CLIENTS = {"manual": ManualClient, "anthropic": AnthropicClient, "openai": OpenAIClient, "ollama": OllamaClient}
