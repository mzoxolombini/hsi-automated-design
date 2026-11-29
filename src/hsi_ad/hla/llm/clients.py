"""LLM back-ends for the automated design search. Every prompt and reply is logged to disk.

* ``manual``    – writes prompt_<n>.md and waits for you to save reply_<n>.md (the mode used in the thesis run)
* ``anthropic`` – Anthropic Messages API (needs ANTHROPIC_API_KEY)
* ``openai``    – OpenAI Chat Completions API (needs OPENAI_API_KEY)
* ``ollama``    – a locally hosted model through Ollama's HTTP API
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional


class LLMClient:
    def __init__(self, log_dir: str | Path, model: Optional[str] = None):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.n = len(list(self.log_dir.glob("prompt_*.md")))

    def _ask(self, prompt: str) -> str:
        raise NotImplementedError

    def complete(self, prompt: str) -> str:
        self.n += 1
        (self.log_dir / f"prompt_{self.n:03d}.md").write_text(prompt, encoding="utf-8")
        reply = self._ask(prompt)
        (self.log_dir / f"reply_{self.n:03d}.md").write_text(reply, encoding="utf-8")
        with open(self.log_dir / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"n": self.n, "model": self.model, "client": type(self).__name__,
                                "time": time.time(), "prompt_chars": len(prompt), "reply_chars": len(reply)}) + "\n")
        return reply


class ManualClient(LLMClient):
    """Prompts are answered outside the framework. Blocks until reply_<n>.md appears."""

    def __init__(self, log_dir, model=None, poll_s: float = 5.0, timeout_s: Optional[float] = None):
        super().__init__(log_dir, model)
        self.poll_s, self.timeout_s = poll_s, timeout_s

    def complete(self, prompt: str) -> str:
        self.n += 1
        p = self.log_dir / f"prompt_{self.n:03d}.md"
        r = self.log_dir / f"reply_{self.n:03d}.md"
        if not r.exists():
            p.write_text(prompt, encoding="utf-8")
            print(f"[manual LLM] answer {p} by saving {r}")
        t0 = time.time()
        while not r.exists():
            if self.timeout_s and time.time() - t0 > self.timeout_s:
                raise TimeoutError(f"no reply at {r}")
            time.sleep(self.poll_s)
        return r.read_text(encoding="utf-8")


class AnthropicClient(LLMClient):
    def _ask(self, prompt: str) -> str:
        import anthropic
        msg = anthropic.Anthropic().messages.create(model=self.model or "claude-opus-5-5", max_tokens=8000,
                                                    messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


class OpenAIClient(LLMClient):
    def _ask(self, prompt: str) -> str:
        from openai import OpenAI
        r = OpenAI().chat.completions.create(model=self.model, messages=[{"role": "user", "content": prompt}])
        return r.choices[0].message.content


class OllamaClient(LLMClient):
    def _ask(self, prompt: str) -> str:
        import requests
        url = os.environ.get("OLLAMA_URL", "http://localhost:11434") + "/api/generate"
        r = requests.post(url, json={"model": self.model, "prompt": prompt, "stream": False}, timeout=600)
        r.raise_for_status()
        return r.json()["response"]


def make_client(kind: str, log_dir, model=None) -> LLMClient:
    return {"manual": ManualClient, "anthropic": AnthropicClient, "openai": OpenAIClient,
            "ollama": OllamaClient}[kind](log_dir, model)
