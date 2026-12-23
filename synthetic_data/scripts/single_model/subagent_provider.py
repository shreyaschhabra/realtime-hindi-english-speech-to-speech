"""File exchange for one Luna subagent response per real pipeline writer request.

No model endpoint or credential is used. A coordinating agent dispatches each saved
request to a subagent, which writes its response to the specified response_path.
The normal runner parses and gates that response and issues retries as usual.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time

from sdg.models import LLMResponse
from sdg.providers import Providers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_provider import HashEmbedder


class SubagentWriter:
    def __init__(self, directory: Path):
        self.directory = directory
        self.calls = 0
        for name in ("requests", "responses", "receipts"):
            (directory / name).mkdir(parents=True, exist_ok=True)

    def complete(self, request):
        key = hashlib.sha256((str(request.seed) + "\n" + request.prompt).encode("utf-8")).hexdigest()
        prompt_path = self.directory / "requests" / f"{key}.md"
        response_path = self.directory / "responses" / f"{key}.md"
        manifest_path = self.directory / "requests" / f"{key}.json"
        prompt_path.write_text(request.prompt, encoding="utf-8")
        payload = {"key": key, "role": request.role, "seed": request.seed,
                   "model": "gpt-6-luna", "prompt_path": str(prompt_path.resolve()),
                   "response_path": str(response_path.resolve()),
                   "prompt_sha256": hashlib.sha256(request.prompt.encode("utf-8")).hexdigest()}
        temporary = manifest_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(manifest_path)
        started = time.monotonic()
        while time.monotonic() - started < 1800:
            if response_path.exists():
                text = response_path.read_text(encoding="utf-8").strip()
                if text.endswith("<!-- response_complete -->"):
                    text = text.removesuffix("<!-- response_complete -->").rstrip()
                    self.calls += 1
                    (self.directory / "receipts" / f"{key}.json").write_text(
                        json.dumps({**payload, "response_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                                    "wait_s": round(time.monotonic() - started, 2)}, indent=2), encoding="utf-8")
                    return LLMResponse(text=text, model="gpt-6-luna-subagent", raw={"subagent_exchange_key": key})
            time.sleep(0.5)
        raise TimeoutError(f"Luna response not supplied within 1800 seconds: {key}")


def build(config):
    writer = SubagentWriter(Path(os.environ["SDG_SUBAGENT_EXCHANGE"]))
    return Providers(llm=writer, embedder=HashEmbedder(),
                     summary=lambda: f"{writer.calls} Luna-subagent replies; no external API endpoint used")
