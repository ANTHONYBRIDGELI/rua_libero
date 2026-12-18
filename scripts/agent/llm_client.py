#!/usr/bin/env python3
"""OpenAI-compatible Chat Completions client (tool calling + reasoning content).

This repository talks to DeepSeek V4.1 Flash 1214 through the OpenCode Go
OpenAI-compatible endpoint (``https://opencode.ai/inference/go/openai/v1``,
model ``deepseek-v4.1-flash``). The API key is read from
``.secrets/opencode_go.key`` (file mode 600, git-ignored) or from the
``OPENCODE_GO_API_KEY`` environment variable.

Only depends on ``requests`` so it can run directly inside the runtime env.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ModelConfig:
    name: str
    provider: str                  # opencode_go
    base_url: str
    model: str
    api_key: str
    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: int = 4096
    reasoning_effort: str | None = "low"
    session_id: str = "ses_rua_robot_eval"
    include_reasoning_in_history: bool = False
    extra_body: dict[str, Any] = field(default_factory=dict)
    request_timeout: float = 300.0
    max_retries: int = 4


def _read_secret(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"找不到密钥文件: {path}")
    return path.read_text(encoding="utf-8").strip()


def _load_opencode_key() -> str:
    env_key = os.environ.get("OPENCODE_GO_API_KEY", "").strip()
    if env_key:
        return env_key
    return _read_secret(ROOT / ".secrets" / "opencode_go.key")


def get_model_configs(reasoning_effort: str = "low") -> dict[str, ModelConfig]:
    """Return the DeepSeek model configuration used by this repository."""
    opencode_key = _load_opencode_key()
    return {
        "deepseek_v4.1_flash_1214": ModelConfig(
            name="deepseek_v4.1_flash_1214",
            provider="opencode_go",
            base_url=os.environ.get("OPENCODE_GO_BASE_URL", "https://opencode.ai/inference/go/openai/v1"),
            model=os.environ.get("OPENCODE_GO_MODEL", "deepseek-v4.1-flash"),
            api_key=opencode_key,
            temperature=0.7,
            top_p=0.95,
            max_tokens=4096,
            reasoning_effort=reasoning_effort,
            session_id="ses_rua_deepseek_eval",
            include_reasoning_in_history=False,
            extra_body={},
        ),
    }


class ChatClient:
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self._session = requests.Session()
        self.stats = {
            "llm_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "request_wall_s": 0.0,
            "errors": 0,
        }

    def _headers(self) -> dict[str, str]:
        h = {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "Content-Type": "application/json",
        }
        if self.cfg.provider == "opencode_go":
            h["x-opencode-session"] = self.cfg.session_id
        return h

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """调用一次 chat.completions，返回 assistant message 与计时/用量信息。"""
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": self.cfg.temperature,
            "top_p": self.cfg.top_p,
            "max_tokens": self.cfg.max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if self.cfg.reasoning_effort:
            # top-level reasoning_effort supported by the OpenCode Go endpoint
            payload["reasoning_effort"] = self.cfg.reasoning_effort
        for k, v in self.cfg.extra_body.items():
            payload[k] = v

        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        last_err = None
        for attempt in range(self.cfg.max_retries + 1):
            t0 = time.time()
            try:
                resp = self._session.post(
                    url,
                    headers=self._headers(),
                    json=payload,
                    timeout=self.cfg.request_timeout,
                )
                dt = time.time() - t0
                if resp.status_code == 200:
                    data = resp.json()
                    self.stats["llm_calls"] += 1
                    self.stats["request_wall_s"] += dt
                    usage = data.get("usage") or {}
                    prompt_t = int(usage.get("prompt_tokens", 0) or 0)
                    completion_t = int(usage.get("completion_tokens", 0) or 0)
                    reasoning_t = int(
                        (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
                    )
                    self.stats["prompt_tokens"] += prompt_t
                    self.stats["completion_tokens"] += completion_t
                    self.stats["reasoning_tokens"] += reasoning_t
                    self.stats["total_tokens"] += int(usage.get("total_tokens", prompt_t + completion_t))
                    choice = (data.get("choices") or [{}])[0]
                    msg = choice.get("message") or {}
                    return {
                        "message": msg,
                        "finish_reason": choice.get("finish_reason"),
                        "usage": usage,
                        "latency_s": dt,
                        "raw_choices": data.get("choices"),
                    }
                # 非 200：打印错误并决定是否重试
                body = resp.text[:500]
                last_err = f"HTTP {resp.status_code}: {body}"
                if resp.status_code not in (408, 409, 429, 500, 502, 503, 504):
                    break
            except Exception as exc:  # noqa: BLE001
                dt = time.time() - t0
                last_err = f"{type(exc).__name__}: {exc}"
            self.stats["errors"] += 1
            if attempt < self.cfg.max_retries:
                time.sleep(min(30.0, 2.0 * (2**attempt)))
        raise RuntimeError(f"LLM 请求失败 ({self.cfg.name}): {last_err}")

    def assistant_message_for_history(self, msg: dict) -> dict:
        """构造要放回 messages 的 assistant 消息（可选保留 reasoning_content）。"""
        out: dict[str, Any] = {"role": "assistant", "content": msg.get("content")}
        if msg.get("tool_calls"):
            out["tool_calls"] = msg["tool_calls"]
        if self.cfg.include_reasoning_in_history and msg.get("reasoning_content"):
            out["reasoning_content"] = msg["reasoning_content"]
        return out


def message_text(msg: dict) -> str:
    """把 message.content 统一成字符串（兼容 content 为 parts 列表的情况）。"""
    c = msg.get("content")
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts = []
        for p in c:
            if isinstance(p, dict):
                parts.append(str(p.get("text", "")))
            else:
                parts.append(str(p))
        return "".join(parts)
    return str(c)
