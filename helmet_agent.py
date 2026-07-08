#!/usr/bin/env python3
"""
Voice question-answering agent clients for the ELF 2 helmet.

The module is intentionally lightweight at import time. Local model processes
are only started by AgentClient.start(), and callers can keep rules-only voice
mode without constructing any model client.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import select
import subprocess
import time
from typing import Callable


ROOT = Path(__file__).resolve().parent
DEFAULT_DEEPSEEK_CMD = ROOT / "deepseek" / "llm_demo"
DEFAULT_DEEPSEEK_MODEL = ROOT / "deepseek" / "DeepSeek-R1-Distill-Qwen-1.5B_W8A8_RK3588.rkllm"
DEFAULT_VOICE_RESPONSE_POLICY = (
    "你是消防头盔语音助手。"
    "请直接用中文回答，只允许1到2句话，尽量控制在40个汉字以内。"
    "优先给结论或动作建议，不要寒暄，不要解释推理过程，不要分点。"
)
DEFAULT_MAX_VOICE_REPLY_CHARS = int(os.getenv("HELMEET_MAX_VOICE_REPLY_CHARS", "60"))
DEFAULT_LLM_TIMEOUT_SECONDS = float(os.getenv("HELMEET_VOICE_LLM_TIMEOUT_SECONDS", "10"))
DEFAULT_LLM_MAX_TOKENS = int(os.getenv("HELMEET_LLM_MAX_TOKENS", "96"))
DEFAULT_VOICE_FALLBACK_REPLY = os.getenv("HELMEET_VOICE_FALLBACK_REPLY", "收到，请继续。")


@dataclass
class AgentConfig:
    provider: str = "disabled"
    api_url: str = ""
    api_key: str = ""
    model: str = ""
    timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS
    max_tokens: int = DEFAULT_LLM_MAX_TOKENS
    response_policy: str = DEFAULT_VOICE_RESPONSE_POLICY
    max_reply_chars: int = DEFAULT_MAX_VOICE_REPLY_CHARS
    fallback_reply: str = DEFAULT_VOICE_FALLBACK_REPLY
    local_cmd: Path = DEFAULT_DEEPSEEK_CMD
    local_model_path: Path = DEFAULT_DEEPSEEK_MODEL


class AgentClient:
    provider_name = "base"

    def start(self) -> bool:
        return True

    def ask(self, question: str, timeout: float | None = None) -> str | None:
        raise NotImplementedError

    def stop(self) -> None:
        return None


class DisabledAgentClient(AgentClient):
    provider_name = "disabled"

    def ask(self, question: str, timeout: float | None = None) -> str | None:
        return None


class DeepSeekAgentClient(AgentClient):
    provider_name = "local"

    def __init__(self, config: AgentConfig):
        self.config = config
        self.process = None

    def start(self) -> bool:
        if not self.config.local_cmd.exists():
            print(f"⚠️ DeepSeek 程序不存在: {self.config.local_cmd}")
            return False
        if not self.config.local_model_path.exists():
            print(f"⚠️ DeepSeek 模型不存在: {self.config.local_model_path}")
            return False

        print("🚀 启动 DeepSeek...")
        try:
            self.process = subprocess.Popen(
                [
                    str(self.config.local_cmd),
                    str(self.config.local_model_path),
                    "10000",
                    "10000",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            time.sleep(2)
            self._flush_output()
            print("✅ DeepSeek 已启动")
            return True
        except Exception as exc:
            print(f"❌ DeepSeek 启动失败: {exc}")
            self.process = None
            return False

    def _flush_output(self) -> None:
        try:
            while self.process and select.select([self.process.stdout], [], [], 0.1)[0]:
                self.process.stdout.readline()
        except Exception:
            pass

    def ask(self, question: str, timeout: float | None = None) -> str | None:
        if not self.process or not self.process.stdin or not self.process.stdout:
            return None

        timeout = self.config.timeout_seconds if timeout is None else timeout
        try:
            prompt = build_voice_prompt(question, self.config.response_policy)
            self.process.stdin.write(prompt + "\n")
            self.process.stdin.flush()

            response = ""
            start_time = time.time()
            while time.time() - start_time < timeout:
                if select.select([self.process.stdout], [], [], 0.5)[0]:
                    line = self.process.stdout.readline()
                    if line:
                        response += line
                        if "user:" in line:
                            break
            return clean_voice_response(response, self.config)
        except Exception as exc:
            print(f"❌ 提问失败: {exc}")
            return None

    def stop(self) -> None:
        if not self.process:
            return None
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except Exception:
            self.process.kill()
        finally:
            self.process = None
        return None


class APIAgentClient(AgentClient):
    provider_name = "api"

    def __init__(self, config: AgentConfig):
        self.config = config

    def start(self) -> bool:
        print(f"🚀 启动 API 模型: {self.config.model}")
        return True

    def ask(self, question: str, timeout: float | None = None) -> str | None:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": self.config.response_policy},
                {"role": "user", "content": question},
            ],
            "temperature": 0.2,
            "max_tokens": self.config.max_tokens,
        }

        try:
            import requests

            response = requests.post(
                self.config.api_url,
                headers=headers,
                json=payload,
                timeout=timeout or self.config.timeout_seconds,
            )
            response.raise_for_status()
            result = response.json()
            content = result["choices"][0]["message"]["content"]
            return clean_voice_response(content, self.config)
        except Exception as exc:
            print(f"❌ API 提问失败: {exc}")
            return None


AgentFactory = Callable[[AgentConfig], AgentClient]
_AGENT_REGISTRY: dict[str, AgentFactory] = {
    DisabledAgentClient.provider_name: lambda config: DisabledAgentClient(),
    DeepSeekAgentClient.provider_name: DeepSeekAgentClient,
    APIAgentClient.provider_name: APIAgentClient,
}


def register_agent_provider(name: str, factory: AgentFactory) -> None:
    """Register future Copaw or other model providers without changing callers."""
    normalized = name.strip().lower()
    if not normalized:
        raise ValueError("agent provider name cannot be empty")
    _AGENT_REGISTRY[normalized] = factory


def available_agent_providers() -> tuple[str, ...]:
    return tuple(sorted(_AGENT_REGISTRY))


def build_agent_client(config: AgentConfig) -> AgentClient | None:
    provider = (config.provider or "disabled").lower()
    if provider == "disabled":
        return None
    if provider == "api" and (not config.api_url or not config.model):
        print("⚠️ API 模式缺少 llm_api_url 或 llm_model，回退到规则回复")
        return None

    factory = _AGENT_REGISTRY.get(provider)
    if factory is None:
        print(f"⚠️ 未知模型来源 {provider}，回退到规则回复")
        return None
    return factory(config)


def build_voice_prompt(question: str, response_policy: str = DEFAULT_VOICE_RESPONSE_POLICY) -> str:
    return f"{response_policy}\n用户问题：{question}\n请直接回答："


def limit_sentence_count(text: str, max_sentences: int = 2) -> str:
    sentences = re.split(r"(?<=[。！？!?])", text)
    kept = []
    for sentence in sentences:
        if sentence.strip():
            kept.append(sentence.strip())
        if len(kept) >= max_sentences:
            break
    return "".join(kept) if kept else text


def contains_bad_voice_meta(text: str) -> bool:
    lowered = text.lower()
    bad_keywords = [
        "wrkllm:warning",
        "warning:",
        "rknpu",
        "driverversion",
        "用户说",
        "需要我",
        "首先",
        "我需要",
        "让我",
        "我先",
        "思考",
        "分析",
        "理一下",
        "作为",
        "不能提供",
    ]
    return any(keyword in lowered for keyword in bad_keywords)


def clean_voice_response(response: str, config: AgentConfig | None = None) -> str:
    config = config or AgentConfig()
    if not response:
        return config.fallback_reply

    response = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL)
    response = re.sub(r"robot:\s*", "", response)
    if "user:" in response:
        response = response.split("user:")[0]

    filtered_lines = []
    for line in response.split("\n"):
        line = line.strip()
        if not line:
            continue
        if contains_bad_voice_meta(line):
            continue
        filtered_lines.append(line)

    response = " ".join(filtered_lines)
    response = re.sub(r"\s+", "", response)
    response = response.replace("```", "")
    response = limit_sentence_count(response, max_sentences=2)

    if contains_bad_voice_meta(response):
        return config.fallback_reply

    if len(response) > config.max_reply_chars:
        response = response[: config.max_reply_chars].rstrip("，,、；;：:")
        if response and response[-1] not in "。！？!?":
            response += "。"

    if not response or len(response) < 2:
        return config.fallback_reply
    return response
