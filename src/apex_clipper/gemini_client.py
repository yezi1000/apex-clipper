"""Gemini Interactions API + Files API wrapper for Apex video understanding."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Optional, Type, TypeVar

from google import genai
from pydantic import BaseModel

from .config import AppConfig
from .pricing import TokenUsage

T = TypeVar("T", bound=BaseModel)


def _strip_json_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _extract_output_text(interaction: Any) -> str:
    text = getattr(interaction, "output_text", None)
    if text:
        return str(text)
    steps = getattr(interaction, "steps", None) or []
    parts: list[str] = []
    for step in steps:
        if getattr(step, "type", None) == "model_output":
            for item in getattr(step, "content", None) or []:
                if getattr(item, "type", None) == "text" and getattr(item, "text", None):
                    parts.append(str(item.text))
    return "\n".join(parts)


class GeminiVideoAnalyzer:
    """Uploads proxy videos via Files API and runs structured analysis via Interactions API."""

    def __init__(self, config: AppConfig, client: Optional[Any] = None):
        self.config = config
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            api_key = self.config.get_api_key()
            self._client = genai.Client(api_key=api_key)
        return self._client

    def _upload_and_wait(self, video_path: Path, poll_interval: float = 2.0, timeout_sec: float = 300.0) -> Any:
        uploaded = self.client.files.upload(file=str(video_path))
        deadline = time.monotonic() + timeout_sec

        while True:
            state = getattr(uploaded, "state", None)
            state_name = getattr(state, "name", state)
            if state_name is None or str(state_name).upper() == "ACTIVE":
                return uploaded
            if str(state_name).upper() in {"FAILED", "ERROR"}:
                raise RuntimeError(f"Gemini 文件处理失败: {video_path.name} (state={state_name})")
            if time.monotonic() > deadline:
                raise TimeoutError(f"等待 Gemini 视频处理超时 ({timeout_sec}s): {video_path.name}")
            time.sleep(poll_interval)
            uploaded = self.client.files.get(name=uploaded.name)

    def _safe_delete_file(self, uploaded: Any) -> None:
        if not self.config.gemini.delete_uploaded_files:
            return
        file_name = getattr(uploaded, "name", None)
        if not file_name:
            return
        try:
            self.client.files.delete(name=file_name)
        except Exception:
            pass

    def analyze_video_with_usage(
        self,
        video_path: Path,
        system_prompt: str,
        user_prompt: str,
        response_model: Type[T],
        *,
        model: str,
        thinking_level: str = "medium",
        processing_mode: str = "static",
        sample_fps: Optional[float] = None,
        service_tier: Optional[str] = None,
        on_invalid_usage: Optional[Callable[[TokenUsage], None]] = None,
    ) -> tuple[T, TokenUsage]:
        """Upload a video clip and return (validated Pydantic result, exact TokenUsage)."""
        last_err: Optional[Exception] = None
        max_retries = max(1, self.config.gemini.max_retries)
        tier = (service_tier or self.config.gemini.service_tier or "standard").strip().lower()

        for attempt in range(1, max_retries + 1):
            uploaded = None
            usage = None
            try:
                uploaded = self._upload_and_wait(video_path)

                video_block: dict[str, Any] = {
                    "type": "video",
                    "uri": uploaded.uri,
                    "mime_type": getattr(uploaded, "mime_type", None) or "video/mp4",
                }
                if processing_mode == "agentic":
                    video_block["processing"] = "agentic"
                elif sample_fps is not None and sample_fps > 0:
                    video_block["processing"] = {
                        "type": "static",
                        "fps": float(sample_fps),
                    }

                use_background = processing_mode == "agentic"
                kwargs: dict[str, Any] = {
                    "model": model,
                    "system_instruction": system_prompt,
                    "input": [
                        video_block,
                        {"type": "text", "text": user_prompt},
                    ],
                    "response_format": {
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": response_model.model_json_schema(),
                    },
                    "generation_config": {
                        "thinking_level": thinking_level,
                        "max_output_tokens": self.config.gemini.max_output_tokens,
                    },
                }
                if tier != "standard":
                    kwargs["service_tier"] = tier
                if use_background:
                    kwargs["background"] = True
                else:
                    kwargs["store"] = False

                interaction = self.client.interactions.create(**kwargs)

                if use_background:
                    while getattr(interaction, "status", None) in {"in_progress", "queued"}:
                        time.sleep(4.0)
                        interaction = self.client.interactions.get(interaction.id)

                usage = TokenUsage.from_interaction_usage(
                    model,
                    getattr(interaction, "usage", None),
                    service_tier=tier,
                    usd_to_cny=self.config.gemini.usd_to_cny,
                )

                status = getattr(interaction, "status", "completed")
                if use_background and status != "completed":
                    err = getattr(interaction, "error", None)
                    raise RuntimeError(f"Gemini 后台分析未完成 (status={status}, error={err})")

                raw_text = _extract_output_text(interaction)
                if not raw_text.strip():
                    raise RuntimeError("Gemini 返回了空文本响应。")

                cleaned = _strip_json_fences(raw_text)
                try:
                    parsed = response_model.model_validate_json(cleaned)
                except Exception:
                    start_idx = cleaned.find("{")
                    end_idx = cleaned.rfind("}")
                    if start_idx != -1 and end_idx > start_idx:
                        data = json.loads(cleaned[start_idx : end_idx + 1])
                        parsed = response_model.model_validate(data)
                    else:
                        raise
                return parsed, usage
            except Exception as exc:
                if usage is not None and on_invalid_usage is not None and getattr(interaction, "usage", None) is not None:
                    on_invalid_usage(usage)
                last_err = exc
                if attempt < max_retries:
                    time.sleep(min(20.0, 2.0 ** attempt))
            finally:
                if uploaded is not None:
                    self._safe_delete_file(uploaded)

        raise RuntimeError(f"Gemini 分析失败 ({video_path.name}): {last_err}") from last_err

    def analyze_video(
        self,
        video_path: Path,
        system_prompt: str,
        user_prompt: str,
        response_model: Type[T],
        *,
        model: str,
        thinking_level: str = "medium",
        processing_mode: str = "static",
        sample_fps: Optional[float] = None,
    ) -> T:
        parsed, _ = self.analyze_video_with_usage(
            video_path=video_path,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
            model=model,
            thinking_level=thinking_level,
            processing_mode=processing_mode,
            sample_fps=sample_fps,
        )
        return parsed
