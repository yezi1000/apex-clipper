"""Gemini Interactions API + Files API wrapper for Apex video understanding."""

from __future__ import annotations

from dataclasses import dataclass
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


class ResponseParseError(RuntimeError):
    """Raised when the model returned text that failed JSON or schema validation."""


class RemoteFileInvalidError(RuntimeError):
    """Raised when a previously uploaded remote file URI is expired or no longer usable."""


@dataclass
class UploadedProxy:
    """Metadata for a proxy video uploaded to Gemini Files API."""

    local_path: Path
    file_size_bytes: int
    remote_name: str
    remote_uri: str
    mime_type: str = "video/mp4"
    uploaded_at: float = 0.0
    state: str = "ACTIVE"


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


def is_remote_file_invalid_error(exc: Exception) -> bool:
    """Return True only when an error indicates the uploaded remote file URI is no longer valid."""
    if isinstance(exc, RemoteFileInvalidError):
        return True
    if isinstance(exc, ResponseParseError):
        return False

    msg = str(exc).lower()
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    try:
        status_int = int(status_code) if status_code is not None else None
    except (TypeError, ValueError):
        status_int = None

    mentions_file = any(tok in msg for tok in ("file", "files/", "uri", "media"))
    mentions_model_only = "model" in msg and not mentions_file

    if status_int in {404, 410} and not mentions_model_only:
        return True
    if mentions_file and any(
        tok in msg
        for tok in (
            "not found",
            "not_found",
            "expired",
            "deleted",
            "inactive",
            "failed_precondition",
            "does not exist",
            "no longer",
            "permission",
            "invalid",
            "404",
            "410",
            "403",
        )
    ):
        return True
    return False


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

    def _wait_until_active(self, proxy: UploadedProxy) -> None:
        while proxy.state != "ACTIVE":
            if proxy.state in {"FAILED", "ERROR"}:
                raise RemoteFileInvalidError(f"Gemini 文件处理失败: {proxy.local_path.name}")
            if time.monotonic() - proxy.uploaded_at >= 300:
                raise TimeoutError(f"等待 Gemini 视频处理超时: {proxy.local_path.name}")
            time.sleep(2)
            remote = self.client.files.get(name=proxy.remote_name)
            state = getattr(remote, "state", None)
            proxy.state = str(getattr(state, "name", state) or "ACTIVE").upper()
            proxy.remote_uri = getattr(remote, "uri", None) or proxy.remote_uri

    def _safe_delete_file(self, uploaded: UploadedProxy | Any) -> None:
        if not self.config.gemini.delete_uploaded_files:
            return
        file_name = (
            uploaded.remote_name
            if isinstance(uploaded, UploadedProxy)
            else getattr(uploaded, "name", None)
        )
        if not file_name:
            return
        try:
            self.client.files.delete(name=file_name)
        except Exception:
            pass

    def _begin_upload(self, video_path: Path) -> UploadedProxy:
        resolved = Path(video_path).resolve()
        size_bytes = resolved.stat().st_size if resolved.exists() else 0
        uploaded = self.client.files.upload(file=str(resolved))
        state = getattr(uploaded, "state", None)
        return UploadedProxy(
            local_path=resolved,
            file_size_bytes=int(size_bytes),
            remote_name=str(getattr(uploaded, "name", "") or ""),
            remote_uri=str(getattr(uploaded, "uri", "") or ""),
            mime_type=str(getattr(uploaded, "mime_type", None) or "video/mp4"),
            uploaded_at=time.monotonic(),
            state=str(getattr(state, "name", state) or "ACTIVE").upper(),
        )

    def upload_proxy(self, video_path: Path) -> UploadedProxy:
        proxy = self._begin_upload(video_path)
        try:
            self._wait_until_active(proxy)
        except Exception:
            self._safe_delete_file(proxy)
            raise
        return proxy

    def run_inference(
        self,
        uploaded: UploadedProxy,
        system_prompt: str,
        user_prompt: str,
        response_model: Type[T],
        *,
        model: str,
        thinking_level: str = "medium",
        processing_mode: str = "static",
        sample_fps: Optional[float] = None,
        service_tier: Optional[str] = None,
    ) -> tuple[Any, TokenUsage]:
        """Stage B: invoke Interactions API on an already-uploaded remote proxy URI."""
        tier = (service_tier or self.config.gemini.service_tier or "standard").strip().lower()
        video_block: dict[str, Any] = {
            "type": "video",
            "uri": uploaded.remote_uri,
            "mime_type": uploaded.mime_type or "video/mp4",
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
            err_msg = f"Gemini 后台分析未完成 (status={status}, error={err})"
            bg_exc: Exception = (
                RemoteFileInvalidError(err_msg)
                if is_remote_file_invalid_error(RuntimeError(err_msg))
                else RuntimeError(err_msg)
            )
            bg_exc.usage = usage  # type: ignore[attr-defined]
            bg_exc.interaction = interaction  # type: ignore[attr-defined]
            raise bg_exc

        return interaction, usage

    def parse_response(self, interaction: Any, response_model: Type[T]) -> T:
        """Stage C: extract text and validate structured JSON without mutating remote upload state."""
        raw_text = _extract_output_text(interaction)
        if not raw_text.strip():
            raise ResponseParseError("Gemini 返回了空文本响应。")

        cleaned = _strip_json_fences(raw_text)
        try:
            return response_model.model_validate_json(cleaned)
        except Exception as first_exc:
            start_idx = cleaned.find("{")
            end_idx = cleaned.rfind("}")
            if start_idx != -1 and end_idx > start_idx:
                try:
                    data = json.loads(cleaned[start_idx : end_idx + 1])
                    return response_model.model_validate(data)
                except Exception as second_exc:
                    raise ResponseParseError(f"Gemini JSON 解析/校验失败: {second_exc}") from second_exc
            raise ResponseParseError(f"Gemini JSON 解析/校验失败: {first_exc}") from first_exc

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
        on_upload: Optional[Callable[[UploadedProxy, bool, str], None]] = None,
        on_reuse_upload: Optional[Callable[[UploadedProxy], None]] = None,
        existing_upload: Optional[UploadedProxy] = None,
    ) -> tuple[T, TokenUsage]:
        """
        Upload a proxy video once, run inference + parsing with retries reusing the valid
        remote file URI, and re-upload only if the remote file becomes expired/invalid.
        """
        last_err: Optional[Exception] = None
        max_retries = max(1, self.config.gemini.max_retries)
        tier = (service_tier or self.config.gemini.service_tier or "standard").strip().lower()

        uploaded: Optional[UploadedProxy] = existing_upload
        owns_upload = existing_upload is None
        task_upload_count = 0

        try:
            for attempt in range(1, max_retries + 1):
                interaction: Any = None
                usage: Optional[TokenUsage] = None
                try:
                    if uploaded is None:
                        reason = "initial" if task_upload_count == 0 else "remote_expired_reupload"
                        uploaded = self._begin_upload(video_path)
                        owns_upload = True
                        is_dup = task_upload_count > 0
                        task_upload_count += 1
                        if on_upload is not None:
                            on_upload(uploaded, is_dup, reason)
                    elif attempt > 1 or existing_upload is not None:
                        if on_reuse_upload is not None:
                            on_reuse_upload(uploaded)

                    self._wait_until_active(uploaded)
                    interaction, usage = self.run_inference(
                        uploaded,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        response_model=response_model,
                        model=model,
                        thinking_level=thinking_level,
                        processing_mode=processing_mode,
                        sample_fps=sample_fps,
                        service_tier=tier,
                    )
                    parsed = self.parse_response(interaction, response_model)
                    return parsed, usage
                except Exception as exc:
                    err_usage = usage if usage is not None else getattr(exc, "usage", None)
                    err_interaction = interaction if interaction is not None else getattr(exc, "interaction", None)
                    if (
                        err_usage is not None
                        and on_invalid_usage is not None
                        and getattr(err_interaction, "usage", None) is not None
                    ):
                        on_invalid_usage(err_usage)
                    if uploaded is not None and is_remote_file_invalid_error(exc):
                        if owns_upload:
                            self._safe_delete_file(uploaded)
                        uploaded = None
                    last_err = exc
                    if attempt < max_retries:
                        time.sleep(min(20.0, 2.0 ** attempt))
        finally:
            if uploaded is not None and owns_upload:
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
