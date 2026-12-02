"""Gemini 4 Hydrogen (Medium) gameplay decision agent using the Interactions API."""

from __future__ import annotations

import base64
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Optional

from google import genai
from PIL import Image

from pvzh_bot.config import BotConfig, resolve_api_key
from pvzh_bot.prompts import build_system_prompt, build_turn_prompt
from pvzh_bot.schemas import TurnDecision, decision_json_schema
from pvzh_bot.vision import prepare_image_for_model


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TokenUsage:
    """Token accounting returned by an Interactions API call."""

    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True)
class AgentStepResult:
    """Decision plus telemetry from a single Gemini 4 Hydrogen turn."""

    decision: TurnDecision
    interaction_id: Optional[str]
    latency_seconds: float
    usage: TokenUsage
    model_image: Image.Image
    raw_text: str


def _strip_json_fences(raw: str) -> str:
    cleaned = raw.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def _extract_usage(interaction: Any) -> TokenUsage:
    usage = getattr(interaction, "usage", None)
    if usage is None:
        return TokenUsage()
    input_tokens = int(getattr(usage, "total_input_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "total_output_tokens", 0) or 0)
    thought_tokens = int(getattr(usage, "total_thought_tokens", 0) or 0)
    total_tokens = int(
        getattr(usage, "total_tokens", 0) or (input_tokens + output_tokens + thought_tokens)
    )
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        thought_tokens=thought_tokens,
        total_tokens=total_tokens,
    )


class HydrogenPvzhAgent:
    """Multimodal PvZ Heroes agent backed by Gemini 4 Hydrogen (`thinking_level="medium"`)."""

    def __init__(
        self,
        config: BotConfig,
        *,
        client: Optional[Any] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self.config = config
        if client is not None:
            self.client = client
        else:
            key = api_key or resolve_api_key()
            if not key:
                raise RuntimeError(
                    "GEMINI_API_KEY is not configured. Copy .env.example to .env and add your key."
                )
            self.client = genai.Client(api_key=key)

        self._system_prompt = build_system_prompt(config.gameplay.preferred_side)
        self._schema = decision_json_schema()
        self._previous_interaction_id: Optional[str] = None
        self._context_turns: int = 0

    @property
    def previous_interaction_id(self) -> Optional[str]:
        return self._previous_interaction_id

    @property
    def context_turns(self) -> int:
        return self._context_turns

    def reset_context(self) -> None:
        """Clear stateful conversation history (e.g., at the start of a new ranked match)."""
        self._previous_interaction_id = None
        self._context_turns = 0

    def _build_generation_config(self) -> dict[str, Any]:
        gen_cfg: dict[str, Any] = {
            "thinking_level": self.config.model.thinking_level,
            "max_output_tokens": self.config.model.max_output_tokens,
        }
        if self.config.model.temperature is not None:
            gen_cfg["temperature"] = self.config.model.temperature
        return gen_cfg

    def decide(
        self,
        screenshot: Image.Image,
        *,
        step_index: int,
        match_number: int,
        last_action_summary: Optional[str] = None,
        stuck_warning: bool = False,
    ) -> AgentStepResult:
        """Analyze a PvZ Heroes screenshot with Gemini 4 Hydrogen and return a TurnDecision."""
        jpeg_bytes, prepared_img = prepare_image_for_model(
            screenshot,
            max_dimension=self.config.vision.max_image_dimension,
            jpeg_quality=self.config.vision.jpeg_quality,
            overlay_grid=self.config.vision.overlay_grid,
        )
        b64_image = base64.b64encode(jpeg_bytes).decode("ascii")

        if self._context_turns >= self.config.model.max_context_turns:
            logger.debug(
                "Context turn limit (%d) reached; starting fresh interaction chain.",
                self.config.model.max_context_turns,
            )
            self.reset_context()

        turn_prompt = build_turn_prompt(
            step_index=step_index,
            match_number=match_number,
            last_action_summary=last_action_summary,
            stuck_warning=stuck_warning,
        )

        input_blocks = [
            {"type": "text", "text": turn_prompt},
            {
                "type": "image",
                "data": b64_image,
                "mime_type": "image/jpeg",
                "resolution": self.config.model.image_resolution,
            },
        ]

        attempts = self.config.model.max_retries + 1
        last_error: Optional[Exception] = None

        for attempt in range(1, attempts + 1):
            t0 = time.perf_counter()
            try:
                kwargs: dict[str, Any] = {
                    "model": self.config.model.name,
                    "system_instruction": self._system_prompt,
                    "input": input_blocks,
                    "generation_config": self._build_generation_config(),
                    "response_format": {
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": self._schema,
                    },
                    "store": self.config.model.store_interactions,
                }
                if self.config.model.store_interactions and self._previous_interaction_id:
                    kwargs["previous_interaction_id"] = self._previous_interaction_id

                interaction = self.client.interactions.create(**kwargs)
                latency = time.perf_counter() - t0
                raw_text = (getattr(interaction, "output_text", None) or "").strip()
                if not raw_text:
                    raise ValueError(
                        f"Empty output_text returned by {self.config.model.name} "
                        f"(status={getattr(interaction, 'status', 'unknown')})."
                    )

                decision = TurnDecision.model_validate_json(_strip_json_fences(raw_text))
                interaction_id = getattr(interaction, "id", None)
                if self.config.model.store_interactions and interaction_id:
                    self._previous_interaction_id = interaction_id
                    self._context_turns += 1

                return AgentStepResult(
                    decision=decision,
                    interaction_id=interaction_id,
                    latency_seconds=latency,
                    usage=_extract_usage(interaction),
                    model_image=prepared_img,
                    raw_text=raw_text,
                )

            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Gemini 4 Hydrogen call failed (attempt %d/%d): %s",
                    attempt,
                    attempts,
                    exc,
                )
                # If a chained interaction expired or failed validation, drop the chain before retrying.
                if self._previous_interaction_id is not None:
                    self.reset_context()
                if attempt < attempts:
                    sleep_s = self.config.model.retry_backoff_seconds * (2 ** (attempt - 1))
                    time.sleep(sleep_s)

        assert last_error is not None
        raise RuntimeError(
            f"Gemini 4 Hydrogen failed after {attempts} attempts: {last_error}"
        ) from last_error

    def ping(self) -> tuple[str, float, TokenUsage]:
        """Run a lightweight connectivity check against the configured Hydrogen model."""
        t0 = time.perf_counter()
        interaction = self.client.interactions.create(
            model=self.config.model.name,
            input="Reply with the single word READY.",
            generation_config={
                "thinking_level": self.config.model.thinking_level,
                "max_output_tokens": 64,
            },
            store=False,
        )
        latency = time.perf_counter() - t0
        text = (getattr(interaction, "output_text", None) or "").strip()
        return text, latency, _extract_usage(interaction)
