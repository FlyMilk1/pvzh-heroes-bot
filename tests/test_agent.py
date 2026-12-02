"""Tests for HydrogenPvzhAgent Interactions API calls, chaining, and retries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from PIL import Image

from pvzh_bot.agent import HydrogenPvzhAgent
from pvzh_bot.config import BotConfig
from pvzh_bot.schemas import GameAction, TurnDecision


@dataclass
class _FakeUsage:
    total_input_tokens: int = 1200
    total_output_tokens: int = 140
    total_thought_tokens: int = 260
    total_tokens: int = 1600


@dataclass
class _FakeInteraction:
    id: str
    output_text: str
    status: str = "completed"
    usage: _FakeUsage = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.usage is None:
            self.usage = _FakeUsage()


class _FakeInteractionsResource:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


class _FakeGenAiClient:
    def __init__(self, responses: list[Any]) -> None:
        self.interactions = _FakeInteractionsResource(responses)


def _sample_decision_json(state: str = "ranked_lobby") -> str:
    return TurnDecision(
        screen_state=state,  # type: ignore[arg-type]
        side="plants",
        turn_number=1,
        resources=1,
        player_hp=20,
        opponent_hp=20,
        board_summary="Ranked lobby visible.",
        strategy="Tap Battle button to enter matchmaking.",
        actions=[GameAction(action="tap", x=760, y=820, reason="Tap Battle")],
        next_poll_seconds=2.0,
    ).model_dump_json()


def test_agent_sends_hydrogen_medium_and_chains_interactions() -> None:
    cfg = BotConfig()
    cfg.model.max_context_turns = 2
    fake_client = _FakeGenAiClient(
        [
            _FakeInteraction(id="int_1", output_text=_sample_decision_json("ranked_lobby")),
            _FakeInteraction(id="int_2", output_text=_sample_decision_json("mulligan")),
            _FakeInteraction(id="int_3", output_text=_sample_decision_json("plant_play")),
        ]
    )
    agent = HydrogenPvzhAgent(cfg, client=fake_client)
    img = Image.new("RGB", (800, 450), color=(40, 120, 60))

    r1 = agent.decide(img, step_index=1, match_number=1)
    assert r1.decision.screen_state == "ranked_lobby"
    assert r1.interaction_id == "int_1"
    assert r1.usage.total_tokens == 1600

    first_call = fake_client.interactions.calls[0]
    assert first_call["model"] == "gemini-4-hydrogen"
    assert first_call["generation_config"]["thinking_level"] == "medium"
    assert first_call["response_format"]["mime_type"] == "application/json"
    assert first_call["input"][1]["type"] == "image"
    assert first_call["input"][1]["resolution"] == "high"
    assert "previous_interaction_id" not in first_call

    r2 = agent.decide(img, step_index=2, match_number=1)
    assert r2.interaction_id == "int_2"
    assert fake_client.interactions.calls[1]["previous_interaction_id"] == "int_1"

    # Turn 3 hits max_context_turns=2 -> resets previous_interaction_id
    r3 = agent.decide(img, step_index=3, match_number=1)
    assert r3.interaction_id == "int_3"
    assert "previous_interaction_id" not in fake_client.interactions.calls[2]


def test_agent_retries_and_resets_chain_on_transient_error() -> None:
    cfg = BotConfig()
    cfg.model.max_retries = 2
    cfg.model.retry_backoff_seconds = 0.01
    fake_client = _FakeGenAiClient(
        [
            _FakeInteraction(id="int_1", output_text=_sample_decision_json("mulligan")),
            RuntimeError("Transient 503 error"),
            _FakeInteraction(id="int_2", output_text=_sample_decision_json("plant_play")),
        ]
    )
    agent = HydrogenPvzhAgent(cfg, client=fake_client)
    img = Image.new("RGB", (640, 360), color=(20, 60, 20))

    agent.decide(img, step_index=1, match_number=1)
    res = agent.decide(img, step_index=2, match_number=1)
    assert res.decision.screen_state == "plant_play"
    assert len(fake_client.interactions.calls) == 3
    # Retry call dropped the stale chain
    assert "previous_interaction_id" not in fake_client.interactions.calls[2]


def test_agent_request_payload_validates_against_genai_sdk_model() -> None:
    from google.genai._gaos.types.interactions import CreateModelInteraction

    cfg = BotConfig()
    fake_client = _FakeGenAiClient(
        [_FakeInteraction(id="int_1", output_text=_sample_decision_json("ranked_lobby"))]
    )
    agent = HydrogenPvzhAgent(cfg, client=fake_client)
    img = Image.new("RGB", (800, 450), color=(40, 120, 60))

    agent.decide(img, step_index=1, match_number=1)
    call_kwargs = fake_client.interactions.calls[0]
    validated = CreateModelInteraction.model_validate(call_kwargs)
    assert validated.model == "gemini-4-hydrogen"
    assert validated.generation_config is not None
    assert validated.generation_config.thinking_level == "medium"
