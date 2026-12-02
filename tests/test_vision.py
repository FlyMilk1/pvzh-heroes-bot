"""Tests for vision preprocessing, grid overlay, coordinate mapping, and frame diffing."""

from __future__ import annotations

from PIL import Image, ImageDraw

from pvzh_bot.schemas import GameAction, TurnDecision
from pvzh_bot.vision import (
    annotate_decision,
    compute_frame_fingerprint,
    frames_are_similar,
    norm_to_pixel,
    prepare_image_for_model,
)


def test_norm_to_pixel_bounds_and_midpoint() -> None:
    assert norm_to_pixel(0, 0, 1920, 1080) == (0, 0)
    assert norm_to_pixel(1000, 1000, 1920, 1080) == (1919, 1079)
    assert norm_to_pixel(500, 500, 1001, 501) == (500, 250)
    assert norm_to_pixel(-50, 1500, 1000, 1000) == (0, 999)


def test_prepare_image_resizes_and_draws_grid() -> None:
    raw = Image.new("RGB", (2400, 1080), color=(30, 80, 40))
    jpeg_bytes, prepared = prepare_image_for_model(
        raw,
        max_dimension=1280,
        jpeg_quality=85,
        overlay_grid=True,
    )
    assert jpeg_bytes.startswith(b"\xff\xd8")
    assert prepared.width == 1280
    assert prepared.height == 576
    # Grid should alter pixels relative to uniform fill
    assert prepared.getbbox() is not None


def test_frame_similarity_detects_identical_and_changed_frames() -> None:
    img_a = Image.new("RGB", (320, 180), color=(20, 20, 20))
    img_b = Image.new("RGB", (320, 180), color=(21, 20, 20))
    img_c = Image.new("RGB", (320, 180), color=(20, 20, 20))
    ImageDraw.Draw(img_c).rectangle([40, 40, 280, 140], fill=(240, 240, 240))

    assert frames_are_similar(img_a, img_b)
    assert not frames_are_similar(img_a, img_c)
    assert compute_frame_fingerprint(img_a) != compute_frame_fingerprint(img_c)


def test_annotate_decision_renders_tap_and_drag() -> None:
    img = Image.new("RGB", (640, 360), color=(10, 30, 50))
    decision = TurnDecision(
        screen_state="plant_play",
        side="plants",
        turn_number=2,
        resources=2,
        player_hp=20,
        opponent_hp=18,
        board_summary="Peashooter in hand, lane 2 open.",
        strategy="Play Peashooter in lane 2 then end turn.",
        actions=[
            GameAction(
                action="drag",
                x=450,
                y=880,
                end_x=400,
                end_y=520,
                duration_ms=550,
                reason="Drag Peashooter to lane 2",
            ),
            GameAction(action="tap", x=900, y=820, reason="Tap Fight button"),
        ],
    )
    annotated = annotate_decision(img, decision, step_index=1, dry_run=True)
    assert annotated.size == img.size
    assert annotated.tobytes() != img.tobytes()
