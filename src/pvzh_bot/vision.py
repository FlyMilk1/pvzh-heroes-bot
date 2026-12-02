"""Screenshot preprocessing, 0-1000 coordinate grid overlay, frame diffing, and annotations."""

from __future__ import annotations

import hashlib
import io
import math

from PIL import Image, ImageDraw, ImageFont

from pvzh_bot.schemas import GameAction, TurnDecision


def norm_to_pixel(norm_x: int, norm_y: int, width: int, height: int) -> tuple[int, int]:
    """Convert normalized [0, 1000] coordinates to pixel coordinates on a (width, height) image."""
    clamped_x = max(0, min(1000, int(norm_x)))
    clamped_y = max(0, min(1000, int(norm_y)))
    px = int(round((clamped_x / 1000.0) * max(1, width - 1)))
    py = int(round((clamped_y / 1000.0) * max(1, height - 1)))
    return px, py


def resize_for_model(image: Image.Image, max_dimension: int) -> Image.Image:
    """Resize image preserving aspect ratio so max(width, height) <= max_dimension."""
    rgb = image.convert("RGB")
    longest = max(rgb.width, rgb.height)
    if longest <= max_dimension:
        return rgb.copy()
    scale = max_dimension / float(longest)
    new_w = max(1, int(round(rgb.width * scale)))
    new_h = max(1, int(round(rgb.height * scale)))
    return rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)


def _load_font(size: int = 14) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in ("arial.ttf", "DejaVuSans.ttf", "consola.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_coordinate_grid(image: Image.Image, step: int = 100) -> Image.Image:
    """Overlay a semi-transparent 0..1000 normalized coordinate grid onto the image."""
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    width, height = base.size

    font_size = max(12, min(18, int(min(width, height) * 0.022)))
    font = _load_font(font_size)

    # Minor grid lines every 50 units, major labeled grid lines every `step` (100) units
    minor_step = max(25, step // 2)
    for norm in range(minor_step, 1000, minor_step):
        is_major = (norm % step) == 0
        line_color = (255, 255, 0, 95) if is_major else (255, 255, 255, 38)
        line_width = 2 if is_major else 1

        px, _ = norm_to_pixel(norm, 0, width, height)
        _, py = norm_to_pixel(0, norm, width, height)

        draw.line([(px, 0), (px, height)], fill=line_color, width=line_width)
        draw.line([(0, py), (width, py)], fill=line_color, width=line_width)

        if is_major:
            label = str(norm)
            # Top X label
            _draw_badge(draw, px + 3, 4, label, font)
            # Left Y label
            _draw_badge(draw, 4, py + 3, label, font)

    combined = Image.alpha_composite(base, overlay)
    return combined.convert("RGB")


def _draw_badge(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    bg: tuple[int, int, int, int] = (0, 0, 0, 165),
    fg: tuple[int, int, int, int] = (255, 255, 110, 240),
) -> None:
    bbox = draw.textbbox((x, y), text, font=font)
    pad = 2
    draw.rectangle(
        [bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad],
        fill=bg,
    )
    draw.text((x, y), text, fill=fg, font=font)


def prepare_image_for_model(
    image: Image.Image,
    *,
    max_dimension: int = 1280,
    jpeg_quality: int = 85,
    overlay_grid: bool = True,
) -> tuple[bytes, Image.Image]:
    """Resize, optionally add 0..1000 grid overlay, and encode JPEG bytes for Gemini."""
    prepared = resize_for_model(image, max_dimension=max_dimension)
    if overlay_grid:
        prepared = draw_coordinate_grid(prepared)
    buf = io.BytesIO()
    prepared.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    return buf.getvalue(), prepared


def _draw_arrow(
    draw: ImageDraw.ImageDraw,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    width: int = 4,
) -> None:
    draw.line([(x1, y1), (x2, y2)], fill=color, width=width)
    angle = math.atan2(y2 - y1, x2 - x1)
    head_len = 18
    head_angle = math.pi / 6.0
    p1 = (
        int(round(x2 - head_len * math.cos(angle - head_angle))),
        int(round(y2 - head_len * math.sin(angle - head_angle))),
    )
    p2 = (
        int(round(x2 - head_len * math.cos(angle + head_angle))),
        int(round(y2 - head_len * math.sin(angle + head_angle))),
    )
    draw.polygon([(x2, y2), p1, p2], fill=color)


def annotate_decision(
    image: Image.Image,
    decision: TurnDecision,
    *,
    step_index: int,
    dry_run: bool = False,
) -> Image.Image:
    """Draw planned taps, drags, and state banner onto a copy of the screenshot."""
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    width, height = annotated.size
    font = _load_font(max(13, min(18, int(min(width, height) * 0.022))))

    # Top banner
    mode_tag = "[DRY-RUN] " if dry_run else ""
    banner = (
        f"{mode_tag}Step {step_index} | {decision.screen_state} | side={decision.side} | "
        f"res={decision.resources} | hp={decision.player_hp}/{decision.opponent_hp}"
    )
    draw.rectangle([0, 0, width, 30], fill=(15, 18, 28))
    draw.text((8, 6), banner[:160], fill=(240, 248, 255), font=font)

    for idx, act in enumerate(decision.actions, start=1):
        _draw_action_marker(draw, act, idx, width, height, font)

    return annotated


def _draw_action_marker(
    draw: ImageDraw.ImageDraw,
    act: GameAction,
    idx: int,
    width: int,
    height: int,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    if act.action == "tap" and act.x is not None and act.y is not None:
        px, py = norm_to_pixel(act.x, act.y, width, height)
        r = 14
        draw.ellipse([px - r, py - r, px + r, py + r], outline=(40, 240, 120), width=4)
        draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(40, 240, 120))
        draw.text((px + r + 4, py - 8), f"#{idx} TAP", fill=(40, 240, 120), font=font)
    elif (
        act.action == "drag"
        and act.x is not None
        and act.y is not None
        and act.end_x is not None
        and act.end_y is not None
    ):
        sx, sy = norm_to_pixel(act.x, act.y, width, height)
        ex, ey = norm_to_pixel(act.end_x, act.end_y, width, height)
        draw.ellipse([sx - 10, sy - 10, sx + 10, sy + 10], outline=(0, 220, 255), width=4)
        _draw_arrow(draw, sx, sy, ex, ey, color=(0, 220, 255), width=4)
        draw.text((sx + 12, sy - 8), f"#{idx} DRAG", fill=(0, 220, 255), font=font)


def compute_frame_fingerprint(image: Image.Image) -> str:
    """Compute a fast perceptual signature of a screenshot (downsampled 32x18 grayscale)."""
    thumb = image.convert("L").resize((32, 18), Image.Resampling.BILINEAR)
    # Quantize slightly so minor JPEG/compression noise doesn't change the hash
    quantized = bytes((p // 16) * 16 for p in thumb.tobytes())
    return hashlib.sha1(quantized).hexdigest()[:16]


def frame_mean_abs_diff(image_a: Image.Image, image_b: Image.Image) -> float:
    """Return normalized mean absolute difference in [0.0, 1.0] between two frames."""
    a_pixels = image_a.convert("L").resize((64, 36), Image.Resampling.BILINEAR).tobytes()
    b_pixels = image_b.convert("L").resize((64, 36), Image.Resampling.BILINEAR).tobytes()
    if not a_pixels:
        return 0.0
    total_diff = sum(abs(pa - pb) for pa, pb in zip(a_pixels, b_pixels))
    return (total_diff / len(a_pixels)) / 255.0


def frames_are_similar(
    image_a: Image.Image,
    image_b: Image.Image,
    threshold: float = 0.015,
) -> bool:
    """Return True when two frames are visually nearly identical."""
    return frame_mean_abs_diff(image_a, image_b) <= threshold
