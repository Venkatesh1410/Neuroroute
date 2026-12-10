"""Read the plaques NeuroRoute draws, and fall back to Tesseract for other images.

Demo and study images are a fixed grid in JetBrains Mono. The reader matches
each cell to a glyph drawn with that same font, so it does not need Tesseract.
Photographs that are not on the grid are passed to Tesseract when the binary
is installed, and otherwise come back unread.
"""

from __future__ import annotations

import hashlib
import io
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_PATH = Path(__file__).resolve().parent / "assets" / "fonts" / "JetBrainsMono-Regular.ttf"
CELL_W = 20
CELL_H = 40
MARGIN = 16
FONT_SIZE = 32
CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.$'-: "


@lru_cache(maxsize=1)
def _font() -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_PATH), FONT_SIZE)


@lru_cache(maxsize=1)
def _templates() -> dict[str, bytes]:
    font = _font()
    out = {}
    for ch in CHARS:
        image = Image.new("L", (CELL_W, CELL_H), 255)
        draw = ImageDraw.Draw(image)
        draw.text((0, 4), ch, font=font, fill=0)
        out[ch] = bytes(1 if p < 180 else 0 for p in image.tobytes())
    return out


def render_plaque(lines: list[str]) -> bytes:
    """Draw a lossless plaque the grid reader is calibrated to."""
    font = _font()
    width = MARGIN * 2 + max(len(line) for line in lines) * CELL_W
    height = MARGIN * 2 + len(lines) * CELL_H
    image = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(image)
    for row, line in enumerate(lines):
        for col, ch in enumerate(line.upper()):
            draw.text((MARGIN + col * CELL_W, MARGIN + row * CELL_H + 4), ch, font=font, fill=0)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _grid_read(image: Image.Image) -> tuple[str, float]:
    gray = image.convert("L")
    pixels = gray.load()
    width, height = gray.size
    templates = _templates()
    rows = []
    scores = []
    row = 0
    while MARGIN + (row + 1) * CELL_H <= height - 8:
        chars = []
        col = 0
        while MARGIN + (col + 1) * CELL_W <= width - 8:
            cell = []
            for y in range(CELL_H):
                for x in range(CELL_W):
                    cell.append(1 if pixels[MARGIN + col * CELL_W + x, MARGIN + row * CELL_H + y] < 180 else 0)
            best_ch = " "
            best = 1.0
            for ch, tmpl in templates.items():
                diff = sum(a != b for a, b in zip(cell, tmpl)) / len(tmpl)
                if diff < best:
                    best = diff
                    best_ch = ch
            chars.append(best_ch if best < 0.28 else " ")
            scores.append(best)
            col += 1
        rows.append("".join(chars).rstrip())
        row += 1
    text = "\n".join(line for line in rows if line.strip())
    mean = sum(scores) / len(scores) if scores else 1.0
    return text, mean


def _tesseract(image: Image.Image) -> str:
    try:
        import pytesseract
    except ImportError:
        return ""
    try:
        return pytesseract.image_to_string(image).strip()
    except Exception:
        return ""


_READ_CACHE: dict[str, dict] = {}
# Demo plaques are a few hundred pixels on a side. Anything larger is a photo.
_PLAQUE_MAX = (900, 400)
_OCR_MAX_SIDE = 1600
_CACHE_LIMIT = 32


def _remember(key: str, result: dict) -> dict:
    if len(_READ_CACHE) >= _CACHE_LIMIT:
        _READ_CACHE.pop(next(iter(_READ_CACHE)))
    _READ_CACHE[key] = result
    return result


def read_image(payload: bytes) -> dict:
    if not payload or len(payload) > 1_500_000:
        return {"text": "", "confidence": 0.0, "engine": "none", "note": "No readable image."}
    key = hashlib.sha256(payload).hexdigest()
    if key in _READ_CACHE:
        return _READ_CACHE[key]
    try:
        image = Image.open(io.BytesIO(payload))
        if image.width * image.height > 8_000_000:
            return {"text": "", "confidence": 0.0, "engine": "none", "note": "Image is too large to read."}
        image.load()
    except Exception:
        return {"text": "", "confidence": 0.0, "engine": "none", "note": "The file is not an image I can open."}
    # The grid reader compares every cell in Python. Only plaque-sized
    # images take that path, so a phone photo does not stall the request.
    if image.width <= _PLAQUE_MAX[0] and image.height <= _PLAQUE_MAX[1]:
        text, mean = _grid_read(image)
    else:
        text, mean = "", 1.0
    if text and mean < 0.16:
        result = {
            "text": text,
            "confidence": max(0.0, 1.0 - mean * 4),
            "engine": "grid",
            "note": "Read the plaque on the calibrated monospace grid.",
        }
        return _remember(key, result)
    if max(image.size) > _OCR_MAX_SIDE:
        image = image.copy()
        image.thumbnail((_OCR_MAX_SIDE, _OCR_MAX_SIDE))
    ocr = _tesseract(image)
    if ocr:
        result = {
            "text": ocr,
            "confidence": 0.55,
            "engine": "tesseract",
            "note": "Tesseract read an image that is not on the plaque grid.",
        }
        return _remember(key, result)
    result = {
        "text": "",
        "confidence": 0.0,
        "engine": "none",
        "note": "I could not read this image. Plaques use the bundled grid; other pictures need Tesseract.",
    }
    return _remember(key, result)
