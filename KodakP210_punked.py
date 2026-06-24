#!/usr/bin/env python3
"""
KodakP210_punked.py — Unified Kodak P210-R BLE print driver + 19 artistic effects.

Subcommands:
  status                     Read printer state, battery, paper, temperature
  list                       List all available effects
  snap   [opts]              Capture with rpicam-still and print/preview
  preview <image> [opts]     Apply effect, save locally — no print
  print  <image> [opts]      Apply effect and send to printer
  replay [jpeg]              Re-send raw JPEG bytes unchanged (no effect)

Options for print / preview / snap:
  --effect EFFECT            One of the 19 named effects (omit for plain print)
  --craze N                  Effect intensity 0.0=subtle … 1.0=extreme (default 0.5)
  --copies N                 Number of copies (default 1)
  --output / -o PATH         Output path for preview (default: <input>.<effect>.jpg)
  --hflip / --vflip          Flip flags passed to rpicam-still (snap only)

Global:
  --mac MAC                  Override printer Bluetooth MAC address

Effects (pass to --effect):
  Artistic  : sketch  emboss  oilpaint  mosaic  watercolor  popart
              halftone  pointillism  linocut  infrared  duotone
              tiltshift  crosshatch  neon
  Composite : embossneon  crosshatchneon
  Analog    : vhs        VHS-C tape grain, chroma bleed, scan-line dimming
  Scrambled : scramble   Analog cable TV v-sync loss + line-shuffle scramble
"""

import asyncio
import struct
import subprocess
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Optional, Callable

import numpy as np
from bleak import BleakClient
from PIL import (Image, ImageDraw, ImageEnhance,
                 ImageFilter, ImageOps)

# ── Hardware constants ────────────────────────────────────────────────────────
PRINTER_MAC = "90:E5:B1:A2:47:A2"
SVC_UUID    = "9877e0cb-a4d5-4860-a50b-ac10d83b6967"
WRITE_CHAR  = "9877e0cc-a4d5-4860-a50b-ac10d83b6967"
READ_CHAR   = "9877e0cd-a4d5-4860-a50b-ac10d83b6967"
CHUNK_SIZE  = 200
IMG_WIDTH   = 640
IMG_HEIGHT  = 1024


# ── Protocol helpers ──────────────────────────────────────────────────────────

def make_job_start(jpeg_bytes: bytes, copies: int = 1) -> bytes:
    low16     = struct.pack('>H', len(jpeg_bytes) % 65536)
    copies_be = struct.pack('>H', copies)
    return b'\x01' + low16 + b'\x00\x00' + copies_be + b'\x00\x00\x00'


def make_data_packets(jpeg_bytes: bytes):
    offset, total = 0, len(jpeg_bytes)
    while offset < total:
        chunk     = jpeg_bytes[offset : offset + CHUNK_SIZE]
        overflow  = (offset >> 16) & 0xFF
        offset_be = struct.pack('>H', offset & 0xFFFF)
        yield bytes([overflow]) + offset_be + b'\x00' + bytes([len(chunk)]) + chunk
        offset += len(chunk)


# ── Status register ───────────────────────────────────────────────────────────

class Status:
    LOW_BATTERY_PCT = 30

    def __init__(self, raw: bytes):
        self.raw     = raw
        self.state   = raw[1] if len(raw) > 1 else 0xFF
        self.flag    = raw[2] if len(raw) > 2 else 0xFF
        self.sheets  = raw[4] if len(raw) > 4 else 0
        self.temp_c  = raw[7] if len(raw) > 7 else 0
        self.battery = raw[9] if len(raw) > 9 else 0xFF

    @property
    def is_idle(self):     return self.state == 0x00
    @property
    def is_printing(self): return self.state == 0x01
    @property
    def battery_ok(self):
        return self.battery == 0xFF or self.battery >= self.LOW_BATTERY_PCT

    def __str__(self):
        st   = {0x00: 'IDLE', 0x01: 'PRINTING'}.get(self.state, f'0x{self.state:02X}')
        bat  = f"{self.battery}%" if self.battery != 0xFF else "?"
        warn = "  *** LOW BATTERY ***" if not self.battery_ok else ""
        return (f"state={st}  flag=0x{self.flag:02X}  battery={bat}  "
                f"sheets={self.sheets}  temp={self.temp_c}C{warn}  "
                f"raw={self.raw.hex()}")


# ══════════════════════════════════════════════════════════════════════════════
# Effect helpers
# ══════════════════════════════════════════════════════════════════════════════

def _lerp(lo: float, hi: float, t: float) -> float:
    """Linear interpolate; t clamped to [0, 1]. craze=0→subtle, craze=1→extreme."""
    return lo + (hi - lo) * max(0.0, min(1.0, float(t)))


# ══════════════════════════════════════════════════════════════════════════════
# Artistic effect functions  (each: Image × craze → Image)
# craze=0.0 subtle · craze=0.5 default · craze=1.0 extreme
# ══════════════════════════════════════════════════════════════════════════════

def fx_sketch(img: Image.Image, craze: float = 0.5) -> Image.Image:
    """Pencil sketch — colour-dodge of blurred negative gives pencil lines."""
    radius = max(1, int(_lerp(3, 21, craze)))
    gray   = img.convert('L')
    blur   = ImageOps.invert(gray).filter(ImageFilter.GaussianBlur(radius=radius))
    base   = np.array(gray, dtype=np.float32) / 255.0
    blend  = np.array(blur, dtype=np.float32) / 255.0
    out    = np.clip(base / (1.0 - blend + 1e-7), 0.0, 1.0)
    return Image.fromarray((out * 255).astype(np.uint8)).convert('RGB')


def fx_emboss(img: Image.Image, craze: float = 0.5) -> Image.Image:
    """Stone-relief emboss with a warm parchment tint."""
    arr = np.array(img.convert('L').filter(ImageFilter.EMBOSS), dtype=np.float32)
    r   = np.clip(arr * _lerp(1.00, 1.06, craze), 0, 255)
    g   = np.clip(arr * _lerp(1.00, 0.94, craze), 0, 255)
    b   = np.clip(arr * _lerp(1.00, 0.80, craze), 0, 255)
    return Image.fromarray(np.stack([r, g, b], axis=2).astype(np.uint8))


def fx_oilpaint(img: Image.Image, craze: float = 0.5) -> Image.Image:
    """Oil painting — colour quantisation followed by repeated mode filter."""
    radius    = max(1, int(_lerp(2, 8, craze)))
    intensity = max(1, int(_lerp(4, 12, craze)))
    levels    = max(1, 256 // intensity)
    quantized = Image.fromarray((np.array(img) // levels * levels).astype(np.uint8))
    size      = 2 * radius + 1
    result    = quantized.filter(ImageFilter.ModeFilter(size=size))
    return result.filter(ImageFilter.ModeFilter(size=size)).filter(ImageFilter.SMOOTH)


def fx_mosaic(img: Image.Image, craze: float = 0.5) -> Image.Image:
    """Pixel-art tile mosaic — downscale then nearest-neighbour upscale."""
    tile = max(2, int(_lerp(6, 30, craze)))
    W, H = img.size
    return (img.resize((max(1, W // tile), max(1, H // tile)), Image.BOX)
               .resize((W, H), Image.NEAREST))


def fx_watercolor(img: Image.Image, craze: float = 0.5) -> Image.Image:
    """Watercolour — median smoothing with edge restoration and brightness lift."""
    passes   = max(1, int(_lerp(2, 10, craze)))
    edge_mix = _lerp(0.70, 0.40, craze)   # less edge at high craze (more dissolved)
    result   = img.copy()
    for _ in range(passes):
        result = result.filter(ImageFilter.MedianFilter(size=3))
    orig   = np.array(img,    dtype=np.float32)
    res    = np.array(result, dtype=np.float32)
    edge3  = (np.array(img.convert('L').filter(ImageFilter.FIND_EDGES),
                        dtype=np.float32) / 255.0)[:, :, np.newaxis]
    blended = res * (1 - edge3 * edge_mix) + orig * (edge3 * edge_mix)
    luma    = (0.299*blended[:,:,0] + 0.587*blended[:,:,1]
               + 0.114*blended[:,:,2])[:, :, np.newaxis]
    blended = blended * 0.82 + luma * 0.18
    return Image.fromarray(np.clip(blended * 1.08 + 8, 0, 255).astype(np.uint8))


def fx_popart(img: Image.Image, craze: float = 0.5) -> Image.Image:
    """Andy Warhol high-saturation posterisation."""
    color_boost = _lerp(1.5, 5.5, craze)
    bits        = max(1, int(_lerp(3.4, 1.0, craze)))
    contrast    = _lerp(1.1, 2.1, craze)
    return ImageEnhance.Contrast(
        ImageOps.posterize(ImageEnhance.Color(img).enhance(color_boost), bits=bits)
    ).enhance(contrast)


def fx_halftone(img: Image.Image, craze: float = 0.5) -> Image.Image:
    """Newspaper halftone dot screen on cream paper."""
    cell   = max(4, int(_lerp(12, 40, craze)))
    W, H   = img.size
    gray   = img.convert('L')
    canvas = Image.new('RGB', (W, H), (248, 245, 238))
    draw   = ImageDraw.Draw(canvas)
    for y in range(0, H + cell, cell):
        for x in range(0, W + cell, cell):
            x0, y0 = x, y
            x1, y1 = min(x + cell, W), min(y + cell, H)
            if x1 <= x0 or y1 <= y0:
                continue
            avg = np.array(gray.crop((x0, y0, x1, y1)), dtype=np.float32).mean() / 255.0
            r   = (cell * 0.58) * (1.0 - avg)
            cx, cy = x0 + cell // 2, y0 + cell // 2
            if r > 0.8:
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(12, 12, 12))
    return canvas


def fx_pointillism(img: Image.Image, craze: float = 0.5) -> Image.Image:
    """Impressionist colour-dot painting on cream paper."""
    spacing  = max(3, int(_lerp(4, 14, craze)))
    dot_size = max(1, int(_lerp(2, 8, craze)))
    arr      = np.array(img)
    H, W     = arr.shape[:2]
    canvas   = Image.new('RGB', (W, H), (242, 236, 214))
    draw     = ImageDraw.Draw(canvas)
    rng      = np.random.default_rng(7)
    ys_b     = np.arange(spacing // 2, H, spacing)
    xs_b     = np.arange(spacing // 2, W, spacing)
    ys, xs   = np.meshgrid(ys_b, xs_b, indexing='ij')
    jit      = max(1, spacing // 3)
    ys       = np.clip(ys + rng.integers(-jit, jit + 1, ys.shape), 0, H-1).ravel()
    xs       = np.clip(xs + rng.integers(-jit, jit + 1, xs.shape), 0, W-1).ravel()
    colors   = arr[ys, xs]
    radii    = rng.integers(max(1, dot_size - 2), dot_size + 3, len(ys))
    for y, x, col, r in zip(ys, xs, colors, radii):
        draw.ellipse([x-r, y-r, x+r, y+r], fill=tuple(col.tolist()))
    return canvas


def fx_linocut(img: Image.Image, craze: float = 0.5,
               ink=(28, 18, 10), paper=(248, 240, 220)) -> Image.Image:
    """Woodblock / lino-cut two-tone stencil with worn texture."""
    threshold   = int(_lerp(140, 96, craze))   # drops with craze → more ink coverage
    noise_sigma = _lerp(3.0, 15.0, craze)
    blur_r      = _lerp(0.8, 1.6, craze)
    gray  = ImageOps.autocontrast(img.convert('L'), cutoff=4)
    gray  = gray.filter(ImageFilter.GaussianBlur(radius=blur_r))
    arr   = np.array(gray, dtype=np.float32)
    noise = np.random.default_rng(42).standard_normal(arr.shape) * noise_sigma
    mask  = (arr + noise) < threshold
    return Image.fromarray(
        np.where(mask[:, :, None], np.array(ink, dtype=np.uint8),
                 np.array(paper, dtype=np.uint8))
    )


def fx_infrared(img: Image.Image, craze: float = 0.5) -> Image.Image:
    """False-colour infrared film: vegetation glows, sky goes dark."""
    intensity = _lerp(0.3, 1.7, craze)   # scales all channel mixing
    contrast  = _lerp(1.1, 1.7, craze)
    color_sat = _lerp(0.8, 0.2, craze)   # desaturate more at high craze
    a   = np.array(img, dtype=np.float32)
    r, g, b = a[:,:,0], a[:,:,1], a[:,:,2]
    out = np.stack([np.clip(g*(1.35*intensity), 0, 255),
                    np.clip(r*(0.80*intensity) + b*(0.15*intensity), 0, 255),
                    np.clip(b*(0.15*intensity) + g*0.05, 0, 255)], axis=2).astype(np.uint8)
    return ImageEnhance.Color(
        ImageEnhance.Contrast(Image.fromarray(out)).enhance(contrast)
    ).enhance(color_sat)


def fx_duotone(img: Image.Image, craze: float = 0.5,
               shadow=(18, 10, 72), highlight=(255, 242, 195)) -> Image.Image:
    """Two-colour toning: deep shadow → warm highlight."""
    # High craze: shadows collapse toward black, highlights saturate
    shadow_scale    = _lerp(1.8, 0.2, craze)   # 0.5→1.0 = unscaled default
    highlight_scale = _lerp(0.85, 1.15, craze)  # 0.5→1.0 = unscaled default
    luma = np.array(img.convert('L'), dtype=np.float32) / 255.0
    s    = np.clip(np.array(shadow,    dtype=np.float32) / 255.0 * shadow_scale,    0, 1)
    h    = np.clip(np.array(highlight, dtype=np.float32) / 255.0 * highlight_scale, 0, 1)
    out  = luma[:,:,None] * h + (1 - luma[:,:,None]) * s
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


def fx_tiltshift(img: Image.Image, craze: float = 0.5,
                 focus_center: float = 0.45) -> Image.Image:
    """Tilt-shift: sharp focus band/oval with progressive blur outside.
    Higher craze narrows the in-focus area and makes it increasingly elliptical."""
    W_px, H_px = img.size
    max_blur   = max(2, int(_lerp(6, 36, craze)))
    focus_half = _lerp(0.35, 0.04, craze)   # half-width of in-focus zone
    dx_weight  = craze * 1.4                 # 0=horizontal band, 1=oval

    blurred   = img.filter(ImageFilter.GaussianBlur(radius=max_blur))
    arr_sharp = np.array(img,     dtype=np.float32)
    arr_blur  = np.array(blurred, dtype=np.float32)

    # 2-D elliptical distance map (vectorised — no row loops)
    y_norm = np.linspace(0, 1, H_px)[:, np.newaxis]   # (H, 1)
    x_norm = np.linspace(0, 1, W_px)[np.newaxis, :]   # (1, W)
    dy     = np.abs(y_norm - focus_center)             # (H, 1) → broadcast (H, W)
    dx     = np.abs(x_norm - 0.5) * dx_weight          # (1, W) → broadcast (H, W)
    dist   = np.sqrt(dy**2 + dx**2)                    # (H, W)

    amt    = np.clip((dist - focus_half) / (focus_half + 1e-9), 0.0, 1.0)  # (H, W)
    result = arr_sharp * (1 - amt[:,:,None]) + arr_blur * amt[:,:,None]
    return Image.fromarray(result.astype(np.uint8))


def fx_crosshatch(img: Image.Image, craze: float = 0.5) -> Image.Image:
    """Pen-and-ink four-layer crosshatch keyed to luminance."""
    spacing = max(4, int(_lerp(30, 6, craze)))   # tighter lines at high craze
    blur_r  = _lerp(0.9, 0.3, craze)             # crisper at high craze
    gray    = np.array(img.convert('L'), dtype=np.float32) / 255.0
    H, W    = gray.shape
    canvas  = np.ones((H, W), dtype=np.float32)
    rows    = np.arange(H, dtype=np.int32)[:, None]
    cols    = np.arange(W, dtype=np.int32)[None, :]
    for pattern, threshold in [
        (rows % spacing == 0,           0.78),
        (cols % spacing == 0,           0.55),
        ((rows + cols) % spacing == 0,  0.35),
        ((rows - cols) % spacing == 0,  0.18),
    ]:
        canvas[pattern & (gray < threshold)] = 0.0
    return (Image.fromarray((canvas * 255).astype(np.uint8))
                 .convert('RGB')
                 .filter(ImageFilter.GaussianBlur(radius=blur_r)))


def fx_neon(img: Image.Image, craze: float = 0.5) -> Image.Image:
    """Glowing neon outlines on black."""
    glow_radius = max(1, int(_lerp(1, 9, craze)))
    boost       = _lerp(1.5, 5.5, craze)
    color_sat   = _lerp(1.2, 2.8, craze)
    result      = np.zeros((*img.size[::-1], 3), dtype=np.float32)
    for i, ch in enumerate(img.split()):
        arr  = np.array(ch.filter(ImageFilter.FIND_EDGES), dtype=np.float32)
        peak = arr.max()
        if peak > 0:
            arr = arr / peak * 255.0
        arr  = np.clip(arr * boost, 0, 255)
        glow = np.array(
            Image.fromarray(arr.astype(np.uint8))
                 .filter(ImageFilter.GaussianBlur(radius=glow_radius)),
            dtype=np.float32
        )
        result[:, :, i] = np.clip(arr + glow * 1.4, 0, 255)
    return ImageEnhance.Color(
        Image.fromarray(result.astype(np.uint8))
             .filter(ImageFilter.GaussianBlur(radius=max(1, glow_radius // 3)))
    ).enhance(color_sat)


# ── Composite effects ─────────────────────────────────────────────────────────

def fx_embossneon(img: Image.Image, craze: float = 0.5) -> Image.Image:
    """Stone-relief emboss with neon-glowing edges overlaid."""
    return fx_neon(fx_emboss(img, craze), craze)


def fx_crosshatchneon(img: Image.Image, craze: float = 0.5) -> Image.Image:
    """Pen-and-ink crosshatch with neon-glowing lines."""
    return fx_neon(fx_crosshatch(img, craze), craze)


def fx_crossbossneon(img: Image.Image, craze: float = 0.5) -> Image.Image:
    """Crosshatch + emboss depth with neon glow; colours drawn from the original image.

    Applying neon after two grayscale passes (crosshatch → emboss) would reduce the
    glow to warm-orange tones only.  Instead we run neon on the original image to
    capture its full RGB spectrum, then screen-blend that against the crosshatch +
    emboss structure so both depth and colour are fully preserved.
    """
    crossboss = fx_emboss(fx_crosshatch(img, craze), craze)
    neon      = fx_neon(img, craze)
    cb = np.array(crossboss, dtype=np.float32) / 255.0
    n  = np.array(neon,      dtype=np.float32) / 255.0
    # Screen blend: 1-(1-a)(1-b) — bright areas from either layer shine through
    blended = 1.0 - (1.0 - cb) * (1.0 - n)
    return Image.fromarray((np.clip(blended, 0, 1) * 255).astype(np.uint8))


# ── Analog / VHS effects ──────────────────────────────────────────────────────

def _vhs_phase1(rgb: np.ndarray, rng: np.random.Generator,
                craze: float = 0.5) -> np.ndarray:
    """VHS-C tape degradation on a float32 H×W×3 array in [0, 1]."""
    H, W = rgb.shape[:2]

    def _pil(a): return Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8))
    def _arr(p): return np.array(p, dtype=np.float32) / 255.0

    # 1. Luma softening (~240-line VHS bandwidth)
    vhs_ratio = _lerp(0.45, 0.15, craze)
    vhs_h     = max(int(H * vhs_ratio), 1)
    soft_w    = _lerp(0.40, 1.00, craze)
    soft  = _arr(_pil(rgb).resize((W, vhs_h), Image.BILINEAR).resize((W, H), Image.BILINEAR))
    rgb   = soft * soft_w + rgb * (1 - soft_w)

    # 2. Chroma bleed — box-blur Cb/Cr horizontally
    bleed  = max(int(W * _lerp(0.01, 0.05, craze)), 4)
    ycbcr  = np.array(_pil(rgb).convert('YCbCr'), dtype=np.float32)
    for ch in (1, 2):
        ch_pil = Image.fromarray(np.clip(ycbcr[:,:,ch], 0, 255).astype(np.uint8), 'L')
        ycbcr[:,:,ch] = np.array(ch_pil.filter(ImageFilter.BoxBlur(bleed)), dtype=np.float32)
    rgb = _arr(Image.fromarray(np.clip(ycbcr, 0, 255).astype(np.uint8), 'YCbCr').convert('RGB'))

    # 3. Chromatic aberration
    ca = max(3, int(W * _lerp(0.002, 0.008, craze)))
    rgb[:,:,0] = np.roll(rgb[:,:,0],  ca, axis=1)
    rgb[:,:,2] = np.roll(rgb[:,:,2], -ca, axis=1)

    # 4. Tape grain (low-res upscaled for JPEG compressibility)
    grain_amp = _lerp(0.03, 0.13, craze)
    gs        = rng.standard_normal((max(H//4,1), max(W//4,1))).astype(np.float32)
    grain     = (np.array(
        Image.fromarray(np.clip(gs*32+128,0,255).astype(np.uint8),'L')
             .resize((W, H), Image.BILINEAR), dtype=np.float32
    ) - 128) / 128 * grain_amp
    rgb += grain[:,:,np.newaxis]

    # 5. Tracking-error line shifts
    n_lo  = max(1, int(_lerp(1, 5, craze)))
    n_hi  = max(n_lo + 1, int(_lerp(4, 14, craze)))
    s_lo  = max(1, int(_lerp(2, 8, craze)))
    s_hi  = max(s_lo + 1, int(_lerp(16, 50, craze)))
    for _ in range(int(rng.integers(n_lo, n_hi))):
        row   = int(rng.integers(0, max(H-3, 1)))
        n     = int(rng.integers(1, 4))
        shift = int(rng.integers(s_lo, s_hi)) * (1 - 2*int(rng.integers(0, 2)))
        rgb[row:row+n] = np.roll(rgb[row:row+n], shift, axis=1)

    # 6. Head-switch noise (bottom 8 %)
    hs_noise = _lerp(0.06, 0.30, craze)
    hs       = int(H * 0.92)
    rgb[hs:] += rng.standard_normal((H-hs, W, 3)).astype(np.float32) * hs_noise

    # 7. Scan-line dimming
    rgb[1::2] *= _lerp(0.92, 0.72, craze)

    # 8. Shadow desaturation
    desat = _lerp(0.15, 0.55, craze)
    luma  = (0.299*rgb[:,:,0] + 0.587*rgb[:,:,1] + 0.114*rgb[:,:,2])
    smask = np.clip(1 - luma*2.5, 0, 1)[:,:,np.newaxis]
    rgb   = rgb*(1-smask*desat) + luma[:,:,np.newaxis]*(smask*desat)
    return np.clip(rgb, 0, 1)


def fx_vhs(img: Image.Image, craze: float = 0.5) -> Image.Image:
    """VHS-C tape: luma softening, chroma bleed, grain, tracking errors, scan-lines."""
    rng = np.random.default_rng()
    rgb = np.array(img.convert('RGB'), dtype=np.float32) / 255.0
    rgb = _vhs_phase1(rgb, rng, craze)
    return Image.fromarray((rgb * 255).astype(np.uint8), 'RGB')


def fx_scramble(img: Image.Image, craze: float = 0.5) -> Image.Image:
    """Analog cable TV scramble: VHS phase + v-sync roll + line-shuffle + inversion."""
    rng  = np.random.default_rng()
    rgb  = np.array(img.convert('RGB'), dtype=np.float32) / 255.0
    H, W = rgb.shape[:2]
    rgb  = _vhs_phase1(rgb, rng, craze)

    def _sign(): return 1 - 2*int(rng.integers(0, 2))

    # V-sync roll + blanking bar
    roll_lo = int(H * _lerp(0.05, 0.15, craze))
    roll_hi = max(roll_lo + 1, int(H * _lerp(0.25, 0.55, craze)))
    roll    = int(rng.integers(roll_lo, roll_hi)) * _sign()
    rgb     = np.roll(rgb, roll, axis=0)
    seam    = roll % H
    bar_lo  = int(_lerp(8,  28, craze))
    bar_hi  = max(bar_lo + 1, int(_lerp(30, 65, craze)))
    bar_h   = int(rng.integers(bar_lo, bar_hi))
    bar_y0  = max(0, seam - bar_h // 2)
    rgb[bar_y0 : min(H, bar_y0 + bar_h)] *= 0.04

    # Horizontal slice scramble
    sl_lo        = int(_lerp(8,  20, craze))
    sl_hi        = max(sl_lo + 1, int(_lerp(20, 40, craze)))
    slice_h      = int(rng.integers(sl_lo, sl_hi))
    slice_starts = np.arange(0, H, slice_h)
    sh_lo        = int(_lerp(10, 50, craze))
    sh_hi        = max(sh_lo + 1, int(_lerp(80, 280, craze)))
    shifts       = (rng.integers(sh_lo, sh_hi, len(slice_starts)) *
                    (rng.integers(0, 2, len(slice_starts)) * 2 - 1))
    for y, sh in zip(slice_starts, shifts):
        end = min(int(y)+slice_h, H)
        rgb[int(y):end] = np.roll(rgb[int(y):end], int(sh), axis=1)

    # Video inversion bands
    inv_lo = int(_lerp(1, 7, craze))
    inv_hi = max(inv_lo + 1, int(_lerp(6, 14, craze)))
    n_inv  = min(int(rng.integers(inv_lo, inv_hi)), len(slice_starts))
    for idx in rng.choice(len(slice_starts), size=n_inv, replace=False):
        y = int(slice_starts[idx])
        rgb[y : min(y+slice_h, H)] = 1.0 - rgb[y : min(y+slice_h, H)]

    # Noise bands (low-res upscaled to stay JPEG-compressible)
    nb_lo = int(_lerp(0, 4, craze))
    nb_hi = max(nb_lo + 1, int(_lerp(3, 9, craze)))
    for _ in range(int(rng.integers(nb_lo, nb_hi))):
        y   = int(rng.integers(0, max(H-slice_h, 1)))
        nh  = int(rng.integers(slice_h//2, slice_h+1))
        end = min(y+nh, H)
        bh  = end - y
        small = rng.random((max(bh//4,1), max(W//8,1), 3)).astype(np.float32)
        rgb[y:end] = np.array(
            Image.fromarray((small*255).astype(np.uint8))
                 .resize((W, bh), Image.NEAREST), dtype=np.float32
        ) / 255.0

    return Image.fromarray((np.clip(rgb, 0, 1)*255).astype(np.uint8), 'RGB')


# ── Effects registry ──────────────────────────────────────────────────────────

EFFECTS: dict[str, tuple[Callable, str]] = {
    'sketch':         (fx_sketch,        'Pencil sketch on white paper'),
    'emboss':         (fx_emboss,        '3-D stone-relief emboss (warm tint)'),
    'oilpaint':       (fx_oilpaint,      'Oil painting via colour quantisation + mode filter'),
    'mosaic':         (fx_mosaic,        'Pixel-art tile mosaic'),
    'watercolor':     (fx_watercolor,    'Soft watercolour wash with edge retention'),
    'popart':         (fx_popart,        'Andy Warhol high-saturation posterisation'),
    'halftone':       (fx_halftone,      'Newspaper halftone dot screen (B&W)'),
    'pointillism':    (fx_pointillism,   'Impressionist colour-dot painting on cream'),
    'linocut':        (fx_linocut,       'Woodblock / lino-cut two-tone stencil'),
    'infrared':       (fx_infrared,      'False-colour infrared film (vegetation glows)'),
    'duotone':        (fx_duotone,       'Two-colour toning: deep shadow → warm highlight'),
    'tiltshift':      (fx_tiltshift,     'Tilt-shift: sharp oval/band fading to heavy blur'),
    'crosshatch':     (fx_crosshatch,    'Pen-and-ink four-layer crosshatch'),
    'neon':           (fx_neon,          'Glowing neon outlines on black'),
    'embossneon':     (fx_embossneon,    'Emboss relief with neon-glowing edges'),
    'crosshatchneon': (fx_crosshatchneon,'Crosshatch pen lines with neon glow'),
    'crossbossneon':  (fx_crossbossneon, 'Crosshatch+emboss depth, neon from original colours'),
    'vhs':            (fx_vhs,           'VHS-C tape: grain, chroma bleed, scan-line dimming'),
    'scramble':       (fx_scramble,      'Analog cable TV: v-sync roll + line-shuffle scramble'),
}


# ── Printer class ─────────────────────────────────────────────────────────────

class KodakP210:
    def __init__(self, mac: str = PRINTER_MAC):
        self.mac     = mac.upper()
        self._client: Optional[BleakClient] = None

    async def connect(self) -> None:
        self._client = BleakClient(self.mac, timeout=15)
        await self._client.connect()
        await self._client._backend._acquire_mtu()
        print(f"Connected to {self.mac}  MTU={self._client.mtu_size}")

    async def disconnect(self) -> None:
        if self._client and self._client.is_connected:
            await self._client.disconnect()

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, *_):
        await self.disconnect()

    async def _write(self, data: bytes) -> None:
        await self._client.write_gatt_char(WRITE_CHAR, data, response=False)

    async def read_status(self) -> Status:
        return Status(bytes(await self._client.read_gatt_char(READ_CHAR)))

    @staticmethod
    def prepare_jpeg(image_path: str, effect: Optional[str] = None,
                     craze: float = 0.5,
                     width: int = IMG_WIDTH, height: int = IMG_HEIGHT,
                     quality: int = 75, max_bytes: int = 110_000) -> bytes:
        img = Image.open(image_path).convert('RGB')
        if img.width > img.height:
            img = img.rotate(90, expand=True)
        img = img.resize((width, height), Image.LANCZOS)
        if effect:
            fn, _ = EFFECTS[effect]
            print(f"Applying effect: {effect}  craze={craze:.2f}")
            img = fn(img, craze=craze)
        for q in range(quality, 19, -1):
            buf = BytesIO()
            img.save(buf, format='JPEG', quality=q, subsampling=0)
            data = buf.getvalue()
            if len(data) <= max_bytes:
                if q < quality:
                    print(f"  (auto quality {quality}→{q}: {len(data)} bytes)")
                return data
        raise RuntimeError(
            f"Cannot compress to <={max_bytes} bytes even at q=20 "
            f"({len(data)} bytes) — try a simpler image or effect"
        )

    async def _preflight(self) -> None:
        status = await self.read_status()
        print(f"Pre-print {status}")
        if not status.is_idle:
            raise RuntimeError(f"Printer not idle (state=0x{status.state:02x})")
        if status.raw[3] != 0x00:
            raise RuntimeError(
                f"Printer error raw[3]=0x{status.raw[3]:02x} — power-cycle and retry"
            )
        if not status.battery_ok:
            raise RuntimeError(f"Battery too low ({status.battery}%) — charge first")
        if status.sheets == 0:
            raise RuntimeError("No paper in printer")

    async def print_image(self, image_path: str, effect: Optional[str] = None,
                          craze: float = 0.5, copies: int = 1,
                          poll_interval: float = 0.6) -> None:
        jpeg = self.prepare_jpeg(image_path, effect=effect, craze=craze)
        print(f"Image: {image_path}  JPEG size: {len(jpeg)} bytes")
        await self._preflight()
        await self._write(make_job_start(jpeg, copies))
        packets = list(make_data_packets(jpeg))
        print(f"Streaming {len(packets)} packets ...")
        for i, pkt in enumerate(packets):
            await self._write(pkt)
            if i % 50 == 0:
                print(f"  {i}/{len(packets)}  ({i * CHUNK_SIZE} bytes)")
        print(f"  {len(packets)}/{len(packets)} — transfer complete")
        print("Waiting for print to complete ...")
        while True:
            await asyncio.sleep(poll_interval)
            st = await self.read_status()
            print(f"  {st}")
            if st.is_idle:
                if st.raw[3] != 0x00:
                    print(f"WARNING: finished with error raw[3]=0x{st.raw[3]:02x}")
                else:
                    print("Print complete!")
                break

    async def print_jpeg_raw(self, jpeg_bytes: bytes,
                             poll_interval: float = 0.6) -> None:
        await self._preflight()
        await self._write(make_job_start(jpeg_bytes))
        for pkt in make_data_packets(jpeg_bytes):
            await self._write(pkt)
        print("Transfer done, waiting ...")
        while True:
            await asyncio.sleep(poll_interval)
            st = await self.read_status()
            if st.is_idle:
                print("Done.")
                break


# ── CLI helpers ───────────────────────────────────────────────────────────────

def _capture_photo(hflip: bool = False, vflip: bool = False,
                   out_path: Optional[str] = None) -> str:
    path = out_path or tempfile.mktemp(suffix='.jpg', prefix='KodakP210_snap_')
    cmd  = ['rpicam-still', '--zsl', '-o', path]
    if hflip:
        cmd.append('--hflip')
    if vflip:
        cmd.append('--vflip')
    print(f"Capturing: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"rpicam-still failed:\n{result.stderr}")
    print(f"Captured → {path}")
    return path


# ── CLI entry points ──────────────────────────────────────────────────────────

async def _cli_print(args):
    async with KodakP210(args.mac) as p:
        await p.print_image(args.image,
                            effect=args.effect,
                            craze=args.craze,
                            copies=args.copies)

async def _cli_snap(args):
    path = _capture_photo(hflip=args.hflip, vflip=args.vflip)
    if getattr(args, 'preview_only', False):
        out  = args.output or Path(path).with_suffix(
            f".{args.effect}.jpg" if args.effect else ".print.jpg"
        )
        jpeg = KodakP210.prepare_jpeg(str(path), effect=args.effect, craze=args.craze)
        Path(out).write_bytes(jpeg)
        print(f"Saved preview → {out}  ({len(jpeg)} bytes)")
    else:
        async with KodakP210(args.mac) as p:
            await p.print_image(path, effect=args.effect,
                                craze=args.craze, copies=args.copies)

async def _cli_status(args):
    async with KodakP210(args.mac) as p:
        print(await p.read_status())

async def _cli_replay(args):
    jpeg = Path(args.jpeg).read_bytes()
    print(f"Replaying {args.jpeg}  ({len(jpeg)} bytes)  [no effect]")
    async with KodakP210(args.mac) as p:
        await p.print_jpeg_raw(jpeg)

def _cli_preview(args):
    effect = args.effect
    out    = args.output or str(Path(args.image).with_suffix(
        f".{effect}.jpg" if effect else ".print.jpg"
    ))
    jpeg   = KodakP210.prepare_jpeg(args.image, effect=effect, craze=args.craze)
    Path(out).write_bytes(jpeg)
    print(f"Saved → {out}  ({len(jpeg)} bytes)")

def _cli_list(_args):
    print(f"\n  {'Effect':<16}  Description")
    print("  " + "-" * 62)
    for name, (_, desc) in EFFECTS.items():
        print(f"  {name:<16}  {desc}")
    print()


# ── Argument parser ───────────────────────────────────────────────────────────

def _build_parser():
    import argparse
    p = argparse.ArgumentParser(
        prog='KodakP210_punked.py',
        description='Kodak P210-R BLE print driver with 18 artistic effects',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument('--mac', default=PRINTER_MAC, metavar='MAC',
                   help='Printer Bluetooth MAC address')
    sub = p.add_subparsers(dest='cmd', metavar='COMMAND')

    def _add_effect_craze(sp):
        sp.add_argument('--effect', choices=list(EFFECTS), metavar='EFFECT',
                        help='Artistic effect to apply (omit for plain)')
        sp.add_argument('--craze', type=float, default=0.5, metavar='N',
                        help='Effect intensity 0.0=subtle … 1.0=extreme (default 0.5)')

    # print
    sp = sub.add_parser('print', help='Apply effect and print an image')
    sp.add_argument('image', help='Source image (JPEG / PNG / etc.)')
    _add_effect_craze(sp)
    sp.add_argument('--copies', type=int, default=1)

    # snap
    sn = sub.add_parser('snap', help='Capture with rpicam-still and print')
    _add_effect_craze(sn)
    sn.add_argument('--copies', type=int, default=1)
    sn.add_argument('--hflip',  action='store_true')
    sn.add_argument('--vflip',  action='store_true')
    sn.add_argument('--preview-only', action='store_true', dest='preview_only')
    sn.add_argument('--output', '-o', metavar='PATH')

    # preview
    pv = sub.add_parser('preview', help='Apply effect and save locally (no print)')
    pv.add_argument('image', help='Source image')
    _add_effect_craze(pv)
    pv.add_argument('--output', '-o', metavar='PATH',
                    help='Output path (default: <image>.<effect>.jpg)')

    # status
    sub.add_parser('status', help='Read printer status')

    # replay
    sp3 = sub.add_parser('replay', help='Re-send raw JPEG bytes (no effect)')
    sp3.add_argument('jpeg', nargs='?',
                     default=str(Path(__file__).parent / 'captured_print.jpg'))

    # list
    sub.add_parser('list', help='List all available effects')

    return p


if __name__ == '__main__':
    parser = _build_parser()
    args   = parser.parse_args()

    dispatch = {
        'print':   lambda: asyncio.run(_cli_print(args)),
        'snap':    lambda: asyncio.run(_cli_snap(args)),
        'status':  lambda: asyncio.run(_cli_status(args)),
        'replay':  lambda: asyncio.run(_cli_replay(args)),
        'preview': lambda: _cli_preview(args),
        'list':    lambda: _cli_list(args),
    }
    dispatch.get(args.cmd, parser.print_help)()
