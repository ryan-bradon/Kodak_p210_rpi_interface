#!/usr/bin/env python3
"""
Kodak P210-R artistic-effects print driver.
Same BLE protocol as printer.py; adds a library of image effects.

Usage:
  python3 effects_printer.py list
  python3 effects_printer.py preview photo.jpg --effect sketch
  python3 effects_printer.py print   photo.jpg --effect oilpaint
  python3 effects_printer.py status
  python3 effects_printer.py replay  [jpeg]

Available effects:
  sketch       Pencil sketch on white paper
  emboss       Stone-relief 3-D emboss
  oilpaint     Oil painting (quantise + mode filter)
  mosaic       Pixel-art tile mosaic
  watercolor   Soft watercolour wash with edge retention
  popart       Andy Warhol high-saturation posterisation
  halftone     Newspaper halftone dot screen
  pointillism  Impressionist colour-dot painting
  linocut      Woodblock / lino-cut two-tone stencil
  infrared     False-colour infrared film
  duotone      Two-colour shadow→highlight toning
  tiltshift    Tilt-shift miniature depth-of-field blur
  crosshatch   Pen-and-ink crosshatch line art
  neon         Glowing neon outlines on black
"""

import asyncio
import struct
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
    offset = 0
    total  = len(jpeg_bytes)
    while offset < total:
        chunk     = jpeg_bytes[offset : offset + CHUNK_SIZE]
        overflow  = (offset >> 16) & 0xFF
        offset_be = struct.pack('>H', offset & 0xFFFF)
        header    = bytes([overflow]) + offset_be + b'\x00' + bytes([len(chunk)])
        yield header + chunk
        offset += len(chunk)


# ── Status register ───────────────────────────────────────────────────────────

class Status:
    LOW_BATTERY_PCT = 30

    def __init__(self, raw: bytes):
        self.raw     = raw
        self.state   = raw[1] if len(raw) > 1  else 0xFF
        self.flag    = raw[2] if len(raw) > 2  else 0xFF
        self.sheets  = raw[4] if len(raw) > 4  else 0
        self.temp_c  = raw[7] if len(raw) > 7  else 0
        self.battery = raw[9] if len(raw) > 9  else 0xFF

    @property
    def is_idle(self):      return self.state == 0x00
    @property
    def is_printing(self):  return self.state == 0x01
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
# Artistic effect functions  (each takes PIL Image, returns PIL Image)
# ══════════════════════════════════════════════════════════════════════════════

def fx_sketch(img: Image.Image) -> Image.Image:
    """Pencil sketch — colour-dodge of a blurred negative gives pencil lines."""
    gray  = img.convert('L')
    inv   = ImageOps.invert(gray)
    blur  = inv.filter(ImageFilter.GaussianBlur(radius=12))
    base  = np.array(gray,  dtype=np.float32) / 255.0
    blend = np.array(blur,  dtype=np.float32) / 255.0
    out   = np.clip(base / (1.0 - blend + 1e-7), 0.0, 1.0)
    return Image.fromarray((out * 255).astype(np.uint8)).convert('RGB')


def fx_emboss(img: Image.Image) -> Image.Image:
    """Stone-relief emboss: grey midpoint with raised highlights."""
    gray  = img.convert('L')
    emb   = gray.filter(ImageFilter.EMBOSS)
    arr   = np.array(emb).astype(np.float32)
    # Slight warm paper tint on the mid-grey
    r = np.clip(arr * 1.03, 0, 255)
    g = np.clip(arr * 0.97, 0, 255)
    b = np.clip(arr * 0.90, 0, 255)
    return Image.fromarray(np.stack([r, g, b], axis=2).astype(np.uint8))


def fx_oilpaint(img: Image.Image, radius: int = 5, intensity: int = 8) -> Image.Image:
    """Oil painting via colour quantisation + repeated mode filter."""
    levels    = max(1, 256 // intensity)
    arr       = (np.array(img) // levels * levels).astype(np.uint8)
    quantized = Image.fromarray(arr)
    size      = 2 * radius + 1
    result    = quantized.filter(ImageFilter.ModeFilter(size=size))
    result    = result.filter(ImageFilter.ModeFilter(size=size))
    result    = result.filter(ImageFilter.SMOOTH)
    return result


def fx_mosaic(img: Image.Image, tile: int = 18) -> Image.Image:
    """Pixel-art tile mosaic — downscale then nearest-neighbour upscale."""
    W, H = img.size
    return (img
            .resize((max(1, W // tile), max(1, H // tile)), Image.BOX)
            .resize((W, H), Image.NEAREST))


def fx_watercolor(img: Image.Image, passes: int = 6) -> Image.Image:
    """Watercolour: repeated median smoothing with edge restoration."""
    result = img.copy()
    for _ in range(passes):
        result = result.filter(ImageFilter.MedianFilter(size=3))

    orig_arr   = np.array(img,    dtype=np.float32)
    result_arr = np.array(result, dtype=np.float32)

    # Recover edges from original
    edges    = img.convert('L').filter(ImageFilter.FIND_EDGES)
    edge_arr = np.array(edges, dtype=np.float32) / 255.0
    e3       = edge_arr[:, :, np.newaxis]
    blended  = result_arr * (1.0 - e3 * 0.55) + orig_arr * (e3 * 0.55)

    # Slight desaturation and brightness lift (paints are diluted)
    luma    = (0.299 * blended[:,:,0] + 0.587 * blended[:,:,1]
               + 0.114 * blended[:,:,2])[:, :, np.newaxis]
    blended = blended * 0.82 + luma * 0.18
    blended = np.clip(blended * 1.08 + 8, 0, 255)
    return Image.fromarray(blended.astype(np.uint8))


def fx_popart(img: Image.Image) -> Image.Image:
    """Andy Warhol pop art — extreme saturation boost then posterise."""
    saturated  = ImageEnhance.Color(img).enhance(3.5)
    posterized = ImageOps.posterize(saturated, bits=2)   # 4 levels/channel
    contrasted = ImageEnhance.Contrast(posterized).enhance(1.6)
    return contrasted


def fx_halftone(img: Image.Image, cell: int = 26) -> Image.Image:
    """Newspaper halftone: B&W dot grid, dot radius ∝ darkness."""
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
            patch = np.array(gray.crop((x0, y0, x1, y1)), dtype=np.float32)
            avg   = patch.mean() / 255.0            # 0=black, 1=white
            r     = (cell * 0.58) * (1.0 - avg)    # darker → bigger dot
            cx, cy = x0 + cell // 2, y0 + cell // 2
            if r > 0.8:
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(12, 12, 12))

    return canvas


def fx_pointillism(img: Image.Image, spacing: int = 9,
                   dot_size: int = 5) -> Image.Image:
    """Impressionist dot painting — grid-sampled colour circles on cream."""
    arr    = np.array(img)
    H, W   = arr.shape[:2]
    canvas = Image.new('RGB', (W, H), (242, 236, 214))
    draw   = ImageDraw.Draw(canvas)
    rng    = np.random.default_rng(7)

    ys_base = np.arange(spacing // 2, H, spacing)
    xs_base = np.arange(spacing // 2, W, spacing)
    ys, xs  = np.meshgrid(ys_base, xs_base, indexing='ij')

    # Slight jitter so it doesn't look mechanical
    jy = rng.integers(-spacing // 3, spacing // 3 + 1, ys.shape)
    jx = rng.integers(-spacing // 3, spacing // 3 + 1, xs.shape)
    ys = np.clip(ys + jy, 0, H - 1).ravel()
    xs = np.clip(xs + jx, 0, W - 1).ravel()

    colors  = arr[ys, xs]
    radii   = rng.integers(max(1, dot_size - 2), dot_size + 3, len(ys))

    for y, x, col, r in zip(ys, xs, colors, radii):
        draw.ellipse([x - r, y - r, x + r, y + r], fill=tuple(col.tolist()))

    return canvas


def fx_linocut(img: Image.Image, threshold: int = 118,
               ink=(28, 18, 10), paper=(248, 240, 220)) -> Image.Image:
    """Woodblock / lino-cut: high-contrast two-tone with worn texture."""
    gray = img.convert('L')
    gray = ImageOps.autocontrast(gray, cutoff=4)
    gray = gray.filter(ImageFilter.GaussianBlur(radius=1.2))

    arr   = np.array(gray, dtype=np.float32)
    noise = np.random.default_rng(42).standard_normal(arr.shape) * 9
    mask  = (arr + noise) < threshold          # True → ink

    ink_arr   = np.array(ink,   dtype=np.uint8)
    paper_arr = np.array(paper, dtype=np.uint8)
    result    = np.where(mask[:, :, None], ink_arr, paper_arr)
    return Image.fromarray(result)


def fx_infrared(img: Image.Image) -> Image.Image:
    """False-colour infrared: vegetation glows white, sky turns dark."""
    arr  = np.array(img, dtype=np.float32)
    r, g, b = arr[:,:,0], arr[:,:,1], arr[:,:,2]

    new_r = np.clip(g * 1.35,              0, 255)   # vegetation → bright
    new_g = np.clip(r * 0.80 + b * 0.15,  0, 255)
    new_b = np.clip(b * 0.15 + g * 0.05,  0, 255)   # sky → dark

    result = Image.fromarray(
        np.stack([new_r, new_g, new_b], axis=2).astype(np.uint8)
    )
    result = ImageEnhance.Contrast(result).enhance(1.4)
    result = ImageEnhance.Color(result).enhance(0.5)   # desaturate slightly
    return result


def fx_duotone(img: Image.Image,
               shadow=(18, 10, 72),
               highlight=(255, 242, 195)) -> Image.Image:
    """Two-colour toning: shadows → deep colour, highlights → warm cream."""
    luma = np.array(img.convert('L'), dtype=np.float32) / 255.0
    s    = np.array(shadow,    dtype=np.float32) / 255.0
    h    = np.array(highlight, dtype=np.float32) / 255.0
    # Interpolate: black=shadow, white=highlight
    out  = luma[:, :, None] * h + (1.0 - luma[:, :, None]) * s
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


def fx_tiltshift(img: Image.Image, focus_center: float = 0.45,
                 focus_width: float = 0.20, max_blur: int = 18) -> Image.Image:
    """Tilt-shift miniature: sharp focus band, progressive blur above and below."""
    H, W = img.size[1], img.size[0]

    # Pre-compute a sequence of blurred versions
    blur_steps = list(range(0, max_blur + 1, 3))   # 0, 3, 6, … 18
    levels     = [img if r == 0 else img.filter(ImageFilter.GaussianBlur(radius=r))
                  for r in blur_steps]
    level_arrs = [np.array(lv, dtype=np.float32) for lv in levels]
    result     = np.empty_like(level_arrs[0])

    half_band = focus_width / 2.0
    for y in range(H):
        dist         = abs(y / H - focus_center) / (half_band + 1e-9)
        blur_amt     = float(np.clip(dist - 1.0, 0.0, 1.0)) * max_blur
        step_f       = blur_amt / max(blur_steps[1], 1)
        idx          = min(int(step_f), len(levels) - 2)
        t            = step_f - idx
        result[y]    = level_arrs[idx][y] * (1 - t) + level_arrs[idx + 1][y] * t

    return Image.fromarray(result.astype(np.uint8))


def fx_crosshatch(img: Image.Image, spacing: int = 18) -> Image.Image:
    """Pen-and-ink crosshatch: four hatch layers keyed to luminance bands."""
    gray = np.array(img.convert('L'), dtype=np.float32) / 255.0
    H, W = gray.shape

    canvas = np.ones((H, W), dtype=np.float32)   # white paper

    rows = np.arange(H, dtype=np.int32)[:, None]
    cols = np.arange(W, dtype=np.int32)[None, :]

    layers = [
        ((rows % spacing == 0),           0.78),   # horizontal — lightest areas
        ((cols % spacing == 0),           0.55),   # vertical
        (((rows + cols) % spacing == 0), 0.35),   # 45° diagonal
        (((rows - cols) % spacing == 0), 0.18),   # 135° diagonal — darkest areas
    ]
    for pattern, threshold in layers:
        canvas[pattern & (gray < threshold)] = 0.0

    result = Image.fromarray((canvas * 255).astype(np.uint8)).convert('RGB')
    # Slight blur softens pencil lines and helps JPEG compress the diagonals
    return result.filter(ImageFilter.GaussianBlur(radius=0.6))


def fx_neon(img: Image.Image, glow_radius: int = 5,
            boost: float = 3.5) -> Image.Image:
    """Glowing neon outlines on black: per-channel edge detection + glow."""
    black  = np.zeros((*img.size[::-1], 3), dtype=np.float32)

    for i, ch in enumerate(img.split()):
        edges = ch.filter(ImageFilter.FIND_EDGES)
        arr   = np.array(edges, dtype=np.float32)
        peak  = arr.max()
        if peak > 0:
            arr = arr / peak * 255.0
        arr   = np.clip(arr * boost, 0, 255)
        glow  = np.array(
            Image.fromarray(arr.astype(np.uint8))
                 .filter(ImageFilter.GaussianBlur(radius=glow_radius)),
            dtype=np.float32
        )
        black[:, :, i] = np.clip(arr + glow * 1.4, 0, 255)

    # Slight smoothing makes edges softer and helps JPEG compress the result
    result = Image.fromarray(black.astype(np.uint8))
    result = result.filter(ImageFilter.GaussianBlur(radius=1))
    return ImageEnhance.Color(result).enhance(2.0)


# ── Effects registry ──────────────────────────────────────────────────────────

EFFECTS: dict[str, tuple[Callable, str]] = {
    'sketch':      (fx_sketch,      'Pencil sketch on white paper'),
    'emboss':      (fx_emboss,      '3-D stone-relief emboss with warm tint'),
    'oilpaint':    (fx_oilpaint,    'Oil painting via colour quantisation + mode filter'),
    'mosaic':      (fx_mosaic,      'Pixel-art tile mosaic'),
    'watercolor':  (fx_watercolor,  'Soft watercolour wash with edge retention'),
    'popart':      (fx_popart,      'Andy Warhol high-saturation posterisation'),
    'halftone':    (fx_halftone,    'Newspaper halftone dot screen (B&W)'),
    'pointillism': (fx_pointillism, 'Impressionist colour-dot painting'),
    'linocut':     (fx_linocut,     'Woodblock / lino-cut two-tone stencil'),
    'infrared':    (fx_infrared,    'False-colour infrared film (vegetation glows)'),
    'duotone':     (fx_duotone,     'Two-colour toning: deep shadow → warm highlight'),
    'tiltshift':   (fx_tiltshift,   'Tilt-shift miniature depth-of-field blur'),
    'crosshatch':  (fx_crosshatch,  'Pen-and-ink four-layer crosshatch'),
    'neon':        (fx_neon,        'Glowing neon outlines on black'),
}


# ── Printer class ─────────────────────────────────────────────────────────────

class KodakP210:
    def __init__(self, mac: str = PRINTER_MAC):
        self.mac = mac.upper()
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
        raw = await self._client.read_gatt_char(READ_CHAR)
        return Status(bytes(raw))

    @staticmethod
    def prepare_jpeg(image_path: str, effect: Optional[str] = None,
                     width: int = IMG_WIDTH, height: int = IMG_HEIGHT,
                     quality: int = 75, max_bytes: int = 110_000) -> bytes:
        img = Image.open(image_path).convert('RGB')
        if img.width < img.height:
            img = img.rotate(90, expand=True)
        img = img.resize((width, height), Image.LANCZOS)

        if effect:
            fn, _ = EFFECTS[effect]
            print(f"Applying effect: {effect}")
            img = fn(img)

        for q in range(quality, 19, -1):
            buf = BytesIO()
            img.save(buf, format='JPEG', quality=q, subsampling=0)
            data = buf.getvalue()
            if len(data) <= max_bytes:
                if q < quality:
                    print(f"  (auto quality {quality}→{q} to fit "
                          f"{len(data)} bytes <= {max_bytes})")
                return data
        raise RuntimeError(
            f"Cannot compress to <={max_bytes} bytes even at q=20 "
            f"({len(data)} bytes)"
        )

    async def print_image(self, image_path: str, effect: Optional[str] = None,
                          copies: int = 1, poll_interval: float = 0.6) -> None:
        jpeg = self.prepare_jpeg(image_path, effect=effect)
        print(f"Image: {image_path}  JPEG size: {len(jpeg)} bytes")

        status = await self.read_status()
        print(f"Pre-print {status}")
        if not status.is_idle:
            raise RuntimeError(f"Printer not idle (state=0x{status.state:02x})")
        if status.raw[3] != 0x00:
            raise RuntimeError(
                f"Printer error (raw[3]=0x{status.raw[3]:02x}) — power-cycle and retry"
            )
        if not status.battery_ok:
            raise RuntimeError(
                f"Battery too low ({status.battery}%) — charge the printer"
            )
        if status.sheets == 0:
            raise RuntimeError("No paper in printer")

        start_pkt = make_job_start(jpeg, copies)
        print(f"Sending job-start ({len(start_pkt)}B): {start_pkt.hex()}")
        await self._write(start_pkt)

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
            status = await self.read_status()
            print(f"  {status}")
            if status.is_idle:
                if status.raw[3] != 0x00:
                    print(f"WARNING: printer finished with error "
                          f"raw[3]=0x{status.raw[3]:02x}")
                else:
                    print("Print complete!")
                break

    async def print_jpeg(self, jpeg_bytes: bytes, copies: int = 1,
                         poll_interval: float = 0.6) -> None:
        status = await self.read_status()
        if not status.is_idle:
            raise RuntimeError("Printer not idle")
        if status.raw[3] != 0x00:
            raise RuntimeError(
                f"Printer error (raw[3]=0x{status.raw[3]:02x}) — power-cycle and retry"
            )
        if not status.battery_ok:
            raise RuntimeError(f"Battery too low ({status.battery}%)")
        await self._write(make_job_start(jpeg_bytes, copies))
        for pkt in make_data_packets(jpeg_bytes):
            await self._write(pkt)
        print("Transfer done, waiting ...")
        while True:
            await asyncio.sleep(poll_interval)
            status = await self.read_status()
            if status.is_idle:
                print("Done.")
                break


# ── CLI ───────────────────────────────────────────────────────────────────────

def _require_effect(args):
    if args.effect not in EFFECTS:
        choices = ', '.join(EFFECTS)
        raise SystemExit(f"Unknown effect '{args.effect}'. Choose from: {choices}")


async def _cli_print(args):
    _require_effect(args)
    async with KodakP210(args.mac) as p:
        await p.print_image(args.image, effect=args.effect, copies=args.copies)


async def _cli_status(args):
    async with KodakP210(args.mac) as p:
        print(await p.read_status())


async def _cli_replay(args):
    jpeg = Path(args.jpeg).read_bytes()
    print(f"Replaying {args.jpeg}  ({len(jpeg)} bytes)  [no effect]")
    async with KodakP210(args.mac) as p:
        await p.print_jpeg(jpeg)


def _cli_preview(args):
    _require_effect(args)
    out  = Path(args.output) if args.output else Path(args.image).with_suffix(
        f'.{args.effect}.jpg'
    )
    jpeg = KodakP210.prepare_jpeg(args.image, effect=args.effect)
    out.write_bytes(jpeg)
    print(f"Saved → {out}  ({len(jpeg)} bytes)")


def _cli_list(_args):
    print(f"{'Effect':<14}  Description")
    print("-" * 60)
    for name, (_, desc) in EFFECTS.items():
        print(f"  {name:<12}  {desc}")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description='Kodak P210-R — artistic effects print driver'
    )
    parser.add_argument('--mac', default=PRINTER_MAC)
    sub = parser.add_subparsers(dest='cmd')

    sp = sub.add_parser('print', help='Apply an effect and print')
    sp.add_argument('image')
    sp.add_argument('--effect', required=True,
                    choices=list(EFFECTS), metavar='EFFECT')
    sp.add_argument('--copies', type=int, default=1)

    sub.add_parser('status', help='Read printer status')

    sp3 = sub.add_parser('replay', help='Re-send raw JPEG (no effect)')
    sp3.add_argument('jpeg', nargs='?',
                     default='/home/ryan/Projects/kodak_p210_hacking/captured_print.jpg')

    sp4 = sub.add_parser('preview', help='Save effect output without printing')
    sp4.add_argument('image')
    sp4.add_argument('--effect', required=True,
                     choices=list(EFFECTS), metavar='EFFECT')
    sp4.add_argument('--output', '-o')

    sub.add_parser('list', help='List all available effects')

    args = parser.parse_args()
    {
        'print':   lambda: asyncio.run(_cli_print(args)),
        'status':  lambda: asyncio.run(_cli_status(args)),
        'replay':  lambda: asyncio.run(_cli_replay(args)),
        'preview': lambda: _cli_preview(args),
        'list':    lambda: _cli_list(args),
    }.get(args.cmd, parser.print_help)()
