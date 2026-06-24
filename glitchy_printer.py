#!/usr/bin/env python3
"""
Kodak P210-R BLE print driver with VHS-C / cable-scramble glitch effects.

Drop-in for printer.py — identical BLE protocol, same CLI, plus:
  `preview <image>`  save the glitched JPEG locally without printing

Glitch pipeline (applied after resize to printer dimensions):

  Phase 1 – Analog / VHS-C tape degradation
    1. Luma softening  — downscale to ~30 % height (≈240-line VHS bandwidth), scale back
    2. Chroma bleed    — box-blur Cb/Cr horizontally (low chroma bandwidth)
    3. Chromatic aber. — R channel shifted right, B shifted left (~3 px)
    4. Tape grain      — spatially-correlated luminance noise (upscaled from ¼ res)
    5. Tracking errors — 3–8 row groups shifted 5–30 px horizontally
    6. Head-switch     — extra noise across the bottom 8 % of frame
    7. Scan-line dim   — every other row ×0.82 (NTSC interlace look)
    8. Shadow desat.   — VHS colour rolloff: dark areas lose saturation

  Phase 2 – V-sync loss + analog cable scramble (Oak Orion / sync-suppression style)
    9.  V-sync roll       — frame rolls vertically; dark blanking bar at wrap seam
   10.  Slice scramble    — image cut into horizontal strips, each shifted sideways
   11.  Inversion bands   — random strips video-inverted (sync-suppression negative look)
   12.  Noise bands       — 2–5 strips replaced with static (fully lost signal)
"""

import asyncio
import struct
from io import BytesIO
from pathlib import Path
from typing import Optional

import numpy as np
from bleak import BleakClient
from PIL import Image, ImageFilter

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
        self.state   = raw[1]  if len(raw) > 1  else 0xFF
        self.flag    = raw[2]  if len(raw) > 2  else 0xFF
        self.sheets  = raw[4]  if len(raw) > 4  else 0
        self.temp_c  = raw[7]  if len(raw) > 7  else 0
        self.battery = raw[9]  if len(raw) > 9  else 0xFF  # % charge, 0xFF = unknown

    @property
    def is_idle(self):
        return self.state == 0x00

    @property
    def is_printing(self):
        return self.state == 0x01

    @property
    def battery_ok(self):
        return self.battery == 0xFF or self.battery >= self.LOW_BATTERY_PCT

    def __str__(self):
        st  = {0x00: 'IDLE', 0x01: 'PRINTING'}.get(self.state, f'0x{self.state:02X}')
        bat = f"{self.battery}%" if self.battery != 0xFF else "?"
        warn = "  ⚠ LOW BATTERY" if not self.battery_ok else ""
        return (f"state={st}  flag=0x{self.flag:02X}  "
                f"battery={bat}  sheets={self.sheets}  temp={self.temp_c}°C"
                f"{warn}  raw={self.raw.hex()}")


# ══════════════════════════════════════════════════════════════════════════════
# VHS-C + bad-FireWire glitch pipeline
# ══════════════════════════════════════════════════════════════════════════════



def apply_vhs_glitch(img: Image.Image, rng_seed: Optional[int] = None,
                     phase: int = 3) -> Image.Image:
    """
    Return a new PIL Image with glitch effects applied.
    phase=1  VHS tape effects only (softening, grain, tracking, scan-lines)
    phase=2  Cable scramble only (v-sync roll, slice shuffle, inversion, noise)
    phase=3  Both (default)
    """
    rng = np.random.default_rng(rng_seed)
    rgb = np.array(img.convert('RGB'), dtype=np.float32) / 255.0
    H, W = rgb.shape[:2]

    def _pil(a):
        return Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8))

    def _arr(p):
        return np.array(p, dtype=np.float32) / 255.0

    def _sign():
        return 1 - 2 * int(rng.integers(0, 2))

    # ── Phase 1: Analog / VHS-C ───────────────────────────────────────────────

    # 1. Luma softening — simulate ~240-line VHS vertical bandwidth
    vhs_h = max(int(H * 0.30), 1)
    soft  = _arr(_pil(rgb).resize((W, vhs_h), Image.BILINEAR).resize((W, H), Image.BILINEAR))
    rgb   = soft * 0.70 + rgb * 0.30

    # 2. Chroma bleed — box-blur Cb and Cr horizontally
    ycbcr = np.array(_pil(rgb).convert('YCbCr'), dtype=np.float32)
    bleed = max(int(W * 0.03), 4)
    for ch in (1, 2):
        ch_pil = Image.fromarray(np.clip(ycbcr[:, :, ch], 0, 255).astype(np.uint8), 'L')
        ycbcr[:, :, ch] = np.array(ch_pil.filter(ImageFilter.BoxBlur(bleed)), dtype=np.float32)
    rgb = _arr(Image.fromarray(np.clip(ycbcr, 0, 255).astype(np.uint8), 'YCbCr').convert('RGB'))

    # 3. Chromatic aberration — R shifted right, B shifted left
    ca = max(3, int(W * 0.005))
    rgb[:, :, 0] = np.roll(rgb[:, :, 0],  ca, axis=1)
    rgb[:, :, 2] = np.roll(rgb[:, :, 2], -ca, axis=1)

    # 4. Tape grain — spatially-correlated luminance noise
    gH = max(H // 4, 1)
    gW = max(W // 4, 1)
    noise_small = rng.standard_normal((gH, gW)).astype(np.float32)
    noise_up    = Image.fromarray(
        np.clip(noise_small * 32 + 128, 0, 255).astype(np.uint8), 'L'
    ).resize((W, H), Image.BILINEAR)
    grain = (np.array(noise_up, dtype=np.float32) - 128.0) / 128.0 * 0.08
    rgb  += grain[:, :, np.newaxis]

    # 5. Tracking-error line shifts
    for _ in range(int(rng.integers(3, 9))):
        row   = int(rng.integers(0, max(H - 3, 1)))
        n_r   = int(rng.integers(1, 4))
        shift = int(rng.integers(5, 31)) * _sign()
        rgb[row : row + n_r] = np.roll(rgb[row : row + n_r], shift, axis=1)

    # 6. Head-switch noise — chaotic bottom 8 % of frame
    hs_start = int(H * 0.92)
    rgb[hs_start:] += (
        rng.standard_normal((H - hs_start, W, 3)).astype(np.float32) * 0.18
    )

    # 7. Scan-line dimming — every other row (NTSC interlace look)
    rgb[1::2] *= 0.82

    # 8. Shadow desaturation — VHS colour rolloff in dark regions
    luma  = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    smask = np.clip(1.0 - luma * 2.5, 0.0, 1.0)[:, :, np.newaxis]
    rgb   = rgb * (1.0 - smask * 0.35) + luma[:, :, np.newaxis] * (smask * 0.35)

    np.clip(rgb, 0.0, 1.0, out=rgb)

    if phase == 1:
        return Image.fromarray((rgb * 255).astype(np.uint8), 'RGB')

    # ── Phase 2: V-sync loss + cable scramble ─────────────────────────────────

    # 9. V-sync roll — the TV can't lock vertical sync; frame rolls
    roll = int(rng.integers(int(H * 0.10), int(H * 0.40))) * _sign()
    rgb  = np.roll(rgb, roll, axis=0)
    # Blanking bar at the wrap seam (the dark interval between frames)
    seam   = roll % H
    bar_h  = int(rng.integers(18, 45))
    bar_y0 = max(0, seam - bar_h // 2)
    bar_y1 = min(H, bar_y0 + bar_h)
    rgb[bar_y0 : bar_y1] *= 0.04   # near-black sync bar

    # 10. Horizontal slice scramble — Oak Orion / line-shuffling scrambler style
    #     Each strip is shifted sideways by a large, independent offset.
    slice_h     = int(rng.integers(14, 30))
    slice_starts = np.arange(0, H, slice_h)
    shifts       = rng.integers(30, 180, size=len(slice_starts)) * (
                       rng.integers(0, 2, size=len(slice_starts)) * 2 - 1
                   )
    for y, sh in zip(slice_starts, shifts):
        end = min(int(y) + slice_h, H)
        rgb[int(y) : end] = np.roll(rgb[int(y) : end], int(sh), axis=1)

    # 11. Video inversion bands — sync-suppression scrambler inverts luma on
    #     some lines, giving that photographic-negative look on random strips.
    n_inv   = min(int(rng.integers(4, 10)), len(slice_starts))
    inv_idx = rng.choice(len(slice_starts), size=n_inv, replace=False)
    for idx in inv_idx:
        y   = int(slice_starts[idx])
        end = min(y + slice_h, H)
        rgb[y : end] = 1.0 - rgb[y : end]

    # 12. Noise bands — lost signal; generated at low res + upscaled so JPEG
    #     can actually compress it (pure per-pixel random is incompressible).
    n_noise = int(rng.integers(2, 6))
    for _ in range(n_noise):
        y    = int(rng.integers(0, max(H - slice_h, 1)))
        nh   = int(rng.integers(slice_h // 2, slice_h + 1))
        end  = min(y + nh, H)
        bh   = end - y
        # 1/8-width × 1/4-height noise upscaled with NEAREST → chunky CRT-static blocks
        ns_h = max(bh // 4, 1)
        ns_w = max(W // 8, 1)
        small = rng.random((ns_h, ns_w, 3)).astype(np.float32)
        block = np.array(
            Image.fromarray((small * 255).astype(np.uint8)).resize((W, bh), Image.NEAREST),
            dtype=np.float32
        ) / 255.0
        rgb[y : end] = block

    np.clip(rgb, 0.0, 1.0, out=rgb)
    return Image.fromarray((rgb * 255).astype(np.uint8), 'RGB')


# ── Main printer class ────────────────────────────────────────────────────────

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
    def prepare_jpeg(image_path: str, width: int = IMG_WIDTH,
                     height: int = IMG_HEIGHT, quality: int = 75,
                     glitch: bool = True, max_bytes: int = 110_000,
                     phase: int = 3) -> bytes:
        img = Image.open(image_path).convert('RGB')
        if img.width < img.height:
            img = img.rotate(90, expand=True)
        img = img.resize((width, height), Image.LANCZOS)
        if glitch:
            img = apply_vhs_glitch(img, phase=phase)
        # Auto-reduce quality until the JPEG fits within the printer's buffer.
        for q in range(quality, 19, -1):
            buf = BytesIO()
            img.save(buf, format='JPEG', quality=q, subsampling=0)
            data = buf.getvalue()
            if len(data) <= max_bytes:
                if q < quality:
                    print(f"  (auto quality {quality}→{q} to fit {len(data)} bytes ≤ {max_bytes})")
                return data
        raise RuntimeError(
            f"Cannot compress image to ≤{max_bytes} bytes even at q=20 "
            f"({len(data)} bytes). Try a less detailed source image."
        )

    async def print_image(self, image_path: str, copies: int = 1,
                          poll_interval: float = 0.6, phase: int = 3) -> None:
        jpeg = self.prepare_jpeg(image_path, phase=phase)
        print(f"Image: {image_path}  JPEG size: {len(jpeg)} bytes")

        status = await self.read_status()
        print(f"Pre-print {status}")
        if not status.is_idle:
            raise RuntimeError(f"Printer not idle (state=0x{status.state:02x})")
        if status.raw[3] != 0x00:
            raise RuntimeError(
                f"Printer has uncleared error (raw[3]=0x{status.raw[3]:02x}, "
                f"flag=0x{status.flag:02x}) — power-cycle the printer and retry"
            )
        if not status.battery_ok:
            raise RuntimeError(
                f"Battery too low to print ({status.battery}%) — charge the printer"
            )
        if status.sheets == 0:
            raise RuntimeError("No paper in printer")

        start_pkt = make_job_start(jpeg, copies)
        print(f"Sending job-start ({len(start_pkt)}B): {start_pkt.hex()}")
        await self._write(start_pkt)

        packets = list(make_data_packets(jpeg))
        print(f"Streaming {len(packets)} data packets ...")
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
                print("Print complete!")
                break

    async def print_jpeg(self, jpeg_bytes: bytes, copies: int = 1,
                         poll_interval: float = 0.6) -> None:
        status = await self.read_status()
        if not status.is_idle:
            raise RuntimeError("Printer not idle")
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

async def _cli_print(args):
    async with KodakP210(args.mac) as p:
        await p.print_image(args.image, copies=args.copies, phase=args.phase)

async def _cli_status(args):
    async with KodakP210(args.mac) as p:
        s = await p.read_status()
        print(s)

async def _cli_replay(args):
    jpeg = Path(args.jpeg).read_bytes()
    print(f"Replaying {args.jpeg}  ({len(jpeg)} bytes)  [no glitch — raw bytes]")
    async with KodakP210(args.mac) as p:
        await p.print_jpeg(jpeg)


def _cli_preview(args):
    """Save the glitched image locally so you can inspect it before printing."""
    out = Path(args.output) if args.output else Path(args.image).with_suffix('.glitch.jpg')
    jpeg = KodakP210.prepare_jpeg(args.image, glitch=True, phase=args.phase)
    out.write_bytes(jpeg)
    print(f"Saved glitched preview → {out}  ({len(jpeg)} bytes)")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Kodak P210-R BLE driver — VHS glitch edition')
    parser.add_argument('--mac', default=PRINTER_MAC)
    sub = parser.add_subparsers(dest='cmd')

    sp = sub.add_parser('print', help='Glitch an image and print it')
    sp.add_argument('image', help='Image file (JPEG/PNG/etc.)')
    sp.add_argument('--copies', type=int, default=1)
    sp.add_argument('--phase', type=int, default=3, choices=[1, 2, 3],
                    help='1=VHS only  2=cable-scramble only  3=both (default)')

    sub.add_parser('status', help='Read printer status')

    sp3 = sub.add_parser('replay', help='Re-send raw JPEG bytes (no glitch)')
    sp3.add_argument('jpeg', nargs='?',
                     default='/home/ryan/Projects/kodak_p210_hacking/captured_print.jpg')

    sp4 = sub.add_parser('preview', help='Save glitched image without printing')
    sp4.add_argument('image', help='Image file (JPEG/PNG/etc.)')
    sp4.add_argument('--output', '-o', help='Output path (default: <input>.glitch.jpg)')
    sp4.add_argument('--phase', type=int, default=3, choices=[1, 2, 3],
                    help='1=VHS only  2=cable-scramble only  3=both (default)')

    args = parser.parse_args()
    if args.cmd == 'print':
        asyncio.run(_cli_print(args))
    elif args.cmd == 'status':
        asyncio.run(_cli_status(args))
    elif args.cmd == 'replay':
        asyncio.run(_cli_replay(args))
    elif args.cmd == 'preview':
        _cli_preview(args)
    else:
        parser.print_help()
