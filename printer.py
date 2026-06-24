#!/usr/bin/env python3
"""
Kodak P210-R (a.k.a. "Kodak Instant") BLE print driver.

Reverse-engineered from btsnoop_hci.log captured from the official Android app
(com.prinics.kodak.photoprinter) while printing a 640×1024 JPEG.

┌──────────────────────────────────────────────────────────────────┐
│  PROTOCOL (Prinics PPVP over BLE)                                │
├──────────────────────────────────────────────────────────────────┤
│  BLE service:   9877e0cb-a4d5-4860-a50b-ac10d83b6967             │
│  Write char:    9877e0cc  (write-without-response, handle 0x10)  │
│  Read char:     9877e0cd  (read-only, handle 0x12)               │
│  MTU:           negotiate 512                                     │
│                                                                   │
│  1. Start-of-job packet (10 bytes):                              │
│     01 [low16_of_total_size BE] 00 00  00 01  00 00 00           │
│                                                                   │
│  2. Data packets (5 + chunk_size bytes each):                    │
│     [overflow] [offset_be2] 00 [chunk_size] [JPEG bytes]         │
│     overflow  = byte_offset // 65536                             │
│     offset_be2= byte_offset %  65536  (big-endian 2 bytes)      │
│     chunk_size= 200 for full chunks, <200 for the final one      │
│                                                                   │
│  3. Job done: signalled by the final short chunk (size < 200)    │
│                                                                   │
│  Status register (16 bytes from read char):                      │
│    [0]: always 0x02                                               │
│    [1]: 0x00 = idle,  0x01 = printing                            │
│    [2]: 0x00 = normal, 0xFF = job received/processing            │
│    [4]: sheets remaining in cassette                              │
│    [7]: temperature °C                                            │
└──────────────────────────────────────────────────────────────────┘

Print spec (P210-R):
  Media: 4×6" dye-sublimation, 300 dpi max
  Native resolution: 1240×1844 px (landscape) or 1844×1240 px (portrait)
  The printer accepts JPEG; tested with 640×1024 (app sends this size).
"""

import asyncio
import struct
import time
from io import BytesIO
from pathlib import Path
from typing import Optional

from bleak import BleakClient
from PIL import Image

# ── Hardware constants ────────────────────────────────────────────────────────
PRINTER_MAC  = "90:E5:B1:A2:47:A2"

SVC_UUID     = "9877e0cb-a4d5-4860-a50b-ac10d83b6967"
WRITE_CHAR   = "9877e0cc-a4d5-4860-a50b-ac10d83b6967"  # write-without-response
READ_CHAR    = "9877e0cd-a4d5-4860-a50b-ac10d83b6967"  # read (status)

CHUNK_SIZE   = 200   # bytes per data packet payload

# Resolution the Android app uses (portrait orientation)
IMG_WIDTH  = 640
IMG_HEIGHT = 1024

# ── Protocol helpers ──────────────────────────────────────────────────────────

def make_job_start(jpeg_bytes: bytes, copies: int = 1) -> bytes:
    """
    Build the 10-byte start-of-job packet.
    Bytes 1-2: low 16 bits of total JPEG size, big-endian.
    Bytes 5-6: copy count, big-endian.
    """
    low16 = struct.pack('>H', len(jpeg_bytes) % 65536)
    copies_be = struct.pack('>H', copies)
    return b'\x01' + low16 + b'\x00\x00' + copies_be + b'\x00\x00\x00'


def make_data_packets(jpeg_bytes: bytes):
    """
    Yield (bytes) data packets covering the full JPEG.
    Protocol:  [overflow:1][offset_be2:2][0x00:1][chunk_size:1][data:chunk_size]
    """
    offset = 0
    total  = len(jpeg_bytes)
    while offset < total:
        chunk = jpeg_bytes[offset : offset + CHUNK_SIZE]
        overflow  = (offset >> 16) & 0xFF
        offset_be = struct.pack('>H', offset & 0xFFFF)
        header    = bytes([overflow]) + offset_be + b'\x00' + bytes([len(chunk)])
        yield header + chunk
        offset += len(chunk)


# ── Status decoding ───────────────────────────────────────────────────────────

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

    # ── Low-level I/O ──────────────────────────────────────────────────────

    async def _write(self, data: bytes) -> None:
        await self._client.write_gatt_char(WRITE_CHAR, data, response=False)

    async def read_status(self) -> Status:
        raw = await self._client.read_gatt_char(READ_CHAR)
        return Status(bytes(raw))

    # ── Image prep ─────────────────────────────────────────────────────────

    @staticmethod
    def prepare_jpeg(image_path: str, width: int = IMG_WIDTH,
                     height: int = IMG_HEIGHT, quality: int = 75) -> bytes:
        """
        Load any PIL-readable image, resize to printer dimensions, encode to JPEG.
        Portrait images are rotated to landscape automatically.
        """
        img = Image.open(image_path).convert('RGB')
        # Rotate to landscape if portrait
        if img.width < img.height:
            img = img.rotate(90, expand=True)
        img = img.resize((width, height), Image.LANCZOS)
        buf = BytesIO()
        img.save(buf, format='JPEG', quality=quality, subsampling=0)
        return buf.getvalue()

    # ── Print job ──────────────────────────────────────────────────────────

    async def print_image(self, image_path: str, copies: int = 1,
                          poll_interval: float = 0.6) -> None:
        """Send an image to the printer and wait for completion."""
        jpeg = self.prepare_jpeg(image_path)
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

        # Send start-of-job
        start_pkt = make_job_start(jpeg, copies)
        print(f"Sending job-start ({len(start_pkt)}B): {start_pkt.hex()}")
        await self._write(start_pkt)

        # Stream JPEG in 200-byte chunks
        packets = list(make_data_packets(jpeg))
        print(f"Streaming {len(packets)} data packets ...")
        for i, pkt in enumerate(packets):
            await self._write(pkt)
            if i % 50 == 0:
                print(f"  {i}/{len(packets)}  ({i*CHUNK_SIZE} bytes)")
        print(f"  {len(packets)}/{len(packets)} — transfer complete")

        # Poll status until done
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
        """Send pre-encoded JPEG bytes directly."""
        status = await self.read_status()
        if not status.is_idle:
            raise RuntimeError(f"Printer not idle")

        await self._write(make_job_start(jpeg_bytes, copies))
        for i, pkt in enumerate(make_data_packets(jpeg_bytes)):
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
        await p.print_image(args.image, copies=args.copies)

async def _cli_status(args):
    async with KodakP210(args.mac) as p:
        s = await p.read_status()
        print(s)

async def _cli_replay(args):
    """Replay the JPEG we extracted from btsnoop — useful for protocol testing."""
    path = Path(args.jpeg)
    jpeg = path.read_bytes()
    print(f"Replaying {path}  ({len(jpeg)} bytes)")
    async with KodakP210(args.mac) as p:
        await p.print_jpeg(jpeg)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Kodak P210-R BLE print driver')
    parser.add_argument('--mac', default=PRINTER_MAC)
    sub = parser.add_subparsers(dest='cmd')

    sp = sub.add_parser('print', help='Print an image file')
    sp.add_argument('image', help='Image file (JPEG/PNG/etc.)')
    sp.add_argument('--copies', type=int, default=1)

    sp2 = sub.add_parser('status', help='Read printer status')

    sp3 = sub.add_parser('replay', help='Re-send captured JPEG from btsnoop')
    sp3.add_argument('jpeg', nargs='?',
                     default='/home/ryan/Projects/kodak_p210_hacking/captured_print.jpg')

    args = parser.parse_args()
    if args.cmd == 'print':
        asyncio.run(_cli_print(args))
    elif args.cmd == 'status':
        asyncio.run(_cli_status(args))
    elif args.cmd == 'replay':
        asyncio.run(_cli_replay(args))
    else:
        parser.print_help()
