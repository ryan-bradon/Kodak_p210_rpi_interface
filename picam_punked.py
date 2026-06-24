#!/usr/bin/env python3
"""
picam_punked.py — Live camera viewfinder with 18 artistic filters.

Effects are imported from KodakP210_punked.py (must be in the same directory).
Processing runs in a background thread so the camera never stalls.

Usage:
    python3 picam_punked.py [--effect EFFECT] [--craze N] [--size WxH]
                            [--hflip] [--vflip] [--qt-preview] [--no-preview]
                            [--brightness N] [--contrast N] [--saturation N]
                            [--sharpness N] [--ev N] [--gain N] [--awb MODE]

Keys (no Enter needed):
    < / >            Previous / next effect
    [ / ]            Craze −0.05 / +0.05
    Space            Save PNG  (image_<effect>_<n>.png)

Typed commands (press Enter):
    next  /  n               Cycle to next effect
    prev  /  p               Cycle to previous effect
    <effect_name>            Switch directly  (e.g.  neon)
    <0-17>                   Switch by index number
    off                      Raw preview — no effect
    craze <0.0-1.0>          Set effect intensity  (e.g.  craze 0.9)
    list                     Print all effects + descriptions
    snap  [filename.jpg]     Save current processed frame to JPEG
    fps                      Show processing frame rate
    quit  /  q               Exit
"""

import argparse
import queue
import select
import sys
import termios
import threading
import time
import tty
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

try:
    from picamera2 import Picamera2, MappedArray, Preview
    from libcamera import Transform
except ImportError:
    sys.exit("picamera2 not found — install: sudo apt install python3-picamera2")

sys.path.insert(0, str(Path(__file__).parent))
from KodakP210_punked import EFFECTS

EFFECT_NAMES = list(EFFECTS.keys())
CRAZE_STEP   = 0.05

# ── Shared state ──────────────────────────────────────────────────────────────
_lock        = threading.Lock()
_current_idx = -1          # -1 = off (raw preview)
_craze       = 0.5
_display_arr = None        # latest processed frame (H×W×3 uint8 RGB)
_snap_path   = None        # set by command loop, cleared by worker
_fps_count   = 0
_fps_ts      = time.monotonic()
_fps_val     = 0.0
_running     = True
# True  → XRGB8888 (4-channel, required by QTGL — X byte read as alpha by Qt
#                   software renderer, causing transparent/black frames)
# False → RGB888   (3-channel, used for --qt-preview and --no-preview)
_use_xrgb    = True

_work_q = queue.Queue(maxsize=1)


# ── Effect worker (background thread) ─────────────────────────────────────────

def _worker():
    global _display_arr, _snap_path, _fps_count, _fps_ts, _fps_val

    while _running:
        try:
            raw = _work_q.get(timeout=0.3)
        except queue.Empty:
            continue

        with _lock:
            idx   = _current_idx
            craze = _craze
            snap  = _snap_path
            _snap_path = None

        if idx < 0 and snap is None:
            continue

        img = Image.fromarray(raw, 'RGB')

        if idx >= 0:
            fn, _ = EFFECTS[EFFECT_NAMES[idx]]
            try:
                img = fn(img, craze=craze)
            except Exception as exc:
                print(f"\n[effect error] {EFFECT_NAMES[idx]}: {exc}")

        if snap:
            try:
                fmt    = 'PNG' if Path(snap).suffix.lower() == '.png' else 'JPEG'
                kwargs = {} if fmt == 'PNG' else {'quality': 90}
                img.save(snap, fmt, **kwargs)
                print(f"\n[snap] saved → {snap}")
            except Exception as exc:
                print(f"\n[snap error] {exc}")

        if idx >= 0:
            arr = np.array(img, dtype=np.uint8)
            with _lock:
                _display_arr = arr
                _fps_count  += 1
                now = time.monotonic()
                if now - _fps_ts >= 1.0:
                    _fps_val   = _fps_count / (now - _fps_ts)
                    _fps_count = 0
                    _fps_ts    = now


# ── Camera post-callback ──────────────────────────────────────────────────────

def _post_callback(request):
    with MappedArray(request, "main") as m:
        if _use_xrgb:
            # XRGB8888 on little-endian ARM: byte 0=B 1=G 2=R 3=X
            raw_rgb = np.ascontiguousarray(m.array[:, :, 2::-1])
        else:
            # RGB888: straight 3-channel copy
            raw_rgb = m.array.copy()

        with _lock:
            idx   = _current_idx
            disp  = _display_arr if idx >= 0 else None
            fps   = _fps_val
            craze = _craze

        if disp is not None:
            rows = min(m.array.shape[0], disp.shape[0])
            cols = min(m.array.shape[1], disp.shape[1])
            if _use_xrgb:
                m.array[:rows, :cols, :3] = disp[:rows, :cols, ::-1]  # RGB→BGR
            else:
                m.array[:rows, :cols] = disp[:rows, :cols]

        _draw_osd(m.array, idx, fps, craze)

        try:
            _work_q.put_nowait(raw_rgb)
        except queue.Full:
            pass


def _draw_osd(arr: np.ndarray, idx: int, fps: float, craze: float) -> None:
    name  = EFFECT_NAMES[idx] if idx >= 0 else "off"
    label = f"{name}  craze={craze:.2f}"
    if fps > 0:
        label += f"  {fps:.1f} fps"
    if _use_xrgb:
        rgb = np.ascontiguousarray(arr[:, :, 2::-1])
        img = Image.fromarray(rgb, 'RGB')
    else:
        img = Image.fromarray(arr, 'RGB')
    draw = ImageDraw.Draw(img)
    draw.text((9, 9), label, fill=(0,   0,   0  ))
    draw.text((8, 8), label, fill=(255, 240, 50 ))
    if _use_xrgb:
        arr[:, :, :3] = np.array(img)[:, :, ::-1]
    else:
        arr[:, :] = np.array(img)


# ── Command handler (called from both typed-line and key paths) ───────────────

def _handle_command(line: str) -> bool:
    """Process one text command. Returns False to signal quit."""
    global _current_idx, _craze, _snap_path, _running

    tok = line.strip().lower().split()
    if not tok:
        return True
    cmd = tok[0]

    if cmd in ('q', 'quit', 'exit'):
        _running = False
        return False

    elif cmd in ('n', 'next'):
        with _lock:
            _current_idx = (_current_idx + 1) % len(EFFECT_NAMES)
            name = EFFECT_NAMES[_current_idx]
        print(f"  → {name}")

    elif cmd in ('p', 'prev'):
        with _lock:
            _current_idx = (_current_idx - 1) % len(EFFECT_NAMES)
            name = EFFECT_NAMES[_current_idx]
        print(f"  → {name}")

    elif cmd == 'off':
        with _lock:
            _current_idx = -1
        print("  → off (raw preview)")

    elif cmd == 'craze':
        if len(tok) < 2:
            with _lock:
                c = _craze
            print(f"  craze = {c:.2f}  (0.0=subtle … 1.0=extreme)")
        else:
            try:
                val = max(0.0, min(1.0, float(tok[1])))
                with _lock:
                    _craze = val
                print(f"  craze → {val:.2f}")
            except ValueError:
                print(f"  bad value: {tok[1]!r}  (use 0.0 … 1.0)")

    elif cmd == 'list':
        print()
        with _lock:
            cur = _current_idx
            c   = _craze
        for i, n in enumerate(EFFECT_NAMES):
            mark = '*' if i == cur else ' '
            _, desc = EFFECTS[n]
            print(f"  {mark} {i:2d}  {n:<16}  {desc}")
        print(f"\n  craze = {c:.2f}\n")

    elif cmd == 'snap':
        path = tok[1] if len(tok) > 1 else f"snap_{int(time.time())}.jpg"
        with _lock:
            _snap_path = path
        print(f"  snap queued → {path}")

    elif cmd == 'fps':
        with _lock:
            fps = _fps_val
        print(f"  {fps:.2f} fps")

    elif cmd in EFFECTS:
        with _lock:
            _current_idx = EFFECT_NAMES.index(cmd)
        print(f"  → {cmd}")

    elif cmd.isdigit() and 0 <= int(cmd) < len(EFFECT_NAMES):
        with _lock:
            _current_idx = int(cmd)
            name = EFFECT_NAMES[_current_idx]
        print(f"  → {name}")

    else:
        print(f"  ? {cmd!r} — type 'list' to see all effects")

    return True


# ── Terminal input loop (main thread) ─────────────────────────────────────────

def _commands():
    global _current_idx, _craze, _running

    print(f"\n  Effects ({len(EFFECT_NAMES)}): {' '.join(EFFECT_NAMES)}")
    print("  Keys (instant):  < >  cycle effects    [ ]  craze ±0.05    Space  save PNG")
    print("  Commands + Enter: next  prev  <effect>  off  craze <0-1>  "
          "list  snap [file]  fps  quit\n")

    buf          = ''
    snap_counter = 0

    def _redraw(msg: str) -> None:
        """Print an action message then redraw the prompt + current buffer."""
        print(f"\r\033[K  {msg}")
        print(f"\r> {buf}", end='', flush=True)

    fd  = sys.stdin.fileno()
    old = termios.tcgetattr(fd)

    try:
        tty.setcbreak(fd)
        print("> ", end='', flush=True)

        while _running:
            ready, _, _ = select.select([sys.stdin], [], [], 0.1)
            if not ready:
                continue

            ch = sys.stdin.read(1)

            # ── Immediate key bindings ────────────────────────────────────
            if ch == '>':
                with _lock:
                    _current_idx = (_current_idx + 1) % len(EFFECT_NAMES)
                    name, c = EFFECT_NAMES[_current_idx], _craze
                _redraw(f"→ {name}  craze={c:.2f}")

            elif ch == '<':
                with _lock:
                    _current_idx = (_current_idx - 1) % len(EFFECT_NAMES)
                    name, c = EFFECT_NAMES[_current_idx], _craze
                _redraw(f"→ {name}  craze={c:.2f}")

            elif ch == ']':
                with _lock:
                    _craze = min(1.0, round(_craze + CRAZE_STEP, 2))
                    c    = _craze
                    name = EFFECT_NAMES[_current_idx] if _current_idx >= 0 else 'off'
                _redraw(f"craze → {c:.2f}  ({name})")

            elif ch == '[':
                with _lock:
                    _craze = max(0.0, round(_craze - CRAZE_STEP, 2))
                    c    = _craze
                    name = EFFECT_NAMES[_current_idx] if _current_idx >= 0 else 'off'
                _redraw(f"craze → {c:.2f}  ({name})")

            elif ch == ' ':
                with _lock:
                    effect_name = EFFECT_NAMES[_current_idx] if _current_idx >= 0 else 'normal'
                snap_counter += 1
                path = f"image_{effect_name}_{snap_counter}.png"
                while Path(path).exists():
                    snap_counter += 1
                    path = f"image_{effect_name}_{snap_counter}.png"
                with _lock:
                    _snap_path = path
                _redraw(f"snap → {path}")

            # ── Line editing ──────────────────────────────────────────────
            elif ch in ('\n', '\r'):
                print()
                if not _handle_command(buf):
                    break
                buf = ''
                print("> ", end='', flush=True)

            elif ch in ('\x7f', '\x08'):   # DEL / backspace
                if buf:
                    buf = buf[:-1]
                    print(f"\r\033[K> {buf}", end='', flush=True)

            elif ch == '\x03':             # Ctrl+C
                print()
                break

            elif ch == '\x04':             # Ctrl+D / EOF
                print()
                break

            elif ch.isprintable():
                buf += ch
                print(ch, end='', flush=True)

    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        _running = False


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    global _current_idx, _craze

    ap = argparse.ArgumentParser(
        description='Live camera viewfinder with 18 artistic filters',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Effects: " + "  ".join(EFFECT_NAMES),
    )
    ap.add_argument('--effect', choices=EFFECT_NAMES, metavar='EFFECT',
                    help='Starting effect (default: off/raw)')
    ap.add_argument('--craze', type=float, default=0.5, metavar='N',
                    help='Effect intensity 0.0=subtle … 1.0=extreme (default 0.5)')
    ap.add_argument('--size', default='640x480', metavar='WxH',
                    help='Preview + processing resolution (default: 640x480)')
    ap.add_argument('--hflip',       action='store_true', help='Horizontal flip')
    ap.add_argument('--vflip',       action='store_true', help='Vertical flip')
    # Preview type
    ap.add_argument('--qt-preview',  action='store_true', dest='qt_preview',
                    help='Qt software preview instead of QTGL (no OpenGL required)')
    ap.add_argument('--no-preview',  action='store_true', dest='no_preview',
                    help='Headless — no preview window (useful over SSH)')
    # Camera image controls (mirror rpicam-apps flag names)
    ap.add_argument('--brightness',  type=float, default=None, metavar='N',
                    help='Brightness -1.0…1.0 (libcamera default 0.0)')
    ap.add_argument('--contrast',    type=float, default=None, metavar='N',
                    help='Contrast 0.0…32.0 (libcamera default 1.0)')
    ap.add_argument('--saturation',  type=float, default=None, metavar='N',
                    help='Saturation 0.0…32.0 (libcamera default 1.0)')
    ap.add_argument('--sharpness',   type=float, default=None, metavar='N',
                    help='Sharpness 0.0…16.0 (libcamera default 1.0)')
    ap.add_argument('--ev',          type=float, default=None, metavar='N',
                    help='Exposure value compensation -8.0…8.0 (default 0.0)')
    ap.add_argument('--gain',        type=float, default=None, metavar='N',
                    help='Analogue gain (1.0 = no extra gain)')
    ap.add_argument('--awb',         default=None, metavar='MODE',
                    choices=['auto', 'incandescent', 'tungsten', 'fluorescent',
                             'indoor', 'daylight', 'cloudy'],
                    help='Auto white balance mode')
    args = ap.parse_args()

    try:
        W, H = (int(v) for v in args.size.lower().split('x'))
    except ValueError:
        sys.exit(f"Bad --size: {args.size!r}  (expected WxH, e.g. 1280x720)")

    if args.effect:
        _current_idx = EFFECT_NAMES.index(args.effect)
    _craze = max(0.0, min(1.0, args.craze))

    # AWB mode name → libcamera integer (enum order matches libcamera spec)
    _AWB = {'auto': 0, 'incandescent': 1, 'tungsten': 2, 'fluorescent': 3,
            'indoor': 4, 'daylight': 5, 'cloudy': 6}

    # Collect any camera controls the user passed
    cam_controls: dict = {}
    if args.brightness is not None: cam_controls['Brightness']    = args.brightness
    if args.contrast   is not None: cam_controls['Contrast']      = args.contrast
    if args.saturation is not None: cam_controls['Saturation']    = args.saturation
    if args.sharpness  is not None: cam_controls['Sharpness']     = args.sharpness
    if args.ev         is not None: cam_controls['ExposureValue'] = args.ev
    if args.gain       is not None: cam_controls['AnalogueGain']  = args.gain
    if args.awb        is not None: cam_controls['AwbMode']       = _AWB[args.awb]

    # XRGB8888 is required by QTGL (OpenGL textures need 4-byte alignment).
    # Qt software renderer (Preview.QT) and headless mode use plain RGB888 —
    # Qt interprets the X byte of XRGB8888 as alpha, causing a transparent frame.
    global _use_xrgb
    _use_xrgb = not args.qt_preview and not args.no_preview
    fmt = "XRGB8888" if _use_xrgb else "RGB888"

    picam2 = Picamera2()
    cfg = picam2.create_preview_configuration(
        main={"size": (W, H), "format": fmt},
        transform=Transform(hflip=int(args.hflip), vflip=int(args.vflip)),
    )
    picam2.configure(cfg)
    picam2.post_callback = _post_callback

    threading.Thread(target=_worker, daemon=True).start()

    if not args.no_preview:
        preview_type = Preview.QT if args.qt_preview else Preview.QTGL
        picam2.start_preview(preview_type)

    picam2.start()
    if cam_controls:
        picam2.set_controls(cam_controls)

    print(f"[picam_punked] {W}x{H}  camera started"
          + (f"  effect={args.effect}  craze={_craze:.2f}" if args.effect
             else "  effect=off")
          + (f"  awb={args.awb}" if args.awb else "")
          + (f"  ev={args.ev:+.1f}" if args.ev is not None else ""))

    try:
        _commands()
    finally:
        try:
            picam2.stop_preview()
        except Exception:
            pass
        picam2.stop()
        picam2.close()
        print("Camera closed.")


if __name__ == '__main__':
    main()
