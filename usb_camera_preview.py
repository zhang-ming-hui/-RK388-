#!/usr/bin/env python3

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np


DEFAULT_DEVICE = "/dev/video21"
WINDOW_TITLE = "USB Camera Preview"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="USB camera preview")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="video device path")
    parser.add_argument("--width", type=int, default=800, help="capture width")
    parser.add_argument("--height", type=int, default=600, help="capture height")
    parser.add_argument("--save-dir", default="captures", help="directory for saved frames")
    return parser.parse_args()


def save_frame(frame, save_dir: Path) -> Path:
    save_dir.mkdir(parents=True, exist_ok=True)
    filename = time.strftime("visible_%Y%m%d_%H%M%S.png")
    path = save_dir / filename
    cv2.imwrite(str(path), frame)
    return path


def normalize_gray(frame: np.ndarray) -> tuple[np.ndarray, int, int]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    min_val = int(gray.min())
    max_val = int(gray.max())
    if max_val == min_val:
        normalized = gray.copy()
    else:
        normalized = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    return normalized, min_val, max_val


def make_legend(height: int) -> np.ndarray:
    gradient = np.linspace(255, 0, height, dtype=np.uint8).reshape(height, 1)
    gradient = np.repeat(gradient, 24, axis=1)
    return cv2.applyColorMap(gradient, cv2.COLORMAP_INFERNO)


def annotate_display(display: np.ndarray, min_val: int, max_val: int, mode: str) -> np.ndarray:
    canvas = cv2.copyMakeBorder(display, 0, 0, 0, 120, cv2.BORDER_CONSTANT, value=(20, 20, 20))
    height = display.shape[0]
    legend = make_legend(height)
    x0 = display.shape[1] + 18
    x1 = x0 + legend.shape[1]
    canvas[:, x0:x1] = legend

    cv2.putText(canvas, "HOT", (x0 - 2, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1)
    cv2.putText(canvas, "COLD", (x0 - 5, height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1)
    cv2.putText(canvas, f"max:{max_val:3d}", (display.shape[1] + 52, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1)
    cv2.putText(canvas, f"min:{min_val:3d}", (display.shape[1] + 52, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1)

    mode_label = {
        "color": "Pseudo color: bright yellow/white = hotter",
        "gray": "Gray: brighter = hotter",
        "raw": "Raw camera view",
    }[mode]
    cv2.putText(canvas, mode_label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1)
    return canvas


def main() -> int:
    args = parse_args()
    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f"Failed to open camera: {args.device}")
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    view_mode = "color"
    save_dir = Path(args.save_dir)

    print("=" * 60)
    print("USB camera preview")
    print(f"device: {args.device}")
    print(f"resolution: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    print("keys: q=quit, s=save, c=pseudo color, g=gray, r=raw")
    print("pseudo color mapping: yellow/white = hotter, purple/black = colder")
    print("=" * 60)

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            print("Failed to read frame")
            break

        normalized_gray, min_val, max_val = normalize_gray(frame)
        if view_mode == "color":
            display = cv2.applyColorMap(normalized_gray, cv2.COLORMAP_INFERNO)
        elif view_mode == "gray":
            display = cv2.cvtColor(normalized_gray, cv2.COLOR_GRAY2BGR)
        else:
            display = frame

        display = annotate_display(display, min_val, max_val, view_mode)
        cv2.imshow(WINDOW_TITLE, display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        if key == ord("s"):
            path = save_frame(display, save_dir)
            print(f"saved: {path}")
        if key == ord("g"):
            view_mode = "gray"
            print("view_mode=gray")
        if key == ord("c"):
            view_mode = "color"
            print("view_mode=color")
        if key == ord("r"):
            view_mode = "raw"
            print("view_mode=raw")

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
