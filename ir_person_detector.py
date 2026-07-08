#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from python_env_bootstrap import bootstrap_user_site
from rknn_runtime_config import resolve_rknn_core_mask

bootstrap_user_site()
from rknnlite.api import RKNNLite


ROOT = Path(__file__).resolve().parent
YOLO_PY_DIR = ROOT / "rknn_yolov5_demo" / "python"
MODEL_PATH = ROOT / "rknn_yolov5_demo" / "model" / "yolov5.rknn"
DEFAULT_DEVICE = "/dev/video23"
WINDOW_TITLE = "IR Person Detector"
PERSON_CLASS_ID = 0

ANCHORS = [
    [[10, 13], [16, 30], [33, 23]],
    [[30, 61], [62, 45], [59, 119]],
    [[116, 90], [156, 198], [373, 326]],
]

sys.path.append(str(YOLO_PY_DIR))
from yolov5 import CLASSES, post_process  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Infrared person detection baseline")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="video device path")
    parser.add_argument("--model", default=str(MODEL_PATH), help="RKNN model path")
    parser.add_argument("--width", type=int, default=512, help="capture width")
    parser.add_argument("--height", type=int, default=200, help="capture height")
    parser.add_argument("--score", type=float, default=0.35, help="minimum person score")
    parser.add_argument(
        "--display",
        choices=["color", "gray", "raw"],
        default="color",
        help="display mode",
    )
    return parser.parse_args()


def letterbox(im: np.ndarray, new_shape=(640, 640), color=(0, 0, 0)):
    shape = im.shape[:2]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    ratio = r
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, ratio, (dw, dh)


def build_ir_views(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """从红外图构造增强后的灰度图和伪彩色图。"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    color = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
    return frame, gray, color


def preprocess_for_model(frame: np.ndarray) -> np.ndarray:
    """给可见光 YOLO 一个更接近自然图像分布的红外输入。"""
    _, _, pseudo_color = build_ir_views(frame)
    rgb = cv2.cvtColor(pseudo_color, cv2.COLOR_BGR2RGB)
    pad_img, _, _ = letterbox(rgb, new_shape=(640, 640))
    return np.expand_dims(pad_img, 0)


def postprocess_boxes(frame: np.ndarray, outputs):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    _, ratio, (dw, dh) = letterbox(rgb, new_shape=(640, 640))
    boxes, classes, scores = post_process(outputs, ANCHORS)
    if boxes is None or len(boxes) == 0:
        return [], [], []

    draw_boxes = boxes.copy()
    draw_boxes[:, [0, 2]] = (draw_boxes[:, [0, 2]] - dw) / ratio
    draw_boxes[:, [1, 3]] = (draw_boxes[:, [1, 3]] - dh) / ratio
    return draw_boxes, classes, scores


def filter_persons(boxes, classes, scores, score_threshold: float):
    persons = []
    for box, cl, score in zip(boxes, classes, scores):
        if int(cl) != PERSON_CLASS_ID or float(score) < score_threshold:
            continue
        persons.append((box, float(score)))
    return persons


def render_display(frame: np.ndarray, display_mode: str, persons, fps: float) -> np.ndarray:
    raw, gray, color = build_ir_views(frame)
    if display_mode == "gray":
        display = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        mode_text = "GRAY: brighter = hotter"
    elif display_mode == "raw":
        display = raw.copy()
        mode_text = "RAW camera view"
    else:
        display = color.copy()
        mode_text = "PSEUDO COLOR: yellow/white = hotter"

    for box, score in persons:
        top, left, right, bottom = map(int, box)
        cv2.rectangle(display, (top, left), (right, bottom), (0, 255, 0), 2)
        cv2.putText(
            display,
            f"person {score:.2f}",
            (top, max(18, left - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

    status = f"mode=infrared  fps={fps:.1f}"
    cv2.putText(display, status, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(display, mode_text, (10, display.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
    return display


def init_model(model_path: str) -> RKNNLite:
    rknn = RKNNLite()
    if rknn.load_rknn(model_path) != 0:
        raise RuntimeError(f"加载模型失败: {model_path}")
    core_mask, core_mask_name = resolve_rknn_core_mask(RKNNLite)
    print(f"--> RKNN NPU core mask: {core_mask_name} ({core_mask})")
    if rknn.init_runtime(core_mask=core_mask) != 0:
        raise RuntimeError("初始化 NPU 失败")
    return rknn


def main() -> int:
    args = parse_args()
    print("=" * 60)
    print("IR person detector baseline")
    print(f"device: {args.device}")
    print(f"model: {args.model}")
    print(f"display: {args.display}")
    print(f"score threshold: {args.score}")
    print("note: this is a visible-light YOLO baseline with IR preprocessing")
    print("keys: q=quit, c=color, g=gray, r=raw")
    print("=" * 60)

    rknn = init_model(args.model)
    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f"无法打开摄像头: {args.device}")
        rknn.release()
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    display_mode = args.display

    try:
        while True:
            start_time = time.time()
            ok, frame = cap.read()
            if not ok or frame is None:
                print("读取摄像头画面失败")
                break

            input_data = preprocess_for_model(frame)
            outputs = rknn.inference(inputs=[input_data])
            boxes, classes, scores = postprocess_boxes(frame, outputs)
            persons = filter_persons(boxes, classes, scores, args.score)

            if persons:
                for box, score in persons:
                    xmin, ymin, xmax, ymax = map(int, box)
                    print(
                        f"[IR person] score={score:.2f} "
                        f"box=({xmin},{ymin})-({xmax},{ymax})"
                    )

            fps = 1.0 / max(time.time() - start_time, 1e-6)
            display = render_display(frame, display_mode, persons, fps)
            cv2.imshow(WINDOW_TITLE, display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                display_mode = "color"
            if key == ord("g"):
                display_mode = "gray"
            if key == ord("r"):
                display_mode = "raw"
    finally:
        cap.release()
        cv2.destroyAllWindows()
        rknn.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
