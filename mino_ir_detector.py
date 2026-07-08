#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Mino thermal camera detector integration helpers."""

from __future__ import annotations

import argparse
import os
import signal
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from python_env_bootstrap import bootstrap_user_site
from rknn_runtime_config import resolve_rknn_core_mask

bootstrap_user_site()
from rknnlite.api import RKNNLite  # noqa: E402


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = ROOT / "Mino_Python_Deploy" / "best_fp.rknn"
DEFAULT_DEVICE = os.getenv("HELMEET_IR_CAMERA_DEV", "/dev/video23")
CLASSES = ("arm", "head", "leg", "person")
CLASS_COLORS = {
    0: (0, 255, 255),
    1: (255, 0, 0),
    2: (0, 255, 0),
    3: (0, 0, 255),
}
PERSON_CLASS_IDS = {3}
BODY_PART_CLASS_IDS = {0, 1, 2}
OBJ_THRESH = 0.25
NMS_THRESH = 0.45
CONF_EPS = 1e-8
IMG_SIZE = (640, 640)
INPUT_FORMAT = "nhwc"
MINO17_FRAME_WIDTH = 512
MINO17_FRAME_HEIGHT = 200
MINO17_YUV_X0 = 256
MINO17_YUV_WIDTH = 256
MINO17_YUV_HEIGHT = 192
DISPLAY_SIZE = (640, 480)
WINDOW_NAME = "Mino Thermal Detector"
WINDOW_CLOSED_MESSAGE = "识别窗口已关闭，停止红外识别任务。"
CLOSE_BUTTON_SIZE = 96
CLOSE_BUTTON_MARGIN = 14
STOP_REQUESTED = False


@dataclass(frozen=True)
class DetectionDiagnostics:
    output_shape: tuple[int, ...]
    score_max: float
    confidence_max: float
    confidence_nonzero: int

    @property
    def confidence_all_zero(self) -> bool:
        return self.confidence_max <= CONF_EPS and self.confidence_nonzero == 0


@dataclass(frozen=True)
class MinoDetection:
    box: np.ndarray
    score: float
    class_id: int
    label: str


def boxes_overlap(box_a: np.ndarray, box_b: np.ndarray) -> bool:
    left = max(float(box_a[0]), float(box_b[0]))
    top = max(float(box_a[1]), float(box_b[1]))
    right = min(float(box_a[2]), float(box_b[2]))
    bottom = min(float(box_a[3]), float(box_b[3]))
    return right > left and bottom > top


def nms_boxes(boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
    x = boxes[:, 0]
    y = boxes[:, 1]
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    areas = w * h
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x[i], x[order[1:]])
        yy1 = np.maximum(y[i], y[order[1:]])
        xx2 = np.minimum(x[i] + w[i], x[order[1:]] + w[order[1:]])
        yy2 = np.minimum(y[i] + h[i], y[order[1:]] + h[order[1:]])

        w1 = np.maximum(0.0, xx2 - xx1 + 0.00001)
        h1 = np.maximum(0.0, yy2 - yy1 + 0.00001)
        inter = w1 * h1
        overlap = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(overlap <= NMS_THRESH)[0]
        order = order[inds + 1]
    return np.array(keep)


def _normalize_model_output(outputs):
    out = np.asarray(outputs[0])
    if out.ndim == 3 and out.shape[-1] == 9:
        return out.reshape(-1, 9), tuple(out.shape)
    if out.ndim == 3 and out.shape[1] == 9:
        return np.transpose(out, (0, 2, 1)).reshape(-1, 9), tuple(out.shape)
    if out.size % 9 != 0:
        raise ValueError(f"Unsupported model output shape: {out.shape}")
    return out.reshape(-1, 9), tuple(out.shape)


def post_process(outputs, obj_thresh: float = OBJ_THRESH):
    out, output_shape = _normalize_model_output(outputs)

    boxes = out[:, :4]
    obj_conf = out[:, 4]
    cls_conf = out[:, 5:]

    x1 = boxes[:, 0] - boxes[:, 2] / 2
    y1 = boxes[:, 1] - boxes[:, 3] / 2
    x2 = boxes[:, 0] + boxes[:, 2] / 2
    y2 = boxes[:, 1] + boxes[:, 3] / 2
    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=-1)

    scores = obj_conf[:, None] * cls_conf
    classes = np.argmax(scores, axis=-1)
    max_scores = np.max(scores, axis=-1)
    confidence_values = out[:, 4:]
    diagnostics = DetectionDiagnostics(
        output_shape=output_shape,
        score_max=float(np.max(max_scores)) if max_scores.size else 0.0,
        confidence_max=float(np.max(confidence_values)) if confidence_values.size else 0.0,
        confidence_nonzero=int(np.count_nonzero(confidence_values)),
    )

    mask = max_scores >= obj_thresh
    boxes_xyxy = boxes_xyxy[mask]
    max_scores = max_scores[mask]
    classes = classes[mask]

    if len(boxes_xyxy) == 0:
        return None, None, None, diagnostics

    keep = nms_boxes(boxes_xyxy, max_scores)
    if len(keep) == 0:
        return None, None, None, diagnostics

    return boxes_xyxy[keep], classes[keep], max_scores[keep], diagnostics


def split_ir_detections(detections: list[MinoDetection]):
    persons = [detection for detection in detections if detection.class_id in PERSON_CLASS_IDS]
    body_parts = [detection for detection in detections if detection.class_id in BODY_PART_CLASS_IDS]
    isolated_body_parts = []
    for detection in body_parts:
        if not any(boxes_overlap(detection.box, person.box) for person in persons):
            isolated_body_parts.append(detection)
    return persons, body_parts, isolated_body_parts


def crop_thermal_view(frame_raw: np.ndarray) -> np.ndarray:
    """Extract the Mino17 right-half thermal image from the combined frame."""
    height, width = frame_raw.shape[:2]
    if width >= MINO17_FRAME_WIDTH and height >= MINO17_YUV_HEIGHT:
        yuv_x1 = MINO17_YUV_X0 + MINO17_YUV_WIDTH
        return frame_raw[0:MINO17_YUV_HEIGHT, MINO17_YUV_X0:yuv_x1]
    raise ValueError(
        f"Mino17 frame is too small or not a Mino17 stream: got {width}x{height}, "
        f"need at least {MINO17_FRAME_WIDTH}x{MINO17_YUV_HEIGHT} combined frame"
    )


def letterbox(im: np.ndarray, new_shape=IMG_SIZE, pad_color=(0, 0, 0)):
    shape = im.shape[:2]
    ratio = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * ratio)), int(round(shape[0] * ratio))
    dw = (new_shape[1] - new_unpad[0]) / 2
    dh = (new_shape[0] - new_unpad[1]) / 2

    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_color)
    return im, ratio, (dw, dh)


def build_model_input(frame_raw: np.ndarray):
    thermal_view = crop_thermal_view(frame_raw)
    padded, ratio, (dw, dh) = letterbox(thermal_view.copy(), new_shape=IMG_SIZE)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    return thermal_view, np.expand_dims(rgb, 0), ratio, dw, dh


def scale_boxes_to_thermal_view(boxes: np.ndarray, ratio: float, dw: float, dh: float, shape) -> np.ndarray:
    scaled = boxes.copy()
    scaled[:, [0, 2]] = (scaled[:, [0, 2]] - dw) / ratio
    scaled[:, [1, 3]] = (scaled[:, [1, 3]] - dh) / ratio
    scaled[:, [0, 2]] = np.clip(scaled[:, [0, 2]], 0, shape[1])
    scaled[:, [1, 3]] = np.clip(scaled[:, [1, 3]], 0, shape[0])
    return scaled


def draw_detections(image: np.ndarray, detections: list[MinoDetection], fps: float) -> np.ndarray:
    display = image.copy()
    persons, _body_parts, isolated_body_parts = split_ir_detections(detections)
    display_detections = persons + isolated_body_parts
    for detection in display_detections:
        left, top, right, bottom = [int(v) for v in detection.box]
        color = CLASS_COLORS.get(detection.class_id, (255, 255, 255))
        cv2.rectangle(display, (left, top), (right, bottom), color, 2)
        cv2.putText(
            display,
            f"{detection.label} {detection.score:.2f}",
            (left, max(18, top - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    status = f"mode=infrared  fps={fps:.1f}"
    cv2.putText(display, status, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return cv2.resize(display, DISPLAY_SIZE, interpolation=cv2.INTER_NEAREST)


def filter_person_detections(detections: list[MinoDetection]):
    persons, _body_parts, _isolated_body_parts = split_ir_detections(detections)
    return [(detection.box, detection.score) for detection in persons]


def filter_limb_detections(detections: list[MinoDetection]):
    _persons, body_parts, _isolated_body_parts = split_ir_detections(detections)
    return [(detection.box, detection.score) for detection in body_parts]


def filter_isolated_limb_detections(detections: list[MinoDetection]):
    _persons, _body_parts, isolated_body_parts = split_ir_detections(detections)
    return [(detection.box, detection.score) for detection in isolated_body_parts]


class MinoThermalDetector:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH, obj_thresh: float = OBJ_THRESH):
        self.model_path = Path(model_path)
        self.obj_thresh = obj_thresh
        self.rknn = None
        self.warned_zero_confidence = False

    def start(self):
        if not self.model_path.exists():
            raise FileNotFoundError(f"热成像模型不存在: {self.model_path}")
        rknn = RKNNLite()
        if rknn.load_rknn(str(self.model_path)) != 0:
            raise RuntimeError(f"加载热成像模型失败: {self.model_path}")
        core_mask, core_mask_name = resolve_rknn_core_mask(RKNNLite)
        print(f"--> RKNN NPU core mask: {core_mask_name} ({core_mask})")
        if rknn.init_runtime(core_mask=core_mask) != 0:
            raise RuntimeError("初始化热成像 NPU 运行环境失败")
        self.rknn = rknn
        return self

    def detect(self, frame_raw: np.ndarray, fps: float = 0.0):
        if self.rknn is None:
            raise RuntimeError("热成像模型尚未初始化")

        thermal_view, input_data, ratio, dw, dh = build_model_input(frame_raw)
        outputs = self.rknn.inference(inputs=[input_data], data_format=INPUT_FORMAT)
        if outputs is None:
            raise RuntimeError("热成像模型推理失败")

        boxes, classes, scores, diagnostics = post_process(outputs, obj_thresh=self.obj_thresh)
        detections: list[MinoDetection] = []
        if boxes is not None:
            real_boxes = scale_boxes_to_thermal_view(boxes, ratio, dw, dh, thermal_view.shape)
            for box, class_id, score in zip(real_boxes, classes, scores):
                class_id = int(class_id)
                label = CLASSES[class_id] if 0 <= class_id < len(CLASSES) else str(class_id)
                detections.append(MinoDetection(box=box, score=float(score), class_id=class_id, label=label))

        if diagnostics.confidence_all_zero and not self.warned_zero_confidence:
            print(
                "⚠️ 热成像模型输出置信度全为 0。请检查当前模型是否为 FP 版本，"
                "或重新导出 raw YOLO heads 后在 Python 中解码。"
            )
            self.warned_zero_confidence = True

        display = draw_detections(thermal_view, detections, fps)
        return display, filter_person_detections(detections), detections, diagnostics

    def release(self):
        if self.rknn is not None:
            self.rknn.release()
            self.rknn = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mino thermal person detector")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="video device path or numeric camera id")
    parser.add_argument("--camera-id", type=int, default=None, help="numeric OpenCV camera id")
    parser.add_argument(
        "--model",
        "--model-path",
        "--model_path",
        dest="model_path",
        default=str(DEFAULT_MODEL_PATH),
        help="RKNN model path",
    )
    parser.add_argument("--width", type=int, default=512, help="capture width")
    parser.add_argument("--height", type=int, default=200, help="capture height")
    parser.add_argument("--score", "--obj-thresh", dest="score", type=float, default=OBJ_THRESH, help="minimum object confidence")
    parser.add_argument("--max-frames", type=int, default=0, help="stop after N frames, 0 means run forever")
    parser.add_argument("--headless", "--no-display", action="store_true", help="run without cv2.imshow")
    parser.add_argument("--save-output", default="", help="save the latest annotated frame to this path")
    parser.add_argument("--save-raw", default="", help="save the latest cropped raw frame to this path")
    return parser.parse_args()


def can_show_cv_window() -> bool:
    return bool(os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))


def _open_capture(device: str, camera_id: int | None, width: int, height: int):
    source = camera_id if camera_id is not None else device
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    cap = cv2.VideoCapture(source, cv2.CAP_V4L2 if isinstance(source, str) else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap, source


def prepare_display_window(headless: bool) -> None:
    if headless:
        return
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 960, 720)
    cv2.moveWindow(WINDOW_NAME, 40, 40)
    try:
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass


def keep_window_on_top(window_name: str = WINDOW_NAME) -> None:
    try:
        cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass


def display_window_closed(window_name: str) -> bool:
    try:
        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            return True
        autosize_prop = getattr(cv2, "WND_PROP_AUTOSIZE", None)
        if autosize_prop is not None and cv2.getWindowProperty(window_name, autosize_prop) < 0:
            return True
        return False
    except Exception:
        return True


def close_button_rect(image_shape) -> tuple[int, int, int, int]:
    height, width = image_shape[:2]
    size = min(CLOSE_BUTTON_SIZE, max(52, min(width, height) - 2 * CLOSE_BUTTON_MARGIN))
    x2 = width - CLOSE_BUTTON_MARGIN
    y1 = CLOSE_BUTTON_MARGIN
    x1 = max(CLOSE_BUTTON_MARGIN, x2 - size)
    y2 = min(height - CLOSE_BUTTON_MARGIN, y1 + size)
    return x1, y1, x2, y2


def point_in_close_button(x: int, y: int, image_shape) -> bool:
    x1, y1, x2, y2 = close_button_rect(image_shape)
    return x1 <= x <= x2 and y1 <= y <= y2


def draw_close_button(image: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = close_button_rect(image.shape)
    size = x2 - x1
    overlay = image.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 210), -1)
    cv2.addWeighted(overlay, 0.82, image, 0.18, 0, image)
    cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 255), 3)

    pad = max(20, int(size * 0.28))
    thickness = max(5, int(size * 0.09))
    cv2.line(image, (x1 + pad, y1 + pad), (x2 - pad, y2 - pad), (255, 255, 255), thickness)
    cv2.line(image, (x2 - pad, y1 + pad), (x1 + pad, y2 - pad), (255, 255, 255), thickness)
    return image


def on_window_mouse(event, x, y, _flags, state) -> None:
    if event == cv2.EVENT_LBUTTONDOWN and state.get("shape") is not None:
        if point_in_close_button(x, y, state["shape"]):
            state["requested"] = True


def install_close_button_mouse_callback(state, window_name: str = WINDOW_NAME) -> None:
    try:
        cv2.setMouseCallback(window_name, on_window_mouse, state)
    except Exception:
        pass


def force_exit_if_cleanup_hangs(delay_seconds: float = 1.0) -> None:
    try:
        parent_pid = os.getpid()
        child_pid = os.fork()
    except (AttributeError, OSError):
        return

    if child_pid == 0:
        try:
            time.sleep(delay_seconds)
            if os.getppid() == parent_pid:
                os.kill(parent_pid, signal.SIGKILL)
        finally:
            os._exit(0)


def exit_after_window_closed(message: str = WINDOW_CLOSED_MESSAGE) -> None:
    print(message, flush=True)
    force_exit_if_cleanup_hangs()
    raise SystemExit(0)


def request_stop(_signum, _frame) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = True


def install_signal_handlers() -> None:
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)


def main() -> int:
    install_signal_handlers()
    args = parse_args()
    if not args.headless and not can_show_cv_window():
        print("No DISPLAY/WAYLAND_DISPLAY found; running headless and skipping cv2.imshow.")
        args.headless = True

    print("=" * 60)
    print("Mino thermal detector")
    print(f"device: {args.camera_id if args.camera_id is not None else args.device}")
    print(f"model: {args.model_path}")
    print(f"resolution: {args.width}x{args.height}")
    print(f"score threshold: {args.score}")
    print(f"headless: {'on' if args.headless else 'off'}")
    print("=" * 60)

    detector = MinoThermalDetector(args.model_path, obj_thresh=args.score).start()
    cap = None
    try:
        cap, source = _open_capture(args.device, args.camera_id, args.width, args.height)
        if not cap.isOpened():
            print(f"Error: Could not open camera {source}")
            return 1

        prepare_display_window(args.headless)
        if not args.headless:
            close_button_state = {"shape": None, "requested": False}
            install_close_button_mouse_callback(close_button_state)
        frame_idx = 0
        window_has_been_shown = False
        while not STOP_REQUESTED:
            if not args.headless and window_has_been_shown and display_window_closed(WINDOW_NAME):
                exit_after_window_closed()

            start_time = time.time()
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Failed to grab frame.")
                break

            fps = 1.0 / max(time.time() - start_time, 1e-6)
            display, persons, detections, _diagnostics = detector.detect(frame, fps=fps)
            if detections:
                for detection in detections:
                    left, top, right, bottom = map(int, detection.box)
                    print(
                        f"frame {frame_idx}: {detection.label} {detection.score:.3f} "
                        f"@ ({left}, {top}, {right}, {bottom})"
                    )

            if args.save_raw:
                cv2.imwrite(args.save_raw, crop_thermal_view(frame))
            if args.save_output:
                cv2.imwrite(args.save_output, display)

            if not args.headless:
                display_frame = display.copy()
                draw_close_button(display_frame)
                close_button_state["shape"] = display_frame.shape
                cv2.imshow(WINDOW_NAME, display_frame)
                keep_window_on_top()
                window_has_been_shown = True
                key = cv2.waitKey(1) & 0xFF
                if close_button_state["requested"] or key == ord("q") or display_window_closed(WINDOW_NAME):
                    exit_after_window_closed()

            frame_idx += 1
            if args.max_frames > 0 and frame_idx >= args.max_frames:
                break
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        detector.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
