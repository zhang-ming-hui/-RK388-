#!/usr/bin/env python3
"""
ELF 2 火灾救援智能头盔集成入口
包含：视觉监控 + 语音识别 + 本地问答 + 温湿度上报
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import select
import subprocess
import sys
import tempfile
import threading
import time

import cv2
import numpy as np
from answer_dsl import load_answer_dsl
from audio_routing import (
    DEFAULT_BLUETOOTH_OUTPUT_SINK,
    DEFAULT_WIRED_ALSA_DEVICE,
    apply_pulse_audio_route,
    configure_audio_environment,
)
from gy30_sensor import read_gy30_lux
import gps_sensor
from helmet_agent import (
    AgentConfig,
    DEFAULT_LLM_MAX_TOKENS,
    DEFAULT_LLM_TIMEOUT_SECONDS,
    DEFAULT_MAX_VOICE_REPLY_CHARS,
    DEFAULT_VOICE_FALLBACK_REPLY,
    DEFAULT_VOICE_RESPONSE_POLICY,
    available_agent_providers,
    build_agent_client,
)
from python_env_bootstrap import bootstrap_user_site
from rknn_runtime_config import RKNN_CORE_MASK_ENV, resolve_rknn_core_mask

bootstrap_user_site()
ROOT = Path(__file__).resolve().parent
YOLO_PY_DIR = ROOT / "rknn_yolov5_demo" / "python"
STREAMING_ASR_DIR = ROOT / "streaming-zh-model"

for extra_path in (YOLO_PY_DIR, STREAMING_ASR_DIR):
    if str(extra_path) not in sys.path:
        sys.path.append(str(extra_path))

from ir_person_detector import ANCHORS
from mino_ir_detector import DEFAULT_MODEL_PATH as MINO_IR_MODEL_PATH
from mino_ir_detector import MINO17_YUV_HEIGHT
from mino_ir_detector import filter_isolated_limb_detections
from mino_ir_detector import MinoThermalDetector
from sender import DEVICE_ID, SEND_INTERVAL, read_sensor, send_data


VISION_MODEL_PATH = ROOT / "rknn_yolov5_demo" / "model" / "yolov5.rknn"
WARNING_AUDIO_FILE = ROOT / ".tts_cache" / "warning_alert.mp3"
WARNING_PERSON_CACHE_FILE = ROOT / ".tts_cache" / "warning_person_detected.mp3"
from yolov5 import CLASSES, post_process  # noqa: E402


SAMPLE_RATE = 16000
AUDIO_DEVICE = os.getenv("HELMEET_AUDIO_DEVICE", DEFAULT_WIRED_ALSA_DEVICE)
AUDIO_OUTPUT_SINK = os.getenv("HELMEET_AUDIO_OUTPUT_SINK", DEFAULT_BLUETOOTH_OUTPUT_SINK)
VOICE_ROLE = "zh-CN-XiaoxiaoNeural"
VOICE_RESPONSE_POLICY = DEFAULT_VOICE_RESPONSE_POLICY
MAX_VOICE_REPLY_CHARS = DEFAULT_MAX_VOICE_REPLY_CHARS
POST_TTS_COOLDOWN_SECONDS = float(os.getenv("HELMEET_POST_TTS_COOLDOWN_SECONDS", "0.8"))
VOICE_LLM_TIMEOUT_SECONDS = DEFAULT_LLM_TIMEOUT_SECONDS
VOICE_BUSY_RETRY_SECONDS = float(os.getenv("HELMEET_VOICE_BUSY_RETRY_SECONDS", "1.0"))
DEFAULT_LLM_PROVIDER = os.getenv("HELMEET_LLM_PROVIDER", "disabled").lower()
DEFAULT_LLM_API_URL = os.getenv("HELMEET_LLM_API_URL", "")
DEFAULT_LLM_API_KEY = os.getenv("HELMEET_LLM_API_KEY", "")
DEFAULT_LLM_MODEL = os.getenv("HELMEET_LLM_MODEL", "")
VOICE_FALLBACK_REPLY = DEFAULT_VOICE_FALLBACK_REPLY
DEFAULT_VOICE_MODE = os.getenv("HELMEET_VOICE_MODE", "rules").lower()
ASSISTANT_AWAKE_SECONDS = float(os.getenv("HELMEET_ASSISTANT_AWAKE_SECONDS", "15"))
SERVER_MESSAGE_WINDOW_SECONDS = float(os.getenv("HELMEET_SERVER_MESSAGE_WINDOW_SECONDS", "20"))
RESCUE_CONFIRM_TIMEOUT_SECONDS = float(os.getenv("HELMEET_RESCUE_CONFIRM_TIMEOUT_SECONDS", "10"))
SMOKE_STATUS_TEXT = os.getenv("HELMEET_SMOKE_STATUS_TEXT", "当前未接入烟雾传感器。")
FALL_DETECT_BIN = ROOT / "fall_detect"
ANSWER_DSL_PATH = Path(os.getenv("HELMEET_ANSWER_DSL", str(ROOT / "answer.dsl")))
TTS_CACHE_DIR = ROOT / ".tts_cache"
TTS_STATE_WAIT_SECONDS = 0.2
TTS_LOCK = threading.Lock()
LOW_LIGHT_LUX_THRESHOLD = float(os.getenv("HELMEET_LOW_LIGHT_LUX", "50"))
LIGHT_SENSOR_INTERVAL_SECONDS = float(os.getenv("HELMEET_LIGHT_SENSOR_INTERVAL_SECONDS", "1.0"))
LIGHT_SENSOR_RETRY_SECONDS = float(os.getenv("HELMEET_LIGHT_SENSOR_RETRY_SECONDS", "5.0"))
GPS_NO_DATA_TIMEOUT_SECONDS = float(os.getenv("HELMEET_GPS_NO_DATA_TIMEOUT_SECONDS", "8.0"))
GPS_RETRY_SECONDS = float(os.getenv("HELMEET_GPS_RETRY_SECONDS", "3.0"))

VISION_MODE_CHOICES = ("visible", "ir", "dual")
DEFAULT_VISION_MODE = os.getenv("HELMEET_VISION_MODE", "visible").lower()
VISIBLE_CAMERA_FALLBACK = "/dev/video21"
IR_CAMERA_FALLBACK = "/dev/video23"
DEFAULT_VISIBLE_CAMERA = os.getenv("HELMEET_VISIBLE_CAMERA_DEV", VISIBLE_CAMERA_FALLBACK)
DEFAULT_IR_CAMERA = os.getenv("HELMEET_IR_CAMERA_DEV", IR_CAMERA_FALLBACK)
DEFAULT_CAMERA_OVERRIDE = os.getenv("HELMEET_CAMERA_DEV")
DEFAULT_IR_DISPLAY = os.getenv("HELMEET_IR_DISPLAY", "color").lower()
DEFAULT_PERSON_SCORE = os.getenv("HELMEET_PERSON_SCORE")
DEFAULT_CAMERA_WIDTH = os.getenv("HELMEET_CAMERA_WIDTH")
DEFAULT_CAMERA_HEIGHT = os.getenv("HELMEET_CAMERA_HEIGHT")
DEFAULT_PERSON_ALERT_MODE = os.getenv("HELMEET_PERSON_ALERT_MODE", "off").lower()
DEFAULT_IR_MODEL_PATH = Path(os.getenv("HELMEET_IR_MODEL_PATH", str(MINO_IR_MODEL_PATH)))
PERSON_ENTER_FRAMES = max(1, int(os.getenv("HELMEET_PERSON_ENTER_FRAMES", "3")))
PERSON_EXIT_FRAMES = max(1, int(os.getenv("HELMEET_PERSON_EXIT_FRAMES", "20")))
SUSPECT_LIMB_ENTER_FRAMES = max(1, int(os.getenv("HELMEET_SUSPECT_LIMB_ENTER_FRAMES", "2")))
SUSPECT_LIMB_EXIT_FRAMES = max(1, int(os.getenv("HELMEET_SUSPECT_LIMB_EXIT_FRAMES", "10")))
VISIBLE_CAMERA_CANDIDATES = [
    DEFAULT_VISIBLE_CAMERA,
    "/dev/video21",
    "/dev/video0",
    "/dev/video10",
    "/dev/video11",
]
IR_CAMERA_CANDIDATES = [
    DEFAULT_IR_CAMERA,
    "/dev/video23",
]
VISIBLE_CAMERA_BLOCKLIST = {
    "/dev/video22",
    "/dev/video23",
    "/dev/video24",
}
IR_CAMERA_BLOCKLIST = {
    "/dev/video21",
    "/dev/video22",
    "/dev/video24",
    "/dev/video0",
    "/dev/video10",
    "/dev/video11",
}
SYS_VIDEO4LINUX_DIR = Path(os.getenv("HELMEET_VIDEO4LINUX_DIR", "/sys/class/video4linux"))
CAMERA_OPEN_ATTEMPTS = max(1, int(os.getenv("HELMEET_CAMERA_OPEN_ATTEMPTS", "3")))
CAMERA_OPEN_RETRY_DELAY_SECONDS = max(0.0, float(os.getenv("HELMEET_CAMERA_OPEN_RETRY_DELAY_SECONDS", "0.35")))
CAMERA_READ_ATTEMPTS = max(1, int(os.getenv("HELMEET_CAMERA_READ_ATTEMPTS", "8")))
CAMERA_READ_RETRY_DELAY_SECONDS = max(0.0, float(os.getenv("HELMEET_CAMERA_READ_RETRY_DELAY_SECONDS", "0.03")))
VISIBLE_NAME_HINTS = (
    "visible",
    "uvc",
    "usb",
    "webcam",
    "camera",
    "rgb",
    "color",
    "rkisp",
    "rkispp",
    "mipi",
    "csi",
)
IR_NAME_HINTS = (
    "infrared",
    "thermal",
    "therm",
    "ir",
    "mino",
)


def _visible_default_device() -> str:
    if DEFAULT_VISIBLE_CAMERA and DEFAULT_VISIBLE_CAMERA not in VISIBLE_CAMERA_BLOCKLIST:
        return DEFAULT_VISIBLE_CAMERA
    return VISIBLE_CAMERA_FALLBACK


def _ir_default_device() -> str:
    if DEFAULT_IR_CAMERA and DEFAULT_IR_CAMERA not in IR_CAMERA_BLOCKLIST:
        return DEFAULT_IR_CAMERA
    return IR_CAMERA_FALLBACK


def normalize_vision_mode(mode: str | None) -> str:
    return mode if mode in VISION_MODE_CHOICES else "visible"


def uses_visible_camera(vision_mode: str) -> bool:
    return vision_mode in {"visible", "dual"}


def uses_ir_camera(vision_mode: str) -> bool:
    return vision_mode in {"ir", "dual"}


class SharedState:
    def __init__(self, **initial):
        self._lock = threading.Lock()
        self._data = dict(initial)

    def update(self, **kwargs):
        with self._lock:
            self._data.update(kwargs)

    def snapshot(self):
        with self._lock:
            return dict(self._data)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ELF 2 头盔主控程序")
    parser.add_argument(
        "--vision-mode",
        choices=VISION_MODE_CHOICES,
        default=normalize_vision_mode(DEFAULT_VISION_MODE),
        help="视觉模式：可见光、红外或双路并排显示",
    )
    parser.add_argument("--camera-dev", default=DEFAULT_CAMERA_OVERRIDE, help="单路摄像头设备节点；dual 模式下兼容为可见光摄像头")
    parser.add_argument("--visible-camera-dev", default=None, help="dual 模式下的可见光摄像头设备节点")
    parser.add_argument("--ir-camera-dev", default=None, help="dual 模式下的红外摄像头设备节点")
    parser.add_argument("--camera-width", type=int, default=int(DEFAULT_CAMERA_WIDTH) if DEFAULT_CAMERA_WIDTH else None)
    parser.add_argument("--camera-height", type=int, default=int(DEFAULT_CAMERA_HEIGHT) if DEFAULT_CAMERA_HEIGHT else None)
    parser.add_argument(
        "--ir-display",
        choices=["color", "gray", "raw"],
        default=DEFAULT_IR_DISPLAY if DEFAULT_IR_DISPLAY in {"color", "gray", "raw"} else "color",
        help="旧红外显示方式参数，当前 Mino 热成像后端保留兼容",
    )
    parser.add_argument("--ir-model", default=str(DEFAULT_IR_MODEL_PATH), help="Mino 热成像 RKNN 模型路径")
    parser.add_argument(
        "--person-score",
        type=float,
        default=float(DEFAULT_PERSON_SCORE) if DEFAULT_PERSON_SCORE else None,
        help="人员识别阈值",
    )
    parser.add_argument(
        "--person-alert",
        choices=["off", "log", "voice"],
        default=DEFAULT_PERSON_ALERT_MODE if DEFAULT_PERSON_ALERT_MODE in {"off", "log", "voice"} else "off",
        help="人员检测提醒方式：关闭、打印日志或语音播报",
    )
    parser.add_argument("--telemetry-interval", type=int, default=SEND_INTERVAL, help="温湿度上报周期（秒）")
    parser.add_argument("--disable-telemetry", action="store_true", help="关闭温湿度后台上传")
    parser.add_argument("--disable-voice", action="store_true", help="关闭后台语音问答")
    parser.add_argument(
        "--voice-mode",
        choices=["rules", "hybrid", "llm"],
        default=DEFAULT_VOICE_MODE if DEFAULT_VOICE_MODE in {"rules", "hybrid", "llm"} else "rules",
        help="语音应答模式：规则、混合或纯模型",
    )
    parser.add_argument(
        "--llm-provider",
        choices=available_agent_providers(),
        default=DEFAULT_LLM_PROVIDER if DEFAULT_LLM_PROVIDER in available_agent_providers() else "disabled",
        help="语音问答使用的模型来源",
    )
    parser.add_argument("--llm-api-url", default=DEFAULT_LLM_API_URL, help="OpenAI 兼容 chat completions 接口 URL")
    parser.add_argument("--llm-api-key", default=DEFAULT_LLM_API_KEY, help="API Key")
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL, help="API 模型名")
    parser.add_argument("--llm-timeout", type=float, default=VOICE_LLM_TIMEOUT_SECONDS, help="模型问答超时时间（秒）")
    parser.add_argument("--llm-max-tokens", type=int, default=DEFAULT_LLM_MAX_TOKENS, help="API 模型最大输出 token 数")
    parser.add_argument("--disable-fall-detect", action="store_true", help="关闭 MPU6050 摔倒检测线程")
    parser.add_argument("--gps-device", default=gps_sensor.DEFAULT_DEVICE, help="GPS 串口设备，例如 /dev/gps0；默认 auto")
    parser.add_argument("--gps-baud", type=int, default=gps_sensor.DEFAULT_BAUD, help="GPS 串口波特率，ATGM336H 常见为 9600")
    parser.add_argument("--headless", action="store_true", help="关闭图像显示窗口，仅保留后台检测")
    parser.add_argument("--print-detections", action="store_true", help="打印逐帧检测框，主要用于视觉调试")
    return parser.parse_args()


def can_show_cv_window() -> bool:
    return bool(os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))


def normalize_camera_device_arg(camera_dev: str | None) -> str | None:
    if not camera_dev or camera_dev == "auto":
        return None
    if camera_dev.isdigit():
        return f"/dev/video{camera_dev}"
    return camera_dev


def normalize_visible_camera_device(camera_dev: str | None) -> str:
    camera_dev = normalize_camera_device_arg(camera_dev)
    if camera_dev and camera_dev != "auto" and camera_dev not in VISIBLE_CAMERA_BLOCKLIST:
        return camera_dev
    return _visible_default_device()


def normalize_ir_camera_device(camera_dev: str | None) -> str:
    camera_dev = normalize_camera_device_arg(camera_dev)
    if camera_dev and camera_dev != "auto" and camera_dev not in IR_CAMERA_BLOCKLIST:
        return camera_dev
    return _ir_default_device()


def resolve_visible_runtime_config(args: argparse.Namespace) -> dict:
    explicit_device = getattr(args, "visible_camera_dev", None)
    fallback_device = getattr(args, "camera_dev", None) if getattr(args, "vision_mode", "visible") != "ir" else None
    camera_dev = normalize_visible_camera_device(explicit_device or fallback_device)
    camera_width = getattr(args, "camera_width", None) if getattr(args, "vision_mode", "visible") == "visible" else None
    camera_height = getattr(args, "camera_height", None) if getattr(args, "vision_mode", "visible") == "visible" else None
    person_score = getattr(args, "person_score", None)
    return {
        "camera_dev": camera_dev,
        "camera_width": camera_width if camera_width is not None else 800,
        "camera_height": camera_height if camera_height is not None else 600,
        "person_score": person_score if person_score is not None else 0.50,
    }


def resolve_ir_runtime_config(args: argparse.Namespace) -> dict:
    explicit_device = getattr(args, "ir_camera_dev", None)
    fallback_device = getattr(args, "camera_dev", None) if getattr(args, "vision_mode", "visible") == "ir" else None
    camera_dev = normalize_ir_camera_device(explicit_device or fallback_device)
    camera_width = getattr(args, "camera_width", None) if getattr(args, "vision_mode", "visible") == "ir" else None
    camera_height = getattr(args, "camera_height", None) if getattr(args, "vision_mode", "visible") == "ir" else None
    person_score = getattr(args, "person_score", None)
    return {
        "camera_dev": camera_dev,
        "camera_width": camera_width if camera_width is not None else 512,
        "camera_height": camera_height if camera_height is not None else 200,
        "person_score": person_score if person_score is not None else 0.35,
    }


def resolve_vision_profiles(args: argparse.Namespace) -> dict[str, dict]:
    vision_mode = normalize_vision_mode(getattr(args, "vision_mode", "visible"))
    profiles = {}
    if uses_visible_camera(vision_mode):
        profiles["visible"] = resolve_visible_runtime_config(args)
    if uses_ir_camera(vision_mode):
        profiles["ir"] = resolve_ir_runtime_config(args)
    return profiles


def resolve_runtime_config(args: argparse.Namespace):
    profiles = resolve_vision_profiles(args)
    profile = profiles["ir"] if normalize_vision_mode(getattr(args, "vision_mode", "visible")) == "ir" else profiles["visible"]
    return profile["camera_dev"], profile["camera_width"], profile["camera_height"], profile["person_score"]


def read_video_device_name(device: str, sys_video_dir: Path | None = None) -> str:
    sys_video_dir = sys_video_dir or SYS_VIDEO4LINUX_DIR
    name_path = sys_video_dir / Path(device).name / "name"
    try:
        return name_path.read_text(encoding="utf-8").strip()
    except Exception:
        return ""


def score_video_device(source: str, device: str, name: str = "") -> int:
    text = f"{device} {name}".lower()
    score = 0
    if source == "ir":
        for hint in VISIBLE_NAME_HINTS:
            if hint in text:
                score -= 100
        for hint in IR_NAME_HINTS:
            if hint in text:
                score += 12
        if device in IR_CAMERA_BLOCKLIST:
            score -= 100
        elif device == "/dev/video23":
            score += 8
        return score

    for hint in IR_NAME_HINTS:
        if hint in text:
            score -= 100
    for hint in VISIBLE_NAME_HINTS:
        if hint in text:
            score += 10
    if device in VISIBLE_CAMERA_BLOCKLIST:
        score -= 100
    elif device == "/dev/video21":
        score += 8
    elif device == "/dev/video0":
        score += 6
    elif device == "/dev/video10":
        score += 5
    elif device == "/dev/video11":
        score += 4
    return score


def discover_video_devices(sys_video_dir: Path | None = None) -> list[dict]:
    sys_video_dir = sys_video_dir or SYS_VIDEO4LINUX_DIR
    if not sys_video_dir.exists():
        return []

    devices = []
    for name_path in sorted(sys_video_dir.glob("video*/name")):
        device = f"/dev/{name_path.parent.name}"
        name = read_video_device_name(device, sys_video_dir)
        devices.append(
            {
                "device": device,
                "name": name or "(unknown)",
                "visible_score": score_video_device("visible", device, name),
                "ir_score": score_video_device("ir", device, name),
            }
        )
    return devices


def video_device_exists(device: str) -> bool:
    return Path(device).exists()


def discovered_camera_candidates(source: str) -> list[str]:
    score_key = "ir_score" if source == "ir" else "visible_score"
    blocklist = IR_CAMERA_BLOCKLIST if source == "ir" else VISIBLE_CAMERA_BLOCKLIST
    devices = [
        item
        for item in discover_video_devices()
        if item["device"] not in blocklist and item[score_key] > 0 and video_device_exists(item["device"])
    ]
    devices.sort(key=lambda item: (-item[score_key], item["device"]))
    return [item["device"] for item in devices]


def filtered_camera_candidates(source: str) -> list[str]:
    if source == "ir":
        return unique_device_list(
            [
                *discovered_camera_candidates("ir"),
                *[dev for dev in IR_CAMERA_CANDIDATES if dev not in IR_CAMERA_BLOCKLIST],
            ]
        )
    return unique_device_list(
        [
            *discovered_camera_candidates("visible"),
            *[dev for dev in VISIBLE_CAMERA_CANDIDATES if dev not in VISIBLE_CAMERA_BLOCKLIST],
        ]
    )


def format_camera_device_state(vision_mode: str, visible_device: str | None = None, ir_device: str | None = None) -> str:
    if vision_mode == "dual":
        return f"visible={visible_device or '-'}; ir={ir_device or '-'}"
    if vision_mode == "ir":
        return ir_device or "-"
    return visible_device or "-"


def unique_device_list(devices):
    result = []
    for dev in devices:
        if dev and dev not in result:
            result.append(dev)
    return result


def normalize_command_text(text: str) -> str:
    normalized = text.lower()
    normalized = normalized.replace("小D", "小d").replace("小ｄ", "小d")
    normalized = re.sub(r"[，。！？、,.!?\s:：;；\"'“”‘’（）()【】\[\]-]", "", normalized)
    return normalized


def contains_any(text: str, keywords) -> bool:
    return any(keyword in text for keyword in keywords)


def estimate_person_distance(persons, frame_height: int):
    if not persons:
        return None

    nearest = None
    for box, _score in persons:
        x1, y1, x2, y2 = box
        pixel_height = max(1.0, float(y2 - y1))
        ratio = pixel_height / max(1.0, float(frame_height))
        if ratio >= 0.75:
            distance = 1.0
        elif ratio >= 0.55:
            distance = 1.5
        elif ratio >= 0.35:
            distance = 2.5
        elif ratio >= 0.25:
            distance = 4.0
        elif ratio >= 0.15:
            distance = 6.0
        else:
            distance = 8.0
        if nearest is None or distance < nearest:
            nearest = distance
    return nearest


def format_distance(distance):
    if distance is None:
        return "未知"
    if distance <= 1.5:
        return f"约{distance:.1f}米"
    return f"约{distance:.0f}米"


def build_chat_client(args: argparse.Namespace):
    if not args:
        return None
    config = AgentConfig(
        provider=getattr(args, "llm_provider", "disabled"),
        api_url=getattr(args, "llm_api_url", ""),
        api_key=getattr(args, "llm_api_key", ""),
        model=getattr(args, "llm_model", ""),
        timeout_seconds=max(0.1, getattr(args, "llm_timeout", VOICE_LLM_TIMEOUT_SECONDS)),
        max_tokens=max(1, getattr(args, "llm_max_tokens", DEFAULT_LLM_MAX_TOKENS)),
        response_policy=VOICE_RESPONSE_POLICY,
        max_reply_chars=MAX_VOICE_REPLY_CHARS,
        fallback_reply=VOICE_FALLBACK_REPLY,
    )
    return build_agent_client(config)


def load_streaming_asr():
    try:
        from realtime_asr import StreamingZhAsrSession, listen_once as listen_streaming_utterance

        return StreamingZhAsrSession, listen_streaming_utterance, None
    except Exception as exc:
        return None, None, exc


def get_sensor_snapshot(shared_state: SharedState, allow_refresh=False):
    snapshot = shared_state.snapshot()
    temp = snapshot.get("latest_temperature")
    humi = snapshot.get("latest_humidity")
    if temp is not None and humi is not None:
        return temp, humi
    if not allow_refresh:
        return None, None
    try:
        temp, humi = read_sensor()
        shared_state.update(
            latest_temperature=temp,
            latest_humidity=humi,
            latest_sensor_timestamp=time.time(),
        )
        return temp, humi
    except Exception:
        return None, None


def read_light_sensor() -> float:
    return read_gy30_lux()


def is_low_light(lux) -> bool:
    try:
        return float(lux) < LOW_LIGHT_LUX_THRESHOLD
    except (TypeError, ValueError):
        return False


def get_light_snapshot(shared_state: SharedState, allow_refresh=False):
    snapshot = shared_state.snapshot()
    lux = snapshot.get("latest_light_lux")
    if lux is not None:
        return lux
    if not allow_refresh:
        return None
    try:
        lux = read_light_sensor()
        shared_state.update(
            latest_light_lux=lux,
            latest_light_timestamp=time.time(),
            light_sensor_error=None,
        )
        return lux
    except Exception as exc:
        shared_state.update(light_sensor_error=str(exc))
        return None


def send_server_event(shared_state: SharedState, event_type: str, extra=None, verbose=True):
    temp, humi = get_sensor_snapshot(shared_state, allow_refresh=True)
    light_lux = get_light_snapshot(shared_state, allow_refresh=True)
    payload_extra = telemetry_payload(shared_state)
    payload_extra["event_type"] = event_type
    if light_lux is not None:
        payload_extra["light_lux"] = round(float(light_lux), 1)
        payload_extra["low_light"] = is_low_light(light_lux)
    if extra:
        payload_extra.update(extra)
    if temp is None or humi is None:
        device_id = shared_state.snapshot().get("device_id", os.getenv("HELMEET_DEVICE_ID", "helmet"))
        payload = {
            "device": device_id,
            "device_id": device_id,
            "timestamp": int(time.time()),
            **payload_extra,
        }
        from sender import send_payload

        return send_payload(payload, verbose=verbose)
    return send_data(temp, humi, extra=payload_extra, verbose=verbose)


def send_server_event_async(shared_state: SharedState, event_type: str, extra=None, verbose=True):
    thread = threading.Thread(
        target=send_server_event,
        args=(shared_state, event_type),
        kwargs={"extra": extra, "verbose": verbose},
        daemon=True,
    )
    thread.start()
    return thread


def speak_text(shared_state: SharedState, text: str, prefix="[🤖 AI 回复]"):
    with TTS_LOCK:
        shared_state.update(audio_output_busy=True)
        try:
            print(f"\n{prefix}: {text}")
            if not play_cached_tts(shared_state, text):
                text_to_speech_dynamic(text, prefix=None)
        finally:
            shared_state.update(audio_output_busy=False)


def send_rescue_request(shared_state: SharedState, reason: str, trigger_text=None, auto=False):
    extra = {
        "rescue_requested": True,
        "rescue_auto": auto,
        "rescue_reason": reason,
        "fall_detected": True,
        "voice_text": trigger_text,
    }
    return send_server_event(shared_state, "rescue_request", extra=extra, verbose=True)


def get_answer_rules(shared_state: SharedState):
    return shared_state.snapshot()["answer_rules"]


def answer_reply(shared_state: SharedState, key: str, default: str = "") -> str:
    return get_answer_rules(shared_state).reply(key, default)


def on_fall_detected(shared_state: SharedState):
    snapshot = shared_state.snapshot()
    if snapshot.get("rescue_pending"):
        return
    deadline = time.time() + RESCUE_CONFIRM_TIMEOUT_SECONDS
    shared_state.update(
        fall_detected=True,
        rescue_pending=True,
        rescue_deadline=deadline,
        assistant_awake_until=deadline + 5,
    )
    send_server_event_async(shared_state, "fall_detected", extra={"fall_detected": True}, verbose=True)
    speak_text(shared_state, answer_reply(shared_state, "rescue_prompt", "检测到摔倒，请问是否需要发送救援请求？"), prefix="[⚠️ 摔倒提醒]")


def handle_rescue_confirmation(text: str, shared_state: SharedState):
    snapshot = shared_state.snapshot()
    if not snapshot.get("rescue_pending"):
        return None
    normalized = normalize_command_text(text)
    rules = get_answer_rules(shared_state)
    if rules.matches_keyword("rescue_negative", normalized):
        shared_state.update(rescue_pending=False, rescue_deadline=None, fall_detected=False)
        return answer_reply(shared_state, "rescue_cancel", "好的，不发送救援请求。")
    if rules.matches_keyword("rescue_positive", normalized):
        ok = send_rescue_request(shared_state, reason="fall_manual_confirmed", trigger_text=text, auto=False)
        shared_state.update(rescue_pending=False, rescue_deadline=None, fall_detected=ok)
        return answer_reply(shared_state, "rescue_sent", "已发送救援请求。") if ok else answer_reply(shared_state, "server_message_fail", "转发失败，请重试。")
    return answer_reply(shared_state, "rescue_confirm_hint", "请回答需要救援，或不用救援。")


def extract_server_message(text: str):
    cleaned = text.strip()
    patterns = [
        r"(?:联系总部|联系服务器|联系后台|呼叫总部|呼叫服务器|发送到服务器|发送给服务器|上报总部)[，,:：]?(.*)",
    ]
    for pattern in patterns:
        match = re.search(pattern, cleaned)
        if match:
            message = match.group(1).strip()
            if message:
                return message
    return ""


def handle_server_message_flow(text: str, shared_state: SharedState):
    normalized = normalize_command_text(text)
    snapshot = shared_state.snapshot()
    rules = get_answer_rules(shared_state)

    if snapshot.get("awaiting_server_message"):
        if rules.matches_keyword("server_cancel", normalized):
            shared_state.update(awaiting_server_message=False)
            return answer_reply(shared_state, "server_cancel", "已取消发送。")
        ok = send_server_event(
            shared_state,
            "voice_message",
            extra={"voice_message": text, "contact_server": True},
            verbose=True,
        )
        shared_state.update(awaiting_server_message=False)
        return answer_reply(shared_state, "server_message_sent", "已转发给服务器。") if ok else answer_reply(shared_state, "server_message_fail", "转发失败，请重试。")

    if rules.matches_keyword("server_contact", normalized):
        immediate_message = extract_server_message(text)
        if immediate_message:
            ok = send_server_event(
                shared_state,
                "voice_message",
                extra={"voice_message": immediate_message, "contact_server": True},
                verbose=True,
            )
            return answer_reply(shared_state, "server_message_sent", "已转发给服务器。") if ok else answer_reply(shared_state, "server_message_fail", "转发失败，请重试。")
        shared_state.update(
            awaiting_server_message=True,
            assistant_awake_until=time.time() + SERVER_MESSAGE_WINDOW_SECONDS,
        )
        return answer_reply(shared_state, "server_message_ready", "请讲，我将转发给服务器。")
    return None


def build_status_reply(text: str, shared_state: SharedState, normalized=None):
    if normalized is None:
        normalized = normalize_command_text(text)
    rules = get_answer_rules(shared_state)
    if rules.matches_intent("temp_humi", normalized):
        temp, humi = get_sensor_snapshot(shared_state, allow_refresh=True)
        if temp is None or humi is None:
            return answer_reply(shared_state, "temp_humi_unavailable", "当前温湿度暂时无法读取。")
        return f"当前温度{temp:.1f}度，湿度{humi:.1f}%。"

    if rules.matches_intent("temp", normalized):
        temp, _ = get_sensor_snapshot(shared_state, allow_refresh=True)
        if temp is None:
            return answer_reply(shared_state, "temp_unavailable", "当前温度暂时无法读取。")
        return f"当前温度{temp:.1f}度。"

    if rules.matches_intent("humi", normalized):
        _, humi = get_sensor_snapshot(shared_state, allow_refresh=True)
        if humi is None:
            return answer_reply(shared_state, "humi_unavailable", "当前湿度暂时无法读取。")
        return f"当前湿度{humi:.1f}%。"

    if rules.matches_intent("smoke", normalized):
        return answer_reply(shared_state, "smoke_unavailable", SMOKE_STATUS_TEXT)

    if rules.matches_intent("person", normalized):
        snapshot = shared_state.snapshot()
        person_count = snapshot.get("person_count", 0) or 0
        person_distance = snapshot.get("person_distance")
        if person_count <= 0:
            return answer_reply(shared_state, "no_person", "前方未检测到人员。")
        if person_distance is None:
            return answer_reply(shared_state, "person_count_only", "前方检测到{person_count}人。").format(person_count=person_count)
        return answer_reply(shared_state, "person_distance", "前方检测到{person_count}人，最近{person_distance}。").format(
            person_count=person_count,
            person_distance=format_distance(person_distance),
        )

    return None


def handle_rule_based_reply(text: str, shared_state: SharedState):
    now = time.time()
    normalized = normalize_command_text(text)
    rules = get_answer_rules(shared_state)

    rescue_reply = handle_rescue_confirmation(text, shared_state)
    if rescue_reply is not None:
        return rescue_reply

    server_reply = handle_server_message_flow(text, shared_state)
    if server_reply is not None:
        return server_reply

    wake_detected = rules.matches_keyword("wake", normalized)
    if wake_detected:
        shared_state.update(assistant_awake_until=now + ASSISTANT_AWAKE_SECONDS)
        normalized_without_wake = rules.remove_keywords("wake", normalized)
        status_reply = build_status_reply(text, shared_state, normalized=normalized_without_wake)
        if status_reply is not None:
            return status_reply
        if normalized_without_wake:
            return answer_reply(shared_state, "unknown", "收到，请再说具体需求。")
        return answer_reply(shared_state, "greeting", "您好，请问有什么吩咐？")

    status_reply = build_status_reply(text, shared_state, normalized=normalized)
    if status_reply is not None:
        shared_state.update(assistant_awake_until=now + ASSISTANT_AWAKE_SECONDS)
        return status_reply

    if shared_state.snapshot().get("assistant_awake_until", 0) > now:
        return answer_reply(shared_state, "unknown", "收到，请再说具体需求。")
    return None


def init_warning_audio():
    print(f"\n⏳ 正在刷新警报语音到本地 ({WARNING_AUDIO_FILE})...")
    WARNING_AUDIO_FILE.parent.mkdir(parents=True, exist_ok=True)
    text = load_answer_dsl(ANSWER_DSL_PATH).reply("warning_person_detected", "前方有人，请注意！")
    subprocess.run(
        ["edge-tts", "--voice", VOICE_ROLE, "--text", text, "--write-media", str(WARNING_AUDIO_FILE)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print("✅ 警报语音本地刷新完毕！之后播报将与 answer.dsl 保持一致。\n")


def sanitize_cache_name(name: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", name)
    return safe.strip("_") or "reply"


def build_tts_cache(shared_state: SharedState):
    rules = get_answer_rules(shared_state)
    TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tts_cache = {}
    for key, text in rules.iter_reply_items():
        if not text or "{" in text or "}" in text:
            continue
        cache_path = TTS_CACHE_DIR / f"{sanitize_cache_name(key)}.mp3"
        tts_cache[text] = cache_path
        if cache_path.exists():
            continue
        try:
            subprocess.run(
                ["edge-tts", "--voice", VOICE_ROLE, "--text", text, "--write-media", str(cache_path)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception as exc:
            print(f"⚠️ 固定回复音频缓存失败 {key}: {exc}")
    shared_state.update(tts_cache=tts_cache)


def mpv_audio_command(audio_file: Path | str) -> list[str]:
    cmd = ["mpv", "--no-video"]
    if AUDIO_OUTPUT_SINK:
        cmd.append(f"--audio-device=pulse/{AUDIO_OUTPUT_SINK}")
    cmd.append(str(audio_file))
    return cmd


def play_cached_tts(shared_state: SharedState, text: str) -> bool:
    snapshot = shared_state.snapshot()
    tts_cache = snapshot.get("tts_cache") or {}
    cache_path = tts_cache.get(text)
    if not cache_path or not Path(cache_path).exists():
        return False
    try:
        subprocess.run(
            mpv_audio_command(cache_path),
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except Exception as exc:
        print(f"⚠️ 缓存语音播报失败: {exc}")
        return False


def audio_file_ready(path: Path | None) -> bool:
    try:
        return path is not None and path.exists() and path.stat().st_size > 0
    except OSError:
        return False


def play_warning_instant():
    warning_text = load_answer_dsl(ANSWER_DSL_PATH).reply("warning_person_detected", "发现目标人员，请注意！")
    print(f"\n🚨 [实时警报]: {warning_text}")
    audio_file = WARNING_AUDIO_FILE
    if not audio_file_ready(audio_file) and audio_file_ready(WARNING_PERSON_CACHE_FILE):
        audio_file = WARNING_PERSON_CACHE_FILE
    if not audio_file_ready(audio_file):
        print(f"⚠️ 人员提醒音频不存在: {audio_file}")
        return
    subprocess.Popen(mpv_audio_command(audio_file), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def text_to_speech_dynamic(text, prefix="[🤖 AI 回复]"):
    if prefix:
        print(f"\n{prefix}: {text}")
    if len(text) > MAX_VOICE_REPLY_CHARS:
        text = text[:MAX_VOICE_REPLY_CHARS]

    temp_mp3 = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False).name
    try:
        subprocess.run(
            ["edge-tts", "--voice", VOICE_ROLE, "--text", text, "--write-media", temp_mp3],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            mpv_audio_command(temp_mp3),
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception as exc:
        print(f"⚠️ 语音播报失败: {exc}")
    finally:
        if os.path.exists(temp_mp3):
            os.unlink(temp_mp3)
    time.sleep(POST_TTS_COOLDOWN_SECONDS)


def can_accept_voice_input(shared_state: SharedState) -> bool:
    snapshot = shared_state.snapshot()
    return not snapshot.get("audio_output_busy") and not snapshot.get("manual_push_to_talk")


def voice_chat_loop(shared_state: SharedState, stop_event: threading.Event):
    if stop_event.wait(3):
        return

    print("\n" + "=" * 60)
    print("🎙️  🤖 流式语音助手已就绪，你可以随时说话...")
    print("=" * 60)

    runtime_args = shared_state.snapshot().get("runtime_args")
    chat_client = None
    if runtime_args.voice_mode in {"hybrid", "llm"}:
        chat_client = build_chat_client(runtime_args)
        if chat_client and not chat_client.start():
            print("⚠️ 语音问答模型启动失败，语音对话不可用")
            chat_client = None
        elif chat_client is None:
            print("⚠️ 当前未启用可用模型，语音助手仅使用规则回复")

    StreamingZhAsrSession, listen_streaming_utterance, streaming_asr_import_error = load_streaming_asr()
    if streaming_asr_import_error is not None or StreamingZhAsrSession is None or listen_streaming_utterance is None:
        print(f"⚠️ 流式语音识别模块不可用: {streaming_asr_import_error}")
        if chat_client is not None:
            chat_client.stop()
        return

    try:
        asr_session = StreamingZhAsrSession()
    except Exception as exc:
        print(f"⚠️ 流式语音识别初始化失败: {exc}")
        if chat_client is not None:
            chat_client.stop()
        return

    try:
        while not stop_event.is_set():
            if not can_accept_voice_input(shared_state):
                if stop_event.wait(TTS_STATE_WAIT_SECONDS):
                    break
                continue

            try:
                text = listen_streaming_utterance(
                    asr_session,
                    stop_event=stop_event,
                    gate=lambda: can_accept_voice_input(shared_state),
                )
            except Exception as exc:
                print(f"⚠️ 流式语音识别异常: {exc}")
                if stop_event.wait(VOICE_BUSY_RETRY_SECONDS):
                    break
                continue

            if not text:
                continue

            shared_state.update(last_voice_text=text, voice_busy=True)
            try:
                print(f"\n[🎤 听到语音]: {text}")

                response = handle_rule_based_reply(text, shared_state)
                if response is None and runtime_args.voice_mode in {"hybrid", "llm"} and chat_client is not None:
                    response = chat_client.ask(text)
                if response:
                    shared_state.update(last_assistant_reply=response)
                    speak_text(shared_state, response)
                else:
                    print("[voice] 未命中唤醒词或规则，已忽略本次输入。")
            finally:
                shared_state.update(voice_busy=False)
    finally:
        shared_state.update(voice_busy=False)
        if chat_client is not None:
            chat_client.stop()


def fall_monitor_loop(shared_state: SharedState, stop_event: threading.Event):
    if not FALL_DETECT_BIN.exists():
        print(f"⚠️ 未找到摔倒检测程序: {FALL_DETECT_BIN}")
        return

    print("🧭 摔倒检测线程已启动")
    process = None
    try:
        process = subprocess.Popen(
            [str(FALL_DETECT_BIN)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        while not stop_event.is_set():
            if process.stdout is None:
                break
            if select.select([process.stdout], [], [], 0.5)[0]:
                line = process.stdout.readline()
                if not line:
                    if process.poll() is not None:
                        break
                    continue
                line = line.strip()
                if not line:
                    continue
                if "确认发生跌倒" in line:
                    print("[fall] 检测到摔倒事件")
                    on_fall_detected(shared_state)
            elif process.poll() is not None:
                break
    except Exception as exc:
        print(f"⚠️ 摔倒检测线程异常: {exc}")
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except Exception:
                process.kill()


def rescue_watchdog_loop(shared_state: SharedState, stop_event: threading.Event):
    while not stop_event.is_set():
        snapshot = shared_state.snapshot()
        deadline = snapshot.get("rescue_deadline")
        if snapshot.get("rescue_pending") and deadline and time.time() >= deadline:
            ok = send_rescue_request(shared_state, reason="fall_timeout_auto", auto=True)
            shared_state.update(rescue_pending=False, rescue_deadline=None, fall_detected=ok)
            if ok:
                speak_text(shared_state, answer_reply(shared_state, "rescue_auto_sent", "10秒未回复，已自动发送救援请求。"), prefix="[⚠️ 自动求援]")
            else:
                speak_text(shared_state, answer_reply(shared_state, "server_message_fail", "转发失败，请重试。"), prefix="[⚠️ 自动求援]")
        if stop_event.wait(0.5):
            break


def gps_payload_from_snapshot(snapshot: dict) -> dict:
    payload = {}
    status = snapshot.get("gps_status")
    if status is not None:
        payload["gps_status"] = status
        payload["gps_fix_valid"] = status == "fix"
    for source_key, target_key in (
        ("gps_message", "gps_message"),
        ("gps_device", "gps_device"),
        ("gps_error", "gps_error"),
    ):
        value = snapshot.get(source_key)
        if value not in (None, ""):
            payload[target_key] = value

    latitude = snapshot.get("gps_latitude")
    longitude = snapshot.get("gps_longitude")
    if latitude is not None and longitude is not None:
        try:
            lat = round(float(latitude), 7)
            lon = round(float(longitude), 7)
        except (TypeError, ValueError):
            lat = None
            lon = None
        if lat is not None and lon is not None:
            payload["latitude"] = lat
            payload["longitude"] = lon
            payload["location"] = f"{lat:.7f},{lon:.7f}"

    altitude = snapshot.get("gps_altitude_m")
    if altitude is not None:
        try:
            payload["gps_altitude_m"] = round(float(altitude), 1)
        except (TypeError, ValueError):
            pass

    satellites = snapshot.get("gps_satellites")
    if satellites is not None:
        try:
            payload["gps_satellites"] = int(satellites)
        except (TypeError, ValueError):
            pass

    utc_time = gps_sensor.normalize_utc_time_text(snapshot.get("gps_utc_time"))
    if utc_time:
        payload["gps_utc_time"] = utc_time

    updated_at = snapshot.get("gps_updated_at")
    if updated_at is not None:
        try:
            payload["gps_updated_at"] = int(float(updated_at))
        except (TypeError, ValueError):
            pass
    return payload


def update_gps_state(
    shared_state: SharedState,
    *,
    status: str,
    message: str,
    device: str | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    altitude_m: float | None = None,
    utc_time: str | None = None,
    satellites: int | None = None,
    error: str | None = None,
) -> None:
    shared_state.update(
        gps_status=status,
        gps_message=message,
        gps_device=device,
        gps_latitude=latitude,
        gps_longitude=longitude,
        gps_altitude_m=altitude_m,
        gps_utc_time=utc_time,
        gps_satellites=satellites,
        gps_updated_at=time.time(),
        gps_error=error,
    )


def gps_loop(
    shared_state: SharedState,
    stop_event: threading.Event,
    device_arg: str | None = None,
    baud: int | None = None,
) -> None:
    configured_device = device_arg or gps_sensor.DEFAULT_DEVICE
    configured_baud = baud if baud in gps_sensor.BAUD_MAP else gps_sensor.DEFAULT_BAUD
    print(f"📍 GPS 采集线程已启动，设备 {configured_device}，波特率 {configured_baud}")
    last_log_key = None

    while not stop_event.is_set():
        fd = None
        device = None
        try:
            device = gps_sensor.resolve_device(configured_device)
            update_gps_state(shared_state, status="starting", message="定位模块检测中", device=device)
            fd = gps_sensor.open_serial(device, configured_baud)
        except Exception as exc:
            message = "定位模块启用失败"
            update_gps_state(shared_state, status="failed", message=message, device=device, error=str(exc))
            log_key = ("failed", str(exc))
            if log_key != last_log_key:
                print(f"[gps] {message}: {exc}")
                last_log_key = log_key
            if stop_event.wait(GPS_RETRY_SECONDS):
                break
            continue

        try:
            started_at = time.monotonic()
            last_nmea_at = started_at
            nmea_detected = False
            merged = gps_sensor.GpsFix()

            for line in gps_sensor.read_nmea_lines(fd, timeout=1.0):
                now = time.monotonic()
                if stop_event.is_set():
                    break
                if not line:
                    timeout_base = last_nmea_at if nmea_detected else started_at
                    if now - timeout_base >= GPS_NO_DATA_TIMEOUT_SECONDS:
                        message = "定位模块启用失败"
                        update_gps_state(
                            shared_state,
                            status="failed",
                            message=message,
                            device=device,
                            error=f"{device} 未收到有效 NMEA 数据",
                        )
                        log_key = ("failed", device, "no-nmea")
                        if log_key != last_log_key:
                            print(f"[gps] {message}: {device} 未收到有效 NMEA 数据")
                            last_log_key = log_key
                        break
                    continue

                if not gps_sensor.is_gps_nmea_sentence(line):
                    continue

                nmea_detected = True
                last_nmea_at = now
                fix = gps_sensor.parse_nmea(line)
                if fix is None:
                    continue
                merged.update_from(fix)
                satellites = gps_sensor.best_satellite_count(merged)

                if gps_sensor.has_valid_position(merged):
                    update_gps_state(
                        shared_state,
                        status="fix",
                        message="定位正常",
                        device=device,
                        latitude=merged.latitude,
                        longitude=merged.longitude,
                        altitude_m=merged.altitude_m,
                        utc_time=merged.gps_time,
                        satellites=satellites,
                    )
                    log_key = ("fix", round(merged.latitude or 0.0, 7), round(merged.longitude or 0.0, 7))
                elif gps_sensor.has_satellite_signal(merged):
                    update_gps_state(
                        shared_state,
                        status="signal",
                        message="检测到卫星信号，等待定位",
                        device=device,
                        satellites=satellites,
                    )
                    log_key = ("signal", satellites)
                else:
                    update_gps_state(
                        shared_state,
                        status="no_signal",
                        message="未检测到卫星信号",
                        device=device,
                        satellites=satellites,
                    )
                    log_key = ("no_signal", satellites)

                if log_key != last_log_key:
                    print(f"[gps] {shared_state.snapshot().get('gps_message') or '定位状态已更新'}")
                    last_log_key = log_key
        except Exception as exc:
            message = "定位模块启用失败"
            update_gps_state(shared_state, status="failed", message=message, device=device, error=str(exc))
            log_key = ("failed", str(exc))
            if log_key != last_log_key:
                print(f"[gps] {message}: {exc}")
                last_log_key = log_key
        finally:
            if fd is not None:
                os.close(fd)

        if stop_event.wait(GPS_RETRY_SECONDS):
            break


def telemetry_payload(shared_state: SharedState):
    snapshot = shared_state.snapshot()
    light_lux = snapshot.get("latest_light_lux")
    extra = {
        "person_detected": snapshot.get("person_detected"),
        "person_count": snapshot.get("person_count"),
        "person_score": snapshot.get("person_score"),
        "person_distance": snapshot.get("person_distance"),
        "suspect_limb_detected": snapshot.get("suspect_limb_detected"),
        "suspect_limb_count": snapshot.get("suspect_limb_count"),
        "suspect_limb_score": snapshot.get("suspect_limb_score"),
        "suspect_limb_distance": snapshot.get("suspect_limb_distance"),
        "fall_detected": snapshot.get("fall_detected"),
        "rescue_pending": snapshot.get("rescue_pending"),
        "vision_mode": snapshot.get("vision_mode"),
        "camera_device": snapshot.get("camera_device"),
        "visible_camera_device": snapshot.get("visible_camera_device"),
        "ir_camera_device": snapshot.get("ir_camera_device"),
        "last_voice_text": snapshot.get("last_voice_text"),
        "last_assistant_reply": snapshot.get("last_assistant_reply"),
    }
    extra.update(gps_payload_from_snapshot(snapshot))
    if light_lux is not None:
        extra["light_lux"] = round(float(light_lux), 1)
        extra["low_light"] = is_low_light(light_lux)
    return {key: value for key, value in extra.items() if value is not None}


def light_sensor_loop(shared_state: SharedState, stop_event: threading.Event, interval: float = LIGHT_SENSOR_INTERVAL_SECONDS):
    interval = max(0.2, float(interval))
    retry_interval = max(interval, LIGHT_SENSOR_RETRY_SECONDS)
    print(f"💡 光照采集线程已启动，周期 {interval:g} 秒，低光阈值 {LOW_LIGHT_LUX_THRESHOLD:g} lux")
    last_error = None
    low_light_voice_prompted = False
    while not stop_event.is_set():
        wait_seconds = interval
        try:
            lux = read_light_sensor()
            snapshot = shared_state.snapshot()
            low_light_active = snapshot.get("vision_mode") == "visible" and is_low_light(lux)
            shared_state.update(
                latest_light_lux=lux,
                latest_light_timestamp=time.time(),
                light_sensor_error=None,
            )
            last_error = None
            if low_light_active and not low_light_voice_prompted:
                low_light_voice_prompted = True
                speak_text(
                    shared_state,
                    answer_reply(shared_state, "low_light_ir_hint", "光照较暗，可以开启红外识别"),
                    prefix="[光照提醒]",
                )
            elif not low_light_active:
                low_light_voice_prompted = False
        except Exception as exc:
            message = str(exc)
            shared_state.update(light_sensor_error=message)
            if message != last_error:
                print(f"[light] 光照读取失败: {message}")
                last_error = message
            wait_seconds = retry_interval

        if stop_event.wait(wait_seconds):
            break


def telemetry_loop(shared_state: SharedState, stop_event: threading.Event, interval: int):
    print(f"🌡️  环境上报线程已启动，周期 {interval} 秒")
    while not stop_event.is_set():
        try:
            if shared_state.snapshot().get("voice_busy"):
                if stop_event.wait(VOICE_BUSY_RETRY_SECONDS):
                    break
                continue
            temp, humi = read_sensor()
            shared_state.update(
                latest_temperature=temp,
                latest_humidity=humi,
                latest_sensor_timestamp=time.time(),
            )
            send_data(temp, humi, extra=telemetry_payload(shared_state), verbose=False)
        except PermissionError as exc:
            print(f"[telemetry] 上报已停止: {exc}")
            print("[telemetry] 解决方式: 将当前用户加入 i2c 组后重新登录，或临时关闭上报 `--disable-telemetry`")
            break
        except Exception as exc:
            print(f"[telemetry] 上报失败: {exc}")

        if stop_event.wait(interval):
            break


def letterbox(im, new_shape=(640, 640), color=(0, 0, 0)):
    shape = im.shape[:2]
    ratio = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * ratio)), int(round(shape[0] * ratio))
    dw = (new_shape[1] - new_unpad[0]) / 2
    dh = (new_shape[0] - new_unpad[1]) / 2

    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, ratio, (dw, dh)


def require_rknnlite():
    try:
        from rknnlite.api import RKNNLite
    except ModuleNotFoundError as exc:
        if exc.name == "rknnlite":
            raise RuntimeError(
                "缺少 rknnlite Python 包，无法启动可见光 RKNN 视觉检测。"
                "请安装 rknn-toolkit-lite2，或确认用户 site-packages 已加入 PYTHONPATH。"
            ) from exc
        raise
    return RKNNLite


def init_model(model_path: Path):
    print("\n--> 初始化视觉模型与运行环境...")
    RKNNLite = require_rknnlite()
    rknn = RKNNLite()
    if rknn.load_rknn(str(model_path)) != 0:
        raise RuntimeError(f"加载视觉模型失败: {model_path}")
    core_mask, core_mask_name = resolve_rknn_core_mask(RKNNLite)
    print(f"--> RKNN NPU core mask: {core_mask_name} ({core_mask})")
    if rknn.init_runtime(core_mask=core_mask) != 0:
        raise RuntimeError("初始化 NPU 失败")
    return rknn


def open_camera(device: str):
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if cap.isOpened():
        return cap
    cap.release()
    return cv2.VideoCapture(device)


def can_read_frame(cap, attempts: int = CAMERA_READ_ATTEMPTS, retry_delay: float = CAMERA_READ_RETRY_DELAY_SECONDS):
    for index in range(max(1, attempts)):
        ok, frame = cap.read()
        if ok and frame is not None:
            return True, frame
        if retry_delay > 0 and index + 1 < attempts:
            time.sleep(retry_delay)
    return False, None


def open_working_camera(
    preferred_device: str,
    candidate_devices,
    width: int,
    height: int,
    *,
    open_attempts: int = CAMERA_OPEN_ATTEMPTS,
    retry_delay: float = CAMERA_OPEN_RETRY_DELAY_SECONDS,
    read_attempts: int = CAMERA_READ_ATTEMPTS,
):
    devices = unique_device_list([preferred_device, *candidate_devices])
    for attempt_index in range(max(1, open_attempts)):
        for device in devices:
            cap = open_camera(device)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            ok, frame = can_read_frame(cap, attempts=read_attempts)
            if ok:
                print(f"✅ 使用摄像头: {device}")
                return cap, device, frame
            print(f"⚠️ 摄像头可打开但无有效画面: {device}")
            cap.release()
        if retry_delay > 0 and attempt_index + 1 < open_attempts:
            print(f"⚠️ 摄像头暂不可用，{retry_delay:.2f}s 后重试 ({attempt_index + 2}/{open_attempts})")
            time.sleep(retry_delay)
    return None, None, None


def prepare_display_window(window_name: str, width: int = 1280, height: int = 720):
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, width, height)
    cv2.moveWindow(window_name, 40, 40)
    try:
        cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass


def visible_person_detection(frame, rknn, person_score):
    display = frame.copy()
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pad_img, ratio, (dw, dh) = letterbox(img, new_shape=(640, 640))
    pad_img = np.expand_dims(pad_img, 0)

    outputs = rknn.inference(inputs=[pad_img])
    boxes, classes, scores = post_process(outputs, ANCHORS)

    persons = []
    if boxes is None or len(boxes) == 0:
        return display, persons

    draw_boxes = boxes.copy()
    draw_boxes[:, [0, 2]] = (draw_boxes[:, [0, 2]] - dw) / ratio
    draw_boxes[:, [1, 3]] = (draw_boxes[:, [1, 3]] - dh) / ratio

    for box, cl, score in zip(draw_boxes, classes, scores):
        if CLASSES[int(cl)] != "person" or float(score) < person_score:
            continue
        persons.append((box, float(score)))
        xmin, ymin, xmax, ymax = map(int, box)
        cv2.rectangle(display, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
        cv2.putText(
            display,
            f"person {score:.2f}",
            (xmin, max(18, ymin - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
    return display, persons


def annotate_visible_display(display, fps, _person_count, camera_dev):
    cv2.putText(display, f"mode=visible  fps={fps:.1f}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
    cv2.putText(display, f"camera={camera_dev}", (10, display.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return display


def process_visible_frame(frame, rknn, person_score, fps, camera_dev):
    display, persons = visible_person_detection(frame, rknn, person_score)
    return annotate_visible_display(display, fps, len(persons), camera_dev), persons


def process_ir_frame(frame, ir_detector, fps):
    display, persons, detections, diagnostics = ir_detector.detect(frame, fps=fps)
    isolated_limb_detections = filter_isolated_limb_detections(detections)
    return display, persons, detections, isolated_limb_detections, diagnostics


def resize_frame_to_height(frame, target_height: int):
    height, width = frame.shape[:2]
    if height == target_height:
        return frame
    ratio = target_height / max(1, height)
    target_width = max(1, int(round(width * ratio)))
    return cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)


def compose_dual_display(visible_display, ir_display, target_height: int = 480):
    visible_panel = resize_frame_to_height(visible_display, target_height)
    ir_panel = resize_frame_to_height(ir_display, target_height)
    separator = np.full((target_height, 4, 3), (8, 12, 18), dtype=np.uint8)
    return np.hstack([visible_panel, separator, ir_panel])


def summarize_person_sources(sources):
    person_count = 0
    scores = []
    distances = []
    for persons, frame_height in sources:
        person_count += len(persons)
        score = max_person_score(persons)
        if score is not None:
            scores.append(score)
        distance = estimate_person_distance(persons, frame_height)
        if distance is not None:
            distances.append(distance)
    return (
        person_count,
        max(scores) if scores else None,
        min(distances) if distances else None,
    )


def max_person_score(persons):
    if not persons:
        return None
    return max(score for _, score in persons)


def main() -> int:
    audio_env, audio_route = configure_audio_environment()
    os.environ.update(audio_env)
    apply_pulse_audio_route(audio_route, env=audio_env)

    args = parse_args()
    if not args.headless and not can_show_cv_window():
        print("⚠️ 当前终端没有 DISPLAY/WAYLAND_DISPLAY，自动切换为 headless 模式，不调用 cv2.imshow。")
        args.headless = True

    answer_rules = load_answer_dsl(ANSWER_DSL_PATH)
    profiles = resolve_vision_profiles(args)
    camera_dev, camera_width, camera_height, person_score = resolve_runtime_config(args)
    visible_profile = profiles.get("visible")
    ir_profile = profiles.get("ir")
    llm_provider = args.llm_provider
    if args.voice_mode == "rules":
        llm_provider = "disabled"
    args.llm_provider = llm_provider
    visible_candidate_devices = filtered_camera_candidates("visible")
    ir_candidate_devices = filtered_camera_candidates("ir")

    print("=" * 60)
    print("ELF 2 智能头盔主控程序")
    print(f"vision_mode: {args.vision_mode}")
    if args.vision_mode == "dual":
        print(f"visible_camera: {visible_profile['camera_dev']}")
        print(f"visible_resolution: {visible_profile['camera_width']}x{visible_profile['camera_height']}")
        print(f"visible_person_score: {visible_profile['person_score']}")
        print(f"ir_camera: {ir_profile['camera_dev']}")
        print(f"ir_resolution: {ir_profile['camera_width']}x{ir_profile['camera_height']}")
        print(f"ir_person_score: {ir_profile['person_score']}")
    else:
        print(f"camera: {camera_dev}")
        print(f"resolution: {camera_width}x{camera_height}")
        print(f"person_score: {person_score}")
    print(f"person_alert: {args.person_alert}")
    print(f"headless: {'on' if args.headless else 'off'}")
    print("voice_asr: streaming-zh-model")
    print(f"telemetry: {'off' if args.disable_telemetry else 'on'}")
    print(f"voice: {'off' if args.disable_voice else 'on'}")
    print(f"voice_mode: {args.voice_mode}")
    print(f"llm_provider: {llm_provider}")
    print(f"rknn_core_mask: {os.getenv(RKNN_CORE_MASK_ENV, 'core0')}")
    print(f"fall_detect: {'off' if args.disable_fall_detect else 'on'}")
    print(f"gps: device={args.gps_device} baud={args.gps_baud}")
    if uses_ir_camera(args.vision_mode):
        print(f"ir_display: {args.ir_display}")
        print(f"ir_model: {args.ir_model}")
    print("=" * 60)
    if args.vision_mode == "dual":
        print(f"可见光默认摄像头: {visible_profile['camera_dev']}")
        print(f"可见光候选摄像头: {visible_candidate_devices}")
        print(f"红外默认摄像头: {ir_profile['camera_dev']}")
        print(f"红外候选摄像头: {ir_candidate_devices}")
    elif args.vision_mode == "visible":
        print(f"可见光默认摄像头: {camera_dev}")
        print(f"可见光候选摄像头: {visible_candidate_devices}")
    else:
        print(f"红外默认摄像头: {camera_dev}")
        print(f"红外候选摄像头: {ir_candidate_devices}")

    if args.person_alert == "voice":
        init_warning_audio()

    visible_window_name = "ELF 2 - AI Fire Rescue Helmet"
    if not args.headless:
        prepare_display_window(visible_window_name)

    stop_event = threading.Event()
    shared_state = SharedState(
        answer_rules=answer_rules,
        device_id=DEVICE_ID,
        vision_mode=args.vision_mode,
        camera_device=format_camera_device_state(
            args.vision_mode,
            visible_profile["camera_dev"] if visible_profile else None,
            ir_profile["camera_dev"] if ir_profile else None,
        ),
        visible_camera_device=visible_profile["camera_dev"] if visible_profile else None,
        ir_camera_device=ir_profile["camera_dev"] if ir_profile else None,
        person_detected=False,
        person_count=0,
        person_score=None,
        person_distance=None,
        person_alert=args.person_alert,
        last_voice_text=None,
        last_assistant_reply=None,
        latest_temperature=None,
        latest_humidity=None,
        latest_sensor_timestamp=None,
        latest_light_lux=None,
        latest_light_timestamp=None,
        light_sensor_error=None,
        gps_status="starting",
        gps_message="定位模块检测中",
        gps_device=None,
        gps_latitude=None,
        gps_longitude=None,
        gps_altitude_m=None,
        gps_utc_time=None,
        gps_satellites=None,
        gps_updated_at=None,
        gps_error=None,
        voice_busy=False,
        audio_output_busy=False,
        manual_push_to_talk=False,
        awaiting_server_message=False,
        assistant_awake_until=0.0,
        fall_detected=False,
        rescue_pending=False,
        rescue_deadline=None,
        suspect_limb_detected=False,
        suspect_limb_count=0,
        suspect_limb_score=None,
        suspect_limb_distance=None,
        runtime_args=args,
        tts_cache={},
    )
    build_tts_cache(shared_state)

    telemetry_thread = None
    light_thread = None
    gps_thread = None
    voice_thread = None
    fall_thread = None
    rescue_thread = None

    if not args.disable_voice:
        voice_thread = threading.Thread(target=voice_chat_loop, args=(shared_state, stop_event), daemon=True)
        voice_thread.start()

    light_thread = threading.Thread(target=light_sensor_loop, args=(shared_state, stop_event), daemon=True)
    light_thread.start()

    gps_thread = threading.Thread(target=gps_loop, args=(shared_state, stop_event, args.gps_device, args.gps_baud), daemon=True)
    gps_thread.start()

    if not args.disable_telemetry:
        telemetry_thread = threading.Thread(
            target=telemetry_loop,
            args=(shared_state, stop_event, args.telemetry_interval),
            daemon=True,
        )
        telemetry_thread.start()

    if not args.disable_fall_detect:
        fall_thread = threading.Thread(target=fall_monitor_loop, args=(shared_state, stop_event), daemon=True)
        rescue_thread = threading.Thread(target=rescue_watchdog_loop, args=(shared_state, stop_event), daemon=True)
        fall_thread.start()
        rescue_thread.start()

    rknn = None
    ir_detector = None
    cap = None
    ir_cap = None
    first_frame = None
    ir_first_frame = None
    visible_camera_dev = visible_profile["camera_dev"] if visible_profile else None
    ir_camera_dev = ir_profile["camera_dev"] if ir_profile else None
    person_present = False
    detected_frames = 0
    missing_frames = 0
    stable_person_count = 0
    stable_person_score = None
    stable_person_distance = None
    suspect_limb_present = False
    suspect_limb_detected_frames = 0
    suspect_limb_missing_frames = 0
    stable_suspect_limb_count = 0
    stable_suspect_limb_score = None
    stable_suspect_limb_distance = None

    try:
        if uses_visible_camera(args.vision_mode):
            rknn = init_model(VISION_MODEL_PATH)
        if uses_ir_camera(args.vision_mode):
            print("\n--> 初始化 Mino 热成像识别模型与运行环境...")
            ir_score = ir_profile["person_score"] if ir_profile else person_score
            ir_detector = MinoThermalDetector(args.ir_model, obj_thresh=ir_score).start()

        if args.vision_mode == "dual":
            cap, active_visible_camera_dev, first_frame = open_working_camera(
                visible_profile["camera_dev"],
                visible_candidate_devices,
                visible_profile["camera_width"],
                visible_profile["camera_height"],
            )
            if cap is None:
                print(
                    "错误: 无法从可见光候选摄像头读取有效画面: "
                    f"{unique_device_list([visible_profile['camera_dev'], *visible_candidate_devices])}"
                )
                return 1
            ir_cap, active_ir_camera_dev, ir_first_frame = open_working_camera(
                ir_profile["camera_dev"],
                ir_candidate_devices,
                ir_profile["camera_width"],
                ir_profile["camera_height"],
            )
            if ir_cap is None:
                print(
                    "错误: 无法从红外候选摄像头读取有效画面: "
                    f"{unique_device_list([ir_profile['camera_dev'], *ir_candidate_devices])}"
                )
                return 1
            visible_camera_dev = active_visible_camera_dev
            ir_camera_dev = active_ir_camera_dev
            shared_state.update(
                camera_device=format_camera_device_state(args.vision_mode, visible_camera_dev, ir_camera_dev),
                visible_camera_device=visible_camera_dev,
                ir_camera_device=ir_camera_dev,
            )
        else:
            source = "ir" if args.vision_mode == "ir" else "visible"
            candidate_devices = ir_candidate_devices if source == "ir" else visible_candidate_devices
            cap, active_camera_dev, first_frame = open_working_camera(camera_dev, candidate_devices, camera_width, camera_height)
            if cap is None:
                print(f"错误: 无法从候选摄像头读取有效画面: {unique_device_list([camera_dev, *candidate_devices])}")
                return 1
            camera_dev = active_camera_dev
            if source == "ir":
                ir_camera_dev = camera_dev
            else:
                visible_camera_dev = camera_dev
            shared_state.update(
                camera_device=format_camera_device_state(args.vision_mode, visible_camera_dev, ir_camera_dev),
                visible_camera_device=visible_camera_dev,
                ir_camera_device=ir_camera_dev,
            )
        print("🎥 视觉监控启动！系统全速运行中... (按 'q' 键退出)")

        while True:
            start_time = time.time()
            if args.vision_mode == "dual":
                if first_frame is not None:
                    visible_frame = first_frame
                    first_frame = None
                    visible_ret_val = True
                else:
                    visible_ret_val, visible_frame = cap.read()
                if ir_first_frame is not None:
                    ir_frame = ir_first_frame
                    ir_first_frame = None
                    ir_ret_val = True
                else:
                    ir_ret_val, ir_frame = ir_cap.read()
                if not visible_ret_val or visible_frame is None:
                    print("未能读取到可见光画面，程序退出。")
                    break
                if not ir_ret_val or ir_frame is None:
                    print("未能读取到红外画面，程序退出。")
                    break

                visible_display, visible_persons = visible_person_detection(
                    visible_frame,
                    rknn,
                    visible_profile["person_score"],
                )
                ir_fps = 1.0 / max(time.time() - start_time, 1e-6)
                ir_display, ir_persons, detections, isolated_limb_detections, _diagnostics = process_ir_frame(
                    ir_frame,
                    ir_detector,
                    ir_fps,
                )
                fps = 1.0 / max(time.time() - start_time, 1e-6)
                visible_display = annotate_visible_display(visible_display, fps, len(visible_persons), visible_camera_dev)
                display = compose_dual_display(visible_display, ir_display)
                if args.print_detections and detections:
                    for detection in detections:
                        left, top, right, bottom = map(int, detection.box)
                        print(
                            f"[thermal] {detection.label} score={detection.score:.2f} "
                            f"box=({left},{top})-({right},{bottom})"
                        )
                current_person_count, current_person_score, current_person_distance = summarize_person_sources(
                    [
                        (visible_persons, visible_frame.shape[0]),
                        (ir_persons, MINO17_YUV_HEIGHT),
                    ]
                )
                suspect_distance_frame_height = MINO17_YUV_HEIGHT
            else:
                if first_frame is not None:
                    frame = first_frame
                    first_frame = None
                    ret_val = True
                else:
                    ret_val, frame = cap.read()
                if not ret_val or frame is None:
                    print("未能读取到画面，程序退出。")
                    break

                fps = 1.0 / max(time.time() - start_time, 1e-6)
                if args.vision_mode == "ir":
                    display, persons, detections, isolated_limb_detections, _diagnostics = process_ir_frame(
                        frame,
                        ir_detector,
                        fps,
                    )
                    if args.print_detections and detections:
                        for detection in detections:
                            left, top, right, bottom = map(int, detection.box)
                            print(
                                f"[thermal] {detection.label} score={detection.score:.2f} "
                                f"box=({left},{top})-({right},{bottom})"
                            )
                    person_sources = [(persons, MINO17_YUV_HEIGHT)]
                    suspect_distance_frame_height = MINO17_YUV_HEIGHT
                else:
                    display, persons = process_visible_frame(frame, rknn, person_score, fps, camera_dev)
                    isolated_limb_detections = []
                    person_sources = [(persons, frame.shape[0])]
                    suspect_distance_frame_height = frame.shape[0]
                current_person_count, current_person_score, current_person_distance = summarize_person_sources(person_sources)

            current_frame_has_person = current_person_count > 0
            current_frame_has_suspect_limb = bool(isolated_limb_detections)
            current_suspect_limb_score = max_person_score(isolated_limb_detections)
            current_suspect_limb_distance = estimate_person_distance(isolated_limb_detections, suspect_distance_frame_height)

            if current_frame_has_person:
                detected_frames += 1
                missing_frames = 0
                if person_present:
                    stable_person_count = current_person_count
                    stable_person_score = current_person_score
                    stable_person_distance = current_person_distance
                elif detected_frames >= PERSON_ENTER_FRAMES:
                    person_present = True
                    stable_person_count = current_person_count
                    stable_person_score = current_person_score
                    stable_person_distance = current_person_distance
                    if args.person_alert == "voice":
                        play_warning_instant()
                    elif args.person_alert == "log":
                        if stable_person_distance is None:
                            print(f"\n[状态更新] 👤 {answer_reply(shared_state, 'person_detected_log', '前方检测到人员。')}")
                        else:
                            print(
                                f"\n[状态更新] 👤 "
                                f"{answer_reply(shared_state, 'person_detected_log_distance', '前方检测到人员，最近{person_distance}。').format(person_distance=format_distance(stable_person_distance))}"
                            )
            else:
                detected_frames = 0
                if person_present:
                    missing_frames += 1
                if person_present and missing_frames >= PERSON_EXIT_FRAMES:
                    if person_present:
                        if args.person_alert == "log":
                            print(f"\n[状态更新] 📉 {answer_reply(shared_state, 'person_left_log', '人员已离开监控画面。')}")
                    person_present = False
                    stable_person_count = 0
                    stable_person_score = None
                    stable_person_distance = None

            if current_frame_has_suspect_limb:
                suspect_limb_detected_frames += 1
                suspect_limb_missing_frames = 0
                if suspect_limb_present:
                    stable_suspect_limb_count = len(isolated_limb_detections)
                    stable_suspect_limb_score = current_suspect_limb_score
                    stable_suspect_limb_distance = current_suspect_limb_distance
                elif suspect_limb_detected_frames >= SUSPECT_LIMB_ENTER_FRAMES:
                    suspect_limb_present = True
                    stable_suspect_limb_count = len(isolated_limb_detections)
                    stable_suspect_limb_score = current_suspect_limb_score
                    stable_suspect_limb_distance = current_suspect_limb_distance
                    suspect_limb_text = answer_reply(shared_state, "suspect_limb_detected_log", "检测到疑似肢体。")
                    if args.person_alert == "voice":
                        speak_text(shared_state, answer_reply(shared_state, "warning_suspect_limb", "检测到疑似肢体，请注意！"), prefix="[⚠️ 红外提醒]")
                    elif args.person_alert == "log":
                        if stable_suspect_limb_distance is None:
                            print(f"\n[状态更新] 🧩 {suspect_limb_text}")
                        else:
                            print(
                                f"\n[状态更新] 🧩 {suspect_limb_text} "
                                f"最近{format_distance(stable_suspect_limb_distance)}。"
                            )
            else:
                suspect_limb_detected_frames = 0
                if suspect_limb_present:
                    suspect_limb_missing_frames += 1
                if suspect_limb_present and suspect_limb_missing_frames >= SUSPECT_LIMB_EXIT_FRAMES:
                    suspect_limb_present = False
                    stable_suspect_limb_count = 0
                    stable_suspect_limb_score = None
                    stable_suspect_limb_distance = None

            shared_state.update(
                person_detected=person_present,
                person_count=stable_person_count,
                person_score=stable_person_score,
                person_distance=stable_person_distance,
                suspect_limb_detected=suspect_limb_present,
                suspect_limb_count=stable_suspect_limb_count,
                suspect_limb_score=stable_suspect_limb_score,
                suspect_limb_distance=stable_suspect_limb_distance,
            )

            if not args.headless:
                cv2.imshow(visible_window_name, display)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        print("\n程序被用户中断")
    finally:
        stop_event.set()
        if voice_thread is not None:
            voice_thread.join(timeout=1)
        if telemetry_thread is not None:
            telemetry_thread.join(timeout=1)
        if gps_thread is not None:
            gps_thread.join(timeout=1)
        if light_thread is not None:
            light_thread.join(timeout=1)
        if fall_thread is not None:
            fall_thread.join(timeout=1)
        if rescue_thread is not None:
            rescue_thread.join(timeout=1)
        if cap is not None:
            cap.release()
        if ir_cap is not None:
            ir_cap.release()
        cv2.destroyAllWindows()
        if ir_detector is not None:
            ir_detector.release()
        if rknn is not None:
            rknn.release()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
