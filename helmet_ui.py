#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Runtime touch UI for the RK3588 rescue helmet."""

from __future__ import annotations

import argparse
import os
import queue
import socket
import time
import tkinter as tk
from tkinter import StringVar, ttk

from PIL import Image

try:
    from PIL import ImageTk
except ImportError:
    ImageTk = None

from audio_routing import apply_pulse_audio_route, configure_audio_environment
from fullscreen_window import prepare_kiosk_window, show_and_lock_kiosk_window
import gps_sensor
from launcher_config import can_launch_gui
from hardware_selftest import format_hardware_failures
from helmet_runtime import HelmetRuntimeController, RuntimeConfig
from sender import DEVICE_ID, SERVER_URL


UI_REFRESH_MS = 80
STATUS_REFRESH_MS = 500
BG_COLOR = "#10151b"
SURFACE_COLOR = "#18212b"
PANEL_COLOR = "#0f1a24"
CARD_COLOR = "#223140"
ACCENT = "#d86f28"
ACCENT_ALT = "#237a73"
TEXT_COLOR = "#edf2f4"
SUBTEXT_COLOR = "#c5d0da"
WARN_COLOR = "#c73e1d"
OK_COLOR = "#2a9d8f"
DIM_COLOR = "#7b8794"

TITLE_FONT = ("DejaVu Sans", 20, "bold")
SECTION_FONT = ("DejaVu Sans", 15, "bold")
BODY_FONT = ("DejaVu Sans", 12)
SMALL_FONT = ("DejaVu Sans", 10)
METRIC_FONT = ("DejaVu Sans", 18, "bold")
COMPACT_METRIC_FONT = ("DejaVu Sans", 15, "bold")
WINDOWED_MINSIZE = (1200, 760)
LOW_LIGHT_LUX_THRESHOLD = float(os.getenv("HELMEET_LOW_LIGHT_LUX", "50"))
LOW_LIGHT_TIP_TEXT = "光照较暗，可以开启红外识别"
LOW_LIGHT_TIP_SECONDS = float(os.getenv("HELMEET_LOW_LIGHT_TIP_SECONDS", "4.0"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="智能头盔运行态触控界面")
    parser.add_argument("--windowed", action="store_true", help="窗口模式启动，不自动全屏")
    parser.add_argument("--vision-mode", choices=["visible", "ir", "dual"], default=None, help="启动时使用的视觉模式")
    parser.add_argument("--camera-dev", default=None, help="摄像头设备节点")
    parser.add_argument("--visible-camera-dev", default=None, help="可见光摄像头设备节点")
    parser.add_argument("--ir-camera-dev", default=None, help="红外摄像头设备节点")
    parser.add_argument("--ir-model", default=None, help="Mino 热成像 RKNN 模型路径")
    parser.add_argument("--person-score", type=float, default=None, help="人员识别阈值")
    parser.add_argument("--disable-telemetry", action="store_true", help="关闭温湿度后台上传")
    parser.add_argument("--disable-voice", action="store_true", help="关闭后台语音问答")
    parser.add_argument("--disable-fall-detect", action="store_true", help="关闭 MPU6050 摔倒检测线程")
    parser.add_argument("--gps-device", default=None, help="GPS 串口设备，例如 /dev/ttyS9；默认 auto")
    parser.add_argument("--gps-baud", type=int, default=None, help="GPS 串口波特率，ATGM336H 常见为 9600")
    return parser.parse_args()


def get_local_ip() -> str:
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        addr = sock.getsockname()[0]
        sock.close()
        return addr
    except Exception:
        try:
            return socket.gethostbyname(socket.gethostname())
        except Exception:
            return "未知"


def build_runtime_config(args: argparse.Namespace) -> RuntimeConfig:
    config = RuntimeConfig.default()
    if args.vision_mode is not None:
        config.vision_mode = args.vision_mode
    if args.camera_dev is not None:
        config.camera_dev = args.camera_dev
    if args.visible_camera_dev is not None:
        config.visible_camera_dev = args.visible_camera_dev
    if args.ir_camera_dev is not None:
        config.ir_camera_dev = args.ir_camera_dev
    if args.ir_model is not None:
        config.ir_model = args.ir_model
    if args.person_score is not None:
        config.person_score = args.person_score
    if args.disable_telemetry:
        config.disable_telemetry = True
    if args.disable_voice:
        config.disable_voice = True
    if args.disable_fall_detect:
        config.disable_fall_detect = True
    if args.gps_device is not None:
        config.gps_device = args.gps_device
    if args.gps_baud is not None:
        config.gps_baud = args.gps_baud
    return config


def gps_display_values(snapshot: dict) -> dict[str, str]:
    values = {
        "status": "定位模块检测中",
        "latitude": "--",
        "longitude": "--",
        "altitude": "--",
        "utc_time": "--",
    }
    status = snapshot.get("gps_status")
    if status == "failed":
        values["status"] = "定位模块启用失败"
        return values
    if status == "no_signal":
        values["status"] = "未检测到卫星信号"
        return values
    if status == "signal":
        values["status"] = "检测到卫星信号，等待定位"
        return values
    if status == "fix":
        latitude = snapshot.get("gps_latitude")
        longitude = snapshot.get("gps_longitude")
        if latitude is None or longitude is None:
            values["status"] = "检测到卫星信号，等待定位"
            return values
        values["status"] = "定位正常"
        values["latitude"] = f"{float(latitude):.7f}"
        values["longitude"] = f"{float(longitude):.7f}"
        altitude = snapshot.get("gps_altitude_m")
        utc_time = snapshot.get("gps_utc_time")
        values["altitude"] = f"{float(altitude):.1f} m" if altitude is not None else "--"
        values["utc_time"] = gps_sensor.normalize_utc_time_text(utc_time) or "--"
        return values
    message = snapshot.get("gps_message")
    if message:
        values["status"] = str(message)
    return values


def format_light_lux(value) -> str:
    if value is None:
        return "-- lux"
    try:
        return f"{float(value):.1f} lux"
    except (TypeError, ValueError):
        return "-- lux"


def should_show_low_light_tip(snapshot: dict, threshold: float = LOW_LIGHT_LUX_THRESHOLD) -> bool:
    if snapshot.get("vision_mode") != "visible":
        return False
    try:
        return float(snapshot.get("latest_light_lux")) < threshold
    except (TypeError, ValueError):
        return False


def format_vision_mode_label(mode: str | None) -> str:
    labels = {
        "visible": "可见光",
        "ir": "红外",
        "dual": "可见光+红外",
    }
    return labels.get(mode or "", "未知")


def format_person_alert_button_label(mode: str | None) -> str:
    return "人员语音提醒：开" if mode == "voice" else "人员语音提醒：关"


def format_hardware_selftest_tip(snapshot: dict) -> str:
    if snapshot.get("hardware_selftest_running"):
        return "硬件自检中：正在检测可见光摄像头、红外摄像头、MPU6050、GY-30、SHT3X-DIS、ATGM336H。"
    failures = snapshot.get("hardware_selftest_failures") or []
    if failures:
        return format_hardware_failures(failures, max_detail_chars=36)
    results = snapshot.get("hardware_selftest_results") or []
    if results:
        return f"硬件自检通过：{len(results)}个模块工作正常。"
    return ""


def is_hardware_selftest_message(message: str) -> bool:
    return str(message).startswith("硬件自检")


class HelmetRuntimeUI:
    def __init__(self, root: tk.Tk, windowed: bool = False, config: RuntimeConfig | None = None):
        self.root = root
        self.windowed = windowed
        self.log_queue: queue.Queue[str] = queue.Queue()
        self.event_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.runtime = HelmetRuntimeController(config=config or RuntimeConfig.default(), log_callback=self._queue_log)
        self.video_photo = None
        self.running = True
        self.server_feedback_until = 0.0

        self.mode_var = StringVar(value=self.runtime.current_mode())
        self.mode_display_var = StringVar(value=format_vision_mode_label(self.runtime.current_mode()))
        self.status_var = StringVar(value="启动中")
        self.device_var = StringVar(value=DEVICE_ID)
        self.server_var = StringVar(value=SERVER_URL)
        self.ip_var = StringVar(value=get_local_ip())
        self.clock_var = StringVar(value="")
        self.person_var = StringVar(value="未检测到")
        self.distance_var = StringVar(value="未知")
        self.temp_var = StringVar(value="--.- °C")
        self.humi_var = StringVar(value="--.- %")
        self.light_var = StringVar(value="-- lux")
        self.gps_status_var = StringVar(value="定位模块检测中")
        self.gps_lat_var = StringVar(value="--")
        self.gps_lon_var = StringVar(value="--")
        self.gps_alt_var = StringVar(value="--")
        self.gps_time_var = StringVar(value="--")
        self.camera_var = StringVar(value="连接中")
        self.voice_var = StringVar(value="等待语音")
        self.alert_var = StringVar(value="无告警")
        self.person_alert_var = StringVar(value=format_person_alert_button_label(self.runtime.current_person_alert()))
        self.server_status_var = StringVar(value="待命")
        self.last_runtime_tip = "系统正在启动，请稍候。"
        self.low_light_tip_active = False
        self.low_light_condition_active = False
        self.low_light_tip_until = 0.0
        self.hardware_tip_var = StringVar(value="硬件自检：等待启动。")
        self.tip_var = StringVar(value=self.last_runtime_tip)
        self.hq_button_text_var = StringVar(value="按住呼叫总部")

        self._configure_window()
        self._configure_styles()
        self._build_layout()
        show_and_lock_kiosk_window(self.root, windowed=self.windowed, fallback_size=WINDOWED_MINSIZE)
        self.runtime.start()
        self._schedule_tasks()

    def _configure_window(self) -> None:
        self.root.title("ELF 2 智能头盔")
        self.root.configure(bg=BG_COLOR)
        prepare_kiosk_window(self.root, windowed=self.windowed, windowed_minsize=WINDOWED_MINSIZE)
        self.root.bind("<Escape>", self._on_escape)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _configure_styles(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Root.TFrame", background=BG_COLOR)
        style.configure("Panel.TFrame", background=PANEL_COLOR)
        style.configure("Section.TLabel", background=BG_COLOR, foreground=TEXT_COLOR, font=SECTION_FONT)
        style.configure("PanelTitle.TLabel", background=PANEL_COLOR, foreground=TEXT_COLOR, font=SECTION_FONT)
        style.configure("InfoLabel.TLabel", background=PANEL_COLOR, foreground=DIM_COLOR, font=SMALL_FONT)
        style.configure("InfoValue.TLabel", background=PANEL_COLOR, foreground=TEXT_COLOR, font=BODY_FONT)
        style.configure("MetricLabel.TLabel", background=CARD_COLOR, foreground=SUBTEXT_COLOR, font=SMALL_FONT)
        style.configure("MetricValue.TLabel", background=CARD_COLOR, foreground=TEXT_COLOR, font=METRIC_FONT)
        style.configure("MetricValueCompact.TLabel", background=CARD_COLOR, foreground=TEXT_COLOR, font=COMPACT_METRIC_FONT)
        style.configure("Mode.TRadiobutton", background=PANEL_COLOR, foreground=TEXT_COLOR, font=BODY_FONT)

    def _build_layout(self) -> None:
        shell = ttk.Frame(self.root, style="Root.TFrame", padding=16)
        shell.pack(fill="both", expand=True)
        shell.columnconfigure(0, weight=9)
        shell.columnconfigure(1, weight=5)
        shell.rowconfigure(1, weight=1)

        header = tk.Frame(shell, bg=BG_COLOR)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 12))
        header.columnconfigure(0, weight=1)
        tk.Label(header, text="ELF 2 火灾救援智能头盔", bg=BG_COLOR, fg=TEXT_COLOR, font=TITLE_FONT).grid(row=0, column=0, sticky="w")
        tk.Label(header, textvariable=self.status_var, bg=ACCENT_ALT, fg=TEXT_COLOR, font=BODY_FONT, padx=14, pady=8).grid(row=0, column=1, padx=8)
        tk.Label(header, textvariable=self.clock_var, bg=SURFACE_COLOR, fg=TEXT_COLOR, font=BODY_FONT, padx=14, pady=8).grid(row=0, column=2, padx=8)
        tk.Button(
            header,
            text="退出界面",
            command=self.close,
            bg=CARD_COLOR,
            fg=TEXT_COLOR,
            activebackground=ACCENT,
            activeforeground=TEXT_COLOR,
            relief="flat",
            font=BODY_FONT,
            padx=16,
            pady=8,
        ).grid(row=0, column=3)

        left = tk.Frame(shell, bg=BG_COLOR)
        left.grid(row=1, column=0, sticky="nsew", padx=(0, 12))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)
        left.rowconfigure(2, weight=0)

        ttk.Label(left, text="实时画面", style="Section.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 8))
        video_panel = tk.Frame(left, bg=PANEL_COLOR, padx=12, pady=12)
        video_panel.grid(row=1, column=0, sticky="nsew")
        video_panel.columnconfigure(0, weight=1)
        video_panel.rowconfigure(0, weight=1)
        self.video_label = tk.Label(video_panel, bg="#05090d", fg=SUBTEXT_COLOR, text="正在加载摄像头画面...", font=BODY_FONT)
        self.video_label.grid(row=0, column=0, sticky="nsew")

        footer = tk.Frame(left, bg=BG_COLOR)
        footer.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        footer.columnconfigure(0, weight=1)
        footer.columnconfigure(1, weight=1)
        footer.columnconfigure(2, weight=1)
        self._metric_card(footer, 0, 0, "前方人员", self.person_var)
        self._metric_card(footer, 0, 1, "最近距离", self.distance_var)
        self._metric_card(footer, 0, 2, "当前模式", self.mode_display_var)

        right = tk.Frame(shell, bg=BG_COLOR)
        right.grid(row=1, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=0)
        right.rowconfigure(1, weight=0)
        right.rowconfigure(2, weight=0)
        right.rowconfigure(3, weight=1, minsize=130)

        sensor_panel = tk.Frame(right, bg=PANEL_COLOR, padx=12, pady=10)
        sensor_panel.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        sensor_panel.columnconfigure(0, weight=1)
        sensor_panel.columnconfigure(1, weight=1)
        ttk.Label(sensor_panel, text="环境感知", style="PanelTitle.TLabel").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))
        self._metric_card(
            sensor_panel,
            1,
            0,
            "温度",
            self.temp_var,
            parent_bg=CARD_COLOR,
            value_style="MetricValueCompact.TLabel",
            card_padx=10,
            card_pady=8,
            grid_padx=4,
            grid_pady=4,
            value_pady=3,
        )
        self._metric_card(
            sensor_panel,
            1,
            1,
            "湿度",
            self.humi_var,
            parent_bg=CARD_COLOR,
            value_style="MetricValueCompact.TLabel",
            card_padx=10,
            card_pady=8,
            grid_padx=4,
            grid_pady=4,
            value_pady=3,
        )
        self._info_row(sensor_panel, 2, "光照强度", self.light_var, pady=2)
        self._info_row(sensor_panel, 3, "定位状态", self.gps_status_var, pady=2)
        self._info_row(sensor_panel, 4, "纬度", self.gps_lat_var, pady=2)
        self._info_row(sensor_panel, 5, "经度", self.gps_lon_var, pady=2)
        self._info_row(sensor_panel, 6, "海拔", self.gps_alt_var, pady=2)
        self._info_row(sensor_panel, 7, "UTC 时间", self.gps_time_var, pady=2)

        state_panel = tk.Frame(right, bg=PANEL_COLOR, padx=12, pady=10)
        state_panel.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        state_panel.columnconfigure(0, weight=1, uniform="state")
        state_panel.columnconfigure(2, weight=1, uniform="state")
        ttk.Label(state_panel, text="设备状态", style="PanelTitle.TLabel").grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 6))
        state_left = tk.Frame(state_panel, bg=PANEL_COLOR)
        state_left.grid(row=1, column=0, sticky="nsew", padx=(0, 10))
        state_left.columnconfigure(1, weight=1)
        tk.Frame(state_panel, bg=DIM_COLOR, width=1).grid(row=1, column=1, sticky="ns")
        state_right = tk.Frame(state_panel, bg=PANEL_COLOR)
        state_right.grid(row=1, column=2, sticky="nsew", padx=(10, 0))
        state_right.columnconfigure(1, weight=1)
        self._info_row(state_left, 0, "设备 ID", self.device_var, pady=2, wraplength=150)
        self._info_row(state_left, 1, "网络地址", self.ip_var, pady=2, wraplength=150)
        self._info_row(state_left, 2, "服务器", self.server_var, pady=2, wraplength=150)
        self._info_row(state_right, 0, "摄像头", self.camera_var, pady=2, wraplength=150)
        self._info_row(state_right, 1, "语音状态", self.voice_var, pady=2, wraplength=150)
        self._info_row(state_right, 2, "安全状态", self.alert_var, pady=2, wraplength=150)

        action_panel = tk.Frame(right, bg=PANEL_COLOR, padx=12, pady=10)
        action_panel.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        action_panel.columnconfigure(0, weight=1)
        action_panel.columnconfigure(1, weight=1)
        ttk.Label(action_panel, text="触控操作", style="PanelTitle.TLabel").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))

        mode_row = tk.Frame(action_panel, bg=PANEL_COLOR)
        mode_row.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        mode_row.columnconfigure(0, weight=1, uniform="mode")
        mode_row.columnconfigure(1, weight=1, uniform="mode")
        mode_row.columnconfigure(2, weight=1, uniform="mode")
        ttk.Radiobutton(
            mode_row,
            text="可见光",
            value="visible",
            variable=self.mode_var,
            style="Mode.TRadiobutton",
            command=self._switch_mode,
        ).grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(
            mode_row,
            text="红外",
            value="ir",
            variable=self.mode_var,
            style="Mode.TRadiobutton",
            command=self._switch_mode,
        ).grid(row=0, column=1, sticky="w", padx=(8, 0))
        ttk.Radiobutton(
            mode_row,
            text="可见光+红外",
            value="dual",
            variable=self.mode_var,
            style="Mode.TRadiobutton",
            command=self._switch_mode,
        ).grid(row=0, column=2, sticky="w", padx=(8, 0))

        tk.Button(
            action_panel,
            text="刷新温湿度",
            command=self._refresh_sensor_now,
            bg=CARD_COLOR,
            fg=TEXT_COLOR,
            activebackground=ACCENT_ALT,
            activeforeground=TEXT_COLOR,
            relief="flat",
            font=BODY_FONT,
            padx=14,
            pady=8,
        ).grid(row=2, column=0, sticky="ew", padx=(0, 6), pady=(0, 8))
        tk.Button(
            action_panel,
            text="一键求援",
            command=self._send_manual_rescue,
            bg=WARN_COLOR,
            fg=TEXT_COLOR,
            activebackground="#df5330",
            activeforeground=TEXT_COLOR,
            relief="flat",
            font=("DejaVu Sans", 12, "bold"),
            padx=14,
            pady=8,
        ).grid(row=2, column=1, sticky="ew", padx=(6, 0), pady=(0, 8))

        self.person_alert_button = tk.Button(
            action_panel,
            textvariable=self.person_alert_var,
            command=self._toggle_person_alert,
            bg=CARD_COLOR,
            fg=TEXT_COLOR,
            activebackground=ACCENT_ALT,
            activeforeground=TEXT_COLOR,
            relief="flat",
            font=BODY_FONT,
            padx=14,
            pady=8,
        )
        self.person_alert_button.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        self._sync_person_alert_button(self.runtime.current_person_alert())

        contact_frame = tk.Frame(action_panel, bg=PANEL_COLOR)
        contact_frame.grid(row=4, column=0, columnspan=2, sticky="ew")
        contact_frame.columnconfigure(0, weight=1)
        self.hq_button = tk.Button(
            contact_frame,
            textvariable=self.hq_button_text_var,
            bg=ACCENT,
            fg=TEXT_COLOR,
            activebackground="#ef8a3c",
            activeforeground=TEXT_COLOR,
            relief="flat",
            font=("DejaVu Sans", 12, "bold"),
            padx=16,
            pady=10,
        )
        self.hq_button.grid(row=0, column=0, sticky="ew")
        self.hq_button.bind("<ButtonPress-1>", self._on_hq_button_press)
        self.hq_button.bind("<ButtonRelease-1>", self._on_hq_button_release)
        tk.Label(
            action_panel,
            textvariable=self.server_status_var,
            bg=PANEL_COLOR,
            fg=SUBTEXT_COLOR,
            font=SMALL_FONT,
            anchor="w",
        ).grid(row=5, column=0, columnspan=2, sticky="ew", pady=(5, 0))

        tip_panel = tk.Frame(right, bg=PANEL_COLOR, padx=12, pady=10)
        tip_panel.grid(row=3, column=0, sticky="nsew")
        tip_panel.columnconfigure(0, weight=1, uniform="tips")
        tip_panel.columnconfigure(2, weight=1, uniform="tips")
        tip_panel.rowconfigure(1, weight=1)
        ttk.Label(tip_panel, text="运行提示", style="PanelTitle.TLabel").grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 6))
        hardware_tip_panel = tk.Frame(tip_panel, bg=PANEL_COLOR)
        hardware_tip_panel.grid(row=1, column=0, sticky="nsew", padx=(0, 10))
        hardware_tip_panel.columnconfigure(0, weight=1)
        hardware_tip_panel.rowconfigure(1, weight=1)
        ttk.Label(hardware_tip_panel, text="硬件自检", style="InfoLabel.TLabel").grid(row=0, column=0, sticky="w")
        tk.Label(
            hardware_tip_panel,
            textvariable=self.hardware_tip_var,
            bg=PANEL_COLOR,
            fg=SUBTEXT_COLOR,
            justify="left",
            anchor="nw",
            wraplength=170,
            font=SMALL_FONT,
        ).grid(row=1, column=0, sticky="nsew", pady=(2, 0))
        tk.Frame(tip_panel, bg=DIM_COLOR, width=1).grid(row=1, column=1, sticky="ns")
        runtime_tip_panel = tk.Frame(tip_panel, bg=PANEL_COLOR)
        runtime_tip_panel.grid(row=1, column=2, sticky="nsew", padx=(10, 0))
        runtime_tip_panel.columnconfigure(0, weight=1)
        runtime_tip_panel.rowconfigure(1, weight=1)
        ttk.Label(runtime_tip_panel, text="运行信息", style="InfoLabel.TLabel").grid(row=0, column=0, sticky="w")
        tk.Label(
            runtime_tip_panel,
            textvariable=self.tip_var,
            bg=PANEL_COLOR,
            fg=SUBTEXT_COLOR,
            justify="left",
            anchor="nw",
            wraplength=170,
            font=BODY_FONT,
        ).grid(row=1, column=0, sticky="nsew", pady=(2, 0))

    def _metric_card(
        self,
        parent: tk.Widget,
        row: int,
        column: int,
        title: str,
        value_var: StringVar,
        parent_bg: str = CARD_COLOR,
        value_style: str = "MetricValue.TLabel",
        card_padx: int = 12,
        card_pady: int = 12,
        grid_padx: int = 6,
        grid_pady: int = 6,
        value_pady: int = 6,
    ) -> None:
        card = tk.Frame(parent, bg=parent_bg, padx=card_padx, pady=card_pady)
        card.grid(row=row, column=column, sticky="nsew", padx=grid_padx, pady=grid_pady)
        if isinstance(parent, tk.Frame):
            try:
                parent.columnconfigure(column, weight=1)
            except Exception:
                pass
        ttk.Label(card, text=title, style="MetricLabel.TLabel").pack(anchor="w")
        ttk.Label(card, textvariable=value_var, style=value_style).pack(anchor="w", pady=(value_pady, 0))

    def _info_row(self, parent: tk.Widget, row: int, title: str, value_var: StringVar, pady: int = 4, wraplength: int = 260) -> None:
        ttk.Label(parent, text=title, style="InfoLabel.TLabel").grid(row=row, column=0, sticky="nw", padx=(0, 12), pady=pady)
        ttk.Label(parent, textvariable=value_var, style="InfoValue.TLabel", wraplength=wraplength, justify="left").grid(row=row, column=1, sticky="ew", pady=pady)

    def _queue_log(self, message: str) -> None:
        self.log_queue.put(message)

    def _schedule_tasks(self) -> None:
        self._poll_runtime()
        self._update_status()
        self._update_video()

    def _poll_runtime(self) -> None:
        try:
            while True:
                message = self.log_queue.get_nowait()
                if is_hardware_selftest_message(message):
                    self.hardware_tip_var.set(message)
                    continue
                self.last_runtime_tip = message
                if not self.low_light_tip_active:
                    self.tip_var.set(message)
        except queue.Empty:
            pass
        try:
            while True:
                event_name, payload = self.event_queue.get_nowait()
                if event_name == "contact_result":
                    ok, message = payload
                    self._after_contact_send(bool(ok), str(message))
                elif event_name == "rescue_result":
                    self._after_rescue_send(bool(payload))
        except queue.Empty:
            pass
        if self.running:
            self.root.after(STATUS_REFRESH_MS, self._poll_runtime)

    def _update_status(self) -> None:
        self.clock_var.set(time.strftime("%Y-%m-%d %H:%M:%S"))
        self.ip_var.set(get_local_ip())
        snapshot = self.runtime.snapshot()
        person_count = snapshot.get("person_count") or 0
        person_distance = snapshot.get("person_distance")
        suspect_limb_detected = bool(snapshot.get("suspect_limb_detected"))
        suspect_limb_count = snapshot.get("suspect_limb_count") or 0
        suspect_limb_distance = snapshot.get("suspect_limb_distance")
        temp = snapshot.get("latest_temperature")
        humi = snapshot.get("latest_humidity")
        light_lux = snapshot.get("latest_light_lux")
        gps_values = gps_display_values(snapshot)
        camera_device = snapshot.get("camera_device") or "未连接"
        last_voice = snapshot.get("last_voice_text") or "等待语音"
        rescue_pending = bool(snapshot.get("rescue_pending"))
        fall_detected = bool(snapshot.get("fall_detected"))
        runtime_error = snapshot.get("runtime_error")
        fps = snapshot.get("latest_fps")
        ptt_active = bool(snapshot.get("hq_push_to_talk"))
        current_mode = snapshot.get("vision_mode") or self.runtime.current_mode()
        person_alert_mode = snapshot.get("person_alert") or self.runtime.current_person_alert()

        if self.runtime.is_active():
            self.status_var.set("运行中")
        else:
            self.status_var.set("异常" if runtime_error else "待机")

        self.mode_display_var.set(format_vision_mode_label(current_mode))
        self._sync_person_alert_button(person_alert_mode)
        self.person_var.set(f"{person_count} 人" if person_count > 0 else "未检测到")
        self.distance_var.set(self._format_distance(person_distance))
        self.temp_var.set(f"{temp:.1f} °C" if temp is not None else "--.- °C")
        self.humi_var.set(f"{humi:.1f} %" if humi is not None else "--.- %")
        self.light_var.set(format_light_lux(light_lux))
        self.gps_status_var.set(gps_values["status"])
        self.gps_lat_var.set(gps_values["latitude"])
        self.gps_lon_var.set(gps_values["longitude"])
        self.gps_alt_var.set(gps_values["altitude"])
        self.gps_time_var.set(gps_values["utc_time"])
        self.camera_var.set(f"{camera_device}" + (f" / {fps:.1f} FPS" if fps else ""))
        if ptt_active:
            self.voice_var.set("总部录音中")
            self.hq_button_text_var.set("松开发送到总部")
        else:
            self.voice_var.set(last_voice[:18] if last_voice else "等待语音")
            self.hq_button_text_var.set("按住呼叫总部")

        if runtime_error:
            self.alert_var.set(f"异常: {runtime_error[:20]}")
        elif rescue_pending:
            self.alert_var.set("等待确认是否求援")
        elif fall_detected:
            self.alert_var.set("已触发求援状态")
        elif person_count > 0:
            self.alert_var.set("前方检测到人员")
        elif suspect_limb_detected:
            self.alert_var.set("检测到疑似肢体")
        else:
            self.alert_var.set("无告警")

        now = time.time()
        if now < self.server_feedback_until:
            pass
        else:
            self.server_status_var.set("待命")

        hardware_tip = format_hardware_selftest_tip(snapshot)
        low_light_now = should_show_low_light_tip(snapshot)
        if hardware_tip:
            self.hardware_tip_var.set(hardware_tip)
        if low_light_now and not self.low_light_condition_active:
            self.low_light_condition_active = True
            self.low_light_tip_active = True
            self.low_light_tip_until = now + LOW_LIGHT_TIP_SECONDS
            self.tip_var.set(LOW_LIGHT_TIP_TEXT)
        elif not low_light_now:
            self.low_light_condition_active = False
            if self.low_light_tip_active:
                self.low_light_tip_active = False
                self.low_light_tip_until = 0.0
                self.tip_var.set(self.last_runtime_tip)
        elif self.low_light_tip_active and now >= self.low_light_tip_until:
            self.low_light_tip_active = False
            self.low_light_tip_until = 0.0
            self.tip_var.set(self.last_runtime_tip)

        if self.running:
            self.root.after(STATUS_REFRESH_MS, self._update_status)

    def _update_video(self) -> None:
        frame = self.runtime.get_latest_frame()
        if frame is not None:
            image = Image.fromarray(frame[:, :, ::-1])
            width = max(640, self.video_label.winfo_width())
            height = max(360, self.video_label.winfo_height())
            image.thumbnail((width, height))
            self.video_photo = self._build_tk_photo(image)
            self.video_label.configure(image=self.video_photo, text="")
        elif not self.runtime.is_active():
            runtime_error = self.runtime.snapshot().get("runtime_error")
            if runtime_error:
                self.video_label.configure(image="", text=f"实时画面不可用\n{str(runtime_error)[:80]}")
            else:
                self.video_label.configure(image="", text="实时画面不可用")

        if self.running:
            self.root.after(UI_REFRESH_MS, self._update_video)

    def _build_tk_photo(self, image: Image.Image):
        if ImageTk is not None:
            return ImageTk.PhotoImage(image=image)
        if image.mode != "RGB":
            image = image.convert("RGB")
        width, height = image.size
        ppm_data = f"P6 {width} {height} 255\n".encode("ascii") + image.tobytes()
        return tk.PhotoImage(data=ppm_data, format="PPM")

    def _format_distance(self, distance) -> str:
        if distance is None:
            return "未知"
        if distance <= 1.5:
            return f"约 {distance:.1f} 米"
        return f"约 {distance:.0f} 米"

    def _switch_mode(self) -> None:
        mode = self.mode_var.get()
        self.status_var.set("切换中")
        self.mode_display_var.set(format_vision_mode_label(mode))
        self.last_runtime_tip = f"正在切换到{format_vision_mode_label(mode)}模式。"
        self.low_light_tip_active = False
        self.low_light_condition_active = False
        self.low_light_tip_until = 0.0
        self.tip_var.set(self.last_runtime_tip)
        self.runtime.restart(vision_mode=mode)

    def _sync_person_alert_button(self, mode: str | None) -> None:
        self.person_alert_var.set(format_person_alert_button_label(mode))
        if not hasattr(self, "person_alert_button"):
            return
        enabled = mode == "voice"
        self.person_alert_button.configure(
            bg=ACCENT_ALT if enabled else CARD_COLOR,
            activebackground=ACCENT if enabled else ACCENT_ALT,
        )

    def _toggle_person_alert(self) -> None:
        next_mode = "off" if self.runtime.current_person_alert() == "voice" else "voice"
        mode = self.runtime.set_person_alert(next_mode)
        self._sync_person_alert_button(mode)
        self._set_server_feedback("人员语音提醒已开启。" if mode == "voice" else "人员语音提醒已关闭。")

    def _refresh_sensor_now(self) -> None:
        temp, humi = self.runtime.refresh_sensor_now()
        if temp is None or humi is None:
            self._set_server_feedback("温湿度刷新失败。")
        else:
            self.temp_var.set(f"{temp:.1f} °C")
            self.humi_var.set(f"{humi:.1f} %")
            self._set_server_feedback("温湿度已刷新。")

    def _on_hq_button_press(self, _event=None) -> None:
        ok, message = self.runtime.start_push_to_talk()
        self._set_server_feedback(message)

    def _on_hq_button_release(self, _event=None) -> None:
        if not self.runtime.snapshot().get("hq_push_to_talk"):
            return
        self._set_server_feedback("录音结束，正在发送到总部...")
        self.runtime.finish_push_to_talk_async(
            after_send=lambda ok, message: self.event_queue.put(("contact_result", (ok, message)))
        )

    def _after_contact_send(self, ok: bool, message: str) -> None:
        self._set_server_feedback(message if message else ("已转发给总部。" if ok else "总部语音发送失败。"))

    def _send_manual_rescue(self) -> None:
        self._set_server_feedback("正在发送求援请求...")
        self.runtime.send_manual_rescue_async(after_send=lambda ok: self.event_queue.put(("rescue_result", ok)))

    def _after_rescue_send(self, ok: bool) -> None:
        self._set_server_feedback("求援请求已发送。" if ok else "求援请求发送失败。")

    def _set_server_feedback(self, text: str, hold_seconds: float = 4.0) -> None:
        self.server_status_var.set(text)
        self.server_feedback_until = time.time() + hold_seconds

    def _on_escape(self, _event=None) -> None:
        if self.root.attributes("-fullscreen"):
            self.root.attributes("-fullscreen", False)
        else:
            self.close()

    def close(self) -> None:
        self.running = False
        self.runtime.stop()
        self.root.destroy()


def main() -> int:
    args = parse_args()
    audio_env, audio_route = configure_audio_environment()
    os.environ.update(audio_env)
    apply_pulse_audio_route(audio_route, env=audio_env)
    if not can_launch_gui():
        print("当前环境不可用图形界面，请检查 DISPLAY/WAYLAND 或安装 tkinter。")
        print("如果是在 SSH/串口终端操作板端显示器，通常需要在命令前加 DISPLAY=:0。")
        return 1
    root = tk.Tk()
    HelmetRuntimeUI(root, windowed=args.windowed, config=build_runtime_config(args))
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
