#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Touch-friendly boot launcher for the RK3588 rescue helmet."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import StringVar, ttk

from audio_routing import configure_audio_environment
from fullscreen_window import prepare_kiosk_window, show_and_lock_kiosk_window


ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable or "python3"
LOG_DIR = ROOT / "logs"


def env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


READ_QUEUE_MS = 80
POLL_PROCESS_MS = 300
WINDOW_MONITOR_MS = 600
TERMINATE_TIMEOUT_SECONDS = 5
WINDOW_CLOSED_STOP_DELAY_MS = 800
CAMERA_HANDOFF_DELAY_MS = max(0, env_int("HELMEET_CAMERA_HANDOFF_DELAY_MS", 3500))
STALE_PROCESS_TERMINATE_TIMEOUT_SECONDS = 2.0
WINDOW_MISSING_LIMIT = 2
WINDOW_COVERED_LIMIT = 2
XPROP_TIMEOUT_SECONDS = 0.25
HANDOFF_TARGET_KEYS = {"ui"}
CAMERA_ACTION_KEYS = {"ui", "main", "vision", "camera", "irperson"}
CAMERA_LAUNCHER_MODES = {"ui", "main", "all", "helmet", "core", "vision", "camera", "irperson"}
STALE_CAMERA_PROCESS_MARKERS = (
    "camera_yolov5.py",
    "mino_ir_detector.py",
    "usb_camera_preview.py",
    "helmet_ui.py",
    "ai_helmet_core.py",
)
RESTORE_WINDOW_DELAYS_MS = (0, 120, 400, 900, 1600)
CHILD_WINDOW_CLOSED_MARKERS = (
    "识别窗口已关闭，停止可见光识别任务。",
    "识别窗口已关闭，停止红外识别任务。",
)

BG_COLOR = "#10151b"
PANEL_COLOR = "#17212b"
SURFACE_COLOR = "#21303d"
TEXT_COLOR = "#edf2f4"
SUBTEXT_COLOR = "#b8c4ce"
ACCENT = "#2a9d8f"
ACCENT_WARN = "#d86f28"
ACCENT_DANGER = "#c73e1d"
BUTTON_ACTIVE = "#304557"

TITLE_FONT = ("DejaVu Sans", 22, "bold")
BODY_FONT = ("DejaVu Sans", 13)
BUTTON_FONT = ("DejaVu Sans", 15, "bold")
SMALL_FONT = ("DejaVu Sans", 10)
LOG_FONT = ("DejaVu Sans Mono", 10)
WINDOWED_MINSIZE = (980, 650)


@dataclass(frozen=True)
class LaunchAction:
    key: str
    title: str
    detail: str
    command: tuple[str, ...]
    accent: str = ACCENT
    window_titles: tuple[str, ...] = ()


@dataclass(frozen=True)
class X11WindowStatus:
    exists: bool
    topmost: bool
    top_title: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ELF 2 触屏启动面板")
    parser.add_argument("--windowed", action="store_true", help="窗口模式启动，不自动全屏")
    parser.add_argument("--display", default=None, help="指定 DISPLAY，例如 :0")
    return parser.parse_args()


def default_display() -> str | None:
    if os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"):
        return None
    for display in (":0", ":1"):
        socket = Path("/tmp/.X11-unix") / f"X{display[1:]}"
        if socket.exists():
            return display
    return None


def candidate_pythonpaths() -> list[Path]:
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    return [
        Path.home() / ".local" / "lib" / version / "site-packages",
        Path.home() / ".local.bak" / "lib" / version / "site-packages",
    ]


def build_child_env(display: str | None = None) -> dict[str, str]:
    env = dict(os.environ)
    if display:
        env["DISPLAY"] = display
    env["PYTHONUNBUFFERED"] = "1"

    existing = [item for item in env.get("PYTHONPATH", "").split(":") if item]
    for path in candidate_pythonpaths():
        text = str(path)
        if path.exists() and text not in existing:
            existing.append(text)
    if existing:
        env["PYTHONPATH"] = ":".join(existing)
    env, _route = configure_audio_environment(env)
    return env


def is_child_window_closed_message(text: str) -> bool:
    return any(marker in text for marker in CHILD_WINDOW_CLOSED_MARKERS)


def _xprop_window_ids(text: str) -> list[str]:
    return re.findall(r"\b0x[0-9a-fA-F]+\b", text)


def _xprop_quoted_values(text: str) -> list[str]:
    return re.findall(r'"([^"]*)"', text)


def _run_xprop(args: list[str], env: dict[str, str]) -> str | None:
    try:
        result = subprocess.run(
            ["xprop", *args],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=XPROP_TIMEOUT_SECONDS,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    return result.stdout


def x11_window_status(expected_titles: tuple[str, ...], display: str | None = None) -> X11WindowStatus | None:
    if not expected_titles:
        return X11WindowStatus(False, False)
    active_display = display or os.getenv("DISPLAY")
    if not active_display:
        return None

    env = dict(os.environ)
    env["DISPLAY"] = active_display
    window_ids: list[str] = []
    for prop in ("_NET_CLIENT_LIST_STACKING", "_NET_CLIENT_LIST"):
        output = _run_xprop(["-root", prop], env)
        if output is None:
            return None
        window_ids = _xprop_window_ids(output)
        if window_ids:
            break

    highest_expected_index = -1
    highest_named_index = -1
    top_title = ""
    for index, window_id in enumerate(window_ids):
        output = _run_xprop(["-id", window_id, "WM_NAME", "_NET_WM_NAME"], env)
        if output is None:
            return None
        titles = [title for title in _xprop_quoted_values(output) if title]
        if titles:
            highest_named_index = index
            top_title = titles[-1]
        if any(expected in title for expected in expected_titles for title in titles):
            highest_expected_index = index

    if highest_expected_index < 0:
        return X11WindowStatus(False, False, top_title)
    return X11WindowStatus(
        exists=True,
        topmost=highest_expected_index >= highest_named_index,
        top_title=top_title,
    )


def x11_window_title_exists(expected_titles: tuple[str, ...], display: str | None = None) -> bool:
    status = x11_window_status(expected_titles, display)
    return bool(status and status.exists)


def x11_window_title_is_topmost(expected_titles: tuple[str, ...], display: str | None = None) -> bool:
    status = x11_window_status(expected_titles, display)
    return bool(status and status.exists and status.topmost)


def x11_window_title_is_covered(expected_titles: tuple[str, ...], display: str | None = None) -> bool:
    status = x11_window_status(expected_titles, display)
    return bool(status and status.exists and not status.topmost)


def launch_actions() -> list[LaunchAction]:
    launcher = str(ROOT / "launcher.py")
    return [
        LaunchAction(
            key="ui",
            title="启动主界面",
            detail="触控界面",
            command=(PYTHON, launcher, "ui"),
            accent=ACCENT,
        ),
        LaunchAction(
            key="main",
            title="后台运行",
            detail="无界面主控",
            command=(PYTHON, launcher, "main", "--", "--headless"),
            accent="#3a86ff",
        ),
        LaunchAction(
            key="vision",
            title="可见光识别",
            detail="摄像头检测",
            command=(PYTHON, launcher, "vision"),
            accent="#7b61ff",
            window_titles=("ELF 2 - AI Fire Rescue Helmet",),
        ),
        LaunchAction(
            key="irperson",
            title="红外识别",
            detail="摄像头检测",
            command=(PYTHON, launcher, "irperson"),
            accent="#4f9d69",
            window_titles=("Mino Thermal Detector",),
        ),
        LaunchAction(
            key="gps",
            title="定位测试",
            detail="GPS/GNSS",
            command=(PYTHON, launcher, "gps"),
            accent="#2d7d9a",
        ),
        LaunchAction(
            key="sensor",
            title="温湿度、光照、运动",
            detail="环境传感器",
            command=(PYTHON, launcher, "sensor"),
            accent="#8a7a20",
        ),
        LaunchAction(
            key="asr",
            title="语音测试",
            detail="流式识别",
            command=(PYTHON, launcher, "asr", "--", "--show-partial"),
            accent="#b36b00",
        ),
        LaunchAction(
            key="probe",
            title="硬件诊断",
            detail="设备检查",
            command=(PYTHON, launcher, "probe"),
            accent="#5c677d",
        ),
    ]


class TouchLauncher:
    def __init__(self, root: tk.Tk, *, windowed: bool = False, display: str | None = None):
        self.root = root
        self.windowed = windowed
        self.display = display
        self.output_queue: queue.Queue[str] = queue.Queue()
        self.process: subprocess.Popen[str] | None = None
        self.process_name = ""
        self.started_at = 0.0
        self.reader_thread: threading.Thread | None = None
        self.current_action: LaunchAction | None = None
        self.stopping = False
        self.stop_reason = ""
        self.pending_action: LaunchAction | None = None
        self.camera_release_not_before = 0.0
        self.monitored_window_titles: tuple[str, ...] = ()
        self.task_window_seen = False
        self.task_window_missing_count = 0
        self.task_window_covered_count = 0
        self.status_var = StringVar(value="待命")
        self.command_var = StringVar(value="未启动")
        self.duration_var = StringVar(value="")
        self.display_var = StringVar(value=os.getenv("DISPLAY") or display or "未设置")

        self._configure_window(windowed)
        self._configure_styles()
        self._build_layout()
        show_and_lock_kiosk_window(self.root, windowed=self.windowed, fallback_size=WINDOWED_MINSIZE)
        self._schedule()

    def _configure_window(self, windowed: bool) -> None:
        self.root.title("ELF 2 启动面板")
        self.root.configure(bg=BG_COLOR)
        prepare_kiosk_window(self.root, windowed=windowed, windowed_minsize=WINDOWED_MINSIZE)
        self.root.bind("<Escape>", self._toggle_fullscreen)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _configure_styles(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Root.TFrame", background=BG_COLOR)
        style.configure("Panel.TFrame", background=PANEL_COLOR)
        style.configure("Title.TLabel", background=BG_COLOR, foreground=TEXT_COLOR, font=TITLE_FONT)
        style.configure("Info.TLabel", background=PANEL_COLOR, foreground=SUBTEXT_COLOR, font=SMALL_FONT)
        style.configure("Value.TLabel", background=PANEL_COLOR, foreground=TEXT_COLOR, font=BODY_FONT)

    def _build_layout(self) -> None:
        shell = ttk.Frame(self.root, style="Root.TFrame", padding=18)
        shell.pack(fill="both", expand=True)
        shell.columnconfigure(0, weight=7)
        shell.columnconfigure(1, weight=5)
        shell.rowconfigure(1, weight=1)

        header = tk.Frame(shell, bg=BG_COLOR)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 14))
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text="ELF 2 智能头盔", style="Title.TLabel").grid(row=0, column=0, sticky="w")
        tk.Label(header, textvariable=self.status_var, bg=ACCENT, fg=TEXT_COLOR, font=BODY_FONT, padx=16, pady=8).grid(row=0, column=1, padx=(10, 0))

        button_panel = tk.Frame(shell, bg=BG_COLOR)
        button_panel.grid(row=1, column=0, sticky="nsew", padx=(0, 14))
        button_panel.columnconfigure(0, weight=1, uniform="action_columns")
        button_panel.columnconfigure(1, weight=1, uniform="action_columns")
        actions = launch_actions()
        for index, action in enumerate(actions):
            self._action_button(button_panel, action, row=index // 2, column=index % 2)

        control_panel = tk.Frame(button_panel, bg=BG_COLOR)
        control_panel.grid(row=(len(actions) + 1) // 2, column=0, columnspan=2, sticky="ew", pady=(12, 0))
        control_panel.columnconfigure(0, weight=1, uniform="control_columns")
        control_panel.columnconfigure(1, weight=1, uniform="control_columns")
        control_panel.columnconfigure(2, weight=1, uniform="control_columns")
        self.stop_button = tk.Button(
            control_panel,
            text="停止当前任务",
            command=self.stop_process,
            bg=ACCENT_DANGER,
            fg=TEXT_COLOR,
            activebackground="#8f2b15",
            activeforeground=TEXT_COLOR,
            relief="flat",
            font=BUTTON_FONT,
            padx=18,
            pady=18,
        )
        self.stop_button.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        tk.Button(
            control_panel,
            text="清空日志",
            command=self.clear_log,
            bg=SURFACE_COLOR,
            fg=TEXT_COLOR,
            activebackground=BUTTON_ACTIVE,
            activeforeground=TEXT_COLOR,
            relief="flat",
            font=BUTTON_FONT,
            padx=18,
            pady=18,
        ).grid(row=0, column=1, sticky="ew", padx=8)
        tk.Button(
            control_panel,
            text="退出面板",
            command=self.close,
            bg=ACCENT_WARN,
            fg=TEXT_COLOR,
            activebackground="#a95519",
            activeforeground=TEXT_COLOR,
            relief="flat",
            font=BUTTON_FONT,
            padx=18,
            pady=18,
        ).grid(row=0, column=2, sticky="ew", padx=(8, 0))

        right = tk.Frame(shell, bg=PANEL_COLOR, padx=12, pady=12)
        right.grid(row=1, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(7, weight=1)

        self._info_row(right, 0, "当前任务", self.command_var)
        self._info_row(right, 2, "显示环境", self.display_var)
        self._info_row(right, 4, "运行时间", self.duration_var)

        tk.Label(right, text="运行日志", bg=PANEL_COLOR, fg=TEXT_COLOR, font=BODY_FONT).grid(row=6, column=0, sticky="w", pady=(12, 6))
        self.log_text = tk.Text(
            right,
            bg="#05090d",
            fg=TEXT_COLOR,
            insertbackground=TEXT_COLOR,
            font=LOG_FONT,
            relief="flat",
            height=18,
            wrap="word",
        )
        self.log_text.grid(row=7, column=0, sticky="nsew")
        self.log_text.configure(state="disabled")

    def _action_button(self, parent: tk.Widget, action: LaunchAction, *, row: int, column: int) -> None:
        frame = tk.Frame(parent, bg=action.accent, padx=2, pady=2)
        frame.grid(row=row, column=column, sticky="nsew", padx=6, pady=6)
        parent.rowconfigure(row, weight=1, uniform="action_rows")
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        button = tk.Button(
            frame,
            text=f"{action.title}\n{action.detail}",
            command=lambda selected=action: self.start_action(selected),
            bg=SURFACE_COLOR,
            fg=TEXT_COLOR,
            activebackground=BUTTON_ACTIVE,
            activeforeground=TEXT_COLOR,
            relief="flat",
            font=BUTTON_FONT,
            padx=18,
            pady=22,
            justify="center",
        )
        button.grid(row=0, column=0, sticky="nsew")

    def _info_row(self, parent: tk.Widget, row: int, label: str, value: StringVar) -> None:
        tk.Label(parent, text=label, bg=PANEL_COLOR, fg=SUBTEXT_COLOR, font=SMALL_FONT).grid(row=row, column=0, sticky="w")
        tk.Label(parent, textvariable=value, bg=PANEL_COLOR, fg=TEXT_COLOR, font=BODY_FONT, anchor="w", justify="left", wraplength=360).grid(
            row=row + 1,
            column=0,
            sticky="ew",
            pady=(2, 8),
        )

    def start_action(self, action: LaunchAction) -> None:
        if self.process is not None:
            if self.process.poll() is None:
                if action.key in HANDOFF_TARGET_KEYS:
                    self._start_after_current_task(action)
                    return
                self.status_var.set("请先停止当前任务")
                return
            self._finish_completed_process()

        if self._defer_action_until_camera_ready(action):
            return

        if self._prepare_camera_resources_for_action(action):
            return

        self._start_action_now(action)

    def _start_after_current_task(self, action: LaunchAction) -> None:
        process = self.process
        if process is None or process.poll() is not None:
            self._start_action_now(action)
            return

        self.pending_action = action
        self.status_var.set(f"正在切换到{action.title}")
        self._append_log(f"[touch-launcher] 正在停止当前任务，准备启动{action.title}...\n")
        if self.stopping:
            return

        self.stopping = True
        self.stop_reason = "handoff"
        threading.Thread(target=self._terminate_process_group, args=(process,), daemon=True).start()

    def _start_action_now(self, action: LaunchAction) -> None:
        env = build_child_env(self.display)
        self.stopping = False
        self.stop_reason = ""
        self.pending_action = None
        self.current_action = action
        self.monitored_window_titles = action.window_titles
        self.task_window_seen = False
        self.task_window_missing_count = 0
        self.task_window_covered_count = 0
        self.process_name = action.title
        self.started_at = time.time()
        self.status_var.set("启动中")
        self.command_var.set(" ".join(action.command))
        self.duration_var.set("0 秒")
        self._append_log(f"$ {' '.join(action.command)}\n")
        self._set_launcher_topmost(False)
        if action.key == "ui":
            self._hide_launcher_window()

        try:
            self.process = subprocess.Popen(
                action.command,
                cwd=str(ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                preexec_fn=os.setsid,
            )
        except Exception as exc:
            self.process = None
            self.status_var.set("启动失败")
            self._append_log(f"[touch-launcher] 启动失败: {exc}\n")
            self._restore_launcher_window()
            return

        self.reader_thread = threading.Thread(target=self._read_output, daemon=True)
        self.reader_thread.start()
        self.status_var.set(f"{action.title}运行中")

    def _read_output(self) -> None:
        process = self.process
        if process is None or process.stdout is None:
            return
        try:
            for line in process.stdout:
                self.output_queue.put(line)
        except Exception as exc:
            self.output_queue.put(f"[touch-launcher] 日志读取失败: {exc}\n")

    def stop_process(self) -> None:
        process = self.process
        if process is None or process.poll() is not None:
            if self.pending_action is not None:
                self.pending_action = None
                self.status_var.set("已取消等待任务")
                self._append_log("[touch-launcher] 已取消等待启动的任务。\n")
                return
            self.status_var.set("没有运行任务")
            return
        if self.stopping:
            self.status_var.set("正在结束" if self.stop_reason == "window_closed" else "正在停止")
            return
        self.pending_action = None
        self.stopping = True
        self.stop_reason = "manual"
        self.status_var.set("正在停止")
        self._append_log("[touch-launcher] 正在停止当前任务...\n")
        threading.Thread(target=self._terminate_process_group, args=(process,), daemon=True).start()

    def _handle_child_window_closed(self) -> None:
        process = self.process
        if process is None or process.poll() is not None or self.stopping:
            return
        self.stopping = True
        self.stop_reason = "window_closed"
        self.status_var.set("正在结束")
        self._append_log("[touch-launcher] 检测到识别窗口关闭，等待任务退出...\n")
        self.root.after(WINDOW_CLOSED_STOP_DELAY_MS, self._terminate_after_child_window_closed)

    def _terminate_after_child_window_closed(self) -> None:
        process = self.process
        if process is None or process.poll() is not None:
            return
        self._append_log("[touch-launcher] 任务未自动退出，正在结束残留进程...\n")
        threading.Thread(target=self._terminate_process_group, args=(process,), daemon=True).start()

    def _terminate_process_group(self, process: subprocess.Popen[str]) -> None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except Exception as exc:
            self.output_queue.put(f"[touch-launcher] 停止失败: {exc}\n")
            return

        deadline = time.time() + TERMINATE_TIMEOUT_SECONDS
        while process.poll() is None and time.time() < deadline:
            time.sleep(0.1)
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except Exception as exc:
                self.output_queue.put(f"[touch-launcher] 强制停止失败: {exc}\n")

    def _read_proc_cmdline(self, pid: int) -> list[str]:
        try:
            raw = (Path("/proc") / str(pid) / "cmdline").read_bytes()
        except Exception:
            return []
        return [part.decode("utf-8", errors="ignore") for part in raw.split(b"\0") if part]

    def _is_stale_camera_process_cmdline(self, cmdline: list[str]) -> bool:
        marker_names = set(STALE_CAMERA_PROCESS_MARKERS)
        first_name = Path(cmdline[0]).name if cmdline else ""
        if first_name in marker_names:
            return True
        if first_name.startswith("python") and any(Path(part).name in marker_names for part in cmdline[1:]):
            return True

        for index, part in enumerate(cmdline):
            if Path(part).name != "launcher.py":
                continue
            mode = cmdline[index + 1] if index + 1 < len(cmdline) else ""
            return mode in CAMERA_LAUNCHER_MODES
        return False

    def _stale_camera_processes(self) -> list[tuple[int, str]]:
        result: list[tuple[int, str]] = []
        current_pid = os.getpid()
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if pid == current_pid:
                continue
            cmdline = self._read_proc_cmdline(pid)
            if not cmdline or not self._is_stale_camera_process_cmdline(cmdline):
                continue
            result.append((pid, " ".join(cmdline)))
        return result

    def _process_exists(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def _terminate_stale_camera_processes(self) -> bool:
        processes = self._stale_camera_processes()
        if not processes:
            return False

        self._append_log("[touch-launcher] 检测到残留视觉进程，正在清理...\n")
        for pid, cmdline in processes:
            self._append_log(f"[touch-launcher] stop stale pid={pid} {cmdline}\n")
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except Exception as exc:
                self._append_log(f"[touch-launcher] 停止残留进程失败 pid={pid}: {exc}\n")

        deadline = time.time() + STALE_PROCESS_TERMINATE_TIMEOUT_SECONDS
        while time.time() < deadline:
            if not any(self._process_exists(pid) for pid, _cmdline in processes):
                break
            time.sleep(0.1)

        for pid, _cmdline in processes:
            if not self._process_exists(pid):
                continue
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception as exc:
                self._append_log(f"[touch-launcher] 强制清理残留进程失败 pid={pid}: {exc}\n")
        return True

    def _prepare_camera_resources_for_action(self, action: LaunchAction) -> bool:
        if not self._action_uses_camera(action):
            return False
        if not self._terminate_stale_camera_processes():
            return False
        self._mark_camera_release_delay(action)
        return self._defer_action_until_camera_ready(action)

    def _action_uses_camera(self, action: LaunchAction | None) -> bool:
        return bool(action and action.key in CAMERA_ACTION_KEYS)

    def _mark_camera_release_delay(self, action: LaunchAction | None) -> None:
        if self._action_uses_camera(action):
            self.camera_release_not_before = max(
                self.camera_release_not_before,
                time.monotonic() + CAMERA_HANDOFF_DELAY_MS / 1000.0,
            )

    def _camera_ready_wait_ms(self, action: LaunchAction) -> int:
        if not self._action_uses_camera(action):
            return 0
        remaining_seconds = self.camera_release_not_before - time.monotonic()
        if remaining_seconds <= 0:
            return 0
        return max(1, int(remaining_seconds * 1000))

    def _defer_action_until_camera_ready(self, action: LaunchAction) -> bool:
        wait_ms = self._camera_ready_wait_ms(action)
        if wait_ms <= 0:
            return False
        self.pending_action = action
        self.status_var.set("等待摄像头释放")
        self._append_log(f"[touch-launcher] 等待摄像头和 NPU 资源释放，{wait_ms} ms 后启动{action.title}。\n")
        self.root.after(wait_ms, lambda selected=action: self._run_deferred_action(selected))
        return True

    def _run_deferred_action(self, action: LaunchAction) -> None:
        if self.pending_action is not action:
            return
        if self.process is not None and self.process.poll() is None:
            return
        self.start_action(action)

    def _restore_launcher_window(self) -> None:
        for delay_ms in RESTORE_WINDOW_DELAYS_MS:
            self.root.after(delay_ms, self._raise_launcher_once)

    def _safe_root_call(self, name: str, *args) -> None:
        func = getattr(self.root, name, None)
        if not callable(func):
            return
        try:
            func(*args)
        except Exception:
            pass

    def _set_launcher_topmost(self, enabled: bool) -> None:
        self._safe_root_call("attributes", "-topmost", bool(enabled))

    def _hide_launcher_window(self) -> None:
        self._safe_root_call("withdraw")

    def _raise_launcher_once(self) -> None:
        self._safe_root_call("deiconify")
        if not self.windowed:
            self._safe_root_call("attributes", "-fullscreen", True)
        self._set_launcher_topmost(True)
        self._safe_root_call("lift")
        self._safe_root_call("focus_force")
        self.root.after(1200, lambda: self._set_launcher_topmost(False))

    def _finish_completed_process(self) -> None:
        process = self.process
        if process is None or process.poll() is None:
            return

        code = process.returncode
        finished_action = self.current_action
        pending_action = self.pending_action
        self._mark_camera_release_delay(finished_action)
        if pending_action is not None:
            self.status_var.set("等待摄像头释放")
        elif self.stopping and self.stop_reason == "window_closed" and code == 0:
            self.status_var.set("任务已结束")
        elif self.stopping:
            self.status_var.set("已停止")
        elif code == 0:
            self.status_var.set("任务已结束")
        else:
            self.status_var.set(f"任务异常退出: {code}")
        self._append_log(f"[touch-launcher] {self.process_name} exited with code {code}\n")
        self.process = None
        self.process_name = ""
        self.current_action = None
        self.stopping = False
        self.stop_reason = ""
        self.pending_action = None
        self.monitored_window_titles = ()
        self.task_window_seen = False
        self.task_window_missing_count = 0
        self.task_window_covered_count = 0
        self._restore_launcher_window()
        if pending_action is not None:
            self._defer_action_until_camera_ready(pending_action)

    def clear_log(self) -> None:
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _schedule(self) -> None:
        self.root.after(READ_QUEUE_MS, self._drain_output)
        self.root.after(POLL_PROCESS_MS, self._poll_process)
        self.root.after(WINDOW_MONITOR_MS, self._monitor_task_windows)

    def _monitor_task_windows(self) -> None:
        process = self.process
        if (
            process is not None
            and process.poll() is None
            and self.monitored_window_titles
            and not self.stopping
        ):
            status = x11_window_status(self.monitored_window_titles, self.display)
            if status is None:
                self.root.after(WINDOW_MONITOR_MS, self._monitor_task_windows)
                return

            if status.exists:
                self.task_window_seen = True
                self.task_window_missing_count = 0
                if status.topmost:
                    self.task_window_covered_count = 0
                else:
                    self.task_window_covered_count += 1
                    if self.task_window_covered_count >= WINDOW_COVERED_LIMIT:
                        self._append_log(f"[touch-launcher] 识别窗口已被遮挡: {status.top_title}\n")
                        self._handle_child_window_closed()
            elif self.task_window_seen:
                self.task_window_missing_count += 1
                self.task_window_covered_count = 0
                if self.task_window_missing_count >= WINDOW_MISSING_LIMIT:
                    self._append_log("[touch-launcher] 检测到识别窗口已关闭。\n")
                    self._handle_child_window_closed()
        self.root.after(WINDOW_MONITOR_MS, self._monitor_task_windows)

    def _drain_output(self) -> None:
        while True:
            try:
                line = self.output_queue.get_nowait()
            except queue.Empty:
                break
            self._append_log(line)
            if is_child_window_closed_message(line):
                self._handle_child_window_closed()
        self.root.after(READ_QUEUE_MS, self._drain_output)

    def _append_log(self, text: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _poll_process(self) -> None:
        process = self.process
        if process is not None:
            if process.poll() is None:
                elapsed = max(0, int(time.time() - self.started_at))
                self.duration_var.set(f"{elapsed} 秒")
            else:
                self._finish_completed_process()
        self.root.after(POLL_PROCESS_MS, self._poll_process)

    def _toggle_fullscreen(self, _event=None) -> None:
        self.root.attributes("-fullscreen", not bool(self.root.attributes("-fullscreen")))

    def close(self) -> None:
        self.pending_action = None
        if self.process is not None and self.process.poll() is None:
            if not self.stopping:
                self.stop_process()
            self.root.after(800, self.close)
            return
        self.root.destroy()


def main() -> int:
    args = parse_args()
    display = args.display or default_display()
    if display and not os.getenv("DISPLAY"):
        os.environ["DISPLAY"] = display

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"触屏启动面板无法连接图形显示: {exc}")
        print("请在板端桌面自启动中运行，或手动指定 DISPLAY，例如: DISPLAY=:0 python3 launcher.py touch")
        return 1
    TouchLauncher(root, windowed=args.windowed, display=display)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
