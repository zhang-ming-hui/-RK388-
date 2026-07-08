#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Integrated runtime controller for the helmet touch UI."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, replace
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
from typing import Callable
import threading
import time

from answer_dsl import load_answer_dsl
import gps_sensor
from hardware_selftest import failed_checks, format_hardware_failures, run_startup_hardware_checks
from sender import send_audio_message


_CORE = None
GPS_NO_DATA_TIMEOUT_SECONDS = 8.0
GPS_RETRY_SECONDS = 3.0


def get_core():
    global _CORE
    if _CORE is None:
        import ai_helmet_core as core

        _CORE = core
    return _CORE


def _safe_int(value):
    return int(value) if value else None


def _safe_float(value):
    return float(value) if value else None


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


VISION_CAMERA_STARTUP_RETRY_SECONDS = max(0.0, _env_float("HELMEET_VISION_CAMERA_STARTUP_RETRY_SECONDS", 45.0))
VISION_CAMERA_RETRY_PAUSE_SECONDS = max(0.0, _env_float("HELMEET_VISION_CAMERA_RETRY_PAUSE_SECONDS", 1.0))


@dataclass
class RuntimeConfig:
    vision_mode: str = "visible"
    ir_display: str = "color"
    person_alert: str = "off"
    telemetry_interval: int = 5
    disable_telemetry: bool = False
    disable_voice: bool = False
    disable_fall_detect: bool = False
    voice_mode: str = "rules"
    llm_provider: str = "disabled"
    llm_api_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    camera_dev: str | None = None
    visible_camera_dev: str | None = None
    ir_camera_dev: str | None = None
    camera_width: int | None = None
    camera_height: int | None = None
    person_score: float | None = None
    ir_model: str = ""
    gps_device: str = gps_sensor.DEFAULT_DEVICE
    gps_baud: int = gps_sensor.DEFAULT_BAUD

    @classmethod
    def default(cls) -> "RuntimeConfig":
        core = get_core()
        vision_mode = core.normalize_vision_mode(core.DEFAULT_VISION_MODE)
        ir_display = core.DEFAULT_IR_DISPLAY if core.DEFAULT_IR_DISPLAY in {"color", "gray", "raw"} else "color"
        person_alert = core.DEFAULT_PERSON_ALERT_MODE if core.DEFAULT_PERSON_ALERT_MODE in {"off", "log", "voice"} else "off"
        voice_mode = core.DEFAULT_VOICE_MODE if core.DEFAULT_VOICE_MODE in {"rules", "hybrid", "llm"} else "rules"
        llm_provider = core.DEFAULT_LLM_PROVIDER if core.DEFAULT_LLM_PROVIDER in {"disabled", "local", "api"} else "disabled"
        return cls(
            vision_mode=vision_mode,
            ir_display=ir_display,
            person_alert=person_alert,
            telemetry_interval=core.SEND_INTERVAL,
            voice_mode=voice_mode,
            llm_provider=llm_provider,
            llm_api_url=core.DEFAULT_LLM_API_URL,
            llm_api_key=core.DEFAULT_LLM_API_KEY,
            llm_model=core.DEFAULT_LLM_MODEL,
            camera_dev=core.normalize_camera_device_arg(core.DEFAULT_CAMERA_OVERRIDE),
            visible_camera_dev=None,
            ir_camera_dev=None,
            camera_width=_safe_int(core.DEFAULT_CAMERA_WIDTH),
            camera_height=_safe_int(core.DEFAULT_CAMERA_HEIGHT),
            person_score=_safe_float(core.DEFAULT_PERSON_SCORE),
            ir_model=str(core.DEFAULT_IR_MODEL_PATH),
            gps_device=gps_sensor.DEFAULT_DEVICE,
            gps_baud=gps_sensor.DEFAULT_BAUD,
        ).normalized()

    def normalized(self) -> "RuntimeConfig":
        core = get_core()
        vision_mode = core.normalize_vision_mode(self.vision_mode)
        ir_display = self.ir_display if self.ir_display in {"color", "gray", "raw"} else "color"
        person_alert = self.person_alert if self.person_alert in {"off", "log", "voice"} else "off"
        voice_mode = self.voice_mode if self.voice_mode in {"rules", "hybrid", "llm"} else "rules"
        llm_provider = self.llm_provider if self.llm_provider in {"disabled", "local", "api"} else "disabled"
        visible_camera_dev = core.normalize_visible_camera_device(
            self.visible_camera_dev or (self.camera_dev if core.uses_visible_camera(vision_mode) else None)
        )
        ir_camera_dev = core.normalize_ir_camera_device(
            self.ir_camera_dev or (self.camera_dev if vision_mode == "ir" else None)
        )
        if vision_mode == "ir":
            camera_dev = ir_camera_dev
        else:
            camera_dev = visible_camera_dev
        gps_baud = self.gps_baud if self.gps_baud in gps_sensor.BAUD_MAP else gps_sensor.DEFAULT_BAUD
        return replace(
            self,
            vision_mode=vision_mode,
            ir_display=ir_display,
            person_alert=person_alert,
            voice_mode=voice_mode,
            llm_provider=llm_provider,
            camera_dev=camera_dev,
            visible_camera_dev=visible_camera_dev,
            ir_camera_dev=ir_camera_dev,
            gps_device=self.gps_device or gps_sensor.DEFAULT_DEVICE,
            gps_baud=gps_baud,
        )

    def to_runtime_args(self) -> SimpleNamespace:
        llm_provider = self.llm_provider
        if self.voice_mode == "rules":
            llm_provider = "disabled"
        return SimpleNamespace(
            vision_mode=self.vision_mode,
            camera_dev=self.camera_dev,
            visible_camera_dev=self.visible_camera_dev,
            ir_camera_dev=self.ir_camera_dev,
            camera_width=self.camera_width,
            camera_height=self.camera_height,
            ir_display=self.ir_display,
            ir_model=self.ir_model,
            person_score=self.person_score,
            person_alert=self.person_alert,
            telemetry_interval=self.telemetry_interval,
            disable_telemetry=self.disable_telemetry,
            disable_voice=self.disable_voice,
            voice_mode=self.voice_mode,
            llm_provider=llm_provider,
            llm_api_url=self.llm_api_url,
            llm_api_key=self.llm_api_key,
            llm_model=self.llm_model,
            disable_fall_detect=self.disable_fall_detect,
            headless=True,
            gps_device=self.gps_device,
            gps_baud=self.gps_baud,
        )


class HelmetRuntimeController:
    def __init__(self, config: RuntimeConfig | None = None, log_callback: Callable[[str], None] | None = None):
        self.config = (config or RuntimeConfig.default()).normalized()
        self.log_callback = log_callback or (lambda _message: None)
        self.state_lock = threading.Lock()
        self.frame_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.shared_state = None
        self.runtime_args = None
        self.threads: list[threading.Thread] = []
        self.camera_thread: threading.Thread | None = None
        self.bootstrap_thread: threading.Thread | None = None
        self.latest_frame = None
        self.running = False
        self.starting = False
        self.last_error = ""
        self.run_token = 0
        self.ptt_lock = threading.Lock()
        self.ptt_process: subprocess.Popen | None = None
        self.ptt_audio_path: str | None = None
        self.ptt_started_at = 0.0

    def log(self, message: str) -> None:
        self.log_callback(message)

    def is_active(self) -> bool:
        return self.running or self.starting

    def current_mode(self) -> str:
        return self.config.vision_mode

    def current_person_alert(self) -> str:
        return self.config.person_alert

    def snapshot(self) -> dict:
        if self.shared_state is None:
            return {
                "vision_mode": self.config.vision_mode,
                "person_alert": self.config.person_alert,
                "runtime_error": self.last_error or None,
                "hq_push_to_talk": bool(self.ptt_process is not None),
                "gps_status": "starting",
                "gps_message": "定位模块检测中",
            }
        snapshot = self.shared_state.snapshot()
        snapshot["person_alert"] = self.config.person_alert
        if self.last_error:
            snapshot["runtime_error"] = self.last_error
        snapshot["hq_push_to_talk"] = bool(self.ptt_process is not None)
        return snapshot

    def get_latest_frame(self):
        with self.frame_lock:
            if self.latest_frame is None:
                return None
            return self.latest_frame.copy()

    def start(self) -> None:
        if self.is_active():
            return
        self.starting = True
        self.last_error = ""
        self.stop_event = threading.Event()
        self.latest_frame = None
        self.run_token += 1
        run_token = self.run_token

        self.bootstrap_thread = threading.Thread(target=self._bootstrap_runtime, args=(run_token,), daemon=True)
        self.bootstrap_thread.start()

    def _bootstrap_runtime(self, run_token: int) -> None:
        try:
            core = get_core()
            self.runtime_args = self.config.to_runtime_args()
            profiles = core.resolve_vision_profiles(self.runtime_args)
            camera_dev, camera_width, camera_height, person_score = core.resolve_runtime_config(self.runtime_args)
            visible_profile = profiles.get("visible")
            ir_profile = profiles.get("ir")
            answer_rules = load_answer_dsl(core.ANSWER_DSL_PATH)
            self.shared_state = core.SharedState(
                answer_rules=answer_rules,
                device_id=core.DEVICE_ID,
                vision_mode=self.runtime_args.vision_mode,
                camera_device=core.format_camera_device_state(
                    self.runtime_args.vision_mode,
                    visible_profile["camera_dev"] if visible_profile else None,
                    ir_profile["camera_dev"] if ir_profile else None,
                ),
                visible_camera_device=visible_profile["camera_dev"] if visible_profile else None,
                ir_camera_device=ir_profile["camera_dev"] if ir_profile else None,
                camera_width=camera_width,
                camera_height=camera_height,
                person_detected=False,
                person_count=0,
                person_score=None,
                person_distance=None,
                person_alert=self.runtime_args.person_alert,
                latest_fps=None,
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
                awaiting_server_message=False,
                assistant_awake_until=0.0,
                fall_detected=False,
                rescue_pending=False,
                rescue_deadline=None,
                suspect_limb_detected=False,
                suspect_limb_count=0,
                suspect_limb_score=None,
                suspect_limb_distance=None,
                hardware_selftest_running=True,
                hardware_selftest_results=[],
                hardware_selftest_failures=[],
                runtime_args=self.runtime_args,
                tts_cache={},
            )
            self.log("硬件自检中：可见光摄像头、红外摄像头、MPU6050、GY-30、SHT3X-DIS、ATGM336H。")
            self._run_hardware_selftest()
            if run_token != self.run_token or self.stop_event.is_set():
                return
            self.log("系统启动中，正在加载模型和服务。")
            core.build_tts_cache(self.shared_state)
            if self.runtime_args.person_alert == "voice":
                core.init_warning_audio()

            self.threads = []
            self.threads.append(threading.Thread(target=core.light_sensor_loop, args=(self.shared_state, self.stop_event), daemon=True))
            self.threads.append(threading.Thread(target=self._gps_loop, args=(run_token,), daemon=True))
            if not self.runtime_args.disable_voice:
                self.threads.append(threading.Thread(target=core.voice_chat_loop, args=(self.shared_state, self.stop_event), daemon=True))
            if not self.runtime_args.disable_telemetry:
                self.threads.append(
                    threading.Thread(
                        target=core.telemetry_loop,
                        args=(self.shared_state, self.stop_event, self.runtime_args.telemetry_interval),
                        daemon=True,
                    )
                )
            if not self.runtime_args.disable_fall_detect:
                self.threads.append(threading.Thread(target=core.fall_monitor_loop, args=(self.shared_state, self.stop_event), daemon=True))
                self.threads.append(threading.Thread(target=core.rescue_watchdog_loop, args=(self.shared_state, self.stop_event), daemon=True))

            for thread in self.threads:
                thread.start()

            if run_token != self.run_token or self.stop_event.is_set():
                return
            self.camera_thread = threading.Thread(target=self._vision_loop, args=(run_token,), daemon=True)
            self.camera_thread.start()
            self.running = True
            self.log("系统已进入实时运行状态。")
        except Exception as exc:
            self.last_error = str(exc)
            self.log(f"运行启动失败: {exc}")
            if self.shared_state is not None:
                self.shared_state.update(runtime_error=str(exc))
            self.stop_event.set()
            self.running = False
        finally:
            self.starting = False

    def _run_hardware_selftest(self) -> None:
        if self.shared_state is None or self.runtime_args is None:
            return
        core = get_core()
        try:
            results = run_startup_hardware_checks(core, self.runtime_args)
            failures = failed_checks(results)
        except Exception as exc:
            results = []
            failures = [
                {
                    "id": "hardware_selftest",
                    "label": "硬件自检流程",
                    "ok": False,
                    "detail": str(exc),
                    "data": {},
                }
            ]
        self.shared_state.update(
            hardware_selftest_running=False,
            hardware_selftest_results=results,
            hardware_selftest_failures=failures,
        )
        if failures:
            self.log(format_hardware_failures(failures, max_detail_chars=80))
        else:
            self.log("硬件自检通过：6个模块工作正常。")

    def stop(self) -> None:
        if not self.is_active():
            return
        self.stop_event.set()
        self.cancel_push_to_talk()
        if self.bootstrap_thread is not None:
            self.bootstrap_thread.join(timeout=2)
            self.bootstrap_thread = None
        if self.camera_thread is not None:
            self.camera_thread.join(timeout=2)
            self.camera_thread = None
        for thread in self.threads:
            thread.join(timeout=1)
        self.threads = []
        self.running = False
        self.starting = False
        self.log("系统运行已停止。")

    def restart(self, vision_mode: str | None = None) -> None:
        if vision_mode:
            self.config.vision_mode = vision_mode
        self.config = self.config.normalized()
        self.stop()
        self.start()

    def set_person_alert(self, mode: str) -> str:
        mode = mode if mode in {"off", "log", "voice"} else "off"
        with self.state_lock:
            self.config.person_alert = mode
            self.config = self.config.normalized()
            if self.runtime_args is not None:
                self.runtime_args.person_alert = mode
            if self.shared_state is not None:
                self.shared_state.update(person_alert=mode)
        if mode == "voice":
            self._prepare_person_warning_audio_async()
        self.log("人员语音提醒已开启。" if mode == "voice" else "人员语音提醒已关闭。")
        return mode

    def _prepare_person_warning_audio_async(self) -> None:
        thread = threading.Thread(target=self._prepare_person_warning_audio, daemon=True)
        thread.start()

    def _prepare_person_warning_audio(self) -> None:
        core = get_core()
        warning_file = core.WARNING_AUDIO_FILE
        fallback_file = getattr(core, "WARNING_PERSON_CACHE_FILE", None)
        if core.audio_file_ready(warning_file):
            return
        if core.audio_file_ready(fallback_file):
            return
        try:
            core.init_warning_audio()
        except Exception as exc:
            self.log(f"人员提醒音频准备失败: {exc}")

    def send_touch_message_async(self, message: str, after_send: Callable[[bool], None] | None = None) -> None:
        thread = threading.Thread(target=self._send_touch_message, args=(message, after_send), daemon=True)
        thread.start()

    def _send_touch_message(self, message: str, after_send: Callable[[bool], None] | None) -> None:
        if self.shared_state is None:
            if after_send is not None:
                after_send(False)
            return
        core = get_core()
        ok = core.send_server_event(
            self.shared_state,
            "touch_message",
            extra={
                "voice_message": message,
                "contact_server": True,
                "message_source": "touch_ui",
            },
            verbose=False,
        )
        self.log("总部消息已发送。" if ok else "总部消息发送失败。")
        if after_send is not None:
            after_send(ok)

    def send_manual_rescue_async(self, after_send: Callable[[bool], None] | None = None) -> None:
        thread = threading.Thread(target=self._send_manual_rescue, args=(after_send,), daemon=True)
        thread.start()

    def _send_manual_rescue(self, after_send: Callable[[bool], None] | None) -> None:
        if self.shared_state is None:
            if after_send is not None:
                after_send(False)
            return
        core = get_core()
        ok = core.send_rescue_request(self.shared_state, reason="touch_ui_manual", trigger_text="touch_ui", auto=False)
        if ok:
            self.shared_state.update(fall_detected=True, rescue_pending=False, rescue_deadline=None)
        self.log("已发送手动求援请求。" if ok else "手动求援发送失败。")
        if after_send is not None:
            after_send(ok)

    def refresh_sensor_now(self):
        if self.shared_state is None:
            return None, None
        core = get_core()
        return core.get_sensor_snapshot(self.shared_state, allow_refresh=True)

    def _update_gps_state(
        self,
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
        if self.shared_state is None:
            return
        self.shared_state.update(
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

    def _gps_loop(self, run_token: int) -> None:
        args = self.runtime_args
        configured_device = getattr(args, "gps_device", gps_sensor.DEFAULT_DEVICE)
        configured_baud = getattr(args, "gps_baud", gps_sensor.DEFAULT_BAUD)
        last_log_key = None

        while not self.stop_event.is_set() and run_token == self.run_token:
            fd = None
            device = None
            try:
                device = gps_sensor.resolve_device(configured_device)
                self._update_gps_state(status="starting", message="定位模块检测中", device=device)
                fd = gps_sensor.open_serial(device, configured_baud)
            except Exception as exc:
                message = "定位模块启用失败"
                self._update_gps_state(status="failed", message=message, device=device, error=str(exc))
                log_key = ("failed", str(exc))
                if log_key != last_log_key:
                    self.log(f"{message}: {exc}")
                    last_log_key = log_key
                if self.stop_event.wait(GPS_RETRY_SECONDS):
                    break
                continue

            try:
                started_at = time.monotonic()
                last_nmea_at = started_at
                nmea_detected = False
                merged = gps_sensor.GpsFix()

                for line in gps_sensor.read_nmea_lines(fd, timeout=1.0):
                    now = time.monotonic()
                    if self.stop_event.is_set() or run_token != self.run_token:
                        break
                    if not line:
                        timeout_base = last_nmea_at if nmea_detected else started_at
                        if now - timeout_base >= GPS_NO_DATA_TIMEOUT_SECONDS:
                            message = "定位模块启用失败"
                            self._update_gps_state(
                                status="failed",
                                message=message,
                                device=device,
                                error=f"{device} 未收到有效 NMEA 数据",
                            )
                            log_key = ("failed", device, "no-nmea")
                            if log_key != last_log_key:
                                self.log(f"{message}: {device} 未收到有效 NMEA 数据")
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
                        self._update_gps_state(
                            status="fix",
                            message="定位正常",
                            device=device,
                            latitude=merged.latitude,
                            longitude=merged.longitude,
                            altitude_m=merged.altitude_m,
                            utc_time=merged.gps_time,
                            satellites=satellites,
                        )
                        log_key = ("fix",)
                    elif gps_sensor.has_satellite_signal(merged):
                        self._update_gps_state(
                            status="signal",
                            message="检测到卫星信号，等待定位",
                            device=device,
                            satellites=satellites,
                        )
                        log_key = ("signal", satellites)
                    else:
                        self._update_gps_state(
                            status="no_signal",
                            message="未检测到卫星信号",
                            device=device,
                            satellites=satellites,
                        )
                        log_key = ("no_signal", satellites)

                    if log_key != last_log_key:
                        self.log(self.shared_state.snapshot().get("gps_message") or "定位状态已更新")
                        last_log_key = log_key
                if self.stop_event.wait(0.2):
                    break
            except Exception as exc:
                message = "定位模块启用失败"
                self._update_gps_state(status="failed", message=message, device=device, error=str(exc))
                log_key = ("failed", str(exc))
                if log_key != last_log_key:
                    self.log(f"{message}: {exc}")
                    last_log_key = log_key
            finally:
                if fd is not None:
                    os.close(fd)

            if self.stop_event.wait(GPS_RETRY_SECONDS):
                break

    def start_push_to_talk(self) -> tuple[bool, str]:
        if self.shared_state is None:
            return False, "系统尚未准备完成。"
        with self.ptt_lock:
            if self.ptt_process is not None:
                return False, "当前已经在录音。"
            temp_wav = tempfile.NamedTemporaryFile(prefix="hq_push_", suffix=".wav", delete=False)
            temp_wav.close()
            audio_path = temp_wav.name
            core = get_core()
            self.shared_state.update(voice_busy=True, manual_push_to_talk=True)
            # 给后台流式识别线程一点时间关闭麦克风，避免和 arecord 抢占设备。
            time.sleep(0.25)
            cmd = [
                "arecord",
                "-D",
                core.AUDIO_DEVICE,
                "-f",
                "S16_LE",
                "-r",
                str(core.SAMPLE_RATE),
                "-c",
                "1",
                audio_path,
            ]
            try:
                self.ptt_process = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self.ptt_audio_path = audio_path
                self.ptt_started_at = time.time()
                self.log("总部语音录音已开始。")
                return True, "按住录音中，松开发送到总部。"
            except Exception as exc:
                self.shared_state.update(voice_busy=False, manual_push_to_talk=False)
                self.ptt_process = None
                self.ptt_audio_path = None
                if os.path.exists(audio_path):
                    os.unlink(audio_path)
                return False, f"录音启动失败: {exc}"

    def finish_push_to_talk_async(self, after_send: Callable[[bool, str], None] | None = None) -> None:
        thread = threading.Thread(target=self._finish_push_to_talk, args=(after_send,), daemon=True)
        thread.start()

    def cancel_push_to_talk(self) -> None:
        with self.ptt_lock:
            process = self.ptt_process
            audio_path = self.ptt_audio_path
            self.ptt_process = None
            self.ptt_audio_path = None
            self.ptt_started_at = 0.0
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except Exception:
                process.kill()
        if audio_path and os.path.exists(audio_path):
            os.unlink(audio_path)
        if self.shared_state is not None:
            self.shared_state.update(voice_busy=False, manual_push_to_talk=False)

    def _finish_push_to_talk(self, after_send: Callable[[bool, str], None] | None) -> None:
        with self.ptt_lock:
            process = self.ptt_process
            audio_path = self.ptt_audio_path
            started_at = self.ptt_started_at
            self.ptt_process = None
            self.ptt_audio_path = None
            self.ptt_started_at = 0.0

        if process is None or not audio_path:
            if self.shared_state is not None:
                self.shared_state.update(voice_busy=False, manual_push_to_talk=False)
            if after_send is not None:
                after_send(False, "没有可发送的录音。")
            return

        try:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except Exception:
                    process.kill()

            duration = time.time() - started_at
            if duration < 0.4:
                if os.path.exists(audio_path):
                    os.unlink(audio_path)
                if self.shared_state is not None:
                    self.shared_state.update(voice_busy=False, manual_push_to_talk=False)
                if after_send is not None:
                    after_send(False, "录音时间太短，未发送。")
                return

            size = os.path.getsize(audio_path) if os.path.exists(audio_path) else 0
            if size < 2048:
                if os.path.exists(audio_path):
                    os.unlink(audio_path)
                if self.shared_state is not None:
                    self.shared_state.update(voice_busy=False, manual_push_to_talk=False)
                if after_send is not None:
                    after_send(False, "录音内容为空或过短。")
                return

            payload = self._build_audio_payload(duration)
            ok = send_audio_message(audio_path, payload=payload, verbose=False)
            self.log("总部语音已发送。" if ok else "总部语音发送失败。")
            if after_send is not None:
                after_send(ok, "已发送语音到总部。" if ok else "语音发送失败。")
        finally:
            if os.path.exists(audio_path):
                os.unlink(audio_path)
            if self.shared_state is not None:
                self.shared_state.update(voice_busy=False, manual_push_to_talk=False)

    def _build_audio_payload(self, duration: float) -> dict:
        snapshot = self.snapshot()
        temp = snapshot.get("latest_temperature")
        humi = snapshot.get("latest_humidity")
        light_lux = snapshot.get("latest_light_lux")
        payload = {
            "device": snapshot.get("device_id") or get_core().DEVICE_ID,
            "device_id": snapshot.get("device_id") or get_core().DEVICE_ID,
            "timestamp": int(time.time()),
            "event_type": "voice_message",
            "contact_server": True,
            "message_source": "touch_press_hold_audio",
            "audio_duration_ms": int(duration * 1000),
            "vision_mode": snapshot.get("vision_mode"),
            "camera_device": snapshot.get("camera_device"),
            "visible_camera_device": snapshot.get("visible_camera_device"),
            "ir_camera_device": snapshot.get("ir_camera_device"),
            "person_detected": snapshot.get("person_detected"),
            "person_count": snapshot.get("person_count"),
            "person_distance": snapshot.get("person_distance"),
            "fall_detected": snapshot.get("fall_detected"),
        }
        if temp is not None:
            payload["temp"] = round(float(temp), 1)
        if humi is not None:
            payload["humi"] = round(float(humi), 1)
        if light_lux is not None:
            payload["light_lux"] = round(float(light_lux), 1)
        payload.update(get_core().gps_payload_from_snapshot(snapshot))
        return payload

    def _set_runtime_error(self, message: str | None) -> None:
        self.last_error = message or ""
        if self.shared_state is not None:
            self.shared_state.update(runtime_error=message)

    def _startup_camera_deadline(self) -> float | None:
        if VISION_CAMERA_STARTUP_RETRY_SECONDS <= 0:
            return None
        return time.time() + VISION_CAMERA_STARTUP_RETRY_SECONDS

    def _wait_before_camera_retry(self, deadline: float | None) -> bool:
        if self.stop_event.is_set():
            return False
        pause_seconds = VISION_CAMERA_RETRY_PAUSE_SECONDS
        if deadline is not None:
            remaining_seconds = deadline - time.time()
            if remaining_seconds <= 0:
                return False
            pause_seconds = min(pause_seconds, remaining_seconds)
        if pause_seconds <= 0:
            return not self.stop_event.is_set()
        return not self.stop_event.wait(pause_seconds)

    def _open_camera_until_ready(
        self,
        core,
        run_token: int,
        label: str,
        preferred_device: str,
        candidate_devices,
        width: int,
        height: int,
        *,
        deadline: float | None,
    ):
        devices = core.unique_device_list([preferred_device, *candidate_devices])
        attempt = 0
        while run_token == self.run_token and not self.stop_event.is_set():
            attempt += 1
            cap, active_device, first_frame = core.open_working_camera(
                preferred_device,
                candidate_devices,
                width,
                height,
                open_attempts=1,
            )
            if cap is not None:
                self._set_runtime_error(None)
                if attempt > 1:
                    self.log(f"{label}已恢复，当前设备: {active_device}")
                return cap, active_device, first_frame

            message = f"{label}暂不可用，正在等待摄像头释放或重新连接: {devices}"
            self._set_runtime_error(message)
            if attempt == 1 or attempt % 5 == 0:
                self.log(message)
            if not self._wait_before_camera_retry(deadline):
                break

        if self.stop_event.is_set() or run_token != self.run_token:
            return None, None, None
        raise RuntimeError(f"{label}启动超时，无法读取有效画面: {devices}")

    def _init_runtime_resource_until_ready(self, run_token: int, label: str, factory, *, deadline: float | None):
        attempt = 0
        last_error = ""
        while run_token == self.run_token and not self.stop_event.is_set():
            attempt += 1
            try:
                resource = factory()
            except Exception as exc:
                last_error = str(exc)
                message = f"{label}暂不可用，正在等待 NPU/运行时释放后重试: {last_error}"
                self._set_runtime_error(message)
                if attempt == 1 or attempt % 5 == 0:
                    self.log(message)
                if not self._wait_before_camera_retry(deadline):
                    break
                continue

            self._set_runtime_error(None)
            if attempt > 1:
                self.log(f"{label}已恢复。")
            return resource

        if self.stop_event.is_set() or run_token != self.run_token:
            return None
        detail = f": {last_error}" if last_error else ""
        raise RuntimeError(f"{label}启动超时，无法初始化{detail}")

    def _vision_loop(self, run_token: int) -> None:
        core = get_core()
        args = self.runtime_args
        profiles = core.resolve_vision_profiles(args)
        camera_dev, camera_width, camera_height, person_score = core.resolve_runtime_config(args)
        visible_profile = profiles.get("visible")
        ir_profile = profiles.get("ir")
        visible_candidate_devices = core.filtered_camera_candidates("visible")
        ir_candidate_devices = core.filtered_camera_candidates("ir")
        visible_camera_dev = visible_profile["camera_dev"] if visible_profile else None
        ir_camera_dev = ir_profile["camera_dev"] if ir_profile else None
        rknn = None
        ir_detector = None
        cap = None
        ir_cap = None
        first_frame = None
        ir_first_frame = None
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
            if core.uses_visible_camera(args.vision_mode):
                rknn = self._init_runtime_resource_until_ready(
                    run_token,
                    "可见光识别模型",
                    lambda: core.init_model(core.VISION_MODEL_PATH),
                    deadline=self._startup_camera_deadline(),
                )
                if rknn is None:
                    return
            if core.uses_ir_camera(args.vision_mode):
                ir_score = ir_profile["person_score"] if ir_profile else person_score
                def start_ir_detector():
                    detector = core.MinoThermalDetector(args.ir_model, obj_thresh=ir_score)
                    try:
                        return detector.start()
                    except Exception:
                        with contextlib.suppress(Exception):
                            detector.release()
                        raise

                ir_detector = self._init_runtime_resource_until_ready(
                    run_token,
                    "红外识别模型",
                    start_ir_detector,
                    deadline=self._startup_camera_deadline(),
                )
                if ir_detector is None:
                    return

            startup_deadline = self._startup_camera_deadline()
            if args.vision_mode == "dual":
                cap, active_visible_camera_dev, first_frame = self._open_camera_until_ready(
                    core,
                    run_token,
                    "可见光摄像头",
                    visible_profile["camera_dev"],
                    visible_candidate_devices,
                    visible_profile["camera_width"],
                    visible_profile["camera_height"],
                    deadline=startup_deadline,
                )
                if cap is None:
                    return
                ir_cap, active_ir_camera_dev, ir_first_frame = self._open_camera_until_ready(
                    core,
                    run_token,
                    "红外摄像头",
                    ir_profile["camera_dev"],
                    ir_candidate_devices,
                    ir_profile["camera_width"],
                    ir_profile["camera_height"],
                    deadline=startup_deadline,
                )
                if ir_cap is None:
                    return
                visible_camera_dev = active_visible_camera_dev
                ir_camera_dev = active_ir_camera_dev
                self.shared_state.update(
                    camera_device=core.format_camera_device_state(args.vision_mode, visible_camera_dev, ir_camera_dev),
                    visible_camera_device=visible_camera_dev,
                    ir_camera_device=ir_camera_dev,
                    camera_width=visible_profile["camera_width"],
                    camera_height=visible_profile["camera_height"],
                )
                self.log(f"双路视觉检测已启动，可见光: {visible_camera_dev}，红外: {ir_camera_dev}")
            else:
                source = "ir" if args.vision_mode == "ir" else "visible"
                candidate_devices = ir_candidate_devices if source == "ir" else visible_candidate_devices
                camera_label = "红外摄像头" if source == "ir" else "可见光摄像头"
                cap, active_camera_dev, first_frame = self._open_camera_until_ready(
                    core,
                    run_token,
                    camera_label,
                    camera_dev,
                    candidate_devices,
                    camera_width,
                    camera_height,
                    deadline=startup_deadline,
                )
                if cap is None:
                    return
                camera_dev = active_camera_dev
                if source == "ir":
                    ir_camera_dev = camera_dev
                else:
                    visible_camera_dev = camera_dev
                self.shared_state.update(
                    camera_device=core.format_camera_device_state(args.vision_mode, visible_camera_dev, ir_camera_dev),
                    visible_camera_device=visible_camera_dev,
                    ir_camera_device=ir_camera_dev,
                    camera_width=camera_width,
                    camera_height=camera_height,
                )
                self.log(f"视觉检测已启动，当前摄像头: {camera_dev}")

            while not self.stop_event.is_set() and run_token == self.run_token:
                start_time = time.time()
                if args.vision_mode == "dual":
                    if first_frame is not None:
                        visible_frame = first_frame
                        first_frame = None
                        visible_ret_val = True
                    else:
                        visible_ret_val, visible_frame = cap.read()
                    if not visible_ret_val or visible_frame is None:
                        self.log("可见光画面中断，正在尝试重新连接。")
                        if cap is not None:
                            cap.release()
                        cap, active_visible_camera_dev, first_frame = core.open_working_camera(
                            visible_camera_dev,
                            visible_candidate_devices,
                            visible_profile["camera_width"],
                            visible_profile["camera_height"],
                        )
                        if cap is None:
                            if self.stop_event.wait(1.0):
                                break
                            continue
                        visible_camera_dev = active_visible_camera_dev
                        self.shared_state.update(
                            camera_device=core.format_camera_device_state(args.vision_mode, visible_camera_dev, ir_camera_dev),
                            visible_camera_device=visible_camera_dev,
                        )
                        continue

                    if ir_first_frame is not None:
                        ir_frame = ir_first_frame
                        ir_first_frame = None
                        ir_ret_val = True
                    else:
                        ir_ret_val, ir_frame = ir_cap.read()
                    if not ir_ret_val or ir_frame is None:
                        self.log("红外画面中断，正在尝试重新连接。")
                        if ir_cap is not None:
                            ir_cap.release()
                        ir_cap, active_ir_camera_dev, ir_first_frame = core.open_working_camera(
                            ir_camera_dev,
                            ir_candidate_devices,
                            ir_profile["camera_width"],
                            ir_profile["camera_height"],
                        )
                        if ir_cap is None:
                            if self.stop_event.wait(1.0):
                                break
                            continue
                        ir_camera_dev = active_ir_camera_dev
                        self.shared_state.update(
                            camera_device=core.format_camera_device_state(args.vision_mode, visible_camera_dev, ir_camera_dev),
                            ir_camera_device=ir_camera_dev,
                        )
                        continue

                    visible_display, visible_persons = core.visible_person_detection(
                        visible_frame,
                        rknn,
                        visible_profile["person_score"],
                    )
                    ir_fps = 1.0 / max(time.time() - start_time, 1e-6)
                    ir_display, ir_persons, _detections, isolated_limb_detections, _diagnostics = core.process_ir_frame(
                        ir_frame,
                        ir_detector,
                        ir_fps,
                    )
                    fps = 1.0 / max(time.time() - start_time, 1e-6)
                    visible_display = core.annotate_visible_display(visible_display, fps, len(visible_persons), visible_camera_dev)
                    display = core.compose_dual_display(visible_display, ir_display)
                    current_person_count, current_person_score, current_person_distance = core.summarize_person_sources(
                        [
                            (visible_persons, visible_frame.shape[0]),
                            (ir_persons, core.MINO17_YUV_HEIGHT),
                        ]
                    )
                    suspect_distance_frame_height = core.MINO17_YUV_HEIGHT
                else:
                    if first_frame is not None:
                        frame = first_frame
                        first_frame = None
                        ret_val = True
                    else:
                        ret_val, frame = cap.read()
                    if not ret_val or frame is None:
                        self.log("摄像头画面中断，正在尝试重新连接。")
                        if cap is not None:
                            cap.release()
                        source = "ir" if args.vision_mode == "ir" else "visible"
                        candidate_devices = ir_candidate_devices if source == "ir" else visible_candidate_devices
                        cap, active_camera_dev, first_frame = core.open_working_camera(
                            camera_dev,
                            candidate_devices,
                            camera_width,
                            camera_height,
                        )
                        if cap is None:
                            if self.stop_event.wait(1.0):
                                break
                            continue
                        camera_dev = active_camera_dev
                        if source == "ir":
                            ir_camera_dev = camera_dev
                        else:
                            visible_camera_dev = camera_dev
                        self.shared_state.update(
                            camera_device=core.format_camera_device_state(args.vision_mode, visible_camera_dev, ir_camera_dev),
                            visible_camera_device=visible_camera_dev,
                            ir_camera_device=ir_camera_dev,
                        )
                        continue

                    fps = 1.0 / max(time.time() - start_time, 1e-6)
                    if args.vision_mode == "ir":
                        display, persons, _detections, isolated_limb_detections, _diagnostics = core.process_ir_frame(
                            frame,
                            ir_detector,
                            fps,
                        )
                        person_sources = [(persons, core.MINO17_YUV_HEIGHT)]
                        suspect_distance_frame_height = core.MINO17_YUV_HEIGHT
                    else:
                        display, persons = core.process_visible_frame(frame, rknn, person_score, fps, camera_dev)
                        isolated_limb_detections = []
                        person_sources = [(persons, frame.shape[0])]
                        suspect_distance_frame_height = frame.shape[0]
                    current_person_count, current_person_score, current_person_distance = core.summarize_person_sources(person_sources)

                current_frame_has_person = current_person_count > 0
                current_frame_has_suspect_limb = bool(isolated_limb_detections)
                current_suspect_limb_score = core.max_person_score(isolated_limb_detections)
                current_suspect_limb_distance = core.estimate_person_distance(isolated_limb_detections, suspect_distance_frame_height)

                if current_frame_has_person:
                    detected_frames += 1
                    missing_frames = 0
                    if person_present:
                        stable_person_count = current_person_count
                        stable_person_score = current_person_score
                        stable_person_distance = current_person_distance
                    elif detected_frames >= core.PERSON_ENTER_FRAMES:
                        person_present = True
                        stable_person_count = current_person_count
                        stable_person_score = current_person_score
                        stable_person_distance = current_person_distance
                        self.log(
                            f"前方检测到{stable_person_count}人，最近{core.format_distance(stable_person_distance)}。"
                        )
                        if args.person_alert == "voice":
                            core.play_warning_instant()
                else:
                    detected_frames = 0
                    if person_present:
                        missing_frames += 1
                    if person_present and missing_frames >= core.PERSON_EXIT_FRAMES:
                        person_present = False
                        stable_person_count = 0
                        stable_person_score = None
                        stable_person_distance = None
                        self.log("人员已离开监控画面。")

                if current_frame_has_suspect_limb:
                    suspect_limb_detected_frames += 1
                    suspect_limb_missing_frames = 0
                    if suspect_limb_present:
                        stable_suspect_limb_count = len(isolated_limb_detections)
                        stable_suspect_limb_score = current_suspect_limb_score
                        stable_suspect_limb_distance = current_suspect_limb_distance
                    elif suspect_limb_detected_frames >= core.SUSPECT_LIMB_ENTER_FRAMES:
                        suspect_limb_present = True
                        stable_suspect_limb_count = len(isolated_limb_detections)
                        stable_suspect_limb_score = current_suspect_limb_score
                        stable_suspect_limb_distance = current_suspect_limb_distance
                        suspect_limb_text = core.answer_reply(self.shared_state, "suspect_limb_detected_log", "检测到疑似肢体。")
                        if stable_suspect_limb_distance is None:
                            self.log(f"疑似肢体：{suspect_limb_text}")
                        else:
                            self.log(f"疑似肢体：{suspect_limb_text} 最近{core.format_distance(stable_suspect_limb_distance)}。")
                        if args.person_alert == "voice":
                            core.speak_text(self.shared_state, core.answer_reply(self.shared_state, "warning_suspect_limb", "检测到疑似肢体，请注意！"), prefix="[⚠️ 红外提醒]")
                else:
                    suspect_limb_detected_frames = 0
                    if suspect_limb_present:
                        suspect_limb_missing_frames += 1
                    if suspect_limb_present and suspect_limb_missing_frames >= core.SUSPECT_LIMB_EXIT_FRAMES:
                        suspect_limb_present = False
                        stable_suspect_limb_count = 0
                        stable_suspect_limb_score = None
                        stable_suspect_limb_distance = None

                self.shared_state.update(
                    person_detected=person_present,
                    person_count=stable_person_count,
                    person_score=stable_person_score,
                    person_distance=stable_person_distance,
                    suspect_limb_detected=suspect_limb_present,
                    suspect_limb_count=stable_suspect_limb_count,
                    suspect_limb_score=stable_suspect_limb_score,
                    suspect_limb_distance=stable_suspect_limb_distance,
                    latest_fps=fps,
                )

                self._decorate_frame(display)
                with self.frame_lock:
                    self.latest_frame = display.copy()
        except Exception as exc:
            self.last_error = str(exc)
            self.log(f"视觉线程异常: {exc}")
            if self.shared_state is not None:
                self.shared_state.update(runtime_error=str(exc))
            self.stop_event.set()
        finally:
            if cap is not None:
                cap.release()
            if ir_cap is not None:
                ir_cap.release()
            if ir_detector is not None:
                ir_detector.release()
            if rknn is not None:
                rknn.release()
            self.running = False

    def _decorate_frame(self, display) -> None:
        core = get_core()
        snapshot = self.shared_state.snapshot()
        temp = snapshot.get("latest_temperature")
        humi = snapshot.get("latest_humidity")
        light_lux = snapshot.get("latest_light_lux")
        person_count = snapshot.get("person_count") or 0
        person_distance = snapshot.get("person_distance")
        rescue_pending = snapshot.get("rescue_pending")
        last_voice = snapshot.get("last_voice_text") or ""

        footer_parts = [time.strftime("%H:%M:%S")]
        if temp is not None and humi is not None:
            footer_parts.append(f"{temp:.1f}C/{humi:.1f}%")
        if light_lux is not None:
            footer_parts.append(f"{light_lux:.0f}lux")
        footer_parts.append(f"people={person_count}")
        if person_distance is not None:
            footer_parts.append(core.format_distance(person_distance))

        footer = "  ".join(footer_parts)
        core.cv2.rectangle(display, (0, max(0, display.shape[0] - 34)), (display.shape[1], display.shape[0]), (8, 12, 18), -1)
        core.cv2.putText(
            display,
            footer,
            (12, display.shape[0] - 10),
            core.cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (240, 240, 240),
            1,
        )

        if rescue_pending:
            core.cv2.rectangle(display, (display.shape[1] - 270, 14), (display.shape[1] - 16, 56), (20, 20, 180), -1)
            core.cv2.putText(
                display,
                "RESCUE CONFIRM WAITING",
                (display.shape[1] - 256, 42),
                core.cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )

        if last_voice:
            voice_text = last_voice[:28]
            core.cv2.rectangle(display, (10, 64), (min(display.shape[1] - 10, 470), 98), (12, 35, 52), -1)
            core.cv2.putText(
                display,
                f"voice: {voice_text}",
                (18, 87),
                core.cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (232, 237, 239),
                1,
            )
