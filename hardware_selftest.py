#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Startup hardware self-test helpers for the helmet runtime."""

from __future__ import annotations

import fcntl
import os
import time
from typing import Any

import gps_sensor
from gy30_sensor import read_gy30_lux
from sht3x_sensor import read_sht3x


I2C_SLAVE = 0x0703
MPU6050_BUS = os.getenv("HELMEET_MPU6050_BUS", "/dev/i2c-4")
MPU6050_ADDR = int(os.getenv("HELMEET_MPU6050_ADDR", "0x68"), 16)
MPU6050_PWR_MGMT_1 = 0x6B
MPU6050_WHO_AM_I = 0x75
MPU6050_ACCEL_XOUT_H = 0x3B
MPU6050_EXPECTED_IDS = {0x68, 0x70}
ATGM336H_PROBE_SECONDS = float(os.getenv("HELMEET_ATGM336H_PROBE_SECONDS", "3.0"))


def make_result(check_id: str, label: str, ok: bool, detail: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "id": check_id,
        "label": label,
        "ok": bool(ok),
        "detail": detail,
        "data": data or {},
    }


def failed_checks(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [result for result in results if not result.get("ok")]


def format_hardware_failures(failures: list[dict[str, Any]], *, max_detail_chars: int = 48) -> str:
    if not failures:
        return ""
    lines = ["硬件自检异常："]
    for failure in failures:
        label = failure.get("label") or failure.get("id") or "硬件模块"
        detail = str(failure.get("detail") or "").strip()
        if len(detail) > max_detail_chars:
            detail = detail[:max_detail_chars] + "..."
        suffix = f"：{detail}" if detail else ""
        lines.append(f"{label}工作不正常{suffix}")
    return "\n".join(lines)


def probe_camera_module(
    core,
    check_id: str,
    label: str,
    preferred_device: str,
    candidate_devices,
    width: int,
    height: int,
) -> dict[str, Any]:
    cap = None
    try:
        cap, active_device, frame = core.open_working_camera(
            preferred_device,
            candidate_devices,
            width,
            height,
        )
        if cap is None or frame is None:
            devices = core.unique_device_list([preferred_device, *candidate_devices])
            return make_result(check_id, label, False, "无法读取有效画面: " + ", ".join(devices))
        return make_result(
            check_id,
            label,
            True,
            f"{active_device} 可读取画面",
            {
                "device": active_device,
                "width": int(frame.shape[1]) if frame is not None else None,
                "height": int(frame.shape[0]) if frame is not None else None,
            },
        )
    except Exception as exc:
        return make_result(check_id, label, False, str(exc))
    finally:
        if cap is not None:
            cap.release()


def probe_mpu6050() -> dict[str, Any]:
    label = "MPU6050"
    try:
        with open(MPU6050_BUS, "r+b", buffering=0) as bus:
            fcntl.ioctl(bus.fileno(), I2C_SLAVE, MPU6050_ADDR)
            bus.write(bytes([MPU6050_WHO_AM_I]))
            raw = bus.read(1) or b""
            bus.write(bytes([MPU6050_PWR_MGMT_1, 0x00]))
            time.sleep(0.05)
            bus.write(bytes([MPU6050_ACCEL_XOUT_H]))
            motion_raw = bus.read(14) or b""
    except PermissionError as exc:
        return make_result("mpu6050", label, False, f"无权限访问 {MPU6050_BUS}: {exc}")
    except FileNotFoundError:
        return make_result("mpu6050", label, False, f"I2C 节点不存在: {MPU6050_BUS}")
    except OSError as exc:
        return make_result("mpu6050", label, False, f"{MPU6050_BUS} addr=0x{MPU6050_ADDR:02x} 未响应: {exc}")

    if len(raw) != 1:
        return make_result("mpu6050", label, False, f"WHO_AM_I 读取长度异常: {len(raw)}")
    chip_id = raw[0]
    if chip_id not in MPU6050_EXPECTED_IDS:
        return make_result("mpu6050", label, False, f"WHO_AM_I=0x{chip_id:02x} 非预期")
    if len(motion_raw) != 14:
        return make_result("mpu6050", label, False, f"运动数据读取长度异常: {len(motion_raw)}")

    def int16(high: int, low: int) -> int:
        value = (high << 8) | low
        return value - 0x10000 if value & 0x8000 else value

    accel_raw = (
        int16(motion_raw[0], motion_raw[1]),
        int16(motion_raw[2], motion_raw[3]),
        int16(motion_raw[4], motion_raw[5]),
    )
    gyro_raw = (
        int16(motion_raw[8], motion_raw[9]),
        int16(motion_raw[10], motion_raw[11]),
        int16(motion_raw[12], motion_raw[13]),
    )
    if not any((*accel_raw, *gyro_raw)):
        return make_result("mpu6050", label, False, "运动数据全为 0，传感器可能处于休眠或通信异常")

    accel_g = tuple(round(value / 16384.0, 3) for value in accel_raw)
    gyro_dps = tuple(round(value / 131.0, 2) for value in gyro_raw)
    return make_result(
        "mpu6050",
        label,
        True,
        (
            f"{MPU6050_BUS} addr=0x{MPU6050_ADDR:02x} WHO_AM_I=0x{chip_id:02x} "
            f"accel_g={accel_g} gyro_dps={gyro_dps}"
        ),
        {
            "bus": MPU6050_BUS,
            "address": MPU6050_ADDR,
            "who_am_i": chip_id,
            "accel_g": accel_g,
            "gyro_dps": gyro_dps,
        },
    )


def probe_gy30() -> dict[str, Any]:
    label = "GY-30"
    try:
        lux = read_gy30_lux()
    except Exception as exc:
        return make_result("gy30", label, False, str(exc))
    return make_result("gy30", label, True, f"lux={lux:.2f}", {"lux": lux})


def probe_sht3x() -> dict[str, Any]:
    label = "SHT3X-DIS"
    try:
        temperature, humidity = read_sht3x()
    except Exception as exc:
        return make_result("sht3x", label, False, str(exc))
    return make_result(
        "sht3x",
        label,
        True,
        f"temp={temperature:.2f}C humi={humidity:.2f}%",
        {"temperature": temperature, "humidity": humidity},
    )


def probe_atgm336h(
    device_arg: str | None = None,
    baud: int | None = None,
    duration: float = ATGM336H_PROBE_SECONDS,
) -> dict[str, Any]:
    label = "ATGM336H"
    fd = None
    try:
        device = gps_sensor.resolve_device(device_arg or gps_sensor.DEFAULT_DEVICE)
        active_baud = baud or gps_sensor.DEFAULT_BAUD
        fd = gps_sensor.open_serial(device, active_baud)
        deadline = time.monotonic() + max(0.5, float(duration))
        for line in gps_sensor.read_nmea_lines(fd, timeout=0.25):
            if time.monotonic() >= deadline:
                break
            if gps_sensor.is_gps_nmea_sentence(line):
                fix = gps_sensor.parse_nmea(line)
                detail = f"{device} 已收到 NMEA 数据"
                data = {"device": device, "baud": active_baud, "source": getattr(fix, "source", None)}
                return make_result("atgm336h", label, True, detail, data)
        return make_result("atgm336h", label, False, f"串口已打开但 {duration:.1f}s 内未收到 NMEA 数据")
    except Exception as exc:
        return make_result("atgm336h", label, False, str(exc))
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


def run_startup_hardware_checks(core, runtime_args) -> list[dict[str, Any]]:
    visible_profile = core.resolve_visible_runtime_config(runtime_args)
    ir_profile = core.resolve_ir_runtime_config(runtime_args)
    results = [
        probe_camera_module(
            core,
            "visible_camera",
            "可见光摄像头",
            visible_profile["camera_dev"],
            core.filtered_camera_candidates("visible"),
            visible_profile["camera_width"],
            visible_profile["camera_height"],
        ),
        probe_camera_module(
            core,
            "ir_camera",
            "红外摄像头",
            ir_profile["camera_dev"],
            core.filtered_camera_candidates("ir"),
            ir_profile["camera_width"],
            ir_profile["camera_height"],
        ),
        probe_mpu6050(),
        probe_gy30(),
        probe_sht3x(),
        probe_atgm336h(
            device_arg=getattr(runtime_args, "gps_device", gps_sensor.DEFAULT_DEVICE),
            baud=getattr(runtime_args, "gps_baud", gps_sensor.DEFAULT_BAUD),
        ),
    ]
    return results
