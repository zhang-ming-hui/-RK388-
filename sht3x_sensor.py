#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""SHT3X-DIS 温湿度传感器测试脚本。"""

from __future__ import annotations

import argparse
import fcntl
import os
import struct
import time


I2C_SLAVE = 0x0703
DEFAULT_BUS = os.getenv("HELMEET_SHT3X_BUS", "/dev/i2c-7")
DEFAULT_ADDR = int(os.getenv("HELMEET_SHT3X_ADDR", "0x44"), 16)
MEASURE_CMD = b"\x2c\x06"


def crc8(data: bytes) -> int:
    """SHT3X CRC8 校验，poly=0x31，init=0xFF。"""
    crc = 0xFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x31) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


def read_sht3x(bus_path: str = DEFAULT_BUS, address: int = DEFAULT_ADDR) -> tuple[float, float]:
    """读取一次 SHT3X 温湿度。"""
    try:
        with open(bus_path, "r+b", buffering=0) as bus:
            fcntl.ioctl(bus.fileno(), I2C_SLAVE, address)
            bus.write(MEASURE_CMD)
            time.sleep(0.02)
            raw = bus.read(6)
    except PermissionError as exc:
        raise PermissionError(
            f"无法访问 {bus_path}。当前用户没有 I2C 设备权限，请使用 sudo 运行，"
            "或把当前用户加入 i2c 用户组后重新登录。"
        ) from exc

    if len(raw) != 6:
        raise RuntimeError(f"读取字节数异常: expected=6 actual={len(raw)}")

    temp_raw, temp_crc, humi_raw, humi_crc = struct.unpack(">HBHB", raw)
    if crc8(raw[0:2]) != temp_crc:
        raise RuntimeError("温度 CRC 校验失败")
    if crc8(raw[3:5]) != humi_crc:
        raise RuntimeError("湿度 CRC 校验失败")

    temperature = -45.0 + 175.0 * (temp_raw / 65535.0)
    humidity = 100.0 * (humi_raw / 65535.0)
    humidity = max(0.0, min(100.0, humidity))
    return round(temperature, 2), round(humidity, 2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SHT3X-DIS 温湿度传感器测试")
    parser.add_argument("--bus", default=DEFAULT_BUS, help="I2C 设备路径")
    parser.add_argument("--addr", default=hex(DEFAULT_ADDR), help="I2C 设备地址，例如 0x44")
    parser.add_argument("--count", type=int, default=1, help="读取次数")
    parser.add_argument("--interval", type=float, default=1.0, help="多次读取之间的间隔秒数")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    address = int(str(args.addr), 16)

    print("=" * 50)
    print("SHT3X-DIS 温湿度测试")
    print(f"I2C 总线: {args.bus}")
    print(f"I2C 地址: 0x{address:02x}")
    print(f"读取次数: {args.count}")
    print("=" * 50)

    try:
        for idx in range(args.count):
            temperature, humidity = read_sht3x(bus_path=args.bus, address=address)
            print(f"[{idx + 1}/{args.count}] 温度: {temperature:.2f}°C | 湿度: {humidity:.2f}%")
            if idx + 1 < args.count:
                time.sleep(args.interval)
    except PermissionError as exc:
        print(f"[权限错误] {exc}")
        print("示例: sudo python3 sht3x_sensor.py")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
