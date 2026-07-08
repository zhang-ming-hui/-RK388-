#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""GY-30/BH1750 光照传感器调试脚本。"""

from __future__ import annotations

import argparse
import errno
import fcntl
import os
from pathlib import Path
import time


I2C_SLAVE = 0x0703
DEFAULT_BUS = os.getenv("HELMEET_GY30_BUS", "/dev/i2c-7")
DEFAULT_ADDR = int(os.getenv("HELMEET_GY30_ADDR", "0x23"), 16)
GY30_ADDRS = (0x23, 0x5C)

POWER_ON = 0x01
RESET = 0x07
ONE_TIME_HIGH_RES_MODE = 0x20
MEASURE_DELAY_SECONDS = 0.18


def parse_address(value: str | int) -> int:
    """Parse an I2C address from CLI/env input."""
    if isinstance(value, int):
        return value
    return int(str(value), 16)


def visible_i2c_buses() -> list[str]:
    """Return /dev/i2c-* paths exposed by the kernel, sorted by bus number."""
    buses: list[tuple[int, str]] = []
    for entry in Path("/sys/class/i2c-dev").glob("i2c-*"):
        try:
            bus_num = int(entry.name.split("-", 1)[1])
        except (IndexError, ValueError):
            continue
        buses.append((bus_num, f"/dev/i2c-{bus_num}"))
    return [path for _, path in sorted(buses)]


def select_i2c_slave(bus, address: int) -> None:
    try:
        fcntl.ioctl(bus.fileno(), I2C_SLAVE, address)
    except OSError as exc:
        raise OSError(exc.errno, f"无法选择 I2C 地址 0x{address:02x}: {exc.strerror}") from exc


def read_gy30_lux(bus_path: str = DEFAULT_BUS, address: int = DEFAULT_ADDR) -> float:
    """Read one lux value from a GY-30/BH1750 sensor."""
    try:
        with open(bus_path, "r+b", buffering=0) as bus:
            select_i2c_slave(bus, address)
            bus.write(bytes([POWER_ON]))
            bus.write(bytes([RESET]))
            bus.write(bytes([ONE_TIME_HIGH_RES_MODE]))
            time.sleep(MEASURE_DELAY_SECONDS)
            raw = bus.read(2) or b""
    except PermissionError as exc:
        raise PermissionError(
            f"无法访问 {bus_path}。当前用户没有 I2C 设备权限，请使用 sudo 运行，"
            "或把当前用户加入 i2c 用户组后重新登录。"
        ) from exc
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            errno.ENOENT,
            f"I2C 设备节点不存在: {bus_path}。请确认 i2c-dev 已启用，或使用 --scan 查看系统总线。",
            bus_path,
        ) from exc
    except OSError as exc:
        if exc.errno == errno.ENXIO:
            raise OSError(
                exc.errno,
                f"{bus_path} 上地址 0x{address:02x} 未响应。请检查 GY-30 供电、GND、SDA/SCL 接线、"
                "ADDR 地址脚，以及实际连接的 I2C 总线。",
            ) from exc
        raise

    if len(raw) != 2:
        raise RuntimeError(f"GY-30 读取长度异常: expected=2 actual={len(raw)}")

    raw_value = int.from_bytes(raw, byteorder="big")
    lux = raw_value / 1.2
    return round(lux, 2)


def scan_gy30(buses: list[str] | None = None, addresses: tuple[int, ...] = GY30_ADDRS) -> list[tuple[str, int, float]]:
    """Try common GY-30 addresses on each visible I2C bus."""
    found: list[tuple[str, int, float]] = []
    for bus_path in buses or visible_i2c_buses():
        for address in addresses:
            try:
                lux = read_gy30_lux(bus_path=bus_path, address=address)
            except (FileNotFoundError, PermissionError):
                raise
            except OSError:
                continue
            except RuntimeError:
                continue
            found.append((bus_path, address, lux))
    return found


def parse_bus_list(value: str) -> list[str]:
    buses: list[str] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if item.startswith("/dev/i2c-"):
            buses.append(item)
        else:
            buses.append(f"/dev/i2c-{int(item)}")
    return buses


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GY-30/BH1750 光照传感器测试")
    parser.add_argument("--bus", default=DEFAULT_BUS, help="I2C 设备路径")
    parser.add_argument("--addr", default=hex(DEFAULT_ADDR), help="I2C 地址，常见为 0x23 或 0x5c")
    parser.add_argument("--count", type=int, default=1, help="读取次数")
    parser.add_argument("--interval", type=float, default=1.0, help="多次读取之间的间隔秒数")
    parser.add_argument("--scan", action="store_true", help="扫描所有可见 I2C 总线上的 GY-30 常见地址")
    parser.add_argument("--buses", help="配合 --scan 使用，逗号分隔，例如 4,7 或 /dev/i2c-7")
    return parser.parse_args()


def print_header(title: str) -> None:
    print("=" * 50)
    print(title)
    print("=" * 50)


def main() -> int:
    args = parse_args()
    address = parse_address(args.addr)

    if args.scan:
        buses = parse_bus_list(args.buses) if args.buses else visible_i2c_buses()
        print_header("GY-30/BH1750 光照传感器扫描")
        print(f"扫描总线: {', '.join(buses) if buses else '(未发现 /sys/class/i2c-dev/i2c-*)'}")
        print("扫描地址: " + ", ".join(f"0x{addr:02x}" for addr in GY30_ADDRS))
        try:
            found = scan_gy30(buses=buses)
        except (PermissionError, FileNotFoundError) as exc:
            print(f"[错误] {exc}")
            return 1

        if not found:
            print("[未发现] 没有在常见地址 0x23/0x5c 检测到 GY-30。")
            return 2

        for bus_path, found_addr, lux in found:
            print(f"[发现] {bus_path} addr=0x{found_addr:02x} lux={lux:.2f}")
        return 0

    print_header("GY-30/BH1750 光照传感器测试")
    print(f"I2C 总线: {args.bus}")
    print(f"I2C 地址: 0x{address:02x}")
    print(f"读取次数: {args.count}")

    try:
        for idx in range(args.count):
            lux = read_gy30_lux(bus_path=args.bus, address=address)
            print(f"[{idx + 1}/{args.count}] 光照强度: {lux:.2f} lux")
            if idx + 1 < args.count:
                time.sleep(args.interval)
    except (PermissionError, FileNotFoundError, OSError, RuntimeError) as exc:
        print(f"[错误] {exc}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
