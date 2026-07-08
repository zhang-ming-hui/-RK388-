#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""USB/serial NMEA GPS reader for the RK3588 helmet."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import glob
import json
import os
from pathlib import Path
import select
import sys
import termios
import time
from typing import Iterable


DEFAULT_DEVICE = os.getenv("HELMEET_GPS_DEVICE", "auto")
DEFAULT_BAUD = int(os.getenv("HELMEET_GPS_BAUD", "9600"))
DEFAULT_TIMEOUT = float(os.getenv("HELMEET_GPS_TIMEOUT", "1.0"))
DEFAULT_PROBE_BAUDS = (9600, 38400, 115200, 4800, 19200, 57600)
MAX_NMEA_BUFFER_BYTES = 4096
STATUS_REPORT_INTERVAL = 10.0

BAUD_MAP = {
    4800: termios.B4800,
    9600: termios.B9600,
    19200: termios.B19200,
    38400: termios.B38400,
    57600: termios.B57600,
    115200: termios.B115200,
}

GPS_TALKERS = {"GP", "GN", "BD", "GB", "GA", "GL"}
NON_GPS_SERIAL_MARKERS = ("CHIPUP", "Mino17")


@dataclass
class GpsFix:
    latitude: float | None = None
    longitude: float | None = None
    fix_valid: bool = False
    fix_quality: int | None = None
    satellites: int | None = None
    satellites_in_view: int | None = None
    hdop: float | None = None
    altitude_m: float | None = None
    speed_knots: float | None = None
    course_deg: float | None = None
    gps_time: str | None = None
    source: str | None = None
    raw: str | None = None

    def update_from(self, other: "GpsFix") -> None:
        previous_fix_valid = self.fix_valid
        for field in self.__dataclass_fields__:
            if field == "fix_valid":
                continue
            value = getattr(other, field)
            if value is not None:
                if field == "gps_time":
                    normalized_time = normalize_utc_time_text(value)
                    if normalized_time is not None:
                        self.gps_time = normalized_time
                elif field == "satellites_in_view" and self.satellites_in_view is not None:
                    self.satellites_in_view = max(self.satellites_in_view, value)
                else:
                    setattr(self, field, value)
        self.fix_valid = previous_fix_valid or other.fix_valid

    def as_dict(self) -> dict:
        return {
            "latitude": self.latitude,
            "longitude": self.longitude,
            "fix_valid": self.fix_valid,
            "fix_quality": self.fix_quality,
            "satellites": self.satellites,
            "satellites_in_view": self.satellites_in_view,
            "hdop": self.hdop,
            "altitude_m": self.altitude_m,
            "speed_knots": self.speed_knots,
            "course_deg": self.course_deg,
            "gps_time": self.gps_time,
            "source": self.source,
            "raw": self.raw,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="USB/serial NMEA GPS reader")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="串口设备，例如 /dev/ttyUSB0；默认 auto")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD, help="串口波特率，常见为 9600")
    parser.add_argument("--count", type=int, default=0, help="读取有效定位次数后退出；0 表示持续运行")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="单次串口读取超时秒数")
    parser.add_argument("--duration", type=float, default=0.0, help="运行秒数；0 表示持续运行")
    parser.add_argument("--raw", action="store_true", help="同时打印原始 NMEA")
    parser.add_argument("--raw-bytes", action="store_true", help="打印非 NMEA 原始字节的十六进制摘要")
    parser.add_argument("--json", action="store_true", help="以 JSON 行输出解析结果")
    parser.add_argument("--scan", action="store_true", help="列出候选串口后退出")
    parser.add_argument("--probe", action="store_true", help="短时探测常见波特率并汇总原始字节状态")
    parser.add_argument(
        "--probe-bauds",
        default=",".join(str(baud) for baud in DEFAULT_PROBE_BAUDS),
        help="--probe 使用的波特率列表，逗号分隔",
    )
    return parser.parse_args()


def candidate_devices() -> list[str]:
    paths: list[str] = []
    patterns = [
        "/dev/gps*",
        "/dev/serial/by-id/*",
        "/dev/ttyUSB*",
        "/dev/ttyACM*",
        "/dev/ttyS*",
    ]
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            if path not in paths:
                paths.append(path)
    return paths


def known_non_gps_targets() -> set[str]:
    targets: set[str] = set()
    for path in sorted(glob.glob("/dev/serial/by-id/*")):
        if any(marker in path for marker in NON_GPS_SERIAL_MARKERS):
            targets.add(path)
            targets.add(os.path.realpath(path))
    return targets


def is_known_non_gps_device(path: str) -> bool:
    if any(marker in path for marker in NON_GPS_SERIAL_MARKERS):
        return True
    return os.path.realpath(path) in known_non_gps_targets()


def gps_candidate_devices() -> list[str]:
    return [path for path in candidate_devices() if not is_known_non_gps_device(path)]


def device_rank(path: str) -> tuple[int, str]:
    name = Path(path).name
    target_name = Path(os.path.realpath(path)).name
    if name.startswith("gps"):
        return (0, path)
    if name.startswith("ttyUSB") or target_name.startswith("ttyUSB"):
        return (1, path)
    if "/dev/serial/by-id/" in path:
        return (2, path)
    if name.startswith("ttyACM") or target_name.startswith("ttyACM"):
        return (3, path)
    if name.startswith("ttyS"):
        return (4, path)
    return (9, path)


def resolve_device(value: str) -> str:
    if value and value != "auto":
        return value
    candidates = gps_candidate_devices()
    if candidates:
        return sorted(candidates, key=device_rank)[0]
    all_devices = candidate_devices()
    if all_devices:
        listed = ", ".join(all_devices)
        raise FileNotFoundError(f"未找到 GPS 串口；当前只发现已知非 GPS 串口或不可用候选: {listed}")
    raise FileNotFoundError("未找到 GPS 串口；请检查 /dev/gps*、/dev/serial/by-id/*、/dev/ttyUSB*、/dev/ttyACM* 或 /dev/ttyS*")


def open_serial(device: str, baud: int) -> int:
    if baud not in BAUD_MAP:
        raise ValueError(f"不支持的波特率: {baud}")
    fd = os.open(device, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
    attrs = termios.tcgetattr(fd)
    attrs[0] = 0
    attrs[1] = 0
    attrs[2] = termios.CLOCAL | termios.CREAD | termios.CS8
    attrs[3] = 0
    attrs[4] = BAUD_MAP[baud]
    attrs[5] = BAUD_MAP[baud]
    attrs[6][termios.VMIN] = 0
    attrs[6][termios.VTIME] = 0
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    return fd


def read_nmea_lines(fd: int, *, timeout: float) -> Iterable[str]:
    buffer = b""
    while True:
        readable, _, _ = select.select([fd], [], [], timeout)
        if not readable:
            yield ""
            continue
        chunk = os.read(fd, 512)
        if not chunk:
            yield ""
            continue
        buffer += chunk
        if len(buffer) > MAX_NMEA_BUFFER_BYTES and b"\n" not in buffer:
            buffer = buffer[-512:]
            yield ""
            continue
        while b"\n" in buffer:
            line, buffer = buffer.split(b"\n", 1)
            text = line.strip().decode("ascii", errors="ignore")
            if text:
                yield text


def read_raw_bytes(fd: int, *, duration: float, timeout: float = 0.25) -> bytes:
    data = bytearray()
    deadline = time.monotonic() + duration
    while time.monotonic() < deadline:
        readable, _, _ = select.select([fd], [], [], timeout)
        if readable:
            chunk = os.read(fd, 1024)
            if chunk:
                data.extend(chunk)
    return bytes(data)


def parse_baud_list(value: str) -> list[int]:
    bauds: list[int] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        baud = int(item)
        if baud not in BAUD_MAP:
            raise ValueError(f"不支持的探测波特率: {baud}")
        if baud not in bauds:
            bauds.append(baud)
    if not bauds:
        raise ValueError("探测波特率列表为空")
    return bauds


def summarize_raw_bytes(data: bytes) -> dict:
    line_count = 0
    nmea_count = 0
    for line in data.splitlines():
        if not line:
            continue
        line_count += 1
        if line.startswith(b"$") and validate_checksum(line.decode("ascii", errors="ignore")):
            nmea_count += 1
    printable = sum(1 for byte in data if byte in b"\r\n\t" or 32 <= byte <= 126)
    zero_bytes = data.count(0)
    return {
        "bytes": len(data),
        "zero_bytes": zero_bytes,
        "printable_bytes": printable,
        "line_count": line_count,
        "nmea_lines": nmea_count,
        "sample_hex": data[:32].hex(),
        "sample_text": data[:80].decode("ascii", errors="replace"),
    }


def probe_device(device: str, bauds: list[int], *, duration: float) -> None:
    print(f"[gps][probe] device={device} duration={duration:.1f}s")
    for baud in bauds:
        try:
            fd = open_serial(device, baud)
        except OSError as exc:
            print(f"[gps][probe] baud={baud} open failed: {exc}")
            continue
        try:
            data = read_raw_bytes(fd, duration=duration)
        finally:
            os.close(fd)
        summary = summarize_raw_bytes(data)
        print(
            "[gps][probe] "
            f"baud={baud} bytes={summary['bytes']} zero={summary['zero_bytes']} "
            f"printable={summary['printable_bytes']} lines={summary['line_count']} "
            f"nmea={summary['nmea_lines']} sample_hex={summary['sample_hex']}"
        )
        if summary["bytes"] and summary["zero_bytes"] == summary["bytes"]:
            print("[gps][probe] warn: only 0x00 bytes received")
        elif summary["nmea_lines"]:
            print("[gps][probe] ok: NMEA detected")
        elif summary["bytes"]:
            print(f"[gps][probe] sample_text={summary['sample_text']!r}")


def validate_checksum(sentence: str) -> bool:
    if not sentence.startswith("$"):
        return False
    if "*" not in sentence:
        return True
    body, checksum_text = sentence[1:].split("*", 1)
    checksum = 0
    for char in body:
        checksum ^= ord(char)
    try:
        expected = int(checksum_text[:2], 16)
    except ValueError:
        return False
    return checksum == expected


def is_gps_nmea_sentence(sentence: str) -> bool:
    if not validate_checksum(sentence):
        return False
    body = sentence[1:].split("*", 1)[0]
    message_id = body.split(",", 1)[0]
    return len(message_id) >= 5 and message_id[:2] in GPS_TALKERS


def parse_float(value: str) -> float | None:
    try:
        return float(value) if value else None
    except ValueError:
        return None


def parse_int(value: str) -> int | None:
    try:
        return int(value) if value else None
    except ValueError:
        return None


def parse_coordinate(value: str, hemisphere: str) -> float | None:
    if not value or not hemisphere:
        return None
    dot = value.find(".")
    if dot < 0:
        return None
    degree_len = dot - 2
    if degree_len <= 0:
        return None
    try:
        degrees = int(value[:degree_len])
        minutes = float(value[degree_len:])
    except ValueError:
        return None
    result = degrees + minutes / 60.0
    if hemisphere in {"S", "W"}:
        result = -result
    return result


def format_utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat()


def normalize_utc_time_text(value: str | None) -> str | None:
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return format_utc_iso(dt)


def parse_rmc_time(time_text: str, date_text: str) -> str | None:
    if not time_text or not date_text or len(date_text) != 6:
        return None
    try:
        hour = int(time_text[0:2])
        minute = int(time_text[2:4])
        second = int(float(time_text[4:]))
        day = int(date_text[0:2])
        month = int(date_text[2:4])
        year = 2000 + int(date_text[4:6])
        return format_utc_iso(datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc))
    except ValueError:
        return None


def parse_nmea(sentence: str) -> GpsFix | None:
    if not validate_checksum(sentence):
        return None
    body = sentence[1:].split("*", 1)[0]
    parts = body.split(",")
    if not parts or len(parts[0]) < 5:
        return None
    talker = parts[0][:2]
    message = parts[0][2:]
    if talker not in GPS_TALKERS:
        return None

    if message == "RMC" and len(parts) >= 10:
        fix = GpsFix(source=parts[0], raw=sentence)
        fix.fix_valid = parts[2] == "A"
        fix.latitude = parse_coordinate(parts[3], parts[4])
        fix.longitude = parse_coordinate(parts[5], parts[6])
        fix.speed_knots = parse_float(parts[7])
        fix.course_deg = parse_float(parts[8])
        fix.gps_time = parse_rmc_time(parts[1], parts[9])
        return fix

    if message == "GGA" and len(parts) >= 10:
        fix = GpsFix(source=parts[0], raw=sentence)
        fix.latitude = parse_coordinate(parts[2], parts[3])
        fix.longitude = parse_coordinate(parts[4], parts[5])
        fix.fix_quality = parse_int(parts[6])
        fix.fix_valid = bool(fix.fix_quality and fix.fix_quality > 0)
        fix.satellites = parse_int(parts[7])
        fix.hdop = parse_float(parts[8])
        fix.altitude_m = parse_float(parts[9])
        return fix

    if message == "GSV" and len(parts) >= 4:
        fix = GpsFix(source=parts[0], raw=sentence)
        fix.satellites_in_view = parse_int(parts[3])
        return fix

    return None


def print_scan() -> None:
    devices = candidate_devices()
    if not devices:
        print("未发现 /dev/gps*、/dev/serial/by-id/*、/dev/ttyUSB*、/dev/ttyACM* 或 /dev/ttyS*")
        return
    for path in devices:
        try:
            target = os.path.realpath(path)
        except OSError:
            target = path
        label = "skip" if is_known_non_gps_device(path) else "gps?"
        reason = " known non-GPS" if label == "skip" else ""
        print(f"[{label}] {path} -> {target}{reason}")


def format_fix(fix: GpsFix) -> str:
    if fix.latitude is None or fix.longitude is None:
        return f"{fix.source or 'NMEA'}: no position yet"
    status = "valid" if fix.fix_valid else "invalid"
    parts = [
        f"{fix.source or 'NMEA'}",
        status,
        f"lat={fix.latitude:.7f}",
        f"lon={fix.longitude:.7f}",
    ]
    if fix.satellites is not None:
        parts.append(f"sat={fix.satellites}")
    if fix.satellites_in_view is not None:
        parts.append(f"in_view={fix.satellites_in_view}")
    if fix.hdop is not None:
        parts.append(f"hdop={fix.hdop}")
    if fix.altitude_m is not None:
        parts.append(f"alt={fix.altitude_m}m")
    if fix.gps_time:
        parts.append(f"time={fix.gps_time}")
    return " ".join(parts)


def has_satellite_signal(fix: GpsFix) -> bool:
    if fix.fix_valid:
        return True
    if fix.satellites is not None and fix.satellites > 0:
        return True
    return fix.satellites_in_view is not None and fix.satellites_in_view > 0


def has_valid_position(fix: GpsFix) -> bool:
    return fix.fix_valid and fix.latitude is not None and fix.longitude is not None


def best_satellite_count(fix: GpsFix) -> int | None:
    counts = [value for value in (fix.satellites, fix.satellites_in_view) if value is not None]
    if not counts:
        return None
    return max(counts)


def format_gnss_test_status(fix: GpsFix) -> str:
    if has_valid_position(fix):
        parts = [
            "[gps] 检测到卫星信号：定位有效",
            f"纬度={fix.latitude:.7f}",
            f"经度={fix.longitude:.7f}",
        ]
        satellites = best_satellite_count(fix)
        if satellites is not None:
            parts.append(f"卫星数={satellites}")
        if fix.hdop is not None:
            parts.append(f"HDOP={fix.hdop}")
        if fix.altitude_m is not None:
            parts.append(f"海拔={fix.altitude_m}m")
        if fix.gps_time:
            parts.append(f"UTC时间={fix.gps_time}")
        return " ".join(parts)

    if has_satellite_signal(fix):
        satellites = best_satellite_count(fix)
        if satellites is None:
            return "[gps] 检测到卫星信号，但尚未获得有效经纬度"
        return f"[gps] 检测到卫星信号，但尚未获得有效经纬度 卫星数={satellites}"

    return "[gps] 未检测到卫星信号"


def gnss_status_key(fix: GpsFix) -> tuple:
    if has_valid_position(fix):
        return (
            "fix",
            round(fix.latitude or 0.0, 7),
            round(fix.longitude or 0.0, 7),
            fix.fix_quality,
            best_satellite_count(fix),
        )
    if has_satellite_signal(fix):
        return ("signal", best_satellite_count(fix), fix.fix_quality)
    return ("no-signal", best_satellite_count(fix), fix.fix_quality)


def main() -> int:
    args = parse_args()
    if args.scan:
        print_scan()
        return 0

    try:
        device = resolve_device(args.device)
    except FileNotFoundError as exc:
        print(f"[gps] {exc}", file=sys.stderr)
        return 2
    if args.probe:
        try:
            bauds = parse_baud_list(args.probe_bauds)
        except ValueError as exc:
            print(f"[gps] {exc}", file=sys.stderr)
            return 2
        probe_device(device, bauds, duration=args.duration or 3.0)
        return 0

    print(f"[gps] 串口设备={device} 波特率={args.baud}")
    try:
        fd = open_serial(device, args.baud)
    except (OSError, ValueError) as exc:
        print(f"[gps] 串口打开失败：{device} {exc}", file=sys.stderr)
        return 2
    print("[gps] 串口打开成功，开始检测 ATGM336H 模块数据...")
    merged = GpsFix()
    valid_count = 0
    nmea_detected = False
    parsed_status_detected = False
    last_status_key: tuple | None = None
    last_status_at = 0.0
    last_wait_at = 0.0
    deadline = time.monotonic() + args.duration if args.duration > 0 else None
    try:
        for line in read_nmea_lines(fd, timeout=args.timeout):
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                if not nmea_detected:
                    print("[gps] 串口已打开，但未收到 ATGM336H NMEA 数据")
                    print("[gps] 数据传输异常：请检查模块供电、TX/RX 交叉接线、GND 共地和波特率")
                    return 1
                if not parsed_status_detected:
                    print("[gps] 已收到 NMEA 数据，但未收到 GGA/RMC/GSV 状态语句，无法判断卫星信号")
                return 0
            if not line:
                if not nmea_detected and now - last_wait_at >= STATUS_REPORT_INTERVAL:
                    print("[gps] 串口已打开，等待 ATGM336H NMEA 数据...")
                    last_wait_at = now
                continue
            if args.raw_bytes and not line.startswith("$"):
                print(f"[gps] raw-bytes={line.encode('ascii', errors='ignore')[:64].hex()}")
            if args.raw:
                print(line)
            if not is_gps_nmea_sentence(line):
                continue
            if not nmea_detected:
                nmea_detected = True
                print("[gps] 串口数据传输正常：已接收 ATGM336H NMEA 数据")
                print("[gps] 开始检测卫星信号和定位状态...")
            fix = parse_nmea(line)
            if fix is None:
                continue
            parsed_status_detected = True
            merged.update_from(fix)
            if args.json:
                print(json.dumps(merged.as_dict(), ensure_ascii=False))
            else:
                status_key = gnss_status_key(merged)
                if status_key != last_status_key or now - last_status_at >= STATUS_REPORT_INTERVAL:
                    print(format_gnss_test_status(merged))
                    last_status_key = status_key
                    last_status_at = now
            if merged.fix_valid and merged.latitude is not None and merged.longitude is not None:
                valid_count += 1
                if args.count and valid_count >= args.count:
                    return 0
    except KeyboardInterrupt:
        print("\n[gps] interrupted", file=sys.stderr)
        return 130
    finally:
        os.close(fd)


if __name__ == "__main__":
    raise SystemExit(main())
