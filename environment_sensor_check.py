#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Combined environment sensor check for SHT3X, GY-30 and MPU6050."""

from __future__ import annotations

import argparse
import json
from typing import Callable, Any

from hardware_selftest import probe_gy30, probe_mpu6050, probe_sht3x


SensorProbe = Callable[[], dict[str, Any]]

SENSOR_CHECKS: tuple[tuple[str, str, SensorProbe], ...] = (
    ("sht3x", "温湿度传感器", probe_sht3x),
    ("gy30", "光照传感器", probe_gy30),
    ("mpu6050", "运动传感器", probe_mpu6050),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="温湿度、光照、运动环境传感器综合检测")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出检测结果")
    return parser.parse_args()


def run_environment_sensor_checks() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for check_id, display_label, probe in SENSOR_CHECKS:
        result = dict(probe())
        result.setdefault("id", check_id)
        result["display_label"] = display_label
        results.append(result)
    return results


def format_result_line(result: dict[str, Any]) -> str:
    status = "正常" if result.get("ok") else "异常"
    display_label = result.get("display_label") or result.get("label") or result.get("id") or "传感器"
    chip_label = result.get("label")
    detail = str(result.get("detail") or "").strip()
    label = f"{display_label}（{chip_label}）" if chip_label and chip_label != display_label else str(display_label)
    suffix = f": {detail}" if detail else ""
    return f"[{status}] {label}{suffix}"


def print_report(results: list[dict[str, Any]]) -> None:
    print("=" * 60)
    print("温湿度、光照、运动环境传感器综合检测")
    print("=" * 60)
    for result in results:
        print(format_result_line(result))
    print("=" * 60)
    if all(result.get("ok") for result in results):
        print("检测结果: 全部环境传感器工作正常")
    else:
        print("检测结果: 存在环境传感器异常，请根据上方详情检查接线、I2C 总线、地址和权限。")


def main() -> int:
    args = parse_args()
    results = run_environment_sensor_checks()
    ok = all(result.get("ok") for result in results)

    if args.json:
        print(json.dumps({"ok": ok, "results": results}, ensure_ascii=False))
    else:
        print_report(results)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
