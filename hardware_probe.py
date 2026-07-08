#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Lightweight runtime preflight checks for the RK3588 helmet prototype."""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import stat
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
MIB = 1024 * 1024

STATUS_OK = "OK"
STATUS_WARN = "WARN"
STATUS_FAIL = "FAIL"
STATUS_ORDER = {STATUS_OK: 0, STATUS_WARN: 1, STATUS_FAIL: 2}

THRESHOLDS = {
    "cpu_load_per_core_warn": 1.0,
    "cpu_load_per_core_fail": 1.5,
    "mem_available_warn_mib": 2048,
    "mem_available_fail_mib": 1024,
    "mem_total_warn_mib": 2048,
    "thermal_warn_c": 70.0,
    "thermal_fail_c": 80.0,
    "voice_min_mem_available_mib": 2048,
    "local_llm_min_mem_available_mib": 3072,
    "telemetry_min_mem_available_mib": 512,
}

CPU_PART_NAMES = {
    "0xd05": "Cortex-A55",
    "0xd0b": "Cortex-A76",
}

KEY_ARTIFACTS = [
    {
        "id": "launcher",
        "label": "Unified launcher",
        "path": "launcher.py",
        "required_for_full": True,
    },
    {
        "id": "core",
        "label": "Integrated core",
        "path": "ai_helmet_core.py",
        "required_for_full": True,
    },
    {
        "id": "sender",
        "label": "Telemetry sender",
        "path": "sender.py",
        "required_for_full": False,
    },
    {
        "id": "fall_detect",
        "label": "Fall detection binary",
        "path": "fall_detect",
        "required_for_full": True,
        "executable": True,
    },
    {
        "id": "vision_model",
        "label": "YOLOv5 RKNN model",
        "path": "rknn_yolov5_demo/model/yolov5.rknn",
        "required_for_full": True,
    },
    {
        "id": "vision_rknn_rt",
        "label": "Vision RKNN runtime",
        "path": "rknn_yolov5_demo/lib/librknnrt.so",
        "required_for_full": True,
    },
    {
        "id": "vision_rga",
        "label": "Vision RGA library",
        "path": "rknn_yolov5_demo/lib/librga.so",
        "required_for_full": True,
    },
    {
        "id": "asr_script",
        "label": "ASR launcher script",
        "path": "streaming-zh-model/realtime_ast.py",
        "required_for_full": True,
    },
    {
        "id": "asr_onnx_model",
        "label": "Streaming ASR ONNX model",
        "path": "streaming-zh-model/model.int8.onnx",
        "required_for_full": True,
    },
    {
        "id": "zipformer_encoder",
        "label": "Zipformer encoder RKNN",
        "path": "rknn_zipformer_demo/model/encoder-epoch-99-avg-1.rknn",
        "required_for_full": False,
    },
    {
        "id": "zipformer_decoder",
        "label": "Zipformer decoder RKNN",
        "path": "rknn_zipformer_demo/model/decoder-epoch-99-avg-1.rknn",
        "required_for_full": False,
    },
    {
        "id": "zipformer_joiner",
        "label": "Zipformer joiner RKNN",
        "path": "rknn_zipformer_demo/model/joiner-epoch-99-avg-1.rknn",
        "required_for_full": False,
    },
    {
        "id": "deepseek_model",
        "label": "Local LLM RKLLM model",
        "path": "deepseek/DeepSeek-R1-Distill-Qwen-1.5B_W8A8_RK3588.rkllm",
        "required_for_full": True,
    },
    {
        "id": "deepseek_runtime",
        "label": "Local LLM runtime",
        "path": "deepseek/librkllmrt.so",
        "required_for_full": True,
    },
    {
        "id": "ir_person_detector",
        "label": "Infrared person detector",
        "path": "mino_ir_detector.py",
        "required_for_full": False,
    },
    {
        "id": "ir_rknn_model",
        "label": "Infrared RKNN model",
        "path": "Mino_Python_Deploy/best.rknn",
        "required_for_full": False,
    },
    {
        "id": "temperature_sensor",
        "label": "Temperature/humidity sensor script",
        "path": "sht3x_sensor.py",
        "required_for_full": False,
    },
    {
        "id": "light_sensor",
        "label": "GY30 light sensor script",
        "path": "gy30_sensor.py",
        "required_for_full": False,
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Probe hardware and runtime resources before starting the RK3588 helmet stack.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print machine-readable JSON only",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="pretty-print JSON when used with --json",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="return a non-zero exit code when the full system is not recommended",
    )
    return parser.parse_args()


def read_text(path: Path, limit: int | None = None) -> str | None:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            return handle.read(limit)
    except OSError:
        return None


def read_bytes(path: Path, limit: int | None = None) -> bytes | None:
    try:
        with path.open("rb") as handle:
            return handle.read(limit)
    except OSError:
        return None


def read_first_line(path: Path) -> str | None:
    text = read_text(path, 4096)
    if text is None:
        return None
    return text.splitlines()[0].strip() if text.splitlines() else ""


def mib(value: int | None) -> int | None:
    if value is None:
        return None
    return int(round(value / MIB))


def parse_int(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(value.strip())
    except ValueError:
        return None


def parse_int_list(value: str | None) -> list[int]:
    if not value:
        return []
    result: list[int] = []
    for part in value.replace(",", " ").split():
        try:
            result.append(int(part))
        except ValueError:
            continue
    return result


def khz_to_mhz(value: int | None) -> float | None:
    if value is None:
        return None
    return round(value / 1000.0, 3)


def hz_to_mhz(value: int | None) -> float | None:
    if value is None:
        return None
    return round(value / 1_000_000.0, 3)


def status_line(status: str, label: str, detail: str) -> str:
    return f"[{status:<4}] {label}: {detail}"


def worst_status(statuses: list[str]) -> str:
    if not statuses:
        return STATUS_WARN
    return max(statuses, key=lambda item: STATUS_ORDER.get(item, 0))


def make_check(
    check_id: str,
    category: str,
    label: str,
    status: str,
    detail: str,
    data: dict[str, Any] | None = None,
    full_blocker: bool = False,
) -> dict[str, Any]:
    return {
        "id": check_id,
        "category": category,
        "label": label,
        "status": status,
        "detail": detail,
        "data": data or {},
        "full_blocker": bool(full_blocker),
    }


def parse_meminfo() -> dict[str, int]:
    values: dict[str, int] = {}
    text = read_text(Path("/proc/meminfo"))
    if not text:
        return values
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, raw_value = line.split(":", 1)
        parts = raw_value.strip().split()
        if not parts:
            continue
        try:
            values[key] = int(parts[0]) * 1024
        except ValueError:
            continue
    return values


def parse_device_tree_compatible() -> list[str]:
    raw = read_bytes(Path("/proc/device-tree/compatible"), 8192)
    if not raw:
        return []
    values: list[str] = []
    for item in raw.split(b"\0"):
        if not item:
            continue
        values.append(item.decode("utf-8", errors="replace"))
    return values


def parse_cpuinfo_processors() -> list[dict[str, Any]]:
    text = read_text(Path("/proc/cpuinfo"))
    if not text:
        return []

    processors: list[dict[str, Any]] = []
    for block in text.strip().split("\n\n"):
        fields: dict[str, str] = {}
        for line in block.splitlines():
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            fields[key.strip()] = value.strip()
        if "processor" not in fields:
            continue
        processor = parse_int(fields.get("processor"))
        if processor is None:
            continue
        part = fields.get("CPU part")
        processors.append(
            {
                "processor": processor,
                "cpu_part": part,
                "model_name": CPU_PART_NAMES.get(part or "", part or "unknown"),
                "variant": fields.get("CPU variant"),
                "revision": fields.get("CPU revision"),
                "features": fields.get("Features", "").split(),
            }
        )
    return processors


def probe_cpufreq_policies(cpu_by_id: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    policies: list[dict[str, Any]] = []
    cpufreq_root = Path("/sys/devices/system/cpu/cpufreq")
    for policy_path in sorted(cpufreq_root.glob("policy*"), key=lambda item: item.name):
        related_cpus = parse_int_list(read_first_line(policy_path / "related_cpus"))
        models = sorted(
            {
                cpu_by_id.get(cpu_id, {}).get("model_name", "unknown")
                for cpu_id in related_cpus
            }
        )
        available_freq_khz = parse_int_list(read_first_line(policy_path / "scaling_available_frequencies"))
        entry = {
            "policy": policy_path.name,
            "related_cpus": related_cpus,
            "model_names": models,
            "governor": read_first_line(policy_path / "scaling_governor"),
            "available_governors": (read_first_line(policy_path / "scaling_available_governors") or "").split(),
            "available_frequencies_mhz": [khz_to_mhz(value) for value in available_freq_khz],
            "cur_freq_mhz": khz_to_mhz(parse_int(read_first_line(policy_path / "scaling_cur_freq"))),
            "min_freq_mhz": khz_to_mhz(parse_int(read_first_line(policy_path / "scaling_min_freq"))),
            "max_freq_mhz": khz_to_mhz(parse_int(read_first_line(policy_path / "scaling_max_freq"))),
        }
        policies.append(entry)
    return policies


def probe_devfreq_devices() -> list[dict[str, Any]]:
    devices: list[dict[str, Any]] = []
    devfreq_root = Path("/sys/class/devfreq")
    for device_path in sorted(devfreq_root.iterdir() if devfreq_root.exists() else []):
        available_freq_hz = parse_int_list(read_first_line(device_path / "available_frequencies"))
        devices.append(
            {
                "name": read_first_line(device_path / "name") or device_path.name,
                "path": str(device_path),
                "governor": read_first_line(device_path / "governor"),
                "available_governors": (read_first_line(device_path / "available_governors") or "").split(),
                "available_frequencies_mhz": [hz_to_mhz(value) for value in available_freq_hz],
                "cur_freq_mhz": hz_to_mhz(parse_int(read_first_line(device_path / "cur_freq"))),
                "min_freq_mhz": hz_to_mhz(parse_int(read_first_line(device_path / "min_freq"))),
                "max_freq_mhz": hz_to_mhz(parse_int(read_first_line(device_path / "max_freq"))),
                "load": read_first_line(device_path / "load"),
                "target_freq_mhz": hz_to_mhz(parse_int(read_first_line(device_path / "target_freq"))),
                "polling_interval_ms": parse_int(read_first_line(device_path / "polling_interval")),
            }
        )
    return devices


def probe_npu_interrupts() -> list[str]:
    text = read_text(Path("/proc/interrupts"))
    if not text:
        return []
    lines: list[str] = []
    for line in text.splitlines():
        lower = line.lower()
        if "fdab0000.npu" in lower or "rknpu" in lower:
            lines.append(line.strip())
    return lines


def describe_cpu_policies(policies: list[dict[str, Any]]) -> str:
    if not policies:
        return "no cpufreq policies found"
    parts: list[str] = []
    for policy in policies:
        cpu_text = ",".join(str(cpu) for cpu in policy.get("related_cpus", [])) or "?"
        model_text = "/".join(policy.get("model_names") or ["unknown"])
        max_freq = policy.get("max_freq_mhz")
        if max_freq is None:
            parts.append(f"{cpu_text} {model_text}")
        else:
            parts.append(f"{cpu_text} {model_text} max {max_freq:g} MHz")
    return "; ".join(parts)


def probe_architecture() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    processors = parse_cpuinfo_processors()
    cpu_by_id = {item["processor"]: item for item in processors}
    cpufreq_policies = probe_cpufreq_policies(cpu_by_id)
    devfreq_devices = probe_devfreq_devices()
    compatible = parse_device_tree_compatible()
    npu_interrupts = probe_npu_interrupts()

    data = {
        "compatible": compatible,
        "cmdline": read_text(Path("/proc/cmdline"), 8192),
        "processors": processors,
        "cpufreq_policies": cpufreq_policies,
        "devfreq_devices": devfreq_devices,
        "npu_interrupts": npu_interrupts,
    }

    checks: list[dict[str, Any]] = []
    if cpufreq_policies:
        status = STATUS_OK
        detail = describe_cpu_policies(cpufreq_policies)
    elif processors:
        status = STATUS_WARN
        detail = f"{len(processors)} CPU(s) visible, but cpufreq policies are unavailable"
    else:
        status = STATUS_WARN
        detail = "CPU topology is unavailable"
    checks.append(
        make_check(
            "cpu_topology",
            "architecture",
            "CPU topology",
            status,
            detail,
            {"processors": processors, "cpufreq_policies": cpufreq_policies},
        )
    )

    npu_devfreq = [device for device in devfreq_devices if "npu" in device.get("name", "").lower()]
    gpu_devfreq = [device for device in devfreq_devices if "gpu" in device.get("name", "").lower()]
    dmc_devfreq = [device for device in devfreq_devices if device.get("name") == "dmc"]
    if npu_devfreq:
        npu = npu_devfreq[0]
        status = STATUS_OK
        detail = (
            f"NPU devfreq {npu['name']} governor={npu.get('governor')} "
            f"cur={npu.get('cur_freq_mhz')} MHz max={npu.get('max_freq_mhz')} MHz"
        )
    elif devfreq_devices:
        status = STATUS_WARN
        detail = "devfreq is present, but no NPU devfreq device was found"
    else:
        status = STATUS_WARN
        detail = "no devfreq devices found for NPU/GPU/DMC"
    checks.append(
        make_check(
            "accelerator_devfreq",
            "architecture",
            "Accelerator devfreq",
            status,
            detail,
            {
                "npu": npu_devfreq,
                "gpu": gpu_devfreq,
                "dmc": dmc_devfreq,
                "npu_interrupts": npu_interrupts,
            },
        )
    )

    return data, checks


def probe_cpu() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cpu_count = os.cpu_count() or 1
    load1 = load5 = load15 = None
    try:
        load1, load5, load15 = os.getloadavg()
    except OSError:
        pass

    data = {
        "cpu_count": cpu_count,
        "load1": load1,
        "load5": load5,
        "load15": load15,
        "load1_per_core": None,
        "machine": platform.machine(),
    }

    if load1 is None:
        check = make_check(
            "cpu_load",
            "resources",
            "CPU load",
            STATUS_WARN,
            "load average is unavailable",
            data,
        )
        return data, [check]

    load_per_core = load1 / max(cpu_count, 1)
    data["load1_per_core"] = load_per_core
    if load_per_core >= THRESHOLDS["cpu_load_per_core_fail"]:
        status = STATUS_FAIL
        detail = f"1m load {load1:.2f} on {cpu_count} cores ({load_per_core:.2f}/core), too busy"
    elif load_per_core >= THRESHOLDS["cpu_load_per_core_warn"]:
        status = STATUS_WARN
        detail = f"1m load {load1:.2f} on {cpu_count} cores ({load_per_core:.2f}/core), limited headroom"
    else:
        status = STATUS_OK
        detail = f"1m load {load1:.2f} on {cpu_count} cores ({load_per_core:.2f}/core)"

    return data, [
        make_check(
            "cpu_load",
            "resources",
            "CPU load",
            status,
            detail,
            data,
            full_blocker=(status == STATUS_FAIL),
        )
    ]


def probe_memory() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    meminfo = parse_meminfo()
    total = meminfo.get("MemTotal")
    available = meminfo.get("MemAvailable")
    swap_total = meminfo.get("SwapTotal")
    swap_free = meminfo.get("SwapFree")
    data = {
        "total_bytes": total,
        "available_bytes": available,
        "swap_total_bytes": swap_total,
        "swap_free_bytes": swap_free,
        "total_mib": mib(total),
        "available_mib": mib(available),
        "swap_total_mib": mib(swap_total),
        "swap_free_mib": mib(swap_free),
    }

    checks: list[dict[str, Any]] = []
    if total is None or available is None:
        checks.append(
            make_check(
                "memory",
                "resources",
                "Memory",
                STATUS_WARN,
                "/proc/meminfo is unavailable or incomplete",
                data,
            )
        )
        return data, checks

    available_mib = available / MIB
    total_mib = total / MIB
    if available_mib < THRESHOLDS["mem_available_fail_mib"]:
        status = STATUS_FAIL
        detail = f"{available_mib:.0f} MiB available of {total_mib:.0f} MiB, too low for full stack"
    elif available_mib < THRESHOLDS["mem_available_warn_mib"]:
        status = STATUS_WARN
        detail = f"{available_mib:.0f} MiB available of {total_mib:.0f} MiB, start selectively"
    elif total_mib < THRESHOLDS["mem_total_warn_mib"]:
        status = STATUS_WARN
        detail = f"{available_mib:.0f} MiB available, but total memory is only {total_mib:.0f} MiB"
    else:
        status = STATUS_OK
        detail = f"{available_mib:.0f} MiB available of {total_mib:.0f} MiB"

    checks.append(
        make_check(
            "memory",
            "resources",
            "Memory",
            status,
            detail,
            data,
            full_blocker=(status == STATUS_FAIL),
        )
    )
    return data, checks


def probe_thermal() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    zones: list[dict[str, Any]] = []
    for zone_path in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        temp_raw = read_first_line(zone_path / "temp")
        if temp_raw is None:
            continue
        try:
            raw_value = float(temp_raw)
        except ValueError:
            continue
        temp_c = raw_value / 1000.0 if raw_value > 200 else raw_value
        zones.append(
            {
                "name": zone_path.name,
                "type": read_first_line(zone_path / "type") or zone_path.name,
                "temp_c": temp_c,
            }
        )

    data = {"zones": zones, "max_temp_c": None}
    if not zones:
        return data, [
            make_check(
                "thermal",
                "resources",
                "Thermal zones",
                STATUS_WARN,
                "no readable thermal zones under /sys/class/thermal",
                data,
            )
        ]

    hottest = max(zones, key=lambda item: item["temp_c"])
    max_temp = float(hottest["temp_c"])
    data["max_temp_c"] = max_temp

    if max_temp >= THRESHOLDS["thermal_fail_c"]:
        status = STATUS_FAIL
        detail = f"hottest zone {hottest['type']} is {max_temp:.1f} C, cool down before full start"
    elif max_temp >= THRESHOLDS["thermal_warn_c"]:
        status = STATUS_WARN
        detail = f"hottest zone {hottest['type']} is {max_temp:.1f} C, thermal headroom is limited"
    else:
        status = STATUS_OK
        detail = f"hottest zone {hottest['type']} is {max_temp:.1f} C"

    return data, [
        make_check(
            "thermal",
            "resources",
            "Thermal zones",
            status,
            detail,
            data,
            full_blocker=(status == STATUS_FAIL),
        )
    ]


def sorted_glob(pattern: str) -> list[str]:
    return sorted(glob.glob(pattern))


def probe_video4linux_names() -> list[dict[str, str]]:
    devices: list[dict[str, str]] = []
    video_root = Path("/sys/class/video4linux")
    for name_path in sorted(video_root.glob("video*/name")):
        device = f"/dev/{name_path.parent.name}"
        devices.append(
            {
                "device": device,
                "name": read_first_line(name_path) or "",
            }
        )
    return devices


def probe_camera() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    nodes = sorted_glob("/dev/video*")
    video4linux = probe_video4linux_names()
    data = {"nodes": nodes, "video4linux": video4linux}
    if nodes:
        status = STATUS_OK
        detail = f"{len(nodes)} video node(s): {', '.join(nodes[:6])}"
        if len(nodes) > 6:
            detail += ", ..."
        named_nodes_all = [
            f"{item['device']}={item['name']}"
            for item in video4linux
            if item["device"] in nodes and item["name"]
        ]
        priority_keywords = ("usb", "mino", "camera", "uvc", "thermal")
        priority_named_nodes = [
            item
            for item in named_nodes_all
            if any(keyword in item.lower() for keyword in priority_keywords)
        ]
        named_nodes = priority_named_nodes + [
            item for item in named_nodes_all if item not in priority_named_nodes
        ]
        if named_nodes:
            detail += "; " + ", ".join(named_nodes[:4])
    else:
        status = STATUS_FAIL
        detail = "no /dev/video* camera nodes found"
        if video4linux:
            detail += ", but video4linux sysfs entries exist"
    return data, [
        make_check(
            "camera_nodes",
            "devices",
            "Camera",
            status,
            detail,
            data,
            full_blocker=(status == STATUS_FAIL),
        )
    ]


def probe_i2c() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    nodes = sorted_glob("/dev/i2c-*")
    sys_devices = sorted_glob("/sys/bus/i2c/devices/i2c-*")
    data = {"nodes": nodes, "sysfs_buses": sys_devices}
    if nodes:
        status = STATUS_OK
        detail = f"{len(nodes)} I2C bus node(s): {', '.join(nodes[:8])}"
    elif sys_devices:
        status = STATUS_WARN
        detail = f"I2C buses exist in sysfs, but /dev/i2c-* nodes are not visible"
    else:
        status = STATUS_WARN
        detail = "no visible I2C buses; sensor and infrared checks may fail"
    return data, [
        make_check(
            "i2c_nodes",
            "devices",
            "I2C",
            status,
            detail,
            data,
            full_blocker=False,
        )
    ]


def probe_audio() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cards_text = read_text(Path("/proc/asound/cards"))
    snd_nodes = sorted_glob("/dev/snd/*")
    cards: list[str] = []
    if cards_text:
        for line in cards_text.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("---"):
                cards.append(stripped)
    data = {
        "cards": cards,
        "cards_file_present": cards_text is not None,
        "snd_nodes": snd_nodes,
    }
    if cards and snd_nodes:
        status = STATUS_OK
        detail = f"{len(cards)} ALSA card line(s), {len(snd_nodes)} /dev/snd node(s)"
    elif cards or snd_nodes:
        status = STATUS_WARN
        detail = "partial ALSA visibility; voice input/output may need device mapping"
    else:
        status = STATUS_FAIL
        detail = "no ALSA cards or /dev/snd nodes found"
    return data, [
        make_check(
            "audio_devices",
            "devices",
            "Audio",
            status,
            detail,
            data,
            full_blocker=(status == STATUS_FAIL),
        )
    ]


def probe_npu() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    device_patterns = ["/dev/rknpu", "/dev/rknn*", "/dev/dri/renderD*"]
    nodes: list[str] = []
    for pattern in device_patterns:
        nodes.extend(sorted_glob(pattern))
    nodes = sorted(set(nodes))
    npu_devfreq = [
        device
        for device in probe_devfreq_devices()
        if "npu" in device.get("name", "").lower()
    ]

    rknn_libs = [
        "rknn_yolov5_demo/lib/librknnrt.so",
        "rknn_zipformer_demo/lib/librknnrt.so",
    ]
    rknn_models = [
        "rknn_yolov5_demo/model/yolov5.rknn",
        "Mino_Python_Deploy/best.rknn",
        "rknn_zipformer_demo/model/encoder-epoch-99-avg-1.rknn",
        "rknn_zipformer_demo/model/decoder-epoch-99-avg-1.rknn",
        "rknn_zipformer_demo/model/joiner-epoch-99-avg-1.rknn",
    ]
    lib_presence = {path: (ROOT / path).exists() for path in rknn_libs}
    model_presence = {path: (ROOT / path).exists() for path in rknn_models}

    data = {
        "nodes": nodes,
        "devfreq": npu_devfreq,
        "runtime_libraries": lib_presence,
        "models": model_presence,
    }
    checks: list[dict[str, Any]] = []

    if nodes:
        status = STATUS_OK
        detail = f"NPU/accelerator node(s): {', '.join(nodes[:6])}"
        full_blocker = False
    elif npu_devfreq:
        status = STATUS_WARN
        detail = "NPU devfreq is visible, but /dev/rknpu or DRM render nodes are not visible in this process"
        full_blocker = False
    else:
        status = STATUS_FAIL
        detail = "no /dev/rknpu, /dev/rknn*, or DRM render nodes found"
        full_blocker = True
    checks.append(
        make_check(
            "npu_device",
            "devices",
            "NPU device",
            status,
            detail,
            {"nodes": nodes, "devfreq": npu_devfreq},
            full_blocker=full_blocker,
        )
    )

    missing_libs = [path for path, exists in lib_presence.items() if not exists]
    if missing_libs:
        status = STATUS_FAIL
        detail = "missing RKNN runtime library: " + ", ".join(missing_libs)
    else:
        status = STATUS_OK
        detail = f"{len(rknn_libs)} RKNN runtime library file(s) present"
    checks.append(
        make_check(
            "npu_runtime_libraries",
            "artifacts",
            "NPU runtime libraries",
            status,
            detail,
            {"runtime_libraries": lib_presence},
            full_blocker=(status == STATUS_FAIL),
        )
    )

    required_models = ["rknn_yolov5_demo/model/yolov5.rknn"]
    missing_required = [path for path in required_models if not (ROOT / path).exists()]
    if missing_required:
        status = STATUS_FAIL
        detail = "missing required RKNN model: " + ", ".join(missing_required)
    else:
        status = STATUS_OK
        detail = "required vision RKNN model is present"
    checks.append(
        make_check(
            "npu_required_models",
            "artifacts",
            "Required RKNN models",
            status,
            detail,
            {"models": model_presence, "required_models": required_models},
            full_blocker=(status == STATUS_FAIL),
        )
    )
    return data, checks


def artifact_entry(spec: dict[str, Any]) -> dict[str, Any]:
    path = ROOT / spec["path"]
    exists = path.exists()
    info: dict[str, Any] = {
        "id": spec["id"],
        "label": spec["label"],
        "path": spec["path"],
        "exists": exists,
        "required_for_full": bool(spec.get("required_for_full")),
        "executable_required": bool(spec.get("executable")),
        "is_executable": False,
        "size_bytes": None,
    }
    if exists:
        try:
            st = path.stat()
            info["size_bytes"] = st.st_size
            info["is_executable"] = bool(st.st_mode & stat.S_IXUSR)
        except OSError:
            pass
    return info


def probe_artifacts() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    artifacts = [artifact_entry(spec) for spec in KEY_ARTIFACTS]
    checks: list[dict[str, Any]] = []
    for artifact in artifacts:
        exists = bool(artifact["exists"])
        executable_ok = (not artifact["executable_required"]) or bool(artifact["is_executable"])
        required = bool(artifact["required_for_full"])
        if exists and executable_ok:
            status = STATUS_OK
            size = artifact["size_bytes"]
            suffix = f", {size} bytes" if size is not None else ""
            detail = f"{artifact['path']} present{suffix}"
        elif exists and not executable_ok:
            status = STATUS_FAIL if required else STATUS_WARN
            detail = f"{artifact['path']} exists but is not executable"
        else:
            status = STATUS_FAIL if required else STATUS_WARN
            detail = f"{artifact['path']} is missing"

        checks.append(
            make_check(
                f"artifact_{artifact['id']}",
                "artifacts",
                artifact["label"],
                status,
                detail,
                artifact,
                full_blocker=(required and status == STATUS_FAIL),
            )
        )
    return artifacts, checks


def get_check(checks: list[dict[str, Any]], check_id: str) -> dict[str, Any] | None:
    for check in checks:
        if check["id"] == check_id:
            return check
    return None


def artifact_ok(artifacts: list[dict[str, Any]], artifact_id: str) -> bool:
    for artifact in artifacts:
        if artifact["id"] == artifact_id:
            if not artifact["exists"]:
                return False
            if artifact["executable_required"] and not artifact["is_executable"]:
                return False
            return True
    return False


def derive_summary(
    checks: list[dict[str, Any]],
    resources: dict[str, Any],
    artifacts: list[dict[str, Any]],
) -> dict[str, Any]:
    blockers = [check for check in checks if check["full_blocker"] and check["status"] == STATUS_FAIL]
    summary_status = worst_status([check["status"] for check in checks])
    recommended_disabled: list[str] = []
    recommendations: list[str] = []

    memory = resources.get("memory", {})
    cpu = resources.get("cpu", {})
    thermal = resources.get("thermal", {})
    available_mib = memory.get("available_mib")
    load_per_core = cpu.get("load1_per_core")
    max_temp_c = thermal.get("max_temp_c")

    audio_check = get_check(checks, "audio_devices")
    camera_check = get_check(checks, "camera_nodes")
    i2c_check = get_check(checks, "i2c_nodes")
    npu_check = get_check(checks, "npu_device")

    voice_bad = (
        (audio_check and audio_check["status"] != STATUS_OK)
        or not artifact_ok(artifacts, "asr_script")
        or not artifact_ok(artifacts, "asr_onnx_model")
        or (available_mib is not None and available_mib < THRESHOLDS["voice_min_mem_available_mib"])
        or (load_per_core is not None and load_per_core >= THRESHOLDS["cpu_load_per_core_warn"])
        or (max_temp_c is not None and max_temp_c >= THRESHOLDS["thermal_warn_c"])
    )
    if voice_bad:
        recommended_disabled.append("voice")
        recommendations.append("Disable voice/ASR when audio is missing, memory is below 2048 MiB, CPU is saturated, or temperature is high.")

    llm_bad = (
        not artifact_ok(artifacts, "deepseek_model")
        or not artifact_ok(artifacts, "deepseek_runtime")
        or (available_mib is not None and available_mib < THRESHOLDS["local_llm_min_mem_available_mib"])
        or (load_per_core is not None and load_per_core >= THRESHOLDS["cpu_load_per_core_warn"])
        or (max_temp_c is not None and max_temp_c >= THRESHOLDS["thermal_warn_c"])
    )
    if llm_bad:
        recommended_disabled.append("local_llm")
        recommendations.append("Disable local LLM first under memory pressure; keep rule-based or remote answers if available.")

    infrared_bad = (
        (i2c_check and i2c_check["status"] != STATUS_OK)
        or not artifact_ok(artifacts, "ir_person_detector")
        or not artifact_ok(artifacts, "ir_rknn_model")
        or (npu_check and npu_check["status"] != STATUS_OK)
    )
    if infrared_bad:
        recommended_disabled.append("infrared")
        recommendations.append("Disable infrared/person thermal extensions when I2C, NPU, or infrared model files are not visible.")

    telemetry_bad = (
        not artifact_ok(artifacts, "sender")
        or (available_mib is not None and available_mib < THRESHOLDS["telemetry_min_mem_available_mib"])
    )
    telemetry_limited = i2c_check and i2c_check["status"] != STATUS_OK
    if telemetry_bad:
        recommended_disabled.append("telemetry")
        recommendations.append("Disable telemetry upload if sender.py is missing or memory is critically low.")
    elif telemetry_limited:
        recommendations.append("Telemetry can run, but environmental sensor fields may be unavailable until I2C devices are visible.")

    vision_bad = (
        (camera_check and camera_check["status"] != STATUS_OK)
        or (npu_check and npu_check["status"] != STATUS_OK)
        or not artifact_ok(artifacts, "vision_model")
        or not artifact_ok(artifacts, "vision_rknn_rt")
    )
    if vision_bad:
        recommended_disabled.append("vision")
        recommendations.append("Disable vision/person detection when camera, NPU, RKNN runtime, or model files are missing.")

    if not recommendations:
        recommendations.append("Full stack has enough visible resources for a normal start; keep monitoring load and temperature.")

    reasons = [check["detail"] for check in blockers]
    can_start_full_system = not blockers
    return {
        "status": summary_status,
        "can_start_full_system": can_start_full_system,
        "full_system_blockers": [
            {
                "id": check["id"],
                "label": check["label"],
                "detail": check["detail"],
            }
            for check in blockers
        ],
        "reasons": reasons,
        "recommended_disabled_modules": sorted(set(recommended_disabled)),
        "recommendations": recommendations,
    }


def derive_performance_notes(resources: dict[str, Any]) -> list[str]:
    architecture = resources.get("architecture", {})
    thermal = resources.get("thermal", {})
    notes: list[str] = []

    compatible = architecture.get("compatible") or []
    if any("rk3588" in item.lower() for item in compatible):
        notes.append("Detected RK3588 device tree compatibility; the board exposes heterogeneous CPU clusters plus NPU/GPU/DMC devfreq controls.")

    cpufreq_policies = architecture.get("cpufreq_policies") or []
    if cpufreq_policies:
        notes.append(
            "CPU scheduling: keep low-rate telemetry, watchdog, and UI work on the A55 cluster when possible; reserve A76 cores for ASR decode, OpenCV preprocessing, and post-processing."
        )
        notes.append(
            "For repeatable benchmarks, run critical CPU-bound workers with taskset or systemd CPUAffinity against the A76 CPUs shown in the CPU topology section."
        )

    devfreq_devices = architecture.get("devfreq_devices") or []
    npu_devices = [device for device in devfreq_devices if "npu" in device.get("name", "").lower()]
    if npu_devices:
        npu = npu_devices[0]
        notes.append(
            "NPU runtime: current code can now use HELMEET_RKNN_CORE_MASK=auto, 0_1_2, or all for RKNNLite benchmarking; compare FPS, latency, and npu-thermal before changing the default."
        )
        if npu.get("governor") != "performance":
            notes.append(
                f"NPU devfreq governor is {npu.get('governor')}; keep it for normal operation, but a controlled benchmark can test performance governor if thermal headroom is available."
            )

    dmc_devices = [device for device in devfreq_devices if device.get("name") == "dmc"]
    if dmc_devices:
        notes.append("Memory bandwidth is visible through DMC devfreq; if FPS drops while NPU load is high, watch DMC frequency and avoid unnecessary frame copies.")

    max_temp_c = thermal.get("max_temp_c")
    if max_temp_c is not None and max_temp_c >= THRESHOLDS["thermal_warn_c"]:
        notes.append(
            f"Thermal headroom is limited now ({max_temp_c:.1f} C); performance work should log thermal zones and avoid locking every unit to maximum frequency for long runs."
        )

    notes.append(
        "Best next architecture step: split vision into capture, preprocess, RKNN inference, and postprocess/display stages with bounded queues; drop stale frames instead of letting latency accumulate."
    )
    notes.append(
        "Use processes, not only threads, for CPU-heavy Python paths if they contend on the GIL; shared state can stay small and message-based."
    )
    return notes


def build_report() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    resources: dict[str, Any] = {}
    devices: dict[str, Any] = {}

    architecture_data, architecture_checks = probe_architecture()
    resources["architecture"] = architecture_data
    checks.extend(architecture_checks)

    cpu_data, cpu_checks = probe_cpu()
    resources["cpu"] = cpu_data
    checks.extend(cpu_checks)

    memory_data, memory_checks = probe_memory()
    resources["memory"] = memory_data
    checks.extend(memory_checks)

    thermal_data, thermal_checks = probe_thermal()
    resources["thermal"] = thermal_data
    checks.extend(thermal_checks)

    camera_data, camera_checks = probe_camera()
    devices["camera"] = camera_data
    checks.extend(camera_checks)

    i2c_data, i2c_checks = probe_i2c()
    devices["i2c"] = i2c_data
    checks.extend(i2c_checks)

    audio_data, audio_checks = probe_audio()
    devices["audio"] = audio_data
    checks.extend(audio_checks)

    npu_data, npu_checks = probe_npu()
    devices["npu"] = npu_data
    checks.extend(npu_checks)

    artifacts, artifact_checks = probe_artifacts()
    checks.extend(artifact_checks)

    report = {
        "schema_version": 2,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "root": str(ROOT),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "thresholds": THRESHOLDS,
        "resources": resources,
        "devices": devices,
        "artifacts": artifacts,
        "checks": checks,
    }
    report["summary"] = derive_summary(checks, resources, artifacts)
    report["performance"] = {"notes": derive_performance_notes(resources)}
    return report


def print_human(report: dict[str, Any]) -> None:
    summary = report["summary"]
    print("RK3588 Helmet Hardware Probe")
    print(f"root: {report['root']}")
    print(f"generated_at: {report['generated_at']}")
    print(
        "full_system: "
        + ("READY" if summary["can_start_full_system"] else "NOT RECOMMENDED")
        + f" ({summary['status']})"
    )
    disabled = summary["recommended_disabled_modules"]
    print("recommended_disabled: " + (", ".join(disabled) if disabled else "none"))
    print()

    for category in ("architecture", "resources", "devices", "artifacts"):
        print(category.upper())
        for check in report["checks"]:
            if check["category"] == category:
                print(status_line(check["status"], check["label"], check["detail"]))
        print()

    print("RECOMMENDATIONS")
    for item in summary["recommendations"]:
        print(f"- {item}")

    print()
    print("PERFORMANCE NOTES")
    for item in report.get("performance", {}).get("notes", []):
        print(f"- {item}")

    if summary["full_system_blockers"]:
        print()
        print("FULL SYSTEM BLOCKERS")
        for blocker in summary["full_system_blockers"]:
            print(f"- {blocker['label']}: {blocker['detail']}")


def main() -> int:
    args = parse_args()
    report = build_report()
    if args.json:
        indent = 2 if args.pretty else None
        print(json.dumps(report, ensure_ascii=False, indent=indent, sort_keys=True))
    else:
        print_human(report)

    if args.strict and not report["summary"]["can_start_full_system"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
