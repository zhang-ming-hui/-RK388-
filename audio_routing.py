#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Project audio routing defaults for headset input and Bluetooth output."""

from __future__ import annotations

from dataclasses import dataclass
import os
import shutil
import subprocess


DEFAULT_WIRED_INPUT_SOURCE = "alsa_input.platform-nau8822-sound.stereo-fallback"
DEFAULT_WIRED_ALSA_DEVICE = "plughw:1,0"
DEFAULT_STREAMING_ASR_DEVICE = "1"
DEFAULT_BLUETOOTH_OUTPUT_CARD = "bluez_card.41_42_C1_81_B4_31"
DEFAULT_BLUETOOTH_OUTPUT_PROFILE = "a2dp_sink"
DEFAULT_BLUETOOTH_OUTPUT_SINK = "bluez_sink.41_42_C1_81_B4_31.a2dp_sink"

FALSE_VALUES = {"0", "false", "no", "off", "disabled"}


@dataclass(frozen=True)
class AudioRoute:
    enabled: bool
    input_source: str
    alsa_input_device: str
    streaming_asr_device: str
    output_card: str
    output_profile: str
    output_sink: str


def _env_enabled(value: str | None, *, default: bool = True) -> bool:
    if value is None:
        return default
    return value.strip().lower() not in FALSE_VALUES


def route_from_env(env: dict[str, str] | None = None) -> AudioRoute:
    source = os.environ if env is None else env
    return AudioRoute(
        enabled=_env_enabled(source.get("HELMEET_AUDIO_ROUTE"), default=True),
        input_source=source.get("HELMEET_AUDIO_INPUT_SOURCE", DEFAULT_WIRED_INPUT_SOURCE),
        alsa_input_device=source.get("HELMEET_AUDIO_DEVICE", DEFAULT_WIRED_ALSA_DEVICE),
        streaming_asr_device=source.get("HELMEET_STREAMING_ASR_DEVICE", DEFAULT_STREAMING_ASR_DEVICE),
        output_card=source.get("HELMEET_AUDIO_OUTPUT_CARD", DEFAULT_BLUETOOTH_OUTPUT_CARD),
        output_profile=source.get("HELMEET_AUDIO_OUTPUT_PROFILE", DEFAULT_BLUETOOTH_OUTPUT_PROFILE),
        output_sink=source.get("HELMEET_AUDIO_OUTPUT_SINK", DEFAULT_BLUETOOTH_OUTPUT_SINK),
    )


def configure_audio_environment(base_env: dict[str, str] | None = None) -> tuple[dict[str, str], AudioRoute]:
    """Return child env with fixed PulseAudio input/output routing.

    PulseAudio's desktop policy can keep changing the session default source to
    the Bluetooth monitor. Setting PULSE_SOURCE/PULSE_SINK on the helmet child
    processes keeps ASR/recording and TTS playback on the intended devices.
    """

    env = dict(os.environ if base_env is None else base_env)
    route = route_from_env(env)
    if not route.enabled:
        return env, route

    env["HELMEET_AUDIO_INPUT_SOURCE"] = route.input_source
    env["HELMEET_AUDIO_DEVICE"] = route.alsa_input_device
    env["HELMEET_STREAMING_ASR_DEVICE"] = route.streaming_asr_device
    env["HELMEET_AUDIO_OUTPUT_CARD"] = route.output_card
    env["HELMEET_AUDIO_OUTPUT_PROFILE"] = route.output_profile
    env["HELMEET_AUDIO_OUTPUT_SINK"] = route.output_sink
    env["PULSE_SOURCE"] = route.input_source
    env["PULSE_SINK"] = route.output_sink
    return env, route


def _run_pactl(args: list[str], *, env: dict[str, str] | None = None) -> tuple[bool, str]:
    try:
        completed = subprocess.run(
            ["pactl", *args],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
    except Exception as exc:
        return False, str(exc)
    if completed.returncode == 0:
        return True, ""
    message = (completed.stderr or completed.stdout or "").strip()
    return False, message or f"pactl {' '.join(args)} exited with {completed.returncode}"


def apply_pulse_audio_route(
    route: AudioRoute,
    *,
    env: dict[str, str] | None = None,
    log=print,
) -> None:
    """Best-effort PulseAudio session routing.

    This is intentionally non-fatal: the child process env is the reliable part
    of the routing, while pactl only keeps desktop playback and ad-hoc commands
    closer to the project defaults.
    """

    if not route.enabled:
        log("[audio] routing disabled by HELMEET_AUDIO_ROUTE")
        return
    if shutil.which("pactl") is None:
        log("[audio] pactl not found; using child process PULSE_SOURCE/PULSE_SINK only")
        return

    steps = [
        ("bluetooth profile", ["set-card-profile", route.output_card, route.output_profile]),
        ("default sink", ["set-default-sink", route.output_sink]),
        ("default source", ["set-default-source", route.input_source]),
    ]
    for label, args in steps:
        ok, message = _run_pactl(args, env=env)
        if ok:
            log(f"[audio] {label}: ok")
        else:
            log(f"[audio] {label}: {message}")
