#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""RK3588 火灾救援智能头盔统一启动器。"""

from __future__ import annotations

import argparse
import os
import subprocess
import time

from audio_routing import apply_pulse_audio_route, configure_audio_environment
from launcher_config import CLI_MODE_CHOICES, build_commands, default_mode
from python_env_bootstrap import build_pythonpath_with_user_site


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RK3588 火灾救援智能头盔统一启动器",
    )
    parser.add_argument(
        "mode",
        nargs="?",
        default=default_mode(),
        choices=CLI_MODE_CHOICES,
        help="要启动的功能模块",
    )
    parser.add_argument(
        "child_args",
        nargs=argparse.REMAINDER,
        help="透传给子程序的参数；如果有选项参数，请在前面加 --",
    )
    return parser.parse_args()


def terminate_processes(processes: list[tuple[str, subprocess.Popen]]) -> None:
    for name, process in processes:
        if process.poll() is None:
            print(f"[launcher] stopping {name} pid={process.pid}")
            process.terminate()

    deadline = time.time() + 5
    for _, process in processes:
        remaining = max(0.0, deadline - time.time())
        if process.poll() is None:
            try:
                process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                process.kill()


def main() -> int:
    args = parse_args()
    child_args = args.child_args
    if child_args and child_args[0] == "--":
        child_args = child_args[1:]
    commands = build_commands(args.mode, child_args)
    print(f"[launcher] mode={args.mode}")
    child_env, audio_route = configure_audio_environment(build_pythonpath_with_user_site())
    apply_pulse_audio_route(audio_route, env=child_env)
    if audio_route.enabled:
        print(
            f"[launcher] audio input={audio_route.input_source} "
            f"alsa={audio_route.alsa_input_device} asr={audio_route.streaming_asr_device}"
        )
        print(f"[launcher] audio output={audio_route.output_sink}")

    if len(commands) == 1:
        name, cmd, cwd = commands[0]
        print(f"[launcher] start {name} cwd={cwd}")
        print(f"[launcher] cmd={' '.join(cmd)}")
        if os.geteuid() == 0 and child_env.get("PYTHONPATH"):
            print(f"[launcher] root pythonpath={child_env['PYTHONPATH']}")
        return subprocess.run(cmd, cwd=str(cwd), env=child_env).returncode

    processes: list[tuple[str, subprocess.Popen]] = []
    try:
        for name, cmd, cwd in commands:
            print(f"[launcher] start {name} cwd={cwd}")
            print(f"[launcher] cmd={' '.join(cmd)}")
            process = subprocess.Popen(cmd, cwd=str(cwd), env=child_env)
            processes.append((name, process))

        while True:
            for name, process in processes:
                code = process.poll()
                if code is not None:
                    print(f"[launcher] {name} exited with code {code}")
                    return code
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[launcher] interrupted by user")
        return 130
    finally:
        terminate_processes(processes)


if __name__ == "__main__":
    raise SystemExit(main())
