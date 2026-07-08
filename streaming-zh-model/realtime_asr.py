#!/usr/bin/env python3
"""流式中文语音识别封装，支持复用到头盔主控程序。"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import sherpa_onnx

try:
    import sounddevice as sd
except ImportError:
    sd = None


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "model.int8.onnx"
DEFAULT_TOKENS = ROOT / "tokens.txt"
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_BLOCK_DURATION = float(os.getenv("HELMEET_STREAMING_ASR_BLOCK_SECONDS", "0.2"))
DEFAULT_NUM_THREADS = int(os.getenv("HELMEET_STREAMING_ASR_THREADS", "4"))
DEFAULT_RULE1_SILENCE = float(os.getenv("HELMEET_STREAMING_ASR_RULE1_SILENCE", "2.4"))
DEFAULT_RULE2_SILENCE = float(os.getenv("HELMEET_STREAMING_ASR_RULE2_SILENCE", "1.2"))
DEFAULT_RULE3_UTTERANCE = float(os.getenv("HELMEET_STREAMING_ASR_RULE3_UTTERANCE", "20.0"))


def normalize_input_device(value: str | int | None) -> str | int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    text = value.strip()
    if not text:
        return None
    if text.isdigit() or (text.startswith("-") and text[1:].isdigit()):
        return int(text)
    return text


DEFAULT_DEVICE = normalize_input_device(os.getenv("HELMEET_STREAMING_ASR_DEVICE") or None)


def ensure_sounddevice() -> None:
    if sd is None:
        raise RuntimeError("缺少 sounddevice，请先执行: pip install sounddevice")


class StreamingZhAsrSession:
    """基于 sherpa-onnx 的流式识别会话，只在句子结束时产出最终文本。"""

    def __init__(
        self,
        *,
        model: str | Path = DEFAULT_MODEL,
        tokens: str | Path = DEFAULT_TOKENS,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        block_duration: float = DEFAULT_BLOCK_DURATION,
        num_threads: int = DEFAULT_NUM_THREADS,
        rule1_silence: float = DEFAULT_RULE1_SILENCE,
        rule2_silence: float = DEFAULT_RULE2_SILENCE,
        rule3_utterance: float = DEFAULT_RULE3_UTTERANCE,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.block_duration = float(block_duration)
        self.block_size = max(1, int(round(self.sample_rate * self.block_duration)))
        self.recognizer = sherpa_onnx.OnlineRecognizer.from_zipformer2_ctc(
            model=str(model),
            tokens=str(tokens),
            num_threads=int(num_threads),
            sample_rate=self.sample_rate,
            enable_endpoint_detection=True,
            rule1_min_trailing_silence=float(rule1_silence),
            rule2_min_trailing_silence=float(rule2_silence),
            rule3_min_utterance_length=float(rule3_utterance),
        )
        self.stream = self.recognizer.create_stream()
        self._last_partial = ""

    def reset(self) -> None:
        self.recognizer.reset(self.stream)
        self._last_partial = ""

    def accept_samples(self, samples: np.ndarray) -> tuple[str | None, str | None]:
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return None, None

        self.stream.accept_waveform(self.sample_rate, samples)
        while self.recognizer.is_ready(self.stream):
            self.recognizer.decode_stream(self.stream)

        partial = self.recognizer.get_result(self.stream).strip()
        changed_partial = None
        if partial and partial != self._last_partial:
            self._last_partial = partial
            changed_partial = partial

        if not self.recognizer.is_endpoint(self.stream):
            return changed_partial, None

        final_text = partial.strip()
        self.reset()
        return changed_partial, final_text or None

    def flush_tail(self) -> str | None:
        tail = np.zeros(int(0.66 * self.sample_rate), dtype=np.float32)
        self.stream.accept_waveform(self.sample_rate, tail)
        self.stream.input_finished()
        while self.recognizer.is_ready(self.stream):
            self.recognizer.decode_stream(self.stream)
        final_text = self.recognizer.get_result(self.stream).strip()
        self.stream = self.recognizer.create_stream()
        self._last_partial = ""
        return final_text or None


def listen_once(
    session: StreamingZhAsrSession,
    *,
    stop_event=None,
    gate: Callable[[], bool] | None = None,
    on_partial: Callable[[str], None] | None = None,
    input_device: str | int | None = DEFAULT_DEVICE,
) -> str | None:
    """阻塞直到得到一句完整识别结果，或 stop_event 触发。"""
    ensure_sounddevice()
    input_device = normalize_input_device(input_device)

    with sd.InputStream(
        channels=1,
        dtype="float32",
        samplerate=session.sample_rate,
        blocksize=session.block_size,
        device=input_device,
    ) as audio_stream:
        while True:
            if stop_event is not None and stop_event.is_set():
                return None
            if gate is not None and not gate():
                session.reset()
                return None

            samples, _ = audio_stream.read(session.block_size)
            if gate is not None and not gate():
                session.reset()
                return None

            partial, final_text = session.accept_samples(samples)
            if partial and on_partial is not None:
                on_partial(partial)
            if final_text:
                return final_text


def _print_partial(partial: str) -> None:
    sys.stdout.write(f"\r>>> {partial}")
    sys.stdout.flush()


def _print_final(text: str) -> None:
    if text:
        sys.stdout.write("\r" + " " * 80 + "\r")
        print(f">>> {text}")


def run_microphone_loop(
    *,
    session: StreamingZhAsrSession | None = None,
    input_device: str | int | None = DEFAULT_DEVICE,
    show_partial: bool = False,
) -> None:
    session = session or StreamingZhAsrSession()
    print("=" * 60)
    print("RK3588 流式语音识别已启动")
    print("模型: streaming-zh-model/model.int8.onnx")
    print("只会在一句话结束后输出最终文本")
    print("按 Ctrl+C 停止")
    print("=" * 60)

    try:
        while True:
            text = listen_once(
                session,
                on_partial=_print_partial if show_partial else None,
                input_device=input_device,
            )
            if text:
                _print_final(text)
    except KeyboardInterrupt:
        print("\n\n正在结束...")
        final_text = session.flush_tail()
        if final_text:
            _print_final(final_text)
        print("已停止。")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RK3588 流式中文语音识别")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="sounddevice 输入设备名或编号")
    parser.add_argument("--list-devices", action="store_true", help="列出 sounddevice 可见的音频设备后退出")
    parser.add_argument("--show-partial", action="store_true", help="显示中间识别结果")
    parser.add_argument("--num-threads", type=int, default=DEFAULT_NUM_THREADS, help="识别线程数")
    parser.add_argument("--block-duration", type=float, default=DEFAULT_BLOCK_DURATION, help="每次读取音频块时长（秒）")
    parser.add_argument("--rule1-silence", type=float, default=DEFAULT_RULE1_SILENCE, help="端点规则1尾部静音时长")
    parser.add_argument("--rule2-silence", type=float, default=DEFAULT_RULE2_SILENCE, help="端点规则2尾部静音时长")
    parser.add_argument("--rule3-utterance", type=float, default=DEFAULT_RULE3_UTTERANCE, help="端点规则3最短语音时长")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="模型文件路径")
    parser.add_argument("--tokens", default=str(DEFAULT_TOKENS), help="tokens 文件路径")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.list_devices:
        ensure_sounddevice()
        print(sd.query_devices())
        print(f"default device: {sd.default.device}")
        return 0
    session = StreamingZhAsrSession(
        model=args.model,
        tokens=args.tokens,
        block_duration=args.block_duration,
        num_threads=args.num_threads,
        rule1_silence=args.rule1_silence,
        rule2_silence=args.rule2_silence,
        rule3_utterance=args.rule3_utterance,
    )
    run_microphone_loop(
        session=session,
        input_device=normalize_input_device(args.device),
        show_partial=args.show_partial,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
