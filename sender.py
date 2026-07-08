#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import fcntl
import os
import socket
import struct
import time
from urllib.parse import urlparse, urlunparse

import requests


def default_voice_server_url(server_url):
    """根据遥测 URL 推导默认语音上传 URL，优先保持旧版 /api/upload 兼容。"""
    parsed = urlparse(server_url)
    path = parsed.path.rstrip("/")
    if path.endswith("/api/v1/telemetry") or path.endswith("/api/v1/events"):
        base_path = path.rsplit("/", 1)[0]
        return urlunparse(parsed._replace(path=f"{base_path}/voice-messages", params="", query="", fragment=""))
    return server_url


# ============ 配置部分 ============
# 【重要】可通过环境变量覆盖，便于后续切换服务器
SERVER_URL = os.getenv("HELMEET_SERVER_URL", "http://39.105.67.205:5000/api/upload")
VOICE_SERVER_URL = os.getenv("HELMEET_VOICE_SERVER_URL", "").strip() or default_voice_server_url(SERVER_URL)
SERVER_API_TOKEN = os.getenv("HELMEET_SERVER_API_TOKEN", "").strip()
SEND_INTERVAL = int(os.getenv("HELMEET_SEND_INTERVAL", "5"))
DEVICE_ID = os.getenv("HELMEET_DEVICE_ID", socket.gethostname())
JSON_REQUEST_TIMEOUT = float(os.getenv("HELMEET_JSON_TIMEOUT", "3"))
AUDIO_REQUEST_TIMEOUT = float(os.getenv("HELMEET_AUDIO_TIMEOUT", "10"))
SHT3X_BUS = os.getenv("HELMEET_SHT3X_BUS", "/dev/i2c-7")
SHT3X_ADDR = int(os.getenv("HELMEET_SHT3X_ADDR", "0x44"), 16)
SHT3X_MEASURE_CMD = b"\x2c\x06"
I2C_SLAVE = 0x0703
# ==================================


def build_auth_headers(token=None):
    """构造可选鉴权头。未配置 token 时返回空字典，保持旧接口行为。"""
    api_token = SERVER_API_TOKEN if token is None else str(token).strip()
    if not api_token:
        return {}
    return {"Authorization": f"Bearer {api_token}"}


def build_payload(temperature, humidity, extra=None):
    """构造上报数据。

    目前保留 temp/humi/device 以兼容现有测试接口，同时预留扩展字段。
    """
    payload = {
        "temp": round(float(temperature), 1),
        "humi": round(float(humidity), 1),
        "device": DEVICE_ID,
        "device_id": DEVICE_ID,
        "timestamp": int(time.time()),
        "event_type": "telemetry",
        "status": "ok",
    }
    if extra:
        payload.update(extra)
    return payload


def send_payload(payload, verbose=True):
    """发送任意遥测数据到服务器。"""
    try:
        response = requests.post(
            SERVER_URL,
            json=payload,
            headers=build_auth_headers(),
            timeout=JSON_REQUEST_TIMEOUT,
        )
        if response.status_code == 200:
            try:
                result = response.json()
            except Exception:
                result = {}
            if verbose:
                print(f"[✓] 发送成功 - 设备: {payload.get('device')} - 时间戳: {result.get('timestamp', payload.get('timestamp'))}")
            return True
        if verbose:
            print(f"[✗] 服务器返回错误: {response.status_code}")
        return False
    except requests.exceptions.ConnectionError:
        if verbose:
            print(f"[✗] 连接失败 - 无法连接到服务器 {SERVER_URL}")
    except requests.exceptions.Timeout:
        if verbose:
            print("[✗] 请求超时")
    except Exception as e:
        if verbose:
            print(f"[✗] 发送异常: {e}")
    return False


def send_audio_message(
    audio_path,
    *,
    payload=None,
    file_field="audio",
    filename=None,
    content_type="audio/wav",
    verbose=True,
):
    """发送带音频文件的总部消息。"""
    file_name = filename or os.path.basename(audio_path)
    data = {}
    if payload:
        for key, value in payload.items():
            if value is None:
                continue
            data[key] = str(value)

    try:
        with open(audio_path, "rb") as audio_file:
            files = {
                file_field: (file_name, audio_file, content_type),
            }
            response = requests.post(
                VOICE_SERVER_URL,
                data=data,
                files=files,
                headers=build_auth_headers(),
                timeout=AUDIO_REQUEST_TIMEOUT,
            )
        if response.status_code == 200:
            if verbose:
                print(f"[✓] 音频消息发送成功 - 设备: {data.get('device', DEVICE_ID)}")
            return True
        if verbose:
            print(f"[✗] 音频消息服务器返回错误: {response.status_code}")
        return False
    except FileNotFoundError:
        if verbose:
            print(f"[✗] 音频文件不存在: {audio_path}")
    except requests.exceptions.ConnectionError:
        if verbose:
            print(f"[✗] 连接失败 - 无法连接到服务器 {VOICE_SERVER_URL}")
    except requests.exceptions.Timeout:
        if verbose:
            print("[✗] 音频消息请求超时")
    except Exception as exc:
        if verbose:
            print(f"[✗] 音频消息发送异常: {exc}")
    return False


def send_data(temperature, humidity, extra=None, verbose=True):
    """兼容旧调用方式，同时支持附加扩展字段。"""
    return send_payload(build_payload(temperature, humidity, extra=extra), verbose=verbose)


def crc8(data):
    """SHT3X CRC8 校验。"""
    crc = 0xFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x31) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


def read_sht3x_sensor(bus_path=SHT3X_BUS, address=SHT3X_ADDR):
    """读取 SHT3X-DIS 传感器。"""
    try:
        with open(bus_path, "r+b", buffering=0) as bus:
            fcntl.ioctl(bus.fileno(), I2C_SLAVE, address)
            bus.write(SHT3X_MEASURE_CMD)
            time.sleep(0.02)
            raw = bus.read(6)
    except PermissionError as exc:
        raise PermissionError(
            f"无法访问 {bus_path}。当前用户没有 I2C 设备权限，请使用 sudo 运行，"
            "或把当前用户加入 i2c 用户组后重新登录。"
        ) from exc

    if len(raw) != 6:
        raise RuntimeError(f"SHT3X 读取长度异常: {len(raw)}")

    temp_raw, temp_crc, humi_raw, humi_crc = struct.unpack(">HBHB", raw)
    if crc8(raw[0:2]) != temp_crc:
        raise RuntimeError("SHT3X 温度 CRC 校验失败")
    if crc8(raw[3:5]) != humi_crc:
        raise RuntimeError("SHT3X 湿度 CRC 校验失败")

    temp = -45.0 + 175.0 * (temp_raw / 65535.0)
    humi = 100.0 * (humi_raw / 65535.0)
    humi = max(0.0, min(100.0, humi))
    return round(temp, 2), round(humi, 2)


def read_sensor():
    """
    读取传感器数据
    当前使用 SHT3X-DIS，通过 I2C 读取真实温湿度。
    """
    return read_sht3x_sensor()

def main():
    print("=" * 50)
    print(f"RK3588 数据发送程序启动")
    print(f"设备 ID: {DEVICE_ID}")
    print(f"目标服务器: {SERVER_URL}")
    print(f"Token 鉴权: {'已启用' if SERVER_API_TOKEN else '未启用'}")
    print(f"发送间隔: {SEND_INTERVAL} 秒")
    print(f"SHT3X 总线: {SHT3X_BUS}")
    print(f"SHT3X 地址: 0x{SHT3X_ADDR:02x}")
    print("=" * 50)
    
    # 测试网络连通性
    try:
        parsed = urlparse(SERVER_URL)
        host = parsed.hostname
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(3)
        result = sock.connect_ex((host, port)) if host else 1
        sock.close()
        if result == 0:
            print(f"[✓] 服务器 {host}:{port} 网络连通")
        else:
            print(f"[!] 警告: 无法连接到服务器 {host}:{port}")
    except Exception as e:
        print(f"[!] 网络测试失败: {e}")
    
    print("\n开始发送数据...\n")
    
    while True:
        try:
            # 读取传感器数据
            temp, humi = read_sensor()
            
            # 发送到服务器
            send_data(temp, humi)
        except PermissionError as e:
            print(f"[!] 权限错误: {e}")
            print("[!] 请将当前用户加入 i2c 组后重新登录，或使用 sudo 运行。")
            break
            
        except KeyboardInterrupt:
            print("\n程序被用户中断")
            break
        except Exception as e:
            print(f"[!] 循环内异常: {e}")
        
        # 等待下一次发送
        time.sleep(SEND_INTERVAL)

if __name__ == "__main__":
    main()
