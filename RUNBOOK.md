# RK3588 火灾救援智能头盔启动与运行说明

本文档整理当前项目的启动方式、部署清单、单模块调试命令、清理记录，以及执行 `python3 launcher.py` 之后系统内部的完整处理链路。

## 1. 项目定位

当前仓库是 RK3588 火灾救援智能头盔原型，目标是把以下能力整合到同一套边缘端程序中：

- 可见光摄像头人员识别
- 红外/热成像人员与疑似肢体识别
- 流式中文语音识别
- 本地规则问答与可选大模型问答
- SHT3X 温湿度读取与服务器上报
- MPU6050 摔倒检测
- 救援请求与总部语音消息上报
- FastAPI 服务端与总部控制台

日常运行优先使用根目录统一入口：

```bash
python3 launcher.py
```

不要再手动进入子目录启动正式链路。子目录脚本主要用于单模块调试。

## 2. 关键入口

| 文件或目录 | 作用 |
| --- | --- |
| `launcher.py` | 统一启动入口，根据模式启动主控、UI 或单模块脚本 |
| `launcher_config.py` | 启动模式映射与默认模式判断 |
| `ai_helmet_core.py` | 无 UI 主控程序集成入口 |
| `helmet_ui.py` | 触控运行界面 |
| `helmet_runtime.py` | UI 后台运行控制器，复用 `ai_helmet_core.py` 的核心能力 |
| `sender.py` | 温湿度、事件、音频消息上传工具 |
| `server/run_server.py` | 服务端启动入口 |
| `server/app.py` | FastAPI 服务端主程序 |
| `answer.dsl` | 语音规则回复配置 |
| `rknn_yolov5_demo/` | 可见光 YOLOv5 识别程序和模型 |
| `Mino_Python_Deploy/` | Mino 热成像模型与转换/测试工具 |
| `streaming-zh-model/` | 流式中文语音识别模型与脚本 |
| `deepseek/` | 本地 DeepSeek RKLLM 推理程序和模型 |
| `fall_detect` | 摔倒检测可执行程序 |
| `mpu/` | MPU6050 相关代码 |
| `environment_sensor_check.py` | 温湿度、光照、运动环境传感器综合检测 |

## 3. 启动清单

### 3.1 启动服务端

总部端或服务器机器上运行：

```bash
python3 server/run_server.py
```

默认监听：

```text
0.0.0.0:5000
```

启动后访问：

```text
http://<server-ip>:5000/
```

主要接口：

| 接口 | 作用 |
| --- | --- |
| `GET /` | 总部控制台 |
| `GET /healthz` | 健康检查 |
| `POST /api/upload` | 兼容旧版 `sender.py` 上报 |
| `POST /api/v1/telemetry` | 标准遥测上报 |
| `POST /api/v1/events` | 标准事件上报 |
| `POST /api/v1/voice-messages` | 总部语音消息上传 |

服务端可选环境变量：

```bash
export HELMET_SERVER_HOST=0.0.0.0
export HELMET_SERVER_PORT=5000
export HELMET_SERVER_DATA_DIR=/path/to/data
export HELMET_SERVER_UPLOAD_DIR=/path/to/uploads
export HELMET_SERVER_DB_PATH=/path/to/helmet_server.db
export HELMET_SERVER_API_TOKEN=your-token
```

### 3.2 启动板端整套系统

板端根目录执行：

```bash
python3 launcher.py
```

默认行为：

- 如果当前环境有 `DISPLAY` 或 `WAYLAND_DISPLAY`，并且能使用 `tkinter`，启动触控 UI。
- 如果没有图形环境，启动无 UI 主控程序 `ai_helmet_core.py`。

### 3.3 强制启动触控 UI

```bash
python3 launcher.py ui
```

桌面环境下用窗口模式调试：

```bash
python3 launcher.py ui -- --windowed
```

从 SSH 打开板端显示器上的窗口：

```bash
export DISPLAY=:0
export XAUTHORITY=/home/elf/.Xauthority
python3 launcher.py ui -- --windowed
```

### 3.4 强制启动无 UI 主控

```bash
python3 launcher.py main
```

可见光模式：

```bash
python3 launcher.py main -- --vision-mode visible
```

红外热成像模式：

```bash
python3 launcher.py main -- --vision-mode ir
```

可见光 + 红外双路模式：

```bash
python3 launcher.py main -- --vision-mode dual
```

关闭某些后台能力：

```bash
python3 launcher.py main -- --disable-telemetry
python3 launcher.py main -- --disable-voice
python3 launcher.py main -- --disable-fall-detect
```

指定摄像头：

```bash
python3 launcher.py main -- --camera-dev /dev/video21
python3 launcher.py main -- --camera-dev /dev/video23 --vision-mode ir
```

### 3.5 单模块调试

所有单模块调试仍然优先通过 `launcher.py` 从根目录启动：

```bash
python3 launcher.py vision
python3 launcher.py camera
python3 launcher.py irperson
python3 launcher.py asr
python3 launcher.py fall
python3 launcher.py sensor
python3 launcher.py sht3x
python3 launcher.py gy30 -- --scan
python3 launcher.py sender
python3 launcher.py ui
```

常见直接调试命令：

```bash
python3 rknn_yolov5_demo/python/camera_yolov5.py --device /dev/video21
python3 usb_camera_preview.py
python3 sht3x_sensor.py
python3 environment_sensor_check.py
python3 sender.py
```

DeepSeek 直接调试：

```bash
cd deepseek
./llm_demo DeepSeek-R1-Distill-Qwen-1.5B_W8A8_RK3588.rkllm 10000 10000
```

流式中文语音识别直接调试：

```bash
cd streaming-zh-model
python3 realtime_ast.py
```

## 4. 常用环境变量

### 4.1 服务器与设备标识

```bash
export HELMEET_SERVER_URL=http://<server-ip>:5000/api/upload
export HELMEET_DEVICE_ID=helmet-001
export HELMEET_SEND_INTERVAL=5
```

说明：

- `HELMEET_SERVER_URL` 默认是 `http://39.105.67.205:5000/api/upload`。
- 正式联调本地服务端时，建议显式设置到当前服务端 IP。
- 按住呼叫总部的音频默认也走 `HELMEET_SERVER_URL`，兼容 `/api/upload` 的 multipart 上传。
- 如果遥测改用 `/api/v1/telemetry` 或 `/api/v1/events`，音频默认推导到同服务的 `/api/v1/voice-messages`；也可以显式设置 `HELMEET_VOICE_SERVER_URL=http://<server-ip>:5000/api/v1/voice-messages`。
- `sender.py` 保留旧字段 `temp`、`humi`、`device`，同时会上报 `device_id`、`timestamp`、`event_type` 等扩展字段。

### 4.2 温湿度传感器

```bash
export HELMEET_SHT3X_BUS=/dev/i2c-7
export HELMEET_SHT3X_ADDR=0x44
```

如果出现 I2C 权限问题，可以临时用 `--disable-telemetry` 关闭上报；长期方案是把当前用户加入 `i2c` 组并重新登录，或按板端权限策略运行。

### 4.3 摄像头

```bash
export HELMEET_VISION_MODE=visible
export HELMEET_VISIBLE_CAMERA_DEV=/dev/video21
export HELMEET_IR_CAMERA_DEV=/dev/video23
export HELMEET_CAMERA_WIDTH=800
export HELMEET_CAMERA_HEIGHT=600
```

当前板端节点经验：

| 节点 | 用途 |
| --- | --- |
| `/dev/video21` | USB 2.0 Camera，可见光摄像头主采集节点 |
| `/dev/video22` | USB 2.0 Camera metadata 节点，不作为图像采集默认节点 |
| `/dev/video23` | Mino17 红外热成像主采集节点 |
| `/dev/video24` | Mino17 metadata 节点，不作为图像采集默认节点 |
| `/dev/video0`、`/dev/video11` | RKISP/MIPI 相关节点，视驱动而定 |

### 4.4 语音与大模型

```bash
export HELMEET_VOICE_MODE=rules
export HELMEET_LLM_PROVIDER=disabled
export HELMEET_LLM_PROVIDER=local
export HELMEET_LLM_PROVIDER=api
export HELMEET_LLM_API_URL=http://<host>/v1/chat/completions
export HELMEET_LLM_API_KEY=your-api-key
export HELMEET_LLM_MODEL=model-name
```

语音模式：

| 模式 | 行为 |
| --- | --- |
| `rules` | 只走 `answer.dsl` 规则回复 |
| `hybrid` | 规则优先，未命中时调用模型 |
| `llm` | 更偏向模型问答 |

模型来源：

| 来源 | 行为 |
| --- | --- |
| `disabled` | 不启用大模型 |
| `local` | 使用 `deepseek/llm_demo` |
| `api` | 使用 OpenAI 兼容 Chat Completions 接口 |

### 4.5 音频路由

系统启动时会通过 `audio_routing.py` 固定项目音频路径：

| 用途 | 默认设备 |
| --- | --- |
| 语音输入 | 3.5mm 有线耳麦麦克风，PulseAudio 源 `alsa_input.platform-nau8822-sound.stereo-fallback` |
| 流式语音识别 | PortAudio/sounddevice 设备 `1`，即 `rockchip-nau8822: dailink-multicodecs nau8822-hifi-0` |
| 按住呼叫总部录音 | ALSA 设备 `plughw:1,0` |
| 语音输出 | 蓝牙骨传导耳机，PulseAudio sink `bluez_sink.41_42_C1_81_B4_31.a2dp_sink` |

`launcher.py` 会给子进程注入：

```bash
PULSE_SOURCE=alsa_input.platform-nau8822-sound.stereo-fallback
PULSE_SINK=bluez_sink.41_42_C1_81_B4_31.a2dp_sink
HELMEET_AUDIO_DEVICE=plughw:1,0
HELMEET_STREAMING_ASR_DEVICE=1
HELMEET_AUDIO_INPUT_SOURCE=alsa_input.platform-nau8822-sound.stereo-fallback
HELMEET_AUDIO_OUTPUT_SINK=bluez_sink.41_42_C1_81_B4_31.a2dp_sink
```

如果需要临时关闭自动路由：

```bash
export HELMEET_AUDIO_ROUTE=off
```

如果更换蓝牙耳机或有线输入设备，可覆盖：

```bash
export HELMEET_AUDIO_INPUT_SOURCE=<pulse-source-name>
export HELMEET_AUDIO_DEVICE=<alsa-device-name>
export HELMEET_STREAMING_ASR_DEVICE=<sounddevice-index-or-name>
export HELMEET_AUDIO_OUTPUT_CARD=<pulse-card-name>
export HELMEET_AUDIO_OUTPUT_SINK=<pulse-sink-name>
```

## 5. `python3 launcher.py` 之后的完整运行链路

### 5.1 启动器解析模式

`launcher.py` 先解析命令行：

```bash
python3 launcher.py [mode] -- [child args]
```

如果没有传 `mode`，会调用 `launcher_config.default_mode()`：

1. 检查是否存在 `DISPLAY` 或 `WAYLAND_DISPLAY`。
2. 尝试导入 `tkinter`。
3. 如果图形界面可用，默认模式是 `ui`。
4. 否则默认模式是 `main`。

随后调用 `launcher_config.build_commands()` 把模式映射成实际命令：

| 模式 | 实际启动 |
| --- | --- |
| `main`、`all`、`helmet`、`core` | `python3 ai_helmet_core.py` |
| `ui` | `python3 helmet_ui.py` |
| `vision` | `python3 rknn_yolov5_demo/python/camera_yolov5.py` |
| `camera` | `python3 usb_camera_preview.py` |
| `irperson` | `python3 mino_ir_detector.py` |
| `asr` | `python3 streaming-zh-model/realtime_ast.py` |
| `fall` | `./fall_detect` |
| `sensor` | `python3 environment_sensor_check.py` |
| `sht3x`、`temphumi` | `python3 sht3x_sensor.py` |
| `gy30`、`light` | `python3 gy30_sensor.py` |
| `sender` | `python3 sender.py` |

启动器还会通过 `python_env_bootstrap.py` 构建子进程环境，补充用户 site-packages 到 `PYTHONPATH`，减少不同运行身份下找不到 Python 包的问题。

### 5.2 有图形环境：进入触控 UI

如果默认进入 `ui`，会启动 `helmet_ui.py`。

UI 启动后：

1. 检查图形环境是否可用。
2. 创建 Tk 窗口。
3. 构建运行配置 `RuntimeConfig`。
4. 创建 `HelmetRuntimeController`。
5. 调用 `runtime.start()` 启动后台运行态。
6. 定时刷新画面和状态。

UI 中主要显示：

- 实时摄像头画面
- 前方人员数量
- 最近估算距离
- 当前视觉模式
- 温度和湿度
- 设备 ID、网络地址、服务器地址
- 摄像头状态、语音状态、安全状态
- 运行提示

UI 中主要操作：

- 切换可见光、红外、可见光+红外模式
- 刷新温湿度
- 一键求援
- 按住录音呼叫总部
- 退出界面

### 5.3 UI 后台控制器启动运行态

`HelmetRuntimeController` 位于 `helmet_runtime.py`。

启动后它会：

1. 懒加载 `ai_helmet_core.py`。
2. 读取默认运行配置。
3. 解析摄像头、分辨率和人员检测阈值。
4. 加载 `answer.dsl`。
5. 创建 `SharedState`，作为各线程之间共享的状态中心。
6. 构建 TTS 缓存。
7. 根据配置启动后台线程。
8. 启动视觉线程 `_vision_loop()`。

后台线程包括：

| 线程 | 作用 |
| --- | --- |
| `voice_chat_loop` | 流式语音识别、规则回复、可选模型问答、TTS 播报 |
| `telemetry_loop` | 读取温湿度并上报服务器 |
| `fall_monitor_loop` | 启动并监听 `fall_detect` |
| `rescue_watchdog_loop` | 摔倒后等待确认，超时自动求援 |
| `_vision_loop` | 摄像头读取、模型推理、画面叠加、共享状态更新 |

UI 和后台线程通过 `SharedState` 交换状态。UI 不直接做模型推理，只读取控制器维护的最新画面和状态。

### 5.4 无图形环境：进入无 UI 主控

如果默认进入 `main`，会启动 `ai_helmet_core.py`。

主控启动后：

1. 解析参数。
2. 如果没有显示环境，自动开启 `headless`。
3. 加载 `answer.dsl`。
4. 解析视觉模式、摄像头、分辨率、人员检测阈值。
5. 创建 `SharedState`。
6. 构建 TTS 缓存。
7. 启动语音、遥测、摔倒检测和救援 watchdog 线程。
8. 初始化视觉模型。
9. 打开摄像头。
10. 进入视觉主循环。

无 UI 主控与 UI 后台控制器使用的核心能力基本相同。区别是：

- 无 UI 主控自己直接执行主循环。
- UI 模式由 `HelmetRuntimeController` 调用和组织这些能力，并把画面交给 Tk 界面展示。

## 6. 视觉识别流程

视觉模式分两类。

### 6.1 可见光模式

模型：

```text
rknn_yolov5_demo/model/yolov5.rknn
```

默认摄像头候选：

```text
/dev/video21
/dev/video0
/dev/video10
/dev/video11
```

处理流程：

1. 初始化 RKNNLite。
2. 加载 YOLOv5 RKNN 模型。
3. 打开候选摄像头并读取第一帧验证。
4. 每帧做 letterbox 预处理。
5. 执行 RKNN 推理。
6. 后处理检测结果。
7. 只保留人员相关结果。
8. 估算最近人员距离。
9. 更新共享状态。
10. 叠加检测框、FPS、设备信息。

### 6.2 红外/热成像模式

模型：

```text
Mino_Python_Deploy/best_fp.rknn
```

默认摄像头候选：

```text
/dev/video23
```

处理流程：

1. 初始化 `MinoThermalDetector`。
2. 从 Mino17 原始画面中裁剪右侧热成像 YUV 区域。
3. 构建模型输入。
4. 执行 RKNN 推理。
5. 后处理类别：`arm`、`head`、`leg`、`person`。
6. 分离完整人员和疑似孤立肢体。
7. 更新共享状态。
8. 叠加检测框和状态文字。

### 6.3 稳定状态判断

为了避免单帧误检，人员状态不是一帧检测到就立刻切换。

主要逻辑：

- 连续检测到若干帧后，认为人员进入画面。
- 连续丢失若干帧后，认为人员离开画面。
- 红外疑似肢体也有类似的进入/退出稳定帧判断。

共享状态中会更新：

```text
person_detected
person_count
person_score
person_distance
suspect_limb_detected
suspect_limb_count
suspect_limb_score
suspect_limb_distance
latest_fps
camera_device
```

## 7. 语音识别与问答流程

语音线程启动后会：

1. 等待系统启动稳定。
2. 初始化 `StreamingZhAsrSession`。
3. 持续监听麦克风输入。
4. 识别完整句子。
5. 写入 `last_voice_text`。
6. 优先走规则回复。
7. 规则未命中时，根据模式决定是否调用本地 DeepSeek 或 API 模型。
8. 清理模型输出。
9. 写入 `last_assistant_reply`。
10. 用 TTS 播报。

规则回复来自：

```text
answer.dsl
```

典型规则能力包括：

- 唤醒词
- 查询温湿度
- 查询前方是否有人
- 查询烟雾状态
- 联系服务器/总部
- 摔倒救援确认
- 取消发送

当 UI 按住呼叫总部时，控制器会设置 `manual_push_to_talk=True`，语音识别线程会暂停接收麦克风，避免和 `arecord` 抢占设备。

## 8. 温湿度与服务器上报流程

温湿度读取在 `sender.py` 中实现，当前默认：

```text
bus: /dev/i2c-7
addr: 0x44
sensor: SHT3X-DIS
```

遥测线程每隔 `HELMEET_SEND_INTERVAL` 秒：

1. 判断当前语音是否忙碌。
2. 读取 SHT3X 温湿度。
3. 更新共享状态。
4. 组装基础 payload。
5. 加入视觉、摔倒、语音状态扩展字段。
6. POST 到 `HELMEET_SERVER_URL`。

如果当前使用标准遥测接口，也可以设置独立的语音上传地址：

```bash
export HELMEET_VOICE_SERVER_URL=http://<server-ip>:5000/api/v1/voice-messages
```

基础兼容字段：

```json
{
  "temp": 26.5,
  "humi": 43.2,
  "device": "helmet-001"
}
```

扩展字段示例：

```json
{
  "device_id": "helmet-001",
  "timestamp": 1770000000,
  "event_type": "telemetry",
  "person_detected": true,
  "person_count": 1,
  "person_distance": 2.5,
  "fall_detected": false,
  "vision_mode": "visible",
  "camera_device": "/dev/video21",
  "last_voice_text": "前方有人吗",
  "last_assistant_reply": "前方检测到1人。"
}
```

## 9. 摔倒检测与救援请求流程

摔倒检测线程会启动：

```bash
./fall_detect
```

随后读取其输出。当输出中出现：

```text
确认发生跌倒
```

系统会执行：

1. 标记 `fall_detected=True`。
2. 标记 `rescue_pending=True`。
3. 设置救援确认倒计时。
4. 异步上报 `fall_detected` 事件。
5. 播报“是否需要发送救援请求”。

如果用户语音确认需要救援：

1. 发送 `rescue_request` 事件。
2. 清除 `rescue_pending`。
3. 标记求援状态。

如果用户语音取消：

1. 清除 `rescue_pending`。
2. 清除摔倒求援状态。

如果倒计时内没有回复：

1. `rescue_watchdog_loop` 自动发送求援请求。
2. 播报自动求援结果。

UI 的“一键求援”按钮也会走同一套服务器事件上报，只是原因字段为 `touch_ui_manual`。

## 10. 总部语音消息流程

触控 UI 中“按住呼叫总部”的流程：

1. 按下按钮。
2. 设置 `manual_push_to_talk=True`。
3. 暂停后台流式语音识别占用麦克风。
4. 启动 `arecord` 录音到临时 WAV 文件。
5. 松开按钮。
6. 停止录音。
7. 检查录音时长和文件大小。
8. 组装音频消息 payload。
9. 调用 `sender.send_audio_message()` 上传。
10. 删除临时音频文件。
11. 恢复语音识别状态。

音频消息 payload 会带上：

```text
device
device_id
timestamp
event_type=voice_message
message_source=touch_press_hold_audio
audio_duration_ms
vision_mode
camera_device
person_detected
person_count
person_distance
fall_detected
temp
humi
light_lux
latitude
longitude
location
gps_status
gps_fix_valid
gps_satellites
gps_altitude_m
gps_utc_time
gps_device
```

## 11. 服务端处理流程

服务端启动后：

1. 创建 FastAPI 应用。
2. 初始化数据库表。
3. 确保 SQLite 兼容字段存在。
4. 挂载 `/media` 静态目录用于访问上传音频。
5. 注册遥测、事件、语音消息和 dashboard 接口。
6. 通过 WebSocket 向控制台广播刷新消息。

数据默认位置：

```text
server/data/helmet_server.db
server/data/uploads/
```

如果设置了 `HELMET_SERVER_API_TOKEN`，板端请求需要带：

```text
Authorization: Bearer <token>
```

当前 `sender.py` 默认未自动附带 token；如启用服务端 token，需要同步扩展板端发送逻辑。

## 12. 项目清理记录

本次整理删除的是运行缓存、日志、临时输出和未接入统一入口的旧调试脚本。

已清理：

- 所有 `__pycache__/`
- 所有 `*.pyc`
- `.tts_cache/`
- `logs/*.log`
- `debug.py`
- `test.py`
- `warning_alert.mp3`
- `streaming-zh-model/result.txt`
- `rknn_zipformer_demo/temp*.wav`
- `rknn_zipformer_demo/temp_segment_*.wav`
- `rknn_yolov5_demo/out.png`
- `Mino_Python_Deploy/debug_npu_vision.jpg`
- `Mino_Python_Deploy/runs/`

未删除：

- `deepseek/`
- `mpu/`
- `rknn_yolov5_demo/model/`
- `streaming-zh-model/` 中的模型和测试音频
- `Mino_Python_Deploy/` 中的模型、转换脚本和工具代码
- `server/data/helmet_server.db`

新增 `.gitignore`，避免后续运行再次产生脏工作区：

```gitignore
__pycache__/
*.py[cod]
.tts_cache/
warning_alert.mp3
logs/*.log
Mino_Python_Deploy/runs/
Mino_Python_Deploy/debug_npu_vision.jpg
rknn_yolov5_demo/out.png
streaming-zh-model/result.txt
rknn_zipformer_demo/temp*.wav
server/data/uploads/
```

## 13. 当前验证结果

已执行：

```bash
python3 launcher.py --help
```

结果：启动器帮助信息正常输出。

已执行 Python 语法检查：

```bash
python3 -B -m py_compile -q launcher.py launcher_config.py python_env_bootstrap.py answer_dsl.py sender.py environment_sensor_check.py sht3x_sensor.py gy30_sensor.py helmet_ui.py helmet_runtime.py mino_ir_detector.py usb_camera_preview.py server/app.py server/config.py server/run_server.py
```

结果：没有语法错误。

最后已再次清理语法检查产生的 `__pycache__/`。

## 14. 推荐日常运行顺序

服务端机器：

```bash
python3 server/run_server.py
```

板端：

```bash
export HELMEET_SERVER_URL=http://<server-ip>:5000/api/upload
python3 launcher.py
```

如果当前是 SSH 且要显示 UI：

```bash
export DISPLAY=:0
export XAUTHORITY=/home/elf/.Xauthority
export HELMEET_SERVER_URL=http://<server-ip>:5000/api/upload
python3 launcher.py ui -- --windowed
```

如果只想验证主控链路但不上传温湿度：

```bash
python3 launcher.py main -- --disable-telemetry
```

如果只想验证摄像头识别：

```bash
python3 launcher.py main -- --disable-voice --disable-telemetry --disable-fall-detect
```

## 15. 注意事项

- `launcher.py` 是正式入口，新增功能应优先接入此入口。
- 正常运行不需要单独启动 `sender.py`，主控里已经有遥测线程。
- `sender.py` 仍保留为单独链路测试脚本。
- `warning_alert.mp3` 是缓存类文件，被删除后如果启用 `--person-alert voice`，程序会重新生成。
- `.tts_cache/` 是 TTS 缓存，删除不影响逻辑，只会让首次运行重新生成固定回复音频。
- 如果没有图形环境，`ai_helmet_core.py` 会自动切到 headless。
- 如果服务端启用了 token，需要同步改造板端请求头。
- 不要删除模型权重、动态库、数据库和板端专用目录，除非明确确认不再需要。
