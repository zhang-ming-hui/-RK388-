# 板子到服务器的数据协议说明

这份文档描述头盔板子上传到总部服务器的数据格式，用于后续网站/总部控制台设计。

## 目标

服务器需要接收并展示这些信息：

- 温度
- 湿度
- 人员数量
- 最近人员距离
- 摔倒状态
- 救援请求
- 总部语音消息
- 当前视觉模式
- 设备标识
- 时间戳

## 当前接口

服务端当前支持以下接口：

### 1. `POST /api/upload`

兼容旧版板子上传方式。

- 支持 `application/json`
- 支持 `multipart/form-data`

### 2. `POST /api/v1/telemetry`

标准遥测上传接口，推荐后续板子优先使用。

### 3. `POST /api/v1/events`

标准事件上传接口，推荐用于摔倒、救援、状态变化等离散事件。

### 4. `POST /api/v1/voice-messages`

用于上传“按住呼叫总部”录制的语音。

## 统一字段

以下字段建议板子尽量都带上：

| 字段名 | 类型 | 说明 |
|---|---|---|
| `device` | string | 兼容旧字段，设备标识 |
| `device_id` | string | 推荐字段，设备唯一 ID |
| `timestamp` | int | 板子侧 Unix 时间戳 |
| `event_type` | string | 事件类型 |
| `temp` | number | 温度，单位摄氏度 |
| `humi` | number | 湿度，单位 % |
| `vision_mode` | string | `visible` 或 `ir` |
| `camera_device` | string | 当前摄像头设备节点 |
| `person_detected` | bool | 是否检测到人员 |
| `person_count` | int | 检测到的人数 |
| `person_distance` | number/string | 最近人员距离，单位米 |
| `fall_detected` | bool | 是否检测到摔倒 |
| `rescue_pending` | bool | 是否在等待救援确认 |
| `last_voice_text` | string | 最近一次语音识别文本 |
| `last_assistant_reply` | string | 最近一次助手回复 |

## event_type 说明

当前建议使用这些 `event_type`：

| event_type | 说明 |
|---|---|
| `telemetry` | 周期性遥测，温湿度/人员/状态 |
| `voice_message` | 发送到总部的语音消息 |
| `rescue_request` | 明确发起救援请求 |
| `fall_detected` | 检测到摔倒事件 |
| `touch_message` | 触控界面触发的消息 |

## 遥测数据示例

```json
{
  "device": "helmet-001",
  "device_id": "helmet-001",
  "timestamp": 1717000000,
  "event_type": "telemetry",
  "temp": 31.2,
  "humi": 48.5,
  "vision_mode": "visible",
  "camera_device": "/dev/video11",
  "person_detected": true,
  "person_count": 2,
  "person_distance": 2.5,
  "fall_detected": false,
  "rescue_pending": false
}
```

## 救援请求示例

```json
{
  "device_id": "helmet-001",
  "timestamp": 1717000123,
  "event_type": "rescue_request",
  "fall_detected": true,
  "rescue_requested": true,
  "rescue_auto": false,
  "rescue_reason": "touch_ui_manual"
}
```

## 总部语音上传

接口：

- `POST /api/v1/voice-messages`

兼容入口：

- `POST /api/upload`

板卡端默认 `HELMEET_SERVER_URL=http://<server-ip>:5000/api/upload` 时，按住呼叫总部的 multipart 音频会走兼容入口。若遥测改用 `/api/v1/telemetry` 或 `/api/v1/events`，`sender.py` 会把默认语音地址推导到同服务的 `/api/v1/voice-messages`；也可以显式设置：

```bash
export HELMEET_VOICE_SERVER_URL=http://<server-ip>:5000/api/v1/voice-messages
```

请求类型：

- `multipart/form-data`

必须字段：

| 字段名 | 类型 | 说明 |
|---|---|---|
| `audio` | file | wav 音频文件 |
| `device_id` | string | 设备 ID |
| `timestamp` | int | 板子侧时间戳 |
| `event_type` | string | 通常为 `voice_message` |

推荐附加字段：

| 字段名 | 类型 | 说明 |
|---|---|---|
| `message_source` | string | 例如 `touch_press_hold_audio` |
| `temp` | number | 当前温度 |
| `humi` | number | 当前湿度 |
| `light_lux` | number | 当前光照，单位 lux |
| `person_count` | int | 当前人数 |
| `person_distance` | number | 最近人员距离 |
| `fall_detected` | bool | 当前摔倒状态 |
| `vision_mode` | string | 当前视觉模式 |
| `camera_device` | string | 当前摄像头设备 |
| `visible_camera_device` | string | 可见光摄像头设备 |
| `ir_camera_device` | string | 红外摄像头设备 |
| `audio_duration_ms` | int | 录音时长 |
| `latitude` | number | GPS 纬度 |
| `longitude` | number | GPS 经度 |
| `location` | string | 经纬度文本，例如 `39.9853900,116.3261300` |
| `gps_status` | string | `fix` / `signal` / `no_signal` / `failed` / `starting` |
| `gps_fix_valid` | bool | 是否已经有效定位 |
| `gps_satellites` | int | 卫星数量 |
| `gps_altitude_m` | number | 海拔，单位米 |
| `gps_utc_time` | string | GPS UTC 时间 |
| `gps_device` | string | GPS 设备节点 |
| `gps_message` | string | 定位状态文本 |

示例：

```text
audio=@message.wav
device_id=helmet-001
timestamp=1717000200
event_type=voice_message
message_source=touch_press_hold_audio
temp=32.1
humi=44.8
light_lux=88.5
person_count=1
person_distance=3.0
fall_detected=false
vision_mode=visible
latitude=39.98539
longitude=116.32613
gps_status=fix
```

## 总部控制台需要实时刷新的字段

网站如果要做总部控制台，建议至少实时展示这些数据：

### 设备卡片

- `device_id`
- `last_seen_at`
- `temp`
- `humi`
- `vision_mode`
- `person_count`
- `person_distance`
- `fall_detected`
- `rescue_pending`

### 趋势图

- `timestamp`
- `temp`
- `humi`

建议画在一张图上：

- 温度线：橙色
- 湿度线：青色

### 救援告警区

- `event_type`
- `device_id`
- `timestamp`
- `fall_detected`
- `rescue_reason`
- `rescue_auto`
- `dispatch_status`

## 网站实时更新建议

推荐总部控制台使用：

- `WebSocket /ws/dashboard`

服务器在收到新遥测、新事件、新救援请求、新语音消息后，会推送刷新通知。

前端收到后应立即重新拉取：

- `/api/v1/dashboard/overview`

这样这些信息会立刻更新：

- 温湿度
- 人员数
- 人员距离
- 摔倒状态
- 救援请求
- 温湿度趋势图

## 兼容性说明

当前服务端仍然兼容旧版 `sender.py` 的字段：

- `temp`
- `humi`
- `device`

后续如果板子升级，建议统一使用：

- `device_id`
- `event_type`
- `timestamp`

## 后续建议

如果后续你要继续扩网站，建议再加：

- 烟雾浓度字段
- 电池电量字段
- GPS / 室内定位字段
- 视频流地址字段
- 救援人员派遣记录字段
