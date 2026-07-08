import argparse
import os
from pathlib import Path
import signal
import sys
import cv2
import time
import numpy as np
import traceback

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from python_env_bootstrap import bootstrap_user_site
from rknn_runtime_config import resolve_rknn_core_mask

bootstrap_user_site()
from rknnlite.api import RKNNLite  # noqa: E402

try:
    from yolov5 import post_process, CLASSES
except Exception as e:
    print(f"\n[致命错误] 导入 yolov5 失败: {e}\n")
    traceback.print_exc()
    raise SystemExit(1)

ANCHORS = [
    [[10, 13], [16, 30], [33, 23]],
    [[30, 61], [62, 45], [59, 119]],
    [[116, 90], [156, 198], [373, 326]]
]

DEFAULT_VISIBLE_CAMERA = "/dev/video21"
VISIBLE_CAMERA_CANDIDATES = [
    DEFAULT_VISIBLE_CAMERA,
    "/dev/video0",
    "/dev/video10",
    "/dev/video11",
]
SYS_VIDEO4LINUX_DIR = Path("/sys/class/video4linux")
WINDOW_NAME = "ELF 2 - AI Fire Rescue Helmet"
WINDOW_CLOSED_MESSAGE = "识别窗口已关闭，停止可见光识别任务。"
CLOSE_BUTTON_SIZE = 96
CLOSE_BUTTON_MARGIN = 14
STOP_REQUESTED = False
VISIBLE_NAME_HINTS = (
    "visible",
    "uvc",
    "usb",
    "webcam",
    "camera",
    "rgb",
    "color",
    "rkisp",
    "rkispp",
    "mipi",
    "csi",
)
IR_NAME_HINTS = (
    "infrared",
    "thermal",
    "therm",
    "ir",
    "mino",
)


def unique_device_list(devices):
    result = []
    for dev in devices:
        if dev and dev not in result:
            result.append(dev)
    return result


def can_show_cv_window():
    return bool(os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))


def normalize_device_arg(device):
    if device in (None, "", "auto"):
        return None
    if isinstance(device, str) and device.isdigit():
        return f"/dev/video{device}"
    return device


def read_video_name(device):
    name_path = SYS_VIDEO4LINUX_DIR / Path(device).name / "name"
    try:
        return name_path.read_text(encoding="utf-8").strip()
    except Exception:
        return ""


def score_video_device(device, name):
    text = f"{device} {name}".lower()
    score = 0
    for hint in IR_NAME_HINTS:
        if hint in text:
            score -= 100
    for hint in VISIBLE_NAME_HINTS:
        if hint in text:
            score += 10
    if device in {"/dev/video22", "/dev/video23", "/dev/video24"}:
        score -= 100
    elif device == "/dev/video21":
        score += 8
    elif device == "/dev/video0":
        score += 6
    elif device == "/dev/video10":
        score += 5
    elif device == "/dev/video11":
        score += 4
    return score


def discover_video_devices():
    devices = []
    if not SYS_VIDEO4LINUX_DIR.exists():
        return devices

    for name_path in sorted(SYS_VIDEO4LINUX_DIR.glob("video*/name")):
        device = f"/dev/{name_path.parent.name}"
        name = read_video_name(device)
        devices.append(
            {
                "device": device,
                "name": name or "(unknown)",
                "score": score_video_device(device, name),
            }
        )
    devices.sort(key=lambda item: (-item["score"], item["device"]))
    return devices


def print_video_devices():
    devices = discover_video_devices()
    if not devices:
        print("未发现 /sys/class/video4linux 下的摄像头节点。")
        return
    print("已发现的视频设备:")
    for item in devices:
        print(f"  {item['device']:<12} score={item['score']:>4} name={item['name']}")


def prepare_display_window(headless, verbose=False):
    if headless:
        return
    if verbose:
        print(f"DISPLAY={os.getenv('DISPLAY', '')}")
        print(f"XAUTHORITY={os.getenv('XAUTHORITY', '')}")
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 720)
    cv2.moveWindow(WINDOW_NAME, 40, 40)
    try:
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass


def keep_window_on_top(window_name=WINDOW_NAME):
    try:
        cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass


def display_window_closed(window_name):
    try:
        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            return True
        autosize_prop = getattr(cv2, "WND_PROP_AUTOSIZE", None)
        if autosize_prop is not None and cv2.getWindowProperty(window_name, autosize_prop) < 0:
            return True
        return False
    except Exception:
        return True


def close_button_rect(image_shape):
    height, width = image_shape[:2]
    size = min(CLOSE_BUTTON_SIZE, max(52, min(width, height) - 2 * CLOSE_BUTTON_MARGIN))
    x2 = width - CLOSE_BUTTON_MARGIN
    y1 = CLOSE_BUTTON_MARGIN
    x1 = max(CLOSE_BUTTON_MARGIN, x2 - size)
    y2 = min(height - CLOSE_BUTTON_MARGIN, y1 + size)
    return x1, y1, x2, y2


def point_in_close_button(x, y, image_shape):
    x1, y1, x2, y2 = close_button_rect(image_shape)
    return x1 <= x <= x2 and y1 <= y <= y2


def draw_close_button(image):
    x1, y1, x2, y2 = close_button_rect(image.shape)
    size = x2 - x1
    overlay = image.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 210), -1)
    cv2.addWeighted(overlay, 0.82, image, 0.18, 0, image)
    cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 255), 3)

    pad = max(20, int(size * 0.28))
    thickness = max(5, int(size * 0.09))
    cv2.line(image, (x1 + pad, y1 + pad), (x2 - pad, y2 - pad), (255, 255, 255), thickness)
    cv2.line(image, (x2 - pad, y1 + pad), (x1 + pad, y2 - pad), (255, 255, 255), thickness)
    return image


def on_window_mouse(event, x, y, _flags, state):
    if event == cv2.EVENT_LBUTTONDOWN and state.get("shape") is not None:
        if point_in_close_button(x, y, state["shape"]):
            state["requested"] = True


def install_close_button_mouse_callback(state, window_name=WINDOW_NAME):
    try:
        cv2.setMouseCallback(window_name, on_window_mouse, state)
    except Exception:
        pass


def force_exit_if_cleanup_hangs(delay_seconds=1.0):
    try:
        parent_pid = os.getpid()
        child_pid = os.fork()
    except (AttributeError, OSError):
        return

    if child_pid == 0:
        try:
            time.sleep(delay_seconds)
            if os.getppid() == parent_pid:
                os.kill(parent_pid, signal.SIGKILL)
        finally:
            os._exit(0)


def exit_after_window_closed(message=WINDOW_CLOSED_MESSAGE):
    print(message, flush=True)
    force_exit_if_cleanup_hangs()
    raise SystemExit(0)


def request_stop(_signum, _frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def install_signal_handlers():
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)


def parse_args():
    parser = argparse.ArgumentParser(description="Visible-light YOLOv5 real-time detection")
    parser.add_argument(
        "--device",
        default="auto",
        help="video device path, for example /dev/video0 or /dev/video11. Use auto to detect automatically.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=800,
        help="requested capture width",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=600,
        help="requested capture height",
    )
    parser.add_argument(
        "--retry-frames",
        type=int,
        default=5,
        help="how many frames to try when validating a camera",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="run without cv2.imshow, useful when no GUI display is available",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="print detected video devices and exit",
    )
    parser.add_argument(
        "--print-detections",
        action="store_true",
        help="print detection boxes for each frame",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print display and environment diagnostics",
    )
    return parser.parse_args()

def letterbox(im, new_shape=(640, 640), color=(0, 0, 0)):
    shape = im.shape[:2]  
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    ratio = r 
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  

    dw /= 2  
    dh /= 2

    if shape[::-1] != new_unpad:  
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)  
    return im, ratio, (dw, dh)

def draw(image, boxes, scores, classes):
    """画框函数，直接修改画面帧"""
    for box, score, cl in zip(boxes, scores, classes):
        top, left, right, bottom = box
        top, left, right, bottom = int(top), int(left), int(right), int(bottom)
        
        if score > 0.5: 
            cv2.rectangle(image, (top, left), (right, bottom), (0, 0, 255), 2)
            cv2.putText(image, '{0} {1:.2f}'.format(CLASSES[cl], score),
                        (top, left - 6),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 255), 2)


def open_camera(device, width, height, retry_frames=5):
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        return None, None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    frame = None
    for _ in range(max(1, retry_frames)):
        ok, candidate = cap.read()
        if ok and candidate is not None:
            frame = candidate
            break

    if frame is None:
        cap.release()
        return None, None

    return cap, frame


def resolve_camera_device(preferred_device, width, height, retry_frames):
    discovered = discover_video_devices()
    preferred_device = normalize_device_arg(preferred_device)

    ranked_candidates = [item["device"] for item in discovered if item["score"] >= 0]
    if not ranked_candidates:
        ranked_candidates = VISIBLE_CAMERA_CANDIDATES

    candidates = unique_device_list(
        [preferred_device, *ranked_candidates, *VISIBLE_CAMERA_CANDIDATES]
    )

    print("候选可见光摄像头:")
    if discovered:
        for item in discovered:
            print(f"  {item['device']:<12} score={item['score']:>4} name={item['name']}")
    else:
        print(f"  {candidates}")

    for device in candidates:
        cap, frame = open_camera(device, width, height, retry_frames=retry_frames)
        if cap is not None:
            print(f"✅ 使用摄像头: {device}")
            return cap, device, frame
        print(f"⚠️ 无法从摄像头读取有效画面: {device}")
    return None, None, None

if __name__ == '__main__':
    install_signal_handlers()
    args = parse_args()
    if args.list_devices:
        print_video_devices()
        raise SystemExit(0)

    headless = args.headless
    if not headless and not can_show_cv_window():
        print("⚠️ 当前环境没有 DISPLAY/WAYLAND_DISPLAY，自动切换为 headless 模式，不调用 cv2.imshow。")
        print("   如果你要弹出识别窗口，请在板端桌面会话中运行，或设置 DISPLAY=:0。")
        headless = True

    model_path = '../model/yolov5.rknn'
    
    print('--> 初始化 RKNNLite...')
    rknn = RKNNLite()
    
    print('--> 加载模型...')
    ret = rknn.load_rknn(model_path)
    if ret != 0:
        print('加载模型失败！')
        exit(ret)
        
    print('--> 初始化运行环境...')
    core_mask, core_mask_name = resolve_rknn_core_mask(RKNNLite)
    print(f"--> RKNN NPU core mask: {core_mask_name} ({core_mask})")
    ret = rknn.init_runtime(core_mask=core_mask)
    if ret != 0:
        print('初始化运行环境失败！')
        exit(ret)

    cap, active_device, first_frame = resolve_camera_device(
        args.device,
        args.width,
        args.height,
        args.retry_frames,
    )
    if cap is None:
        print("错误: 未找到可用的可见光摄像头节点，请检查 /dev/video* 映射。")
        exit()

    print("摄像头启动成功！按 'q' 键退出实时识别。")
    print(f"当前摄像头: {active_device}")
    if headless:
        print("当前为 headless 模式：不显示窗口；如需逐帧检测框请加 --print-detections。")
    else:
        prepare_display_window(headless, verbose=args.verbose)
        close_button_state = {"shape": None, "requested": False}
        install_close_button_mouse_callback(close_button_state)

    try:
        window_has_been_shown = False
        while not STOP_REQUESTED:
            if not headless and window_has_been_shown and display_window_closed(WINDOW_NAME):
                exit_after_window_closed()

            start_time = time.time()
            
            if first_frame is not None:
                frame = first_frame
                first_frame = None
                ret_val = True
            else:
                ret_val, frame = cap.read()
            if not ret_val:
                print("未能读取到画面，尝试重连...")
                cap.release()
                cap, active_device, first_frame = resolve_camera_device(
                    active_device,
                    args.width,
                    args.height,
                    args.retry_frames,
                )
                if cap is None:
                    print("错误: 摄像头重连失败。")
                    break
                continue

            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            pad_img, ratio, (dw, dh) = letterbox(img, new_shape=(640, 640))
            pad_img = np.expand_dims(pad_img, 0)

            outputs = rknn.inference(inputs=[pad_img])

            boxes, classes, scores = post_process(outputs, ANCHORS)

            if boxes is not None and len(boxes) > 0:
                draw_boxes = boxes.copy()
                draw_boxes[:, [0, 2]] = (draw_boxes[:, [0, 2]] - dw) / ratio
                draw_boxes[:, [1, 3]] = (draw_boxes[:, [1, 3]] - dh) / ratio
                
                draw(frame, draw_boxes, scores, classes)

                if args.print_detections:
                    for box, score, cl in zip(draw_boxes, scores, classes):
                        if score > 0.5:
                            class_name = CLASSES[cl]
                            xmin, ymin, xmax, ymax = map(int, box)
                            print(f"[实时抓拍] 目标: {class_name: <10} | 把握: {score:.2f} | 坐标: 左上({xmin}, {ymin}) 右下({xmax}, {ymax})")

            fps = 1.0 / (time.time() - start_time)
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            if not headless:
                display_frame = frame.copy()
                draw_close_button(display_frame)
                close_button_state["shape"] = display_frame.shape
                cv2.imshow(WINDOW_NAME, display_frame)
                keep_window_on_top()
                window_has_been_shown = True
                key = cv2.waitKey(1) & 0xFF
                if close_button_state["requested"] or key == ord('q') or display_window_closed(WINDOW_NAME):
                    exit_after_window_closed()
            else:
                time.sleep(0.001)
    finally:
        cap.release()
        if not headless:
            cv2.destroyAllWindows()
        rknn.release()
