import cv2
import argparse
import numpy as np

OBJ_THRESH = 0.25
NMS_THRESH = 0.45
CONF_EPS = 1e-8

CLASSES = ("arm", "head", "leg", "person")
CLASS_COLORS = {
    0: (0, 255, 255),    # arm: yellow
    1: (255, 0, 0),      # head: blue
    2: (0, 255, 0),      # leg: green
    3: (0, 0, 255),      # person: red
}

CAMERA_WIDTH = 512
CAMERA_HEIGHT = 200
THERMAL_X0 = 256
THERMAL_WIDTH = 256
THERMAL_HEIGHT = 192
IMG_SIZE = (640, 640)
DISPLAY_SIZE = (640, 480)


class DetectionDiagnostics:
    def __init__(self, output_shape, score_max, confidence_max, confidence_nonzero):
        self.output_shape = output_shape
        self.score_max = score_max
        self.confidence_max = confidence_max
        self.confidence_nonzero = confidence_nonzero

    @property
    def confidence_all_zero(self):
        return self.confidence_max <= CONF_EPS and self.confidence_nonzero == 0

# ==========================================
#  极简后处理引擎 (专门适配你训练的带有端到端融合的 ONNX 模型)
# ==========================================
def nms_boxes(boxes, scores):
    x = boxes[:, 0]
    y = boxes[:, 1]
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]

    areas = w * h
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x[i], x[order[1:]])
        yy1 = np.maximum(y[i], y[order[1:]])
        xx2 = np.minimum(x[i] + w[i], x[order[1:]] + w[order[1:]])
        yy2 = np.minimum(y[i] + h[i], y[order[1:]] + h[order[1:]])

        w1 = np.maximum(0.0, xx2 - xx1 + 0.00001)
        h1 = np.maximum(0.0, yy2 - yy1 + 0.00001)
        inter = w1 * h1

        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= NMS_THRESH)[0]
        order = order[inds + 1]
    return np.array(keep)

def _normalize_model_output(outputs):
    out = np.asarray(outputs[0])
    if out.ndim == 3 and out.shape[-1] == 9:
        return out.reshape(-1, 9), tuple(out.shape)
    if out.ndim == 3 and out.shape[1] == 9:
        return np.transpose(out, (0, 2, 1)).reshape(-1, 9), tuple(out.shape)
    if out.size % 9 != 0:
        raise ValueError("Unsupported model output shape: {}".format(out.shape))
    return out.reshape(-1, 9), tuple(out.shape)


def post_process(outputs, obj_thresh=OBJ_THRESH, return_diagnostics=False):
    out, output_shape = _normalize_model_output(outputs)

    # 提取坐标和置信度 (模型已经完全解码，直接就是真实像素和概率，不要加任何多余的公式！)
    boxes = out[:, :4]       # [x_center, y_center, width, height] (值域大概在 0~640)
    obj_conf = out[:, 4]     # 框里有物体的概率 (值域 0~1)
    cls_conf = out[:, 5:]    # 属于哪个残缺肢体的概率 (值域 0~1)

    # 中心点坐标转换成左上角右下角 (xywh -> xyxy)
    x1 = boxes[:, 0] - boxes[:, 2] / 2
    y1 = boxes[:, 1] - boxes[:, 3] / 2
    x2 = boxes[:, 0] + boxes[:, 2] / 2
    y2 = boxes[:, 1] + boxes[:, 3] / 2
    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=-1)

    # 计算最终得分
    scores = obj_conf[:, None] * cls_conf
    classes = np.argmax(scores, axis=-1)
    max_scores = np.max(scores, axis=-1)
    confidence_values = out[:, 4:]
    diag = DetectionDiagnostics(
        output_shape=output_shape,
        score_max=float(np.max(max_scores)) if max_scores.size else 0.0,
        confidence_max=float(np.max(confidence_values)) if confidence_values.size else 0.0,
        confidence_nonzero=int(np.count_nonzero(confidence_values)),
    )

    # 用正常的阈值过滤废框 (恢复正常的 0.25 门槛)
    mask = max_scores >= obj_thresh
    boxes_xyxy = boxes_xyxy[mask]
    max_scores = max_scores[mask]
    classes = classes[mask]

    if len(boxes_xyxy) == 0:
        result = (None, None, None)
        return (*result, diag) if return_diagnostics else result

    # 调用 NMS 去除重叠框
    keep = nms_boxes(boxes_xyxy, max_scores)
    if len(keep) == 0:
        result = (None, None, None)
        return (*result, diag) if return_diagnostics else result

    result = (boxes_xyxy[keep], classes[keep], max_scores[keep])
    return (*result, diag) if return_diagnostics else result

# ==========================================
#  画框与显示工具
# ==========================================
def draw(image, boxes, scores, classes):
    for box, score, cl in zip(boxes, scores, classes):
        left, top, right, bottom = [int(_b) for _b in box]
        class_id = int(cl)
        color = CLASS_COLORS.get(class_id, (255, 255, 255))
        label = CLASSES[class_id] if 0 <= class_id < len(CLASSES) else str(class_id)
        text = "{} {:.2f}".format(label, float(score))

        cv2.rectangle(image, (left, top), (right, bottom), color, 2)
        text_origin = (left, max(16, top - 6))
        cv2.putText(image, text, text_origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

def setup_model(args):
    if args.runtime == 'lite':
        from py_utils.rknn_executor import RKNNLite_model_container
        model = RKNNLite_model_container(args.model_path)
        platform = 'rknnlite'
    else:
        from py_utils.rknn_executor import RKNN_model_container
        model = RKNN_model_container(args.model_path, args.target, args.device_id)
        platform = 'rknn'
    print('Model-{} is {} model, starting val'.format(args.model_path, platform))
    return model, platform


def crop_thermal_view(frame_raw):
    height, width = frame_raw.shape[:2]
    if width < CAMERA_WIDTH or height < THERMAL_HEIGHT:
        raise ValueError(
            "Mino17 frame is too small: got {}x{}, need at least {}x{}".format(
                width, height, CAMERA_WIDTH, THERMAL_HEIGHT
            )
        )
    return frame_raw[0:THERMAL_HEIGHT, THERMAL_X0:THERMAL_X0 + THERMAL_WIDTH]


def letterbox(im, new_shape=IMG_SIZE, pad_color=(0, 0, 0)):
    shape = im.shape[:2]
    ratio = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * ratio)), int(round(shape[0] * ratio))
    dw = (new_shape[1] - new_unpad[0]) / 2
    dh = (new_shape[0] - new_unpad[1]) / 2

    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_color)
    return im, ratio, dw, dh


def build_input(frame_raw):
    img_src = crop_thermal_view(frame_raw)
    padded, ratio, dw, dh = letterbox(img_src.copy(), new_shape=IMG_SIZE, pad_color=(0, 0, 0))
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    return img_src, rgb, ratio, dw, dh


def scale_boxes_to_source(boxes, ratio, dw, dh, source_shape):
    real_boxes = boxes.copy()
    real_boxes[:, [0, 2]] = (real_boxes[:, [0, 2]] - dw) / ratio
    real_boxes[:, [1, 3]] = (real_boxes[:, [1, 3]] - dh) / ratio
    real_boxes[:, [0, 2]] = np.clip(real_boxes[:, [0, 2]], 0, source_shape[1])
    real_boxes[:, [1, 3]] = np.clip(real_boxes[:, [1, 3]], 0, source_shape[0])
    return real_boxes


def format_detection(label, score, box):
    left, top, right, bottom = [int(v) for v in box]
    return "{} {:.3f} @ ({}, {}, {}, {})".format(label, float(score), left, top, right, bottom)


def print_output_columns(outputs):
    out, output_shape = _normalize_model_output(outputs)
    print("output_shape={}".format(output_shape))
    for idx in range(out.shape[1]):
        col = out[:, idx]
        print(
            "col{}: min={:.6f}, max={:.6f}, mean={:.6f}, nonzero={}".format(
                idx,
                float(np.min(col)),
                float(np.max(col)),
                float(np.mean(col)),
                int(np.count_nonzero(col)),
            )
        )


# ==========================================
#  主程序入口
# ==========================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Mino Rescue AI Deploy')
    parser.add_argument('--model_path', type=str, default='best_fp.rknn', help='model path (.rknn)')
    parser.add_argument('--target', type=str, default='rk3588', help='target RKNPU platform')
    parser.add_argument('--device_id', type=str, default=None, help='device id')
    parser.add_argument('--runtime', type=str, default='lite', choices=['lite', 'toolkit'], help='RKNN runtime backend')
    parser.add_argument('--camera-id', type=int, default=23, help='OpenCV camera index')
    parser.add_argument('--max-frames', type=int, default=0, help='stop after N frames, 0 means run forever')
    parser.add_argument('--no-display', action='store_true', help='run without cv2.imshow')
    parser.add_argument('--save-output', type=str, default='', help='save the latest annotated frame to this path')
    parser.add_argument('--save-raw', type=str, default='', help='save the latest cropped raw frame to this path')
    parser.add_argument('--obj-thresh', type=float, default=OBJ_THRESH, help='object confidence threshold')
    parser.add_argument('--data-format', type=str, default='nhwc', choices=['nhwc', 'nchw'], help='RKNN input data format')
    parser.add_argument('--print-empty', action='store_true', help='print frames with no detections')
    parser.add_argument('--print-detections', action='store_true', help='print detection boxes for each frame')
    parser.add_argument('--dump-output', action='store_true', help='print output column statistics for the first frame')
    parser.add_argument('--save-debug-input', type=str, default='', help='save the first model input image to this path')
    args = parser.parse_args()

    model, platform = setup_model(args)

    cap = cv2.VideoCapture(args.camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    if not cap.isOpened():
        print("Error: Could not open camera {}. (请检查设备号是否正确)".format(args.camera_id))
        raise SystemExit(1)

    print(
        "摄像头启动成功: camera_id={}, requested_frame={}x{}, model_input={}x{}, classes={}".format(
            args.camera_id,
            CAMERA_WIDTH,
            CAMERA_HEIGHT,
            IMG_SIZE[0],
            IMG_SIZE[1],
            CLASSES,
        )
    )
    if not args.no_display:
        print("NPU推理中... 按 'q' 键退出")

    frame_idx = 0
    warned_zero_confidence = False
    while True:
        ret, frame_raw = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        try:
            img_src, img, ratio, dw, dh = build_input(frame_raw)
        except ValueError as exc:
            print("Invalid camera frame: {}".format(exc))
            break

        if platform in ['pytorch', 'onnx']:
            input_data = img.transpose((2,0,1))
            input_data = input_data.reshape(1,*input_data.shape).astype(np.float32)
            input_data = input_data/255.
        elif platform == 'rknnlite':
            if args.data_format == 'nchw':
                input_data = img.transpose((2, 0, 1)).reshape(1, 3, IMG_SIZE[1], IMG_SIZE[0])
            else:
                input_data = np.expand_dims(img, 0)
        else:
            input_data = img

        if args.save_debug_input and frame_idx == 0:
            cv2.imwrite(args.save_debug_input, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            print("saved debug model input: {}".format(args.save_debug_input))
        
        outputs = model.run([input_data], data_format=args.data_format)
        if outputs is None:
            print("frame {}: inference failed".format(frame_idx))
            break
        if args.dump_output and frame_idx == 0:
            print_output_columns(outputs)
        
        boxes, classes, scores, diag = post_process(
            outputs,
            obj_thresh=args.obj_thresh,
            return_diagnostics=True,
        )

        img_p = img_src.copy()
        
        if boxes is not None:
            real_boxes = scale_boxes_to_source(boxes, ratio, dw, dh, img_src.shape)
            draw(img_p, real_boxes, scores, classes)
            if args.print_detections:
                for box, cl, score in zip(real_boxes, classes, scores):
                    print("frame {}: {}".format(frame_idx, format_detection(CLASSES[int(cl)], score, box)))
        elif args.print_empty:
            print(
                "frame {}: no detections, max_score={:.6f}, max_conf={:.6f}, conf_nonzero={}, output_shape={}".format(
                    frame_idx,
                    diag.score_max,
                    diag.confidence_max,
                    diag.confidence_nonzero,
                    diag.output_shape,
                )
            )

        if diag.confidence_all_zero and not warned_zero_confidence:
            print(
                "Warning: model output has decoded boxes, but confidence/class columns are all 0. "
                "The current RKNN output is quantized as one int8 tensor; decoded box coordinates "
                "can dominate the output range and round 0-1 confidence values down to 0. "
                "Re-export this decoded-output model as FP, or export raw YOLO heads and decode them in Python."
            )
            warned_zero_confidence = True

        if args.save_raw:
            cv2.imwrite(args.save_raw, img_src)
        if args.save_output:
            cv2.imwrite(args.save_output, img_p)

        img_show = cv2.resize(img_p, DISPLAY_SIZE, interpolation=cv2.INTER_NEAREST)

        if not args.no_display:
            cv2.imshow("Mino Rescue AI - Thermal Camera", img_show)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        frame_idx += 1
        if args.max_frames > 0 and frame_idx >= args.max_frames:
            break

    cap.release()
    cv2.destroyAllWindows()
    if hasattr(model, 'release'):
        model.release()
