#!/usr/bin/env python3
import argparse

from rknn.api import RKNN


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export the gray sensor YOLO ONNX model to RKNN."
    )
    parser.add_argument("onnx_model", help="path to the source ONNX model")
    parser.add_argument(
        "--output",
        default="best_fp.rknn",
        help="output RKNN path; defaults to best_fp.rknn",
    )
    parser.add_argument(
        "--target",
        default="rk3588",
        help="target RKNPU platform; defaults to rk3588",
    )
    parser.add_argument(
        "--quant",
        action="store_true",
        help="enable int8 quantization. Do not use this for decoded YOLO output unless calibration preserves confidence channels.",
    )
    parser.add_argument(
        "--dataset",
        default="",
        help="calibration dataset file, required only with --quant",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.quant and not args.dataset:
        raise SystemExit("--dataset is required when --quant is enabled")

    rknn = RKNN(verbose=True)
    try:
        print("--> Config model")
        rknn.config(
            mean_values=[[0, 0, 0]],
            std_values=[[255, 255, 255]],
            target_platform=args.target,
        )
        print("done")

        print("--> Loading ONNX model")
        ret = rknn.load_onnx(model=args.onnx_model)
        if ret != 0:
            raise SystemExit("Load ONNX failed: {}".format(ret))
        print("done")

        print("--> Building RKNN model")
        ret = rknn.build(
            do_quantization=args.quant,
            dataset=args.dataset if args.quant else None,
        )
        if ret != 0:
            raise SystemExit("Build RKNN failed: {}".format(ret))
        print("done")

        print("--> Export RKNN model")
        ret = rknn.export_rknn(args.output)
        if ret != 0:
            raise SystemExit("Export RKNN failed: {}".format(ret))
        print("done: {}".format(args.output))
    finally:
        rknn.release()


if __name__ == "__main__":
    main()
