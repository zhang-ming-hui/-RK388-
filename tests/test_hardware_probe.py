import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hardware_probe


def check(check_id, status=hardware_probe.STATUS_OK, *, full_blocker=False):
    return hardware_probe.make_check(
        check_id,
        "test",
        check_id,
        status,
        f"{check_id} detail",
        {},
        full_blocker=full_blocker,
    )


def artifact(artifact_id, exists=True, executable_required=False, is_executable=True):
    return {
        "id": artifact_id,
        "label": artifact_id,
        "path": artifact_id,
        "exists": exists,
        "required_for_full": True,
        "executable_required": executable_required,
        "is_executable": is_executable,
        "size_bytes": 1 if exists else None,
    }


def required_artifacts():
    return [
        artifact("asr_script"),
        artifact("asr_onnx_model"),
        artifact("deepseek_model"),
        artifact("deepseek_runtime"),
        artifact("ir_person_detector"),
        artifact("ir_rknn_model"),
        artifact("sender"),
        artifact("vision_model"),
        artifact("vision_rknn_rt"),
    ]


def healthy_resources(max_temp_c=35.0):
    return {
        "memory": {"available_mib": 4096},
        "cpu": {"load1_per_core": 0.2},
        "thermal": {"max_temp_c": max_temp_c},
    }


def healthy_checks():
    return [
        check("memory"),
        check("cpu_load"),
        check("thermal"),
        check("audio_devices"),
        check("camera_nodes"),
        check("i2c_nodes"),
        check("npu_device"),
    ]


class DeriveSummaryTests(unittest.TestCase):
    def test_cool_temperature_with_healthy_inputs_disables_nothing(self):
        summary = hardware_probe.derive_summary(
            healthy_checks(),
            healthy_resources(max_temp_c=25.0),
            required_artifacts(),
        )

        self.assertEqual(summary["recommended_disabled_modules"], [])
        self.assertTrue(summary["can_start_full_system"])
        self.assertIn("Full stack", summary["recommendations"][0])

    def test_high_temperature_disables_voice_and_local_llm(self):
        checks = healthy_checks()
        checks[2] = check("thermal", hardware_probe.STATUS_WARN)

        summary = hardware_probe.derive_summary(
            checks,
            healthy_resources(max_temp_c=75.0),
            required_artifacts(),
        )

        self.assertEqual(summary["status"], hardware_probe.STATUS_WARN)
        self.assertIn("voice", summary["recommended_disabled_modules"])
        self.assertIn("local_llm", summary["recommended_disabled_modules"])
        self.assertNotIn("vision", summary["recommended_disabled_modules"])
        self.assertTrue(summary["can_start_full_system"])

    def test_missing_camera_and_npu_disable_vision_and_infrared(self):
        checks = [
            check("memory"),
            check("cpu_load"),
            check("thermal"),
            check("audio_devices"),
            check("camera_nodes", hardware_probe.STATUS_FAIL, full_blocker=True),
            check("i2c_nodes"),
            check("npu_device", hardware_probe.STATUS_FAIL, full_blocker=True),
        ]

        summary = hardware_probe.derive_summary(
            checks,
            healthy_resources(max_temp_c=35.0),
            required_artifacts(),
        )

        self.assertEqual(summary["status"], hardware_probe.STATUS_FAIL)
        self.assertFalse(summary["can_start_full_system"])
        self.assertIn("vision", summary["recommended_disabled_modules"])
        self.assertIn("infrared", summary["recommended_disabled_modules"])
        self.assertNotIn("voice", summary["recommended_disabled_modules"])
        self.assertEqual(
            {blocker["id"] for blocker in summary["full_system_blockers"]},
            {"camera_nodes", "npu_device"},
        )


if __name__ == "__main__":
    unittest.main()
