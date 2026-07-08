import os
import unittest
from unittest.mock import patch


from rknn_runtime_config import resolve_rknn_core_mask, rknn_core_mask_options


class DummyRKNNLite:
    NPU_CORE_AUTO = 0
    NPU_CORE_0 = 1
    NPU_CORE_1 = 2
    NPU_CORE_0_1 = 3
    NPU_CORE_2 = 4
    NPU_CORE_0_1_2 = 7
    NPU_CORE_ALL = 65535


class RknnRuntimeConfigTests(unittest.TestCase):
    def test_core_mask_options_include_common_aliases(self):
        options = rknn_core_mask_options(DummyRKNNLite)

        self.assertEqual(options["auto"], 0)
        self.assertEqual(options["core0"], 1)
        self.assertEqual(options["0_1_2"], 7)
        self.assertEqual(options["all"], 65535)

    def test_default_keeps_core0_compatibility(self):
        with patch.dict(os.environ, {}, clear=True):
            value, name = resolve_rknn_core_mask(DummyRKNNLite)

        self.assertEqual(value, 1)
        self.assertEqual(name, "core0")

    def test_env_can_select_three_npu_cores(self):
        with patch.dict(os.environ, {"HELMEET_RKNN_CORE_MASK": "0,1,2"}):
            value, name = resolve_rknn_core_mask(DummyRKNNLite)

        self.assertEqual(value, 7)
        self.assertEqual(name, "0_1_2")

    def test_numeric_core_mask_is_allowed(self):
        value, name = resolve_rknn_core_mask(DummyRKNNLite, "7")

        self.assertEqual(value, 7)
        self.assertEqual(name, "7")


if __name__ == "__main__":
    unittest.main()
