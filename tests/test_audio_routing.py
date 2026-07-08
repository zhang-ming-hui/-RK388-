import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import audio_routing


class AudioRoutingTests(unittest.TestCase):
    def test_configure_audio_environment_sets_wired_input_and_bluetooth_output(self):
        env, route = audio_routing.configure_audio_environment({})

        self.assertTrue(route.enabled)
        self.assertEqual(env["PULSE_SOURCE"], audio_routing.DEFAULT_WIRED_INPUT_SOURCE)
        self.assertEqual(env["PULSE_SINK"], audio_routing.DEFAULT_BLUETOOTH_OUTPUT_SINK)
        self.assertEqual(env["HELMEET_AUDIO_DEVICE"], audio_routing.DEFAULT_WIRED_ALSA_DEVICE)
        self.assertEqual(env["HELMEET_STREAMING_ASR_DEVICE"], audio_routing.DEFAULT_STREAMING_ASR_DEVICE)
        self.assertEqual(env["HELMEET_AUDIO_OUTPUT_SINK"], audio_routing.DEFAULT_BLUETOOTH_OUTPUT_SINK)

    def test_configure_audio_environment_keeps_explicit_overrides(self):
        base = {
            "HELMEET_AUDIO_INPUT_SOURCE": "custom_source",
            "HELMEET_AUDIO_OUTPUT_SINK": "custom_sink",
            "HELMEET_AUDIO_DEVICE": "hw:9,0",
            "HELMEET_STREAMING_ASR_DEVICE": "9",
        }

        env, route = audio_routing.configure_audio_environment(base)

        self.assertEqual(route.input_source, "custom_source")
        self.assertEqual(route.output_sink, "custom_sink")
        self.assertEqual(route.alsa_input_device, "hw:9,0")
        self.assertEqual(route.streaming_asr_device, "9")
        self.assertEqual(env["PULSE_SOURCE"], "custom_source")
        self.assertEqual(env["PULSE_SINK"], "custom_sink")

    def test_configure_audio_environment_can_be_disabled(self):
        env, route = audio_routing.configure_audio_environment({"HELMEET_AUDIO_ROUTE": "off"})

        self.assertFalse(route.enabled)
        self.assertNotIn("PULSE_SOURCE", env)
        self.assertNotIn("PULSE_SINK", env)


if __name__ == "__main__":
    unittest.main()
