import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import launcher_config


class LauncherConfigTests(unittest.TestCase):
    def test_probe_mode_builds_hardware_probe_command(self):
        commands = launcher_config.build_commands("probe", ["--json"])

        self.assertEqual(len(commands), 1)
        name, command, cwd = commands[0]
        self.assertEqual(name, "probe")
        self.assertEqual(command[0], launcher_config.PYTHON)
        self.assertEqual(Path(command[1]).name, "hardware_probe.py")
        self.assertEqual(command[2:], ["--json"])
        self.assertEqual(cwd, launcher_config.ROOT)

    def test_diagnose_alias_builds_hardware_probe_command(self):
        commands = launcher_config.build_commands("diagnose", ["--strict"])

        name, command, cwd = commands[0]
        self.assertEqual(name, "probe")
        self.assertEqual(Path(command[1]).name, "hardware_probe.py")
        self.assertEqual(command[2:], ["--strict"])
        self.assertEqual(cwd, launcher_config.ROOT)

    def test_sensor_mode_builds_environment_sensor_check_command(self):
        commands = launcher_config.build_commands("sensor", ["--json"])

        name, command, cwd = commands[0]
        self.assertEqual(name, "sensor")
        self.assertEqual(command[0], launcher_config.PYTHON)
        self.assertEqual(Path(command[1]).name, "environment_sensor_check.py")
        self.assertEqual(command[2:], ["--json"])
        self.assertEqual(cwd, launcher_config.ROOT)

    def test_sht3x_mode_keeps_single_temperature_humidity_check(self):
        commands = launcher_config.build_commands("sht3x", ["--count", "3"])

        name, command, cwd = commands[0]
        self.assertEqual(name, "sht3x")
        self.assertEqual(command[0], launcher_config.PYTHON)
        self.assertEqual(Path(command[1]).name, "sht3x_sensor.py")
        self.assertEqual(command[2:], ["--count", "3"])
        self.assertEqual(cwd, launcher_config.ROOT)


if __name__ == "__main__":
    unittest.main()
