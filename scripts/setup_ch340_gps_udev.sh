#!/usr/bin/env bash
set -euo pipefail

RULE_PATH="/etc/udev/rules.d/84-elf-helmet-ch340-gps.rules"

if [ "$(id -u)" -ne 0 ]; then
  echo "Please run with sudo: sudo bash scripts/setup_ch340_gps_udev.sh" >&2
  exit 1
fi

cat > "$RULE_PATH" <<'RULE'
# ELF helmet GPS: make QinHeng CH340/CH341 GPS serial adapters usable.
ACTION=="add", SUBSYSTEM=="tty", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="7523", MODE="0660", GROUP="dialout", SYMLINK+="gps0"
RULE

udevadm control --reload-rules
udevadm trigger
systemctl stop brltty-udev.service brltty.service 2>/dev/null || true
systemctl mask brltty-udev.service 2>/dev/null || true
pkill -x brltty 2>/dev/null || true

echo "Installed udev override: $RULE_PATH"
echo "Masked brltty-udev.service so it cannot steal CH340 GPS adapters."
echo "Unplug and replug the CH340 GPS adapter, then run:"
echo "  cd /userdata/workdspace"
echo "  sudo bash scripts/bind_ch340_gps.sh"
echo "  python3 launcher.py gps -- --device /dev/gps0 --raw"
