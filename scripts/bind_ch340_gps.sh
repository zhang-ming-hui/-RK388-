#!/usr/bin/env bash
set -euo pipefail

GPS_VENDOR="1a86"
GPS_PRODUCT="7523"
NEW_ID="/sys/bus/usb-serial/drivers/generic/new_id"

if [ "$(id -u)" -ne 0 ]; then
  echo "Please run with sudo: sudo bash scripts/bind_ch340_gps.sh" >&2
  exit 1
fi

if [ ! -w "$NEW_ID" ]; then
  echo "generic usb-serial driver new_id is not writable: $NEW_ID" >&2
  exit 1
fi

echo "[gps] binding CH340 $GPS_VENDOR:$GPS_PRODUCT to generic usb-serial driver"
printf '%s %s' "$GPS_VENDOR" "$GPS_PRODUCT" > "$NEW_ID" || true

echo "[gps] waiting for /dev/ttyUSB* ..."
for _ in $(seq 1 20); do
  if ls /dev/ttyUSB* >/dev/null 2>&1; then
    udevadm settle || true
    for device in /dev/ttyUSB*; do
      chgrp dialout "$device" 2>/dev/null || true
      chmod 660 "$device" 2>/dev/null || true
    done
    ls -l /dev/ttyUSB* /dev/gps0 2>/dev/null || true
    if [ -e /dev/gps0 ]; then
      echo "[gps] next test: python3 launcher.py gps -- --device /dev/gps0 --raw"
    else
      echo "[gps] next test: python3 launcher.py gps -- --device /dev/ttyUSB0 --raw"
    fi
    exit 0
  fi
  sleep 0.25
done

echo "[gps] /dev/ttyUSB* did not appear. Recent USB messages:" >&2
dmesg | tail -n 60 >&2
exit 1
