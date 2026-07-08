#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AUTOSTART_DIR="$HOME/.config/autostart"
DESKTOP_FILE="$AUTOSTART_DIR/elf-helmet-touch-launcher.desktop"

mkdir -p "$AUTOSTART_DIR"

cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Type=Application
Name=ELF 2 Helmet Touch Launcher
Comment=Start the ELF 2 helmet touch launch panel
Exec=/bin/bash "$ROOT/scripts/run_touch_launcher.sh"
Path=$ROOT
Terminal=false
X-GNOME-Autostart-enabled=true
EOF

echo "Installed autostart entry: $DESKTOP_FILE"
echo "It will run: $ROOT/scripts/run_touch_launcher.sh"
