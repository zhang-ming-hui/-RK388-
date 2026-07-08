#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p logs
exec >> "$ROOT/logs/touch_launcher_autostart.log" 2>&1

DISPLAY_TIMEOUT_SECONDS="${ELF_TOUCH_LAUNCHER_DISPLAY_TIMEOUT:-30}"
GEOMETRY_TIMEOUT_SECONDS="${ELF_TOUCH_LAUNCHER_GEOMETRY_TIMEOUT:-12}"
GEOMETRY_STABLE_SAMPLES="${ELF_TOUCH_LAUNCHER_GEOMETRY_STABLE_SAMPLES:-3}"

log() {
  printf '[touch-launcher-autostart] %s\n' "$*"
}

if [[ -z "${DISPLAY:-}" && -S /tmp/.X11-unix/X0 ]]; then
  export DISPLAY=:0
elif [[ -z "${DISPLAY:-}" && -S /tmp/.X11-unix/X1 ]]; then
  export DISPLAY=:1
fi

display_socket_exists() {
  local number="${DISPLAY#*:}"
  number="${number%%.*}"
  [[ -n "$number" && -S "/tmp/.X11-unix/X$number" ]]
}

can_probe_screen_geometry() {
  command -v xrandr >/dev/null 2>&1 || command -v xdpyinfo >/dev/null 2>&1
}

wait_for_x11() {
  local deadline=$((SECONDS + DISPLAY_TIMEOUT_SECONDS))
  while (( SECONDS < deadline )); do
    if [[ -n "${DISPLAY:-}" ]]; then
      if command -v xdpyinfo >/dev/null 2>&1; then
        if xdpyinfo -display "$DISPLAY" >/dev/null 2>&1; then
          return 0
        fi
      elif display_socket_exists; then
        return 0
      fi
    fi
    sleep 0.5
  done
  return 1
}

current_screen_geometry() {
  local geometry=""
  [[ -n "${DISPLAY:-}" ]] || return 1
  if command -v xrandr >/dev/null 2>&1; then
    geometry="$(xrandr --current 2>/dev/null | awk '/ connected/ && match($0, /[0-9]+x[0-9]+\+[0-9]+\+[0-9]+/) { print substr($0, RSTART, RLENGTH); exit }')" || true
  fi
  if [[ -z "$geometry" ]] && command -v xdpyinfo >/dev/null 2>&1; then
    geometry="$(xdpyinfo -display "$DISPLAY" 2>/dev/null | awk '/dimensions:/ { print $2; exit }')" || true
  fi
  [[ -n "$geometry" ]] && printf '%s\n' "$geometry"
}

wait_for_stable_geometry() {
  local deadline=$((SECONDS + GEOMETRY_TIMEOUT_SECONDS))
  local last_geometry=""
  local stable_count=0
  local geometry=""

  while (( SECONDS < deadline )); do
    geometry="$(current_screen_geometry || true)"
    if [[ -n "$geometry" && "$geometry" == "$last_geometry" ]]; then
      stable_count=$((stable_count + 1))
    elif [[ -n "$geometry" ]]; then
      last_geometry="$geometry"
      stable_count=1
    else
      stable_count=0
    fi

    if (( stable_count >= GEOMETRY_STABLE_SAMPLES )); then
      log "display geometry stable: $geometry"
      return 0
    fi
    sleep 0.5
  done
  return 1
}

log "starting, DISPLAY=${DISPLAY:-unset}"
if ! wait_for_x11; then
  log "display did not become ready within ${DISPLAY_TIMEOUT_SECONDS}s; starting launcher anyway"
elif ! can_probe_screen_geometry; then
  log "display geometry tools are unavailable; using Tk fullscreen repair only"
elif ! wait_for_stable_geometry; then
  log "display geometry did not stabilize within ${GEOMETRY_TIMEOUT_SECONDS}s; starting launcher anyway"
fi

exec /usr/bin/python3 "$ROOT/launcher.py" touch
