#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
# Pre-configured Super Giovanni 1985/1986 NES ROM Launcher
# Supports:
#   1) Zero-install built-in cycle-timed Ricoh 2A03 (6502 + 4-ch APU) + frame-snapshot 2C02 PPU Web Launcher (default)
#   2) Native macOS/Linux emulators (Mesen, OpenEmu, RetroArch + retroarch_giovanni.cfg, FCEUX) via --native
#
# Usage:
#   ./nes/play_nes.sh                 # Starts pre-configured GES-85 NES Launcher on http://127.0.0.1:4174/launcher/
#   ./nes/play_nes.sh --rom unrom     # Starts with 1986 UNROM-128 (128 KiB CHR-RAM) pre-selected
#   ./nes/play_nes.sh --native        # Opens directly in Mesen / OpenEmu / RetroArch / FCEUX if installed

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROM_SLOT="nrom"
PORT="${NES_LAUNCHER_PORT:-4174}"
USE_NATIVE="0"
OPEN_BROWSER="1"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --rom)
      if [[ $# -lt 2 ]]; then echo "Missing value for --rom (expected: nrom or unrom)" >&2; exit 1; fi
      ROM_SLOT="$2"
      shift 2
      ;;
    --port)
      if [[ $# -lt 2 ]]; then echo "Missing value for --port (expected integer 1024..65535)" >&2; exit 1; fi
      PORT="$2"
      shift 2
      ;;
    --native)
      USE_NATIVE="1"
      shift
      ;;
    --no-open)
      OPEN_BROWSER="0"
      shift
      ;;
    -h|--help)
      sed -n '2,11p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1 (try --help)" >&2
      exit 1
      ;;
  esac
done

case "$ROM_SLOT" in
  nrom)  ROM_FILE="$SCRIPT_DIR/super_giovanni_1985_nrom40k.nes" ;;
  unrom) ROM_FILE="$SCRIPT_DIR/super_giovanni_1986_unrom128k.nes" ;;
  *)
    echo "Invalid --rom value '$ROM_SLOT' (expected 'nrom' or 'unrom')" >&2
    exit 1
    ;;
esac

if ! [[ "$PORT" =~ ^[0-9]+$ ]] || (( PORT < 1024 || PORT > 65535 )); then
  echo "Invalid --port value '$PORT' (expected integer 1024..65535)" >&2
  exit 1
fi

if [[ ! -f "$ROM_FILE" ]]; then
  echo "Missing ROM file: $ROM_FILE" >&2
  exit 1
fi

find_retroarch_nes_core() {
  local core
  for core in \
    "$HOME/Library/Application Support/RetroArch/cores/mesen_libretro.dylib" \
    "$HOME/Library/Application Support/RetroArch/cores/nestopia_libretro.dylib" \
    "$HOME/Library/Application Support/RetroArch/cores/fceumm_libretro.dylib" \
    "/usr/lib/libretro/mesen_libretro.so" \
    "/usr/lib/libretro/nestopia_libretro.so" \
    "/usr/lib/libretro/fceumm_libretro.so" \
    "/usr/lib/x86_64-linux-gnu/libretro/nestopia_libretro.so" \
    "$HOME/.config/retroarch/cores/mesen_libretro.so" \
    "$HOME/.config/retroarch/cores/nestopia_libretro.so" \
    "$HOME/.config/retroarch/cores/fceumm_libretro.so"; do
    if [[ -f "$core" ]]; then
      printf '%s\n' "$core"
      return 0
    fi
  done
  return 1
}

if [[ "$USE_NATIVE" == "1" ]]; then
  if [[ -d "/Applications/Mesen.app" ]]; then
    echo "Launching Mesen with $(basename "$ROM_FILE")..."
    exec open -a Mesen "$ROM_FILE"
  elif [[ -d "/Applications/OpenEmu.app" ]]; then
    echo "Launching OpenEmu with $(basename "$ROM_FILE")..."
    exec open -a OpenEmu "$ROM_FILE"
  elif command -v retroarch >/dev/null 2>&1; then
    if CORE_PATH="$(find_retroarch_nes_core)"; then
      echo "Launching RetroArch ($(basename "$CORE_PATH")) with retroarch_giovanni.cfg..."
      exec retroarch --appendconfig "$SCRIPT_DIR/launcher/retroarch_giovanni.cfg" -L "$CORE_PATH" "$ROM_FILE"
    else
      echo "RetroArch found, but no NES libretro core (mesen/nestopia/fceumm) detected; falling back to built-in GES-85 Launcher..."
    fi
  elif command -v fceux >/dev/null 2>&1; then
    echo "Launching FCEUX with $(basename "$ROM_FILE")..."
    exec fceux "$ROM_FILE"
  else
    echo "No native NES emulator found (Mesen/OpenEmu/RetroArch/FCEUX); falling back to built-in GES-85 Launcher..."
  fi
fi

URL="http://127.0.0.1:${PORT}/launcher/?rom=${ROM_SLOT}"

# Check if port is already serving; fail fast with helpful URL instead of hanging or racing
if python3 -c "import socket,sys; s=socket.socket(); rc=s.connect_ex(('127.0.0.1', int(sys.argv[1]))); s.close(); sys.exit(0 if rc==0 else 1)" "$PORT" 2>/dev/null; then
  echo "Port ${PORT} is already listening on 127.0.0.1 — open ${URL} directly or pass --port <PORT>." >&2
  if [[ "$OPEN_BROWSER" == "1" ]]; then
    if [[ "$(uname -s)" == "Darwin" ]] && command -v open >/dev/null 2>&1; then open "$URL"; elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$URL"; fi
  fi
  exit 0
fi

echo "=================================================================="
echo "  GES-85 // SUPER GIOVANNI 1985 & 1986 NES ROM LAUNCHER"
echo "=================================================================="
echo "  Launcher URL : $URL"
echo "  Slot 1 [1]   : super_giovanni_1985_nrom40k.nes  (40 KiB · 0.832s batch)"
echo "  Slot 2 [2]   : super_giovanni_1986_unrom128k.nes (128 KiB · 0.602s batch)"
echo "  Controls     : Arrows/AD=Move | Space/Z/Up=A(Jump) | Shift/X=B(Sprint)"
echo "                 Enter=START (Play/Pause+NN Map) | Tab/C=SELECT (1P<->AI) | R=Reset | M=Mute"
echo "=================================================================="

if [[ "$OPEN_BROWSER" == "1" ]]; then
  OPEN_CMD=""
  if [[ "$(uname -s)" == "Darwin" ]] && command -v open >/dev/null 2>&1; then
    OPEN_CMD="open"
  elif command -v xdg-open >/dev/null 2>&1; then
    OPEN_CMD="xdg-open"
  fi
  if [[ -n "$OPEN_CMD" ]]; then
    (
      for _ in $(seq 1 25); do
        if python3 -c "import socket,sys; s=socket.socket(); rc=s.connect_ex(('127.0.0.1', int(sys.argv[1]))); s.close(); sys.exit(0 if rc==0 else 1)" "$PORT" 2>/dev/null; then
          "$OPEN_CMD" "$URL" >/dev/null 2>&1
          exit 0
        fi
        sleep 0.1
      done
    ) &
  fi
fi

exec python3 -m http.server "$PORT" --bind 127.0.0.1 --directory "$SCRIPT_DIR"
