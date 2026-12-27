#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
#
# Stage the unified GitHub Pages site combining:
#   - /             : 1985 40 KiB NES ROM Demo + Short Summary + Full Illustrated Article
#   - /nes/launcher/: Full-Screen 1985/1986 NES 6502 WASM Emulator + raw .nes downloads
#   - /play/        : Intermediate Milestone — 101.3 KiB Micro-WASM Browser Prototype
#   - /article/     : Convenience redirect to ../#article

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-$REPO_ROOT/_site}"

case "$OUT_DIR" in
  ""|"/"|"$HOME"|"$REPO_ROOT")
    echo "Refusing unsafe OUT_DIR: $OUT_DIR" >&2
    exit 1
    ;;
esac

cd "$REPO_ROOT"

if [[ ! -d web/dist || "${STAGE_REBUILD_WEB:-0}" == "1" ]]; then
  (cd web && npm run build)
fi

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR/play" "$OUT_DIR/nes/launcher" "$OUT_DIR/article"

# 1. Intermediate Browser Prototype at /play/
cp -R web/dist/. "$OUT_DIR/play/"

# 2. Primary 1985 NROM-256 + alternative 1986 UNROM-128 .nes ROMs and 27.9 KiB WASM Launcher
cp nes/super_giovanni_1985_nrom40k.nes "$OUT_DIR/nes/"
cp nes/super_giovanni_1986_unrom128k.nes "$OUT_DIR/nes/"
cp nes/launcher/index.html "$OUT_DIR/nes/launcher/"
cp nes/launcher/apu_worklet.js "$OUT_DIR/nes/launcher/"
cp nes/launcher/nes6502_web.wasm "$OUT_DIR/nes/launcher/"
cp nes/launcher/retroarch_giovanni.cfg "$OUT_DIR/nes/launcher/"

# 3. Unified Root Page at / (1985 NES ROM Demo + Summary + Full Illustrated Article, pure Python stdlib)
PYTHON_BIN="$(command -v python3 || command -v python)"
"$PYTHON_BIN" scripts/build_pages_article.py "$OUT_DIR"

# 4. Convenience redirects (/nes/ -> /nes/launcher/ and /article/ -> ../#article) + .nojekyll
cat > "$OUT_DIR/nes/index.html" <<'HTML'
<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta http-equiv="refresh" content="0; url=./launcher/" />
    <title>Super Giovanni — 1985 NES 6502 Launcher</title>
  </head>
  <body>
    <p>Redirecting to <a href="./launcher/">Super Giovanni 1985 NES 6502 Launcher</a>...</p>
  </body>
</html>
HTML

cat > "$OUT_DIR/article/index.html" <<'HTML'
<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta http-equiv="refresh" content="0; url=../#article" />
    <title>The 1985 Cartridge Challenge — Endless Super Giovanni</title>
  </head>
  <body>
    <p>Redirecting to <a href="../#article">The 1985 Cartridge Challenge</a>...</p>
  </body>
</html>
HTML
touch "$OUT_DIR/.nojekyll"

# 5. Integrity check: exact bit-for-bit match of shipped binaries + all entry routes present
cmp -s web/public/models/giovanni_decoder.wasm "$OUT_DIR/play/models/giovanni_decoder.wasm"
cmp -s web/public/models/giovanni_weights_q4.bin "$OUT_DIR/play/models/giovanni_weights_q4.bin"
cmp -s nes/super_giovanni_1985_nrom40k.nes "$OUT_DIR/nes/super_giovanni_1985_nrom40k.nes"
cmp -s nes/super_giovanni_1986_unrom128k.nes "$OUT_DIR/nes/super_giovanni_1986_unrom128k.nes"
cmp -s nes/launcher/nes6502_web.wasm "$OUT_DIR/nes/launcher/nes6502_web.wasm"
cmp -s nes/launcher/apu_worklet.js "$OUT_DIR/nes/launcher/apu_worklet.js"
cmp -s nes/launcher/retroarch_giovanni.cfg "$OUT_DIR/nes/launcher/retroarch_giovanni.cfg"
test -f "$OUT_DIR/index.html"
! grep -aq $'\x00' "$OUT_DIR/index.html"
! grep -qE 'TOK[0-9]+' "$OUT_DIR/index.html"
test -f "$OUT_DIR/play/index.html"
test -f "$OUT_DIR/nes/launcher/index.html"
test -f "$OUT_DIR/assets/fig11_nes6502_ppu_proof.png"
test -f "$OUT_DIR/assets/super_giovanni_1985_6502_live.gif"

echo "Staged unified GitHub Pages site -> $OUT_DIR"
echo "  NES Demo + Article: $OUT_DIR/index.html"
echo "  NES Launcher      : $OUT_DIR/nes/launcher/index.html"
echo "  Browser Prototype : $OUT_DIR/play/index.html"
