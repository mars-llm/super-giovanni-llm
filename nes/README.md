# 1985 & 1986 Stock NES Cartridges (`6502` / `2 KiB RAM` / `0` Multiplies)

Two 100% original, **full playable** iNES 1.0 `.nes` cartridges compiled for unmodified stock **`1.789773 MHz` MOS 6502 (Ricoh 2A03)** NES hardware — **zero custom co-processors, zero expansion RAM (`1,152 B` neural ping-pong / `1,970 B` reserved inside stock `2,048 B` NES RAM with disjoint `LIVE_MAP`), preemptive background 6502 neural forging during 60 FPS gameplay, `START`-timing-seeded LFSR branching, Power Core & 1-UP Core `?`-block pickups, multi-variant clouds/horizon props/tile skins, authentic in-RAM `TOP SCORE` tracking, and zero hardware multiplications** — verified from cold power-on reset (randomized RAM/OAM/VRAM garbage, 29,658-cycle 2C02G warmup, OAM decay guard, and Mapper 2 bus-conflict enforcement) in a cycle-timed Ricoh 2A03 + frame-snapshot 2C02 PPU emulator and headless Mesen 2 (ready for Mesen, FCEUX, OpenEmu, RetroArch, or an EverDrive N8; not yet filmed off a physical console PCB).

![Live real-time 1985 40 KiB NROM-256 6502 emulator gameplay, neural Super-Enemy FX, and concurrent background 6502 level forging capture](../docs/assets/super_giovanni_1985_6502_live.gif)

*(Real-time 20 FPS capture — zero speed-up — directly from the built-in 2A03/2C02 emulator: boots on the 1985 Title Screen while pre-forging Stage #1 in the background, plays Stages 1–3 in `1P PLAY` — including Stage 3's Neural Cyber-Twilight 2C02 FX & `24×16` Storm-Wyvern Super-Enemy — then toggles `SELECT` on Stage 4 for the built-in 6502 `AI AUTO-DEMO`, flipping pre-forged stages in 2 VBlank frames (`~33 ms`) with zero AI wait and unbroken 4-channel 2A03 chiptunes.)*

## Instant Play: Pre-Configured GES-85 NES Launcher (Zero Installs!)

No external emulator required — launch BOTH compiled `.nes` cartridges immediately at 60 FPS with authentic 4-channel Ricoh 2A03 hardware audio (`AudioWorklet` + exact NTSC Frame Counter, synced to your host audio device's native sample rate) and live 6502/2C02 hardware telemetry:

```bash
# Start the pre-configured GES-85 Launcher on http://127.0.0.1:4174/launcher/
./nes/play_nes.sh                  # Slot 1: 1985 NROM-256 (40 KiB · 0.735 s batch · 0.786 s live BG in Mesen 2)
./nes/play_nes.sh --rom unrom      # Slot 2: 1986 UNROM-128 CHR-RAM (128 KiB · 0.568 s batch · 0.603 s live BG in Mesen 2)
./nes/play_nes.sh --native         # Optional: open in Mesen / OpenEmu / RetroArch (retroarch_giovanni.cfg) / FCEUX
```

- **macOS Finder Double-Click:** [`nes/Play_Super_Giovanni_NES.command`](Play_Super_Giovanni_NES.command)
- **Zero-Dependency WASM Core:** [`nes/launcher/nes6502_web.c`](launcher/nes6502_web.c) → `27.9 KiB` (`28,517 B`) [`nes6502_web.wasm`](launcher/nes6502_web.wasm) implementing all **151/151 official MOS 6502 opcodes** & up to `256 KiB` iNES ROMs (rebuilt & verified against both ROMs at 44.1 / 48.0 / 96.0 kHz by pure-stdlib [`nes/build_launcher_wasm.py`](build_launcher_wasm.py))
- **Pre-Configured Controls:** `←`/`→` (`A`/`D`) Move · `Space`/`Z`/`↑` **A** (Jump / Forge Live in Pause) · `Shift`/`X` **B** (Sprint / Next Stage in Pause) · `Enter` **START** (Play / Pause & Toggle Live 6502 Neural Net Overview on Nametable 1) · `Tab`/`C` **SELECT** (`1P ↔ AI Demo`) · `1`/`2` Switch Cartridge · `R` Reset · `P` Pause · `M` Mute · plus USB/Bluetooth Gamepad & clickable NES Pad.

## Shipped Playable Cartridges

You can also load either `.nes` file directly in **Mesen**, **FCEUX**, **OpenEmu**, **RetroArch** (with [`launcher/retroarch_giovanni.cfg`](launcher/retroarch_giovanni.cfg)), or an **EverDrive N8**:

| Cartridge | Stock Hardware Board | ROM Size | PRG Used | RAM Usage (of `2,048 B`) | Emulated Speed @ `1.79 MHz` | Raw & Repaired Parity | 400-Screen Marathon *(NES 16×16 / 84 px)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`super_giovanni_1985_nrom40k.nes`** | 1985 `NROM-256` (Mapper 0 — *Super Mario Bros.*, `32K PRG + 8K CHR-ROM`) | **`40 KiB`** (`40,976 B`) | `32,739 / 32,762 B` (`99.9%`) | **`1,152 B`** AI ping-pong (`1,970 B` reserved w/ `LIVE_MAP`, `78 B` free) | **`0.735 s`** batch (`1,314,948.44` cycles per screen over 100 screens) / **`0.786 s`** live BG (Mesen 2 frame samples) | `1,792/1,792` (`100.000%`) | `93.0%` raw · `99.25%` untouched · `48.8%` zero-edit · `59.2%` raw pipes |
| **`super_giovanni_1986_unrom128k.nes`** | 1986 `UNROM-128` (Mapper 2 — *Mega Man / Castlevania*, `128K PRG + 8K CHR-RAM`, bus-conflict safe) | **`128 KiB`** (`131,088 B`) | `93,744 / 131,072 B` (`71.5%`, incl. `8K` CHR in B6) | **`1,152 B`** AI ping-pong (`1,970 B` reserved w/ `LIVE_MAP`, `78 B` free) | **`0.568 s`** batch (`1,016,921.29` cycles per screen over 100 screens) / **`0.603 s`** live BG (Mesen 2 frame samples) | `1,792/1,792` (`100.000%`) | `92.2%` raw · `99.55%` untouched · `55.8%` zero-edit · `100.0%` unique |

### Exact Internal RAM Breakdown (Stock `2,048 B`, Zero Cart WRAM, Dual-Thread Disjoint Layout)
- **Live Playable Stage (`LIVE_MAP`, `$0100–$01DF`):** **`224 B`** (owned exclusively by the 60-Hz NMI game engine while Main Thread forges Stage `N+1` in the background!)
- **6502 Hardware Stack (`$01E0–$01FF`):** Reserve 32 B. The reset code sets SP to `$FF`. The strict test observed `$EA` on NROM (21 B) and `$ED` on UNROM (18 B).
- **OAM DMA Shadow Page (`$0200–$02FF`):** **`256 B`** (DMA-refreshed before every `$2001=$1E` enable so 2C02G dynamic DRAM OAM never decays)
- **Neural Ping-Pong Activation Buffers:** `BUF_A` (`$0300–$047F`, `384 B`) + `BUF_B` (`$0480–$077F`, `768 B`) = **`1,152 B`** (owned 100% by Main Thread neural engine)
- **Permanent Game, Item, Top Score, Enemy, Boss, Neural FX, `LIVE_Z`, HUD, NN Overlay, Game Over & Audio State:** `$0780–$07D0` = **`81 B`**
- **Disjoint Zero Page (`$0000–$00FF`):** **`237 B`** live (`$00–$8F` & `$A0–$EF` neural thread; `$90–$9F` & `$F0–$FF` NMI 60-Hz game/sync/controller thread)
- **Reserved RAM** totals 1,970 B on each ROM. This leaves 78 B outside the allocation. With the observed stack depths, the totals are 1,959 B on NROM and 1,956 B on UNROM.

### Controls & Full 1985 Game Features (NMI-Synced 60 FPS + 4-Channel Ricoh 2A03 Audio)
- **Title Screen:** Press **`SELECT`** or **`UP` / `DOWN`** to choose **`1P PLAY`** (default) or **`AI AUTO-DEMO`**, then press **`START`** (or **`A`**) to begin.
- **D-Pad Left / Right:** Run Orange Super Giovanni (3-frame animated run cycle + hardware OAM H-flip + swept zero-penetration wall collision).
- **B (hold):** Sprint (`3 px/frame` vs. `2 px/frame` walk).
- **A / Up:** Deterministic `84 px` parabolic jump (raised-fist jump pose + live 2A03 Pulse-1 sweep SFX); stomp Spiky Plum Beetle-Walkers (`+100` pts), Sky-Blue Winged Flyers (`+200` pts), 2-HP Super-Enemies (`+200` armor crack / `+500` KO!), and bonk `?`-Blocks for Gold Coins (`+200` pts), **Power Core** shields (absorbs 1 enemy/boss hit + smashes bricks from below), or rare **1-UP Cores** (`+1` life, suppressed on boss stages for `spr_ovf == 0`).
- **SELECT (in-game):** Toggle between **`1P PLAY`** and the cartridge's built-in 6502 **`AI AUTO-DEMO`** anytime — a fresh rising-edge D-pad/A/B press immediately hands control back to the human player (both modes run the exact same live 6502 neural level generator; only Giovanni's controller input switches between human and built-in autopilot).
- **START (in-game):** Pause gameplay & toggle the **Dark-CRT 6502 Neural Network Schematic Screen** instantaneously in 1 VBlank (`$2000` hardware Nametable 0 `$2000` ↔ Nametable 1 `$2400` with jet-black `$3F00=$0F` CRT backdrop, zero blackout; `DOWN` is intentionally untouched in gameplay!). Renders a visual S-curve 5-layer circuit diagram (`[Z]→[FC0]→[FC1]→[D0]↓[D1]→[D2]→[GRD]→[MAP]`) using 14 custom schematic CHR tiles, a glowing golden OAM pointer hopping live across the active 6502 layer, a 12-segment emerald progress bar + plain-English step name (`FC0 LATENT`..`STAGE READY!`), and a framed golden telemetry card (`STG`, `DIFF`, `MODE`, `BOSS`, `FX`, `SEED`, `RAM`). While paused: press **`A`** to forge the next stage live while watching the schematic run, **`B`** to jump straight into the next stage, **`SELECT`** to toggle `1P ↔ AI`, or **`START`** to resume (restoring authentic biome sky immediately)!
- **Neural-Driven Super-Enemies & 2C02 Special FX (Every 2–4 Stages):** Pure 6502 assembly inspects the preserved neural latent code (`Z` at `$E0–$EF`) and generated stage geometry (`BUF_A`, zero mutation) to trigger **Inferno Dusk**, **Midnight Thunder Storm**, or **Neural Cyber-Twilight** (`$3F00` palette swaps, `$3F00` lightning flashes, `$2005` seismic screen shake, 4 OAM weather particles) and spawn a pre-rendered `24×16`, 2-HP Super-Enemy (**Mecha-King Shroom** with seismic leaps, landing shake & rolling fire embers, or **Storm-Wyvern** with neural-amplified swoop dives & aimed diagonal lightning orbs).
- **Preemptive Background Neural Forging (Walk off right edge `x >= 238`, or `START → B`):** While the 60-Hz NMI handles Title Screen / Gameplay / 4-channel 2A03 Audio in `~6%` of the 1.79 MHz CPU, the Main Thread continuously pre-forges Stage `N+1` into `BUF_A` (`0.786 s` live on NROM / `0.603 s` live on UNROM in Mesen 2 — finishing well before Giovanni crosses a screen!). Crossing `x >= 238` triggers a **0-ms AI-wait, 2-frame (`~33 ms`) flip-screen stage swap** with zero "FORGING" freeze and unbroken 4-channel chiptune music!
- **True Animated 1985 `GAME OVER` Screen + Session `TOP SCORE` (`3 → 2 → 1 → 0`):** Taking 3 hits (with single-hit pit protection and Power Core shield absorption) hides all gameplay/enemy sprites cleanly, plays a **6-note descending 2A03 Game Over melody** (`C5→B4→A4→G4→E4→C4` on Pulse 2 + Triangle), and reveals a **centered `16×9` riveted 1985 `GAME OVER` card** displaying live `SCORE`, persistent session `TOP` (`HI_HI:HI_LO` at `$07CF–$07D0`, zeroed cleanly on cold boot and preserved across restarts, plus `localStorage` persistence in the browser launcher), `STG`, `CN`, and a blinking golden cursor beside `PRESS START!` until `START`/`A` starts a fresh run (auto-restarts after `2.0 s` in `AI AUTO-DEMO`).
- **4-Channel Ricoh 2A03 Hardware Audio (`$4015 = $0F` / `$0B` on Triangle rests):** Pulse 1 SFX (Jump, 2-note Coin `B5→E6`, Stomp, Hurt, Menu Blip, Stage Chime), Pulse 2 original 32-step 1985 Overworld melody, Triangle walking bassline, and **Noise channel** (`$400C..$400F`) thunder claps & boss seismic impacts, using hardware-accurate even-index length-counter durations.

## How It Works (Compiled-Weight 6502 Machine Opcodes)
1. **Exact Locked-Shift Integer QAT (`train_nes6502.py`):** Trains ternary `{-1, 0, +1}` (NROM) and 5-level `{-2, -1, 0, +1, +2}` (UNROM) weights with exact `uint5 [0..31]` activations and fixed right-shifts — zero train/export drift. Both original 38 KiB QAT checkpoints are tracked in [`nes/weights/`](weights/) so `build_nes6502_rom.py --verify` works out-of-the-box on a fresh clone.
2. **Weight-Tied Metatile Head + Hot Outer Weights Compiled Into 3-Cycle Zero-Page `ADC` Opcodes (`build_nes6502_rom.py`):** On `NROM-256`, `D1` and `D2` (`2,796 / 12,005` = `23.3%` of active non-zero weights, covering `78,576 / 102,824` = `76.4%` of all non-zero runtime ops, with shiftless quarter-bias `D2` argmax and fast `sh=3/4/5` bit-shifts) compile directly into unrolled 2-byte Zero-Page `ADC`/`SBC` instructions with `ASL A` folding for `±2` weights (zero weights emit nothing). Inner layers (`FC0`, 2-bit packed `FC1` with 4-pair unrolled `DOT_2BIT_32`, and `D0`) execute as compact multiply-free loop tables (`UNROM-128` unrolls `FC0_ZD`, `FC1`, and `D0` too across 8 banks — `98.7%` of runtime ops compiled). Combined with `START`-timing LFSR entropy mixing, weight-shared `2×2` metatile pipe templates in `d2`, 3 cloud styles, 3 horizon props (bush/hill/fence), weathered brick/ground skins, Power Core & 1-UP Core pickups, session `TOP SCORE`, directional `AI AUTO-DEMO` boss evasion, RLE Title Banner + Neural Schematic, and stock Bank 6 CHR-RAM upload on UNROM, the full engine fits into `32,739 / 32,762 B` (`0.735 s` raw / `0.786 s` live BG in Mesen 2) on NROM and `93,744 B` (`0.568 s` raw / `0.603 s` live BG in Mesen 2) on stock CHR-RAM UNROM with `100.000%` bit-exact raw AND repaired parity (`224/224` Stage 1 parity verified independently in Mesen 2), `0` uninitialized RAM reads, `0` mid-frame PPU writes, `0` decayed 2C02G OAM enables, hardened NES-001 Soft-Reset, and `8,192/8,192` CHR-RAM parity. See [`docs/VERIFICATION.md`](../docs/VERIFICATION.md) for full verification commands and outputs.
3. **Complete 4-Pass 6502 Guardrail + Zero-Mutation Decorators:** Enforces horizontal pipe pairing, spawn-zone pipe exclusion (`cols 0..1`), vertical `[ ]` stem grounding to solid floor + 2-tile pipe headroom, `<= 4`-tile pipe height, `<= 3`-tile pit width with crisp 2-tile-thick ground crust, guaranteed open spawn runway (`col 1` rows `7..11`, `col 2` rows `9..11`) & right exit, 2-tile headroom above row-8 walls (zero floor-to-ceiling seals), and 4-tile jump chimneys ahead of every ground-level wall/pipe (zero overhang softlocks); 3 sky cloud shapes, 3 horizon props (bush, grassy hill, fence), and alternate weathered stone/brick skins decorate the PPU nametable directly without mutating `LIVE_MAP` or `BUF_A`.

## Rebuild & Verify From Scratch

```bash
# 1. Optional: retrain both exact-integer 6502 models (~3.5 min on CPU; pre-trained checkpoints live in nes/weights/)
./venv/bin/python nes/train_nes6502.py

# 2. Rebuild BOTH iNES 1.0 cartridges AND run full 100.000% raw+repaired bit-parity, 0 mid-frame PPU writes & Stage-3 Boss check
./venv/bin/python nes/build_nes6502_rom.py --verify --screens 8

# 3. Verify already-shipped ROMs without rebuilding (also run by scripts/verify_from_scratch.sh Stage 7)
./venv/bin/python nes/build_nes6502_rom.py --verify-only --screens 8

# 4. Run strict NES-001 hardware compliance suite & 40-timing AI Demo stress test
cc -O2 -I. -Wall -Wextra -Werror nes/test_nes_hardware_strict.c -o /tmp/test_nes_hardware_strict && /tmp/test_nes_hardware_strict
cc -O3 -I. -Wall -Wextra -Werror nes/test_ai_demo_timings.c -o /tmp/test_ai_demo_timings && /tmp/test_ai_demo_timings 40 25

# 5. Run independent dot-accurate Mesen 2 headless verification (macOS Mesen.app)
/Applications/Mesen.app/Contents/MacOS/Mesen --testRunner nes/verify_mesen.lua nes/super_giovanni_1985_nrom40k.nes
/Applications/Mesen.app/Contents/MacOS/Mesen --testRunner nes/verify_mesen.lua nes/super_giovanni_1986_unrom128k.nes

# 6. Re-record the real-time 1985 6502 emulator capture GIF (docs/assets/super_giovanni_1985_6502_live.gif)
./venv/bin/python nes/build_nes6502_gif.py
```
