# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
"""
Record an authentic, real-time animated GIF of the playable 1985 40 KB NROM-256 (or 1986 128 KB stock UNROM-128)
NES cartridge running live through the cycle-timed Ricoh 2A03 (MOS 6502) + frame-snapshot 2C02 PPU emulator.

Shows real 60-FPS gameplay (sampled at exact 20 FPS = 50 ms/frame real-time pacing — zero speed-up!)
interleaved with real-time 6502 neural inference telemetry (exact live 6502 cycle count ticking up
as the 1.79 MHz CPU generates the next screen inside 2,048 B of stock NES RAM with 0 multiplies).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
NES_DIR = REPO_ROOT / "nes"


def _load_mono_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size, index=1 if p.endswith(".ttc") else 0)
            except OSError:
                try:
                    return ImageFont.truetype(p, size=size)
                except OSError:
                    continue
    return ImageFont.load_default()


def _badge_from_ines_header(rom_path: Path) -> str:
    hdr = rom_path.read_bytes()[:16]
    if len(hdr) < 16 or hdr[:4] != b"NES\x1a":
        raise RuntimeError(f"Invalid iNES header in {rom_path}")
    prg_kb = hdr[4] * 16
    chr_kb = hdr[5] * 8
    mapper = ((hdr[6] >> 4) & 0x0F) | (hdr[7] & 0xF0)
    if mapper == 2:
        chr_desc = "CHR-RAM" if chr_kb == 0 else f"{chr_kb}K CHR"
        return f"1986 UNROM-128 · {prg_kb} KB ({chr_desc})"
    return f"1985 NROM-256 · {prg_kb + chr_kb} KB ({prg_kb}K+{chr_kb}K)"


def build_nes_gif(rom_path: Path, out_gif: Path, num_screens: int = 4, storyboard_out: Path | None = None) -> dict:
    emu_src = NES_DIR / "nes6502_emu.c"
    rom_badge = _badge_from_ines_header(rom_path)

    with tempfile.TemporaryDirectory(prefix="nes6502_gif_") as td:
        td_p = Path(td)
        emu_bin = td_p / "nes6502_emu"
        cc = os.environ.get("CC") or shutil.which("clang") or shutil.which("gcc")
        if not cc:
            raise RuntimeError("No C compiler (CC / clang / gcc) found to build nes6502_emu.c")
        subprocess.run([cc, "-O3", "-Wall", "-Wextra", "-Werror", str(emu_src), "-o", str(emu_bin)], check=True)
        res = subprocess.run(
            [str(emu_bin), str(rom_path), str(td_p / "rec"), "record", str(num_screens)],
            check=True,
            capture_output=True,
            text=True,
        )
        data = json.loads(res.stdout)
        frames_meta = data["screens"]
        if not frames_meta:
            raise RuntimeError("Emulator produced zero recorded frames!")
        phases = {m["phase"] for m in frames_meta}
        max_scr = max(int(m.get("screen", 0)) for m in frames_meta)
        has_bg_infer = any(int(m.get("bg_infer", 0)) == 1 for m in frames_meta)
        if not {"title", "play"}.issubset(phases) or not has_bg_infer or max_scr < num_screens:
            raise RuntimeError(
                f"Incomplete GIF capture: phases={sorted(phases)}, has_bg_infer={has_bg_infer}, max_screen={max_scr} < {num_screens}"
            )

        # Exact 2x nearest-neighbor PPU viewport (512x480) + crisp GES-85 top & bottom telemetry bars
        sw, sh = 512, 480
        top_h, red_h, bot_h = 40, 4, 54
        W = sw
        H = top_h + red_h + sh + bot_h

        f_top = _load_mono_font(14)
        f_bot = _load_mono_font(13)
        f_small = _load_mono_font(11)

        rgb_frames: list[Image.Image] = []
        durations: list[int] = []

        default_forge_cyc = 1_320_000 if data.get("mapper") == 2 else 1_560_000
        for meta in frames_meta:
            im = Image.open(meta["ppm"]).convert("RGB").resize((sw, sh), Image.Resampling.NEAREST)
            canvas = Image.new("RGB", (W, H), (20, 21, 23))
            draw = ImageDraw.Draw(canvas)

            # Top hardware masthead
            draw.rectangle([0, 0, W, top_h], fill=(20, 21, 23))
            draw.rectangle([0, top_h, W, top_h + red_h], fill=(216, 40, 0))
            draw.text((12, 11), f"GES-85 // {rom_badge}", font=f_top, fill=(248, 184, 0))
            rtxt = "1.79 MHz 6502 · 0 MUL"
            rb = draw.textbbox((0, 0), rtxt, font=f_small)
            draw.text((W - 12 - (rb[2] - rb[0]), 13), rtxt, font=f_small, fill=(216, 220, 230))

            # Unedited 2C02 PPU frame
            canvas.paste(im, (0, top_h + red_h))

            # Bottom live real-time hardware telemetry strip
            by = top_h + red_h + sh
            draw.rectangle([0, by, W, H], fill=(20, 21, 23))
            draw.line([0, by, W, by], fill=(60, 64, 76), width=2)

            if meta["phase"] == "title":
                mode_lbl = "AI AUTO-DEMO" if int(meta.get("mode", 0)) else "1P PLAY"
                bg_inf = int(meta.get("bg_infer", 0)) == 1
                nxt_rdy = int(meta.get("next_ready", 0)) == 1
                draw.ellipse([12, by + 11, 22, by + 21], fill=(255, 106, 0) if bg_inf else (64, 224, 96))
                draw.text(
                    (28, by + 8),
                    f"1985 TITLE BANNER · CURSOR: {mode_lbl}",
                    font=f_bot,
                    fill=(255, 228, 130),
                )
                if bg_inf:
                    cyc = int(meta["inf_cycles"])
                    tot = max(default_forge_cyc, int(meta.get("last_inf_cycles", 0)))
                    frac = min(0.99, cyc / tot)
                    draw.text((28, by + 29), f"BG 6502 PRE-FORGE STG#01: {int(frac*100):2d}%", font=f_small, fill=(255, 196, 98))
                    bx0, bx1, by0, by1 = 290, W - 12, by + 31, by + 42
                    draw.rectangle([bx0, by0, bx1, by1], fill=(38, 42, 54), outline=(100, 108, 128), width=1)
                    fill_w = max(2, int((bx1 - bx0 - 4) * frac))
                    draw.rectangle([bx0 + 2, by0 + 2, bx0 + 2 + fill_w, by1 - 2], fill=(255, 106, 0))
                else:
                    rdy_txt = "STG#01 PRE-FORGED IN 6502 RAM ✓ (0 ms WAIT!)" if nxt_rdy else "2A03 4-CH LIVE · PRESS START"
                    draw.text((28, by + 29), rdy_txt, font=f_small, fill=(134, 239, 172))
            else:
                scr = int(meta["screen"])
                score = int(meta.get("score", 0))
                is_demo = int(meta.get("mode", 0)) == 1
                mode_tag = "6502 AI DEMO" if is_demo else "1P PLAY"
                bg_inf = int(meta.get("bg_infer", 0)) == 1
                nxt_rdy = int(meta.get("next_ready", 0)) == 1
                last_sec = int(meta["last_inf_cycles"]) / 1_789_773.0
                fx = int(meta.get("fx", 0))
                boss = int(meta.get("boss", 0))
                bhp = int(meta.get("boss_hp", 0))
                boss_names = {1: "MECHA-KING", 2: "STORM-WYVERN"}
                if fx > 0 and boss > 0:
                    led_col = (255, 64, 64) if bhp > 0 else (248, 184, 0)
                    hp_txt = f"{bhp}HP" if bhp > 0 else "KO!"
                    top_line = f"60 FPS BOSS: {boss_names.get(boss, 'BOSS')} [{hp_txt}] · STG#{scr:02d}"
                    top_col = (255, 210, 140)
                else:
                    led_col = (88, 196, 255) if is_demo else (64, 224, 96)
                    top_line = f"60 FPS LIVE [{mode_tag}] · STG#{scr:02d} · SCORE {score:06d}"
                    top_col = (232, 250, 236)
                draw.ellipse([12, by + 11, 22, by + 21], fill=(255, 106, 0) if bg_inf else led_col)
                draw.text((28, by + 8), top_line, font=f_bot, fill=top_col)
                if bg_inf:
                    cyc = int(meta["inf_cycles"])
                    tot = max(default_forge_cyc, int(meta.get("last_inf_cycles", 0)))
                    frac = min(0.99, cyc / tot)
                    draw.text(
                        (28, by + 29),
                        f"BG FORGE STG#{scr+1:02d}: {int(frac*100):2d}% ({cyc/1789773.0:.2f}s)",
                        font=f_small,
                        fill=(255, 196, 98),
                    )
                    bx0, bx1, by0, by1 = 292, W - 12, by + 31, by + 42
                    draw.rectangle([bx0, by0, bx1, by1], fill=(38, 42, 54), outline=(100, 108, 128), width=1)
                    fill_w = max(2, int((bx1 - bx0 - 4) * frac))
                    draw.rectangle([bx0 + 2, by0 + 2, bx0 + 2 + fill_w, by1 - 2], fill=(255, 106, 0))
                else:
                    rdy_lbl = (
                        f"STG#{scr+1:02d} PRE-FORGED ✓ ({last_sec:.2f}s BG · 0 ms WAIT!)"
                        if nxt_rdy
                        else f"BG AI: {last_sec:.2f}s @ 1.79 MHz · 4-CH 2A03 LIVE"
                    )
                    draw.text((28, by + 29), rdy_lbl, font=f_small, fill=(134, 239, 172))

            rgb_frames.append(canvas)
            durations.append(50)  # Exact 20 FPS = 50 ms/frame real-time speed!

        # Quantize with shared 96-color global palette including Title, Overworld, Boss/FX & AI Demo frames!
        boss_idxs = [i for i, m in enumerate(frames_meta) if int(m.get("fx", 0)) > 0]
        picks = [0, len(rgb_frames) // 3, boss_idxs[len(boss_idxs) // 2] if boss_idxs else (2 * len(rgb_frames)) // 3, len(rgb_frames) - 1]
        sample_strip = Image.new("RGB", (W * len(picks), H))
        for idx, p in enumerate(picks):
            sample_strip.paste(rgb_frames[p], (idx * W, 0))
        pal_ref = sample_strip.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        p_frames = [fr.quantize(palette=pal_ref, dither=Image.Dither.NONE) for fr in rgb_frames]

        out_gif.parent.mkdir(parents=True, exist_ok=True)
        p_frames[0].save(
            out_gif,
            save_all=True,
            append_images=p_frames[1:],
            duration=durations,
            loop=0,
            optimize=True,
            disposal=1,
        )

        # Optional 6-frame visual inspection storyboard
        if storyboard_out is not None:
            title_idxs = [i for i, m in enumerate(frames_meta) if m["phase"] == "title"]
            play_idxs = [i for i, m in enumerate(frames_meta) if m["phase"] == "play"]
            inf_idxs = [i for i, m in enumerate(frames_meta) if m["phase"] == "play" and int(m.get("bg_infer", 0)) == 1]
            demo_idxs = [i for i, m in enumerate(frames_meta) if m["phase"] == "play" and int(m.get("mode", 0)) == 1]
            # Pick 6 telling moments: Title Banner, STG#01 live play, mid-infer, STG#02 play, STG#03 Neural Boss+FX, STG#04 6502 AI DEMO!
            chosen = []
            if title_idxs:
                chosen.append(title_idxs[min(2, len(title_idxs) - 1)])
            if play_idxs:
                chosen.append(play_idxs[min(16, len(play_idxs) - 1)])
            if inf_idxs:
                chosen.append(inf_idxs[len(inf_idxs) // 3])
            stg2_idxs = [i for i, m in enumerate(frames_meta) if m["phase"] == "play" and int(m.get("screen", 0)) == 2]
            if stg2_idxs:
                chosen.append(stg2_idxs[len(stg2_idxs) // 2])
            elif len(play_idxs) > 80:
                chosen.append(play_idxs[len(play_idxs) // 2])
            if boss_idxs:
                chosen.append(boss_idxs[min(18, len(boss_idxs) - 1)])
            elif len(play_idxs) > 120:
                chosen.append(play_idxs[(3 * len(play_idxs)) // 4])
            if demo_idxs:
                chosen.append(demo_idxs[min(20, len(demo_idxs) - 1)])
            elif play_idxs:
                chosen.append(play_idxs[-10 if len(play_idxs) > 10 else -1])
            chosen = chosen[:6]
            sb = Image.new("RGB", (3 * W + 40, 2 * H + 30), (16, 18, 24))
            for k, fi in enumerate(chosen):
                r, c = divmod(k, 3)
                sb.paste(rgb_frames[fi], (10 + c * (W + 10), 10 + r * (H + 10)))
            sb.save(storyboard_out)

        info = {
            "rom": rom_path.name,
            "out_gif": str(out_gif),
            "size_kb": round(out_gif.stat().st_size / 1024, 1),
            "frames": len(p_frames),
            "duration_sec": round(sum(durations) / 1000.0, 2),
            "screens_recorded": num_screens,
            "bg_infer_frames": sum(1 for m in frames_meta if int(m.get("bg_infer", 0)) == 1),
            "play_frames": sum(1 for m in frames_meta if m["phase"] == "play"),
        }
        print(json.dumps(info, indent=2))
        return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", type=Path, default=NES_DIR / "super_giovanni_1985_nrom40k.nes")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "assets" / "super_giovanni_1985_6502_live.gif")
    ap.add_argument("--screens", type=int, default=4)
    ap.add_argument("--storyboard", type=Path, default=None)
    args = ap.parse_args()
    build_nes_gif(args.rom, args.out, args.screens, args.storyboard)
