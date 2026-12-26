/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com> */
/*
 * Multi-Timing AI Auto-Demo Stress Test for 1985 NROM-256 & 1986 UNROM-128 ROMs.
 * Boots each cartridge across 40 distinct START-press frames (mixing live 1/60 s
 * frame entropy into the 16-bit Galois LFSR), plays up to 25 continuous stages
 * per timing, and reports exact survival, stage totals, boss/enemy hits, and
 * pit-death counts (asserting <3.3% pit deaths/stage, 0 stuck timeouts, and >=50% clears).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define main emu_orig_main
#include "nes6502_emu.c"
#undef main

static int load_ines_clean(NES *n, const char *path) {
    memset(n, 0, sizeof(*n));
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint8_t h[16];
    if (fread(h, 1, 16, f) != 16 || memcmp(h, "NES\x1a", 4) != 0) {
        fclose(f);
        return -2;
    }
    n->mapper = (uint8_t)((h[6] >> 4) | (h[7] & 0xF0));
    n->v_mirror = (h[6] & 1) ? 1 : 0;
    n->prg_size = (uint32_t)h[4] * 16384U;
    n->prg = (uint8_t *)malloc(n->prg_size);
    if (!n->prg || fread(n->prg, 1, n->prg_size, f) != n->prg_size) {
        fclose(f);
        free(n->prg);
        return -3;
    }
    if (h[5] > 0) {
        if (fread(n->chr, 1, 8192, f) != 8192) {
            fclose(f);
            free(n->prg);
            return -4;
        }
        n->chr_is_ram = 0;
    } else {
        n->chr_is_ram = 1;
    }
    fclose(f);
    n->SP = 0xFD;
    n->P = 0x24;
    n->min_sp = 0xFF;
    n->PC = read16(n, 0xFFFC);
    return 0;
}

static int run_multi_timing(const char *rom_path, const char *tag, int num_timings, int target_stages) {
    int gameovers = 0, stuck = 0, stg_tot = 0;
    int king_hits = 0, wyv_hits = 0, en_hits = 0, pit_deaths = 0;

    for (int t = 0; t < num_timings; t++) {
        NES n;
        if (load_ines_clean(&n, rom_path) != 0) {
            fprintf(stderr, "Failed to load %s\n", rom_path);
            return 1;
        }
        uint64_t next_vbl = 29780ULL, vbl_clr = 0ULL, fn = 0ULL;
        int pressed_sel = 0, pressed_st = 0;
        uint8_t target_f = (uint8_t)(65 + t * 5);
        int prev_lives = 3;

        while (n.ram[0x0789] < target_stages && n.ram[0x07C5] == 0 && fn < 16000ULL) {
            if (vbl_clr && n.cycles >= vbl_clr) {
                n.ppu_status &= ~0x80;
                n.in_vblank = 0;
                vbl_clr = 0ULL;
            }
            if (n.cycles >= next_vbl) {
                n.ppu_status |= 0x80;
                n.in_vblank = 1;
                vbl_clr = next_vbl + 2273ULL;
                fn++;
                next_vbl += (fn & 1ULL) ? 29781ULL : 29780ULL;
                if (n.ppu_ctrl & 0x80) {
                    if (n.ram[0x079E] == 1 && n.ram[0xF7] == 1) {
                        if (!pressed_sel) {
                            n.pad_state = 0x04;
                            pressed_sel = 1;
                        } else if (n.ram[0x97] >= target_f && !pressed_st) {
                            n.pad_state = 0x08;
                            pressed_st = 1;
                        } else {
                            n.pad_state = 0x00;
                        }
                    } else {
                        n.pad_state = 0x00;
                    }

                    int cur_lives = n.ram[0x9C];
                    uint8_t pre_px = n.ram[0x90], pre_py = n.ram[0x91], pre_vy = n.ram[0x92], pre_gr = n.ram[0x93];
                    uint8_t pre_bt = n.ram[0x07A5], pre_bhp = n.ram[0x07A6];
                    if (n.ram[0x079E] == 0 && cur_lives < prev_lives) {
                        // Pit death sets PL_X=16, PL_Y=191, PL_VY=0, PL_GRND=1 (enemy/boss hurt sets PL_VY=-3, PL_GRND=0)
                        if (pre_py >= 214 || (pre_px == 16 && pre_py == 191 && pre_vy == 0 && pre_gr == 1)) pit_deaths++;
                        else if (pre_bhp && pre_bt == 1) king_hits++;
                        else if (pre_bhp && pre_bt == 2) wyv_hits++;
                        else en_hits++;
                    }
                    prev_lives = cur_lives;
                    cpu_nmi(&n);
                }
            }
            if (cpu_step(&n) < 0) {
                free(n.prg);
                return 2;
            }
        }
        if (n.ram[0x07C5]) gameovers++;
        else if (n.ram[0x0789] < target_stages) stuck++;
        stg_tot += n.ram[0x0789];
        free(n.prg);
    }

    int cleared = num_timings - gameovers - stuck;
    int pass = (stuck == 0 && pit_deaths * 30 <= stg_tot && cleared >= (num_timings / 2));
    printf("%s [%s] ai_demo_timings=%d/%d cleared %d stages (go=%d stuck=%d total_stg=%d | pit=%d king=%d wyv=%d en=%d)\n",
           pass ? "PASS" : "FAIL", tag, cleared, num_timings, target_stages,
           gameovers, stuck, stg_tot, pit_deaths, king_hits, wyv_hits, en_hits);
    return pass ? 0 : 1;
}

int main(int argc, char **argv) {
    int timings = (argc >= 2) ? atoi(argv[1]) : 40;
    int stages = (argc >= 3) ? atoi(argv[2]) : 25;
    if (timings <= 0) timings = 40;
    if (stages <= 0) stages = 25;
    const char *nrom = (argc >= 4) ? argv[3] : "nes/super_giovanni_1985_nrom40k.nes";
    const char *unrom = (argc >= 5) ? argv[4] : "nes/super_giovanni_1986_unrom128k.nes";
    int f1 = run_multi_timing(nrom, "NROM-256", timings, stages);
    int f2 = run_multi_timing(unrom, "UNROM-128", timings, stages);
    return (f1 + f2) ? 1 : 0;
}
