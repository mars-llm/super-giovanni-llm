/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com> */
/*
 * Cycle-Accurate Ricoh 2A03 (MOS 6502) + NES 2C02 PPU Hardware Emulator (iNES 1.0 NROM / Stock UNROM)
 *
 * Strictly enforces real 1985/1986 Nintendo Entertainment System hardware constraints:
 *   - 1.789773 MHz NTSC Ricoh 2A03 (MOS 6502, zero hardware multiplier, zero illegal opcodes!)
 *   - Exact 2,048 bytes internal CPU RAM ($0000-$07FF, mirrored through $1FFF) — ZERO cart WRAM!
 *   - Standard iNES 1.0 PRG-ROM ($8000-$FFFF):
 *       * Mapper 0 (NROM-128 / NROM-256) + 8 KB CHR-ROM (or CHR-RAM)
 *       * Mapper 2 (Stock 1986 UNROM-128) with authentic bus-conflict enforcement + 8 KB CHR-RAM!
 *   - Exact 6502 instruction cycle timing (+1 page-cross, +1/+2 branch, 513/514-cycle OAM DMA)
 *   - Authentic NTSC VBlank window (~2,273 cycles before pre-render clears $2002.7) & odd-frame 29,780/29,781 timing
 *   - Authentic 2C02 PPU rendering: $2001 masks & left-8px clipping, nametable-aware scroll,
 *     sprite-to-BG priority, 8-sprites-per-scanline hardware evaluation, and 2C02 RGB color emphasis!
 *
 * Usage:
 *   clang -O3 -Wall -Wextra -Werror nes6502_emu.c -o nes6502_emu
 *   ./nes6502_emu super_giovanni_1985_nrom40k.nes out_prefix [num_screens | playtest | record N]
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Standard NTSC 2C02 NES Hardware Master Palette (64 colors) */
static const uint8_t NES_PAL[64][3] = {
    {84,84,84},{0,30,116},{8,16,144},{48,0,136},{68,0,100},{92,0,48},{84,4,0},{60,24,0},
    {32,42,0},{8,58,0},{0,64,0},{0,60,0},{0,50,60},{0,0,0},{0,0,0},{0,0,0},
    {152,150,152},{8,76,196},{48,50,236},{92,30,228},{136,20,176},{160,20,100},{152,34,32},{120,60,0},
    {84,90,0},{40,114,0},{8,124,0},{0,118,40},{0,102,120},{0,0,0},{0,0,0},{0,0,0},
    {236,238,236},{76,154,236},{120,124,236},{176,98,236},{228,84,236},{236,88,180},{236,106,100},{212,136,32},
    {160,170,0},{116,196,0},{76,208,32},{56,204,108},{56,180,204},{60,60,60},{0,0,0},{0,0,0},
    {236,238,236},{168,204,236},{188,188,236},{212,178,236},{236,174,236},{236,174,212},{236,180,176},{228,196,144},
    {204,210,120},{180,222,120},{168,226,144},{152,226,180},{160,214,228},{160,162,160},{0,0,0},{0,0,0}
};

typedef struct {
    /* CPU registers */
    uint8_t A, X, Y, SP, P;
    uint16_t PC;
    uint64_t cycles;
    uint8_t min_sp;

    /* Hardware Memory */
    uint8_t ram[2048];      /* Exact 2 KB internal NES RAM! */
    uint8_t *prg;
    uint32_t prg_size;
    uint8_t mapper;
    uint8_t prg_bank;       /* UNROM Mapper 2 bank ($8000-$BFFF) */
    uint8_t chr[8192];      /* 8 KB CHR-ROM or stock UNROM CHR-RAM */
    uint8_t chr_is_ram;     /* 1 when iNES hdr[5] == 0 (stock UNROM CHR-RAM) */

    /* PPU Hardware State (Authentic Loopy 15-bit v/t/x/w latches + VBlank flag!) */
    uint8_t vram[2048];     /* 2 KB Nametable VRAM */
    uint8_t palette[32];    /* 32-byte Palette RAM */
    uint8_t oam[256];       /* 64 hardware sprites */
    uint8_t ppu_ctrl, ppu_mask, ppu_status, oam_addr;
    uint16_t ppu_v;         /* 15-bit current VRAM address */
    uint16_t ppu_t;         /* 15-bit temporary VRAM / scroll address */
    uint8_t ppu_x;          /* 3-bit fine X scroll */
    uint8_t ppu_w;          /* write latch toggle (0=first write, 1=second write) */
    uint8_t ppu_buf;
    uint8_t in_vblank;
    uint8_t v_mirror;
    uint8_t oam_dirty;       /* 1 at cold boot (real 2C02G OAM DRAM garbage until $4014 DMA!) */
    uint64_t oam_last_dma_cyc;
    uint64_t render_off_since;
    uint32_t bad_ppu_writes; /* Mid-frame $2003/$2004/$2006/$2007/$4014 writes while rendering enabled outside VBlank */
    uint32_t bad_oam_enables; /* Enabling sprites ($2001.4) with uninitialized or decayed 2C02G OAM DRAM! */

    /* Controller 1 ($4016) */
    uint8_t pad_state;
    uint8_t pad_shift;
    uint8_t pad_strobe;

    /* Telemetry counters */
    uint64_t last_screen_cycles;
    uint32_t apu_writes;
    int screen_count;
} NES;

#define FLAG_C 0x01
#define FLAG_Z 0x02
#define FLAG_I 0x04
#define FLAG_D 0x08
#define FLAG_B 0x10
#define FLAG_U 0x20
#define FLAG_V 0x40
#define FLAG_N 0x80

static inline void set_zn(NES *nes, uint8_t v) {
    nes->P = (nes->P & ~(FLAG_Z | FLAG_N)) | (v == 0 ? FLAG_Z : 0) | (v & 0x80);
}

static inline uint16_t ppu_mirror_nt(NES *nes, uint16_t addr) {
    addr &= 0x0FFF;
    if (nes->v_mirror) {
        return addr & 0x07FF;
    } else {
        uint16_t nt = (addr >> 10) & 3;
        return ((nt >> 1) << 10) | (addr & 0x03FF);
    }
}

static uint8_t ppu_read_vram(NES *nes, uint16_t addr) {
    addr &= 0x3FFF;
    if (addr < 0x2000) return nes->chr[addr];
    if (addr < 0x3F00) return nes->vram[ppu_mirror_nt(nes, addr)];
    uint16_t pa = addr & 0x1F;
    if ((pa & 3) == 0) pa &= 0x0F;
    return nes->palette[pa];
}

static void ppu_write_vram(NES *nes, uint16_t addr, uint8_t val) {
    addr &= 0x3FFF;
    if (addr < 0x2000) {
        if (nes->chr_is_ram) nes->chr[addr] = val;
        return;
    }
    if (addr < 0x3F00) {
        nes->vram[ppu_mirror_nt(nes, addr)] = val;
    } else {
        uint16_t pa = addr & 0x1F;
        if ((pa & 3) == 0) pa &= 0x0F;
        nes->palette[pa] = val & 0x3F;
    }
}

static inline void push8(NES *nes, uint8_t v) {
    nes->ram[0x100 + nes->SP--] = v;
    if (nes->SP < nes->min_sp) nes->min_sp = nes->SP;
}
static inline uint8_t pull8(NES *nes) { return nes->ram[0x100 + (++nes->SP)]; }
static uint8_t cpu_read(NES *nes, uint16_t addr);
static inline uint16_t read16(NES *nes, uint16_t a) { return cpu_read(nes, a) | ((uint16_t)cpu_read(nes, (uint16_t)(a + 1)) << 8); }
static inline uint16_t read16_zp(NES *nes, uint8_t a) { return nes->ram[a] | ((uint16_t)nes->ram[(uint8_t)(a + 1)] << 8); }

static void cpu_nmi(NES *nes) {
    push8(nes, (uint8_t)(nes->PC >> 8));
    push8(nes, (uint8_t)(nes->PC & 0xFF));
    push8(nes, (uint8_t)((nes->P & ~FLAG_B) | FLAG_U));
    nes->P |= FLAG_I;
    nes->PC = read16(nes, 0xFFFA);
    nes->cycles += 7U;
}

static uint8_t cpu_read(NES *nes, uint16_t addr) {
    if (addr < 0x2000) return nes->ram[addr & 0x07FF];
    if (addr < 0x4000) {
        switch (addr & 7) {
            case 2: {
                uint8_t s = nes->ppu_status;
                nes->ppu_status &= ~0x80;
                nes->ppu_w = 0;
                return s;
            }
            case 4: return nes->oam[nes->oam_addr];
            case 7: {
                uint16_t va = nes->ppu_v & 0x3FFF;
                uint8_t v = ppu_read_vram(nes, va);
                uint8_t ret = (va < 0x3F00) ? nes->ppu_buf : v;
                /* Real 2C02 palette reads ($3F00-$3FFF) still buffer shadowed nametable at va - $1000! */
                nes->ppu_buf = (va < 0x3F00) ? v : ppu_read_vram(nes, (uint16_t)(va - 0x1000));
                nes->ppu_v = (uint16_t)((nes->ppu_v + ((nes->ppu_ctrl & 0x04) ? 32 : 1)) & 0x3FFF);
                return ret;
            }
            default: return 0;
        }
    }
    if (addr == 0x4016) {
        uint8_t bit = nes->pad_shift & 1;
        if (!nes->pad_strobe) nes->pad_shift = (nes->pad_shift >> 1) | 0x80;
        /* Authentic 2A03 open-bus upper bits ($40 from $4016 read)! */
        return (uint8_t)(0x40U | bit);
    }
    if (addr >= 0x8000) {
        if (nes->mapper == 2) {
            if (addr < 0xC000) {
                return nes->prg[(uint32_t)nes->prg_bank * 16384U + (uint32_t)(addr - 0x8000)];
            } else {
                return nes->prg[(nes->prg_size - 16384U) + (uint32_t)(addr - 0xC000)];
            }
        }
        return nes->prg[(uint32_t)(addr - 0x8000) % nes->prg_size];
    }
    return 0;
}

static void cpu_write(NES *nes, uint16_t addr, uint8_t val) {
    if (addr < 0x2000) { nes->ram[addr & 0x07FF] = val; return; }
    if (addr < 0x4000) {
        uint8_t reg = (uint8_t)(addr & 7);
        /* Authentic 2C02G cold-boot warmup: $2000/$2001/$2005/$2006 writes ignored for first ~29,658 CPU cycles! */
        if (nes->cycles < 29658ULL && (reg == 0 || reg == 1 || reg == 5 || reg == 6)) {
            return;
        }
        switch (reg) {
            case 0: {
                uint8_t prev = nes->ppu_ctrl;
                nes->ppu_ctrl = val;
                nes->ppu_t = (uint16_t)((nes->ppu_t & 0xF3FF) | ((uint16_t)(val & 3) << 10));
                if (!(prev & 0x80) && (val & 0x80) && (nes->ppu_status & 0x80)) {
                    cpu_nmi(nes);
                }
                break;
            }
            case 1: {
                int was_on = (nes->ppu_mask & 0x18) != 0;
                int now_on = (val & 0x18) != 0;
                if (was_on && !now_on) {
                    nes->render_off_since = nes->cycles;
                }
                if ((val & 0x10) && !was_on) {
                    int decayed = (nes->render_off_since > 0 &&
                                   (nes->cycles - nes->render_off_since) > 2500ULL &&
                                   (nes->oam_last_dma_cyc < nes->render_off_since ||
                                    (nes->cycles - nes->oam_last_dma_cyc) > 2500ULL));
                    if (nes->oam_dirty || decayed) {
                        nes->bad_oam_enables++;
                    }
                }
                nes->ppu_mask = val;
                break;
            }
            case 3:
                if ((nes->ppu_mask & 0x18) && !nes->in_vblank) nes->bad_ppu_writes++;
                nes->oam_addr = val;
                break;
            case 4:
                if ((nes->ppu_mask & 0x18) && !nes->in_vblank) nes->bad_ppu_writes++;
                nes->oam[nes->oam_addr++] = val;
                break;
            case 5:
                if (!nes->ppu_w) {
                    nes->ppu_x = val & 7;
                    nes->ppu_t = (uint16_t)((nes->ppu_t & 0xFFE0) | (val >> 3));
                } else {
                    nes->ppu_t = (uint16_t)((nes->ppu_t & 0x8C1F) | ((uint16_t)(val & 7) << 12) | ((uint16_t)(val >> 3) << 5));
                }
                nes->ppu_w ^= 1;
                break;
            case 6:
                if ((nes->ppu_mask & 0x18) && !nes->in_vblank) nes->bad_ppu_writes++;
                if (!nes->ppu_w) {
                    nes->ppu_t = (uint16_t)((nes->ppu_t & 0x00FF) | ((uint16_t)(val & 0x3F) << 8));
                } else {
                    nes->ppu_t = (uint16_t)((nes->ppu_t & 0xFF00) | val);
                    nes->ppu_v = nes->ppu_t;
                }
                nes->ppu_w ^= 1;
                break;
            case 7:
                if ((nes->ppu_mask & 0x18) && !nes->in_vblank) {
                    nes->bad_ppu_writes++;
                }
                ppu_write_vram(nes, nes->ppu_v & 0x3FFF, val);
                nes->ppu_v = (uint16_t)((nes->ppu_v + ((nes->ppu_ctrl & 0x04) ? 32 : 1)) & 0x3FFF);
                break;
        }
        return;
    }
    if (addr == 0x4014) {
        if ((nes->ppu_mask & 0x18) && !nes->in_vblank) {
            nes->bad_ppu_writes++;
        }
        uint16_t base = (uint16_t)val << 8;
        for (int i = 0; i < 256; i++) nes->oam[(nes->oam_addr + i) & 0xFF] = cpu_read(nes, (uint16_t)(base + i));
        nes->cycles += 513U + (nes->cycles & 1U);
        nes->oam_dirty = 0;
        nes->oam_last_dma_cyc = nes->cycles;
        return;
    }
    if ((addr >= 0x4000 && addr <= 0x4013) || addr == 0x4015 || addr == 0x4017) {
        nes->apu_writes++;
        return;
    }
    if (addr == 0x4016) {
        nes->pad_strobe = val & 1;
        if (nes->pad_strobe) nes->pad_shift = nes->pad_state;
        return;
    }
    if (addr >= 0x8000 && nes->mapper == 2) {
        /* Authentic 1986 discrete-logic UNROM bus conflict (74HC161 latches val & ROM_byte!) */
        uint8_t bus = val & cpu_read(nes, addr);
        uint32_t nbanks = nes->prg_size / 16384U;
        nes->prg_bank = (uint8_t)(bus % nbanks);
    }
}

static inline void do_adc(NES *nes, uint8_t m) {
    uint16_t sum = (uint16_t)nes->A + m + (nes->P & FLAG_C ? 1 : 0);
    uint8_t r = (uint8_t)sum;
    nes->P = (nes->P & ~(FLAG_C | FLAG_V))
           | (sum > 0xFF ? FLAG_C : 0)
           | (((~(nes->A ^ m) & (nes->A ^ r)) & 0x80) ? FLAG_V : 0);
    nes->A = r;
    set_zn(nes, r);
}

static inline void do_sbc(NES *nes, uint8_t m) { do_adc(nes, m ^ 0xFF); }

static inline void do_cmp(NES *nes, uint8_t reg, uint8_t m) {
    uint16_t d = (uint16_t)reg - m;
    nes->P = (nes->P & ~FLAG_C) | (reg >= m ? FLAG_C : 0);
    set_zn(nes, (uint8_t)d);
}

static inline void do_branch(NES *nes, int cond) {
    int8_t off = (int8_t)cpu_read(nes, nes->PC++);
    nes->cycles += 2;
    if (cond) {
        uint16_t old_pc = nes->PC;
        nes->PC = (uint16_t)(nes->PC + off);
        nes->cycles += ((old_pc ^ nes->PC) & 0xFF00) ? 2 : 1;
    }
}

/* Execute one official 6502 instruction with exact Ricoh 2A03 cycle count! Returns 1 OK, 0 on BRK, -1 on illegal. */
static int cpu_step(NES *nes) {
    uint8_t op = cpu_read(nes, nes->PC++);
    uint16_t a, base;
    uint8_t v, z;

    switch (op) {
        /* LDA */
        case 0xA9: nes->A = cpu_read(nes, nes->PC++); set_zn(nes, nes->A); nes->cycles += 2; break;
        case 0xA5: z = cpu_read(nes, nes->PC++); nes->A = nes->ram[z]; set_zn(nes, nes->A); nes->cycles += 3; break;
        case 0xB5: z = cpu_read(nes, nes->PC++); nes->A = nes->ram[(uint8_t)(z + nes->X)]; set_zn(nes, nes->A); nes->cycles += 4; break;
        case 0xAD: a = read16(nes, nes->PC); nes->PC += 2; nes->A = cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 4; break;
        case 0xBD: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->X; nes->A = cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;
        case 0xB9: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->Y; nes->A = cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;
        case 0xB1: z = cpu_read(nes, nes->PC++); base = read16_zp(nes, z); a = base + nes->Y; nes->A = cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 5 + (((base ^ a) & 0xFF00) ? 1 : 0); break;

        /* LDX */
        case 0xA2: nes->X = cpu_read(nes, nes->PC++); set_zn(nes, nes->X); nes->cycles += 2; break;
        case 0xA6: z = cpu_read(nes, nes->PC++); nes->X = nes->ram[z]; set_zn(nes, nes->X); nes->cycles += 3; break;
        case 0xB6: z = cpu_read(nes, nes->PC++); nes->X = nes->ram[(uint8_t)(z + nes->Y)]; set_zn(nes, nes->X); nes->cycles += 4; break;
        case 0xAE: a = read16(nes, nes->PC); nes->PC += 2; nes->X = cpu_read(nes, a); set_zn(nes, nes->X); nes->cycles += 4; break;
        case 0xBE: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->Y; nes->X = cpu_read(nes, a); set_zn(nes, nes->X); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;

        /* LDY */
        case 0xA0: nes->Y = cpu_read(nes, nes->PC++); set_zn(nes, nes->Y); nes->cycles += 2; break;
        case 0xA4: z = cpu_read(nes, nes->PC++); nes->Y = nes->ram[z]; set_zn(nes, nes->Y); nes->cycles += 3; break;
        case 0xB4: z = cpu_read(nes, nes->PC++); nes->Y = nes->ram[(uint8_t)(z + nes->X)]; set_zn(nes, nes->Y); nes->cycles += 4; break;
        case 0xAC: a = read16(nes, nes->PC); nes->PC += 2; nes->Y = cpu_read(nes, a); set_zn(nes, nes->Y); nes->cycles += 4; break;
        case 0xBC: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->X; nes->Y = cpu_read(nes, a); set_zn(nes, nes->Y); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;

        /* STA / STX / STY */
        case 0x85: z = cpu_read(nes, nes->PC++); nes->ram[z] = nes->A; nes->cycles += 3; break;
        case 0x95: z = cpu_read(nes, nes->PC++); nes->ram[(uint8_t)(z + nes->X)] = nes->A; nes->cycles += 4; break;
        case 0x8D: a = read16(nes, nes->PC); nes->PC += 2; cpu_write(nes, a, nes->A); nes->cycles += 4; break;
        case 0x9D: a = read16(nes, nes->PC) + nes->X; nes->PC += 2; cpu_write(nes, a, nes->A); nes->cycles += 5; break;
        case 0x99: a = read16(nes, nes->PC) + nes->Y; nes->PC += 2; cpu_write(nes, a, nes->A); nes->cycles += 5; break;
        case 0x91: z = cpu_read(nes, nes->PC++); a = read16_zp(nes, z) + nes->Y; cpu_write(nes, a, nes->A); nes->cycles += 6; break;
        case 0x86: z = cpu_read(nes, nes->PC++); nes->ram[z] = nes->X; nes->cycles += 3; break;
        case 0x96: z = cpu_read(nes, nes->PC++); nes->ram[(uint8_t)(z + nes->Y)] = nes->X; nes->cycles += 4; break;
        case 0x8E: a = read16(nes, nes->PC); nes->PC += 2; cpu_write(nes, a, nes->X); nes->cycles += 4; break;
        case 0x84: z = cpu_read(nes, nes->PC++); nes->ram[z] = nes->Y; nes->cycles += 3; break;
        case 0x94: z = cpu_read(nes, nes->PC++); nes->ram[(uint8_t)(z + nes->X)] = nes->Y; nes->cycles += 4; break;
        case 0x8C: a = read16(nes, nes->PC); nes->PC += 2; cpu_write(nes, a, nes->Y); nes->cycles += 4; break;

        /* Transfers */
        case 0xAA: nes->X = nes->A; set_zn(nes, nes->X); nes->cycles += 2; break;
        case 0xA8: nes->Y = nes->A; set_zn(nes, nes->Y); nes->cycles += 2; break;
        case 0x8A: nes->A = nes->X; set_zn(nes, nes->A); nes->cycles += 2; break;
        case 0x98: nes->A = nes->Y; set_zn(nes, nes->A); nes->cycles += 2; break;
        case 0x9A: nes->SP = nes->X; nes->cycles += 2; break;
        case 0xBA: nes->X = nes->SP; set_zn(nes, nes->X); nes->cycles += 2; break;

        /* Stack */
        case 0x48: push8(nes, nes->A); nes->cycles += 3; break;
        case 0x68: nes->A = pull8(nes); set_zn(nes, nes->A); nes->cycles += 4; break;
        case 0x08: push8(nes, nes->P | FLAG_B | FLAG_U); nes->cycles += 3; break;
        case 0x28: nes->P = (pull8(nes) & ~FLAG_B) | FLAG_U; nes->cycles += 4; break;

        /* ADC */
        case 0x69: do_adc(nes, cpu_read(nes, nes->PC++)); nes->cycles += 2; break;
        case 0x65: z = cpu_read(nes, nes->PC++); do_adc(nes, nes->ram[z]); nes->cycles += 3; break;
        case 0x75: z = cpu_read(nes, nes->PC++); do_adc(nes, nes->ram[(uint8_t)(z + nes->X)]); nes->cycles += 4; break;
        case 0x6D: a = read16(nes, nes->PC); nes->PC += 2; do_adc(nes, cpu_read(nes, a)); nes->cycles += 4; break;
        case 0x7D: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->X; do_adc(nes, cpu_read(nes, a)); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;
        case 0x79: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->Y; do_adc(nes, cpu_read(nes, a)); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;
        case 0x71: z = cpu_read(nes, nes->PC++); base = read16_zp(nes, z); a = base + nes->Y; do_adc(nes, cpu_read(nes, a)); nes->cycles += 5 + (((base ^ a) & 0xFF00) ? 1 : 0); break;

        /* SBC */
        case 0xE9: do_sbc(nes, cpu_read(nes, nes->PC++)); nes->cycles += 2; break;
        case 0xE5: z = cpu_read(nes, nes->PC++); do_sbc(nes, nes->ram[z]); nes->cycles += 3; break;
        case 0xF5: z = cpu_read(nes, nes->PC++); do_sbc(nes, nes->ram[(uint8_t)(z + nes->X)]); nes->cycles += 4; break;
        case 0xED: a = read16(nes, nes->PC); nes->PC += 2; do_sbc(nes, cpu_read(nes, a)); nes->cycles += 4; break;
        case 0xFD: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->X; do_sbc(nes, cpu_read(nes, a)); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;
        case 0xF9: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->Y; do_sbc(nes, cpu_read(nes, a)); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;
        case 0xF1: z = cpu_read(nes, nes->PC++); base = read16_zp(nes, z); a = base + nes->Y; do_sbc(nes, cpu_read(nes, a)); nes->cycles += 5 + (((base ^ a) & 0xFF00) ? 1 : 0); break;

        /* AND / ORA / EOR / BIT */
        case 0x29: nes->A &= cpu_read(nes, nes->PC++); set_zn(nes, nes->A); nes->cycles += 2; break;
        case 0x25: nes->A &= nes->ram[cpu_read(nes, nes->PC++)]; set_zn(nes, nes->A); nes->cycles += 3; break;
        case 0x2D: a = read16(nes, nes->PC); nes->PC += 2; nes->A &= cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 4; break;
        case 0x3D: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->X; nes->A &= cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;
        case 0x09: nes->A |= cpu_read(nes, nes->PC++); set_zn(nes, nes->A); nes->cycles += 2; break;
        case 0x05: nes->A |= nes->ram[cpu_read(nes, nes->PC++)]; set_zn(nes, nes->A); nes->cycles += 3; break;
        case 0x0D: a = read16(nes, nes->PC); nes->PC += 2; nes->A |= cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 4; break;
        case 0x1D: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->X; nes->A |= cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;
        case 0x49: nes->A ^= cpu_read(nes, nes->PC++); set_zn(nes, nes->A); nes->cycles += 2; break;
        case 0x45: nes->A ^= nes->ram[cpu_read(nes, nes->PC++)]; set_zn(nes, nes->A); nes->cycles += 3; break;
        case 0x4D: a = read16(nes, nes->PC); nes->PC += 2; nes->A ^= cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 4; break;
        case 0x5D: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->X; nes->A ^= cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;
        case 0x24: v = nes->ram[cpu_read(nes, nes->PC++)]; nes->P = (nes->P & ~(FLAG_Z|FLAG_V|FLAG_N)) | ((nes->A & v) == 0 ? FLAG_Z : 0) | (v & (FLAG_V|FLAG_N)); nes->cycles += 3; break;
        case 0x2C: a = read16(nes, nes->PC); nes->PC += 2; v = cpu_read(nes, a); nes->P = (nes->P & ~(FLAG_Z|FLAG_V|FLAG_N)) | ((nes->A & v) == 0 ? FLAG_Z : 0) | (v & (FLAG_V|FLAG_N)); nes->cycles += 4; break;

        /* CMP / CPX / CPY */
        case 0xC9: do_cmp(nes, nes->A, cpu_read(nes, nes->PC++)); nes->cycles += 2; break;
        case 0xC5: do_cmp(nes, nes->A, nes->ram[cpu_read(nes, nes->PC++)]); nes->cycles += 3; break;
        case 0xCD: a = read16(nes, nes->PC); nes->PC += 2; do_cmp(nes, nes->A, cpu_read(nes, a)); nes->cycles += 4; break;
        case 0xD9: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->Y; do_cmp(nes, nes->A, cpu_read(nes, a)); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;
        case 0xE0: do_cmp(nes, nes->X, cpu_read(nes, nes->PC++)); nes->cycles += 2; break;
        case 0xE4: do_cmp(nes, nes->X, nes->ram[cpu_read(nes, nes->PC++)]); nes->cycles += 3; break;
        case 0xC0: do_cmp(nes, nes->Y, cpu_read(nes, nes->PC++)); nes->cycles += 2; break;
        case 0xC4: do_cmp(nes, nes->Y, nes->ram[cpu_read(nes, nes->PC++)]); nes->cycles += 3; break;

        /* INC / DEC / INX / DEX / INY / DEY */
        case 0xE6: z = cpu_read(nes, nes->PC++); nes->ram[z]++; set_zn(nes, nes->ram[z]); nes->cycles += 5; break;
        case 0xF6: z = cpu_read(nes, nes->PC++); v = ++nes->ram[(uint8_t)(z + nes->X)]; set_zn(nes, v); nes->cycles += 6; break;
        case 0xEE: a = read16(nes, nes->PC); nes->PC += 2; v = cpu_read(nes, a) + 1; cpu_write(nes, a, v); set_zn(nes, v); nes->cycles += 6; break;
        case 0xC6: z = cpu_read(nes, nes->PC++); nes->ram[z]--; set_zn(nes, nes->ram[z]); nes->cycles += 5; break;
        case 0xCE: a = read16(nes, nes->PC); nes->PC += 2; v = cpu_read(nes, a) - 1; cpu_write(nes, a, v); set_zn(nes, v); nes->cycles += 6; break;
        case 0xE8: nes->X++; set_zn(nes, nes->X); nes->cycles += 2; break;
        case 0xCA: nes->X--; set_zn(nes, nes->X); nes->cycles += 2; break;
        case 0xC8: nes->Y++; set_zn(nes, nes->Y); nes->cycles += 2; break;
        case 0x88: nes->Y--; set_zn(nes, nes->Y); nes->cycles += 2; break;

        /* Shifts & Rotates */
        case 0x0A: nes->P = (nes->P & ~FLAG_C) | ((nes->A >> 7) & 1); nes->A <<= 1; set_zn(nes, nes->A); nes->cycles += 2; break;
        case 0x06: z = cpu_read(nes, nes->PC++); nes->P = (nes->P & ~FLAG_C) | ((nes->ram[z] >> 7) & 1); nes->ram[z] <<= 1; set_zn(nes, nes->ram[z]); nes->cycles += 5; break;
        case 0x4A: nes->P = (nes->P & ~FLAG_C) | (nes->A & 1); nes->A >>= 1; set_zn(nes, nes->A); nes->cycles += 2; break;
        case 0x46: z = cpu_read(nes, nes->PC++); nes->P = (nes->P & ~FLAG_C) | (nes->ram[z] & 1); nes->ram[z] >>= 1; set_zn(nes, nes->ram[z]); nes->cycles += 5; break;
        case 0x2A: v = (nes->P & FLAG_C) ? 1 : 0; nes->P = (nes->P & ~FLAG_C) | ((nes->A >> 7) & 1); nes->A = (nes->A << 1) | v; set_zn(nes, nes->A); nes->cycles += 2; break;
        case 0x26: z = cpu_read(nes, nes->PC++); v = (nes->P & FLAG_C) ? 1 : 0; nes->P = (nes->P & ~FLAG_C) | ((nes->ram[z] >> 7) & 1); nes->ram[z] = (nes->ram[z] << 1) | v; set_zn(nes, nes->ram[z]); nes->cycles += 5; break;
        case 0x6A: v = (nes->P & FLAG_C) ? 0x80 : 0; nes->P = (nes->P & ~FLAG_C) | (nes->A & 1); nes->A = (nes->A >> 1) | v; set_zn(nes, nes->A); nes->cycles += 2; break;
        case 0x66: z = cpu_read(nes, nes->PC++); v = (nes->P & FLAG_C) ? 0x80 : 0; nes->P = (nes->P & ~FLAG_C) | (nes->ram[z] & 1); nes->ram[z] = (nes->ram[z] >> 1) | v; set_zn(nes, nes->ram[z]); nes->cycles += 5; break;

        /* Branches */
        case 0x10: do_branch(nes, !(nes->P & FLAG_N)); break;
        case 0x30: do_branch(nes,  (nes->P & FLAG_N)); break;
        case 0x50: do_branch(nes, !(nes->P & FLAG_V)); break;
        case 0x70: do_branch(nes,  (nes->P & FLAG_V)); break;
        case 0x90: do_branch(nes, !(nes->P & FLAG_C)); break;
        case 0xB0: do_branch(nes,  (nes->P & FLAG_C)); break;
        case 0xD0: do_branch(nes, !(nes->P & FLAG_Z)); break;
        case 0xF0: do_branch(nes,  (nes->P & FLAG_Z)); break;

        /* Jumps & Calls */
        case 0x4C: nes->PC = read16(nes, nes->PC); nes->cycles += 3; break;
        case 0x6C: {
            a = read16(nes, nes->PC);
            /* Authentic 6502 page-wrap indirect JMP bug preserved! */
            uint16_t hi_a = (a & 0xFF00) | ((a + 1) & 0x00FF);
            nes->PC = cpu_read(nes, a) | ((uint16_t)cpu_read(nes, hi_a) << 8);
            nes->cycles += 5;
            break;
        }
        case 0x20: {
            a = read16(nes, nes->PC);
            uint16_t ret = (uint16_t)(nes->PC + 1);
            push8(nes, (uint8_t)(ret >> 8));
            push8(nes, (uint8_t)(ret & 0xFF));
            nes->PC = a;
            nes->cycles += 6;
            break;
        }
        case 0x60: {
            uint8_t lo = pull8(nes);
            uint8_t hi = pull8(nes);
            nes->PC = (uint16_t)((((uint16_t)hi << 8) | lo) + 1);
            nes->cycles += 6;
            break;
        }
        case 0x40: {
            nes->P = (pull8(nes) & ~FLAG_B) | FLAG_U;
            uint8_t lo = pull8(nes);
            uint8_t hi = pull8(nes);
            nes->PC = ((uint16_t)hi << 8) | lo;
            nes->cycles += 6;
            break;
        }

        /* Flags & Misc */
        case 0x18: nes->P &= ~FLAG_C; nes->cycles += 2; break;
        case 0x38: nes->P |=  FLAG_C; nes->cycles += 2; break;
        case 0x58: nes->P &= ~FLAG_I; nes->cycles += 2; break;
        case 0x78: nes->P |=  FLAG_I; nes->cycles += 2; break;
        case 0xB8: nes->P &= ~FLAG_V; nes->cycles += 2; break;
        case 0xD8: nes->P &= ~FLAG_D; nes->cycles += 2; break;
        case 0xF8: nes->P |=  FLAG_D; nes->cycles += 2; break;
        case 0xEA: nes->cycles += 2; break; /* NOP */
        case 0x00:
            fprintf(stderr, "UNEXPECTED 6502 BRK ($00) at PC=$%04X\n", (unsigned)(nes->PC - 1));
            return 0;
        default:
            fprintf(stderr, "ILLEGAL 6502 OPCODE $%02X at PC=$%04X\n", op, (unsigned)(nes->PC - 1));
            return -1;
    }
    return 1;
}

/* Render authentic NES 2C02 PPU 256x240 frame with nametable-aware scroll, $2001 masks, BG priority & 8-sprites/scanline! */
static int dump_ppu_ppm(NES *nes, const char *path) {
    uint8_t fb[240][256][3];
    uint8_t bg_opaque[240][256];
    memset(bg_opaque, 0, sizeof(bg_opaque));

    uint8_t bg_idx = nes->palette[0] & 0x3F;
    uint8_t gray_mask = (nes->ppu_mask & 0x01) ? 0x30 : 0x3F;
    int show_bg = (nes->ppu_mask & 0x08) != 0;
    int show_sp = (nes->ppu_mask & 0x10) != 0;
    int bg_left8 = (nes->ppu_mask & 0x02) != 0;
    int sp_left8 = (nes->ppu_mask & 0x04) != 0;
    uint8_t base_nt_x = (uint8_t)((nes->ppu_t >> 10) & 1);
    uint8_t base_nt_y = (uint8_t)((nes->ppu_t >> 11) & 1);
    int scroll_x = ((nes->ppu_t & 0x1F) << 3) | (nes->ppu_x & 7);
    int scroll_y = (((nes->ppu_t >> 5) & 0x1F) << 3) | ((nes->ppu_t >> 12) & 7);

    for (int y = 0; y < 240; y++) {
        int raw_y = y + scroll_y;
        uint8_t nt_y = base_nt_y;
        if (raw_y >= 240) {
            raw_y -= 240;
            nt_y ^= 1;
        }
        int ty = raw_y >> 3;
        for (int x = 0; x < 256; x++) {
            uint8_t ci = bg_idx & gray_mask;
            if (show_bg && (bg_left8 || x >= 8)) {
                int raw_x = x + scroll_x;
                uint8_t nt_x = base_nt_x;
                if (raw_x >= 256) {
                    raw_x -= 256;
                    nt_x ^= 1;
                }
                int tx = raw_x >> 3;
                uint16_t nt_base = (uint16_t)(0x2000 + ((nt_y << 1) | nt_x) * 0x0400);
                uint8_t tile = ppu_read_vram(nes, (uint16_t)(nt_base + ty * 32 + tx));
                uint8_t attr = ppu_read_vram(nes, (uint16_t)(nt_base + 0x3C0 + (ty >> 2) * 8 + (tx >> 2)));
                int shift = ((ty & 2) << 1) | (tx & 2);
                uint8_t pal_id = (attr >> shift) & 3;
                uint16_t pat = (uint16_t)((nes->ppu_ctrl & 0x10 ? 0x1000 : 0x0000) + tile * 16 + (raw_y & 7));
                uint8_t lo = nes->chr[pat];
                uint8_t hi = nes->chr[pat + 8];
                int bit = 7 - (raw_x & 7);
                uint8_t px = (uint8_t)(((lo >> bit) & 1) | (((hi >> bit) & 1) << 1));
                if (px != 0) {
                    ci = (nes->palette[pal_id * 4 + px] & 0x3F) & gray_mask;
                    bg_opaque[y][x] = 1;
                }
            }
            fb[y][x][0] = NES_PAL[ci][0];
            fb[y][x][1] = NES_PAL[ci][1];
            fb[y][x][2] = NES_PAL[ci][2];
        }
    }

    /* Authentic 2C02 Sprite Evaluation: first 8 in-range sprites per scanline (OAM 0..63), lower index wins priority! */
    if (show_sp) {
        int sp_h = (nes->ppu_ctrl & 0x20) ? 16 : 8;
        for (int y = 0; y < 240; y++) {
            int line_sp[8];
            int found = 0;
            for (int s = 0; s < 64; s++) {
                int sy = (int)nes->oam[s * 4 + 0] + 1;
                if (y >= sy && y < sy + sp_h && sy < 240) {
                    if (found < 8) {
                        line_sp[found++] = s;
                    } else {
                        break;
                    }
                }
            }
            /* Authentic 2C02 front-to-back priority: lowest-OAM opaque sprite wins pixel BEFORE BG priority test! */
            uint8_t sp_claimed[256];
            memset(sp_claimed, 0, sizeof(sp_claimed));
            for (int k = 0; k < found; k++) {
                int s = line_sp[k];
                int sy = (int)nes->oam[s * 4 + 0] + 1;
                uint8_t tile = nes->oam[s * 4 + 1];
                uint8_t attr = nes->oam[s * 4 + 2];
                int sx = (int)nes->oam[s * 4 + 3];
                uint8_t pal_id = attr & 3;
                int behind_bg = (attr & 0x20) != 0;
                int dy = y - sy;
                int row_y = (attr & 0x80) ? (sp_h - 1 - dy) : dy;
                uint16_t pat;
                if (sp_h == 16) {
                    uint16_t tbl = (tile & 1) ? 0x1000 : 0x0000;
                    uint8_t tid = (uint8_t)((tile & 0xFE) + (row_y >= 8 ? 1 : 0));
                    pat = (uint16_t)(tbl + tid * 16 + (row_y & 7));
                } else {
                    pat = (uint16_t)((nes->ppu_ctrl & 0x08 ? 0x1000 : 0x0000) + tile * 16 + row_y);
                }
                uint8_t lo = nes->chr[pat], hi = nes->chr[pat + 8];
                for (int dx = 0; dx < 8; dx++) {
                    int px_x = sx + dx;
                    if (px_x < 0 || px_x >= 256) continue;
                    if (!sp_left8 && px_x < 8) continue;
                    if (sp_claimed[px_x]) continue;
                    int bit = (attr & 0x40) ? dx : (7 - dx);
                    uint8_t px = (uint8_t)(((lo >> bit) & 1) | (((hi >> bit) & 1) << 1));
                    if (px == 0) continue;
                    sp_claimed[px_x] = 1;
                    if (behind_bg && bg_opaque[y][px_x]) continue;
                    uint8_t ci = (nes->palette[16 + pal_id * 4 + px] & 0x3F) & gray_mask;
                    fb[y][px_x][0] = NES_PAL[ci][0];
                    fb[y][px_x][1] = NES_PAL[ci][1];
                    fb[y][px_x][2] = NES_PAL[ci][2];
                }
            }
        }
    }

    /* Authentic 2C02 RGB Color Emphasis bits ($2001 bits 5..7; all-3 set $E0 attenuates all channels!) */
    if (nes->ppu_mask & 0xE0) {
        int emp_r = (nes->ppu_mask & 0x20) ? 1 : 0;
        int emp_g = (nes->ppu_mask & 0x40) ? 1 : 0;
        int emp_b = (nes->ppu_mask & 0x80) ? 1 : 0;
        int all3 = emp_r && emp_g && emp_b;
        for (int y = 0; y < 240; y++) {
            for (int x = 0; x < 256; x++) {
                if (all3 || !emp_r) fb[y][x][0] = (uint8_t)((fb[y][x][0] * 3) >> 2);
                if (all3 || !emp_g) fb[y][x][1] = (uint8_t)((fb[y][x][1] * 3) >> 2);
                if (all3 || !emp_b) fb[y][x][2] = (uint8_t)((fb[y][x][2] * 3) >> 2);
            }
        }
    }

    FILE *f = fopen(path, "wb");
    if (!f) { perror("open ppm"); return -1; }
    if (fprintf(f, "P6\n256 240\n255\n") < 0 || fwrite(fb, 1, sizeof(fb), f) != sizeof(fb) || fclose(f) != 0) {
        fprintf(stderr, "Failed writing PPM: %s\n", path);
        return -1;
    }
    return 0;
}

static int dump_raw_bin(const char *path, const uint8_t *buf, size_t n) {
    FILE *bf = fopen(path, "wb");
    if (!bf) { perror("open bin"); return -1; }
    if (fwrite(buf, 1, n, bf) != n || fclose(bf) != 0) {
        fprintf(stderr, "Failed writing bin: %s\n", path);
        return -1;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <rom.nes> <out_prefix> [num_screens | playtest | record N]\n", argv[0]);
        return 1;
    }
    int playtest = (argc >= 4 && strcmp(argv[3], "playtest") == 0);
    int record = (argc >= 4 && strcmp(argv[3], "record") == 0);
    int max_screens = playtest ? 4 : (record ? ((argc >= 5) ? atoi(argv[4]) : 4) : ((argc >= 4) ? atoi(argv[3]) : 4));
    if (max_screens < 1 || max_screens > 200) {
        fprintf(stderr, "Invalid screen count: %d\n", max_screens);
        return 1;
    }

    NES nes;
    memset(&nes, 0, sizeof(nes));
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("open rom"); return 1; }

    int exit_code = 1;
    uint8_t hdr[16];
    if (fread(hdr, 1, 16, f) != 16 || memcmp(hdr, "NES\x1a", 4) != 0) {
        fprintf(stderr, "Invalid iNES 1.0 header!\n");
        goto cleanup;
    }
    uint8_t prg_banks = hdr[4];
    uint8_t chr_banks = hdr[5];
    uint8_t has_trainer = (hdr[6] & 0x04) != 0;
    nes.mapper = ((hdr[6] >> 4) & 0x0F) | (hdr[7] & 0xF0);
    nes.v_mirror = hdr[6] & 1;

    if (has_trainer) {
        fprintf(stderr, "Unsupported iNES trainer flag!\n");
        goto cleanup;
    }
    if (prg_banks == 0 || chr_banks > 1) {
        fprintf(stderr, "Invalid iNES bank counts: PRG=%u CHR=%u\n", prg_banks, chr_banks);
        goto cleanup;
    }
    if (nes.mapper == 0) {
        if (prg_banks != 1 && prg_banks != 2) {
            fprintf(stderr, "Unsupported NROM PRG bank count: %u\n", prg_banks);
            goto cleanup;
        }
    } else if (nes.mapper == 2) {
        if (prg_banks < 2 || prg_banks > 16 || (prg_banks & (prg_banks - 1)) != 0) {
            fprintf(stderr, "Unsupported UNROM PRG bank count: %u\n", prg_banks);
            goto cleanup;
        }
    } else {
        fprintf(stderr, "Unsupported iNES mapper: %u (supported: 0 NROM, 2 UNROM)\n", nes.mapper);
        goto cleanup;
    }

    nes.prg_size = (uint32_t)prg_banks * 16384U;
    nes.chr_is_ram = (chr_banks == 0) ? 1 : 0;
    nes.prg = (uint8_t *)malloc(nes.prg_size);
    if (!nes.prg) {
        fprintf(stderr, "Out of memory allocating %u bytes for PRG-ROM\n", nes.prg_size);
        goto cleanup;
    }
    if (fread(nes.prg, 1, nes.prg_size, f) != nes.prg_size) {
        fprintf(stderr, "PRG read error (truncated ROM)\n");
        goto cleanup;
    }
    if (chr_banks > 0) {
        if (fread(nes.chr, 1, 8192, f) != 8192) {
            fprintf(stderr, "CHR read error (truncated ROM)\n");
            goto cleanup;
        }
    }
    fclose(f);
    f = NULL;

    /* Authentic 1985 NES-001 Cold-Boot Power-On State: non-zero DRAM/SRAM garbage + unknown UNROM latch! */
    for (size_t i = 0; i < sizeof(nes.ram); i++) nes.ram[i] = (uint8_t)(0xA5U ^ (i * 37U));
    for (size_t i = 0; i < sizeof(nes.oam); i++) nes.oam[i] = (uint8_t)(0x5AU ^ (i * 19U));
    for (size_t i = 0; i < sizeof(nes.vram); i++) nes.vram[i] = (uint8_t)(0xCCU ^ (i * 13U));
    for (size_t i = 0; i < sizeof(nes.palette); i++) nes.palette[i] = (uint8_t)((i * 7U + 3U) & 0x3FU);
    if (nes.chr_is_ram) {
        for (size_t i = 0; i < sizeof(nes.chr); i++) nes.chr[i] = (uint8_t)(0x55U ^ (i * 29U));
    }
    if (nes.mapper == 2) {
        nes.prg_bank = (uint8_t)((prg_banks - 1U) & 7U);
    }
    nes.oam_dirty = 1;

    /* Authentic 6502 Power-On Reset */
    nes.SP = 0xFD;
    nes.min_sp = 0xFD;
    nes.P = FLAG_I | FLAG_U;
    nes.PC = read16(&nes, 0xFFFC);

    printf("{\"rom_prg_kb\": %u, \"rom_chr_kb\": %u, \"chr_is_ram\": %s, \"mapper\": %u, \"reset_vec\": \"0x%04X\", \"screens\": [\n",
           nes.prg_size / 1024U, (unsigned)chr_banks * 8U, nes.chr_is_ram ? "true" : "false", nes.mapper, nes.PC);

    /* Authentic NTSC VBlank scheduling: 29,780 / 29,781 cycles/frame; $2002.7 auto-clears ~2,273 cycles later at pre-render! */
    uint64_t next_vblank = 29780ULL;
    uint64_t vblank_clear_at = 0ULL;
    uint64_t frame_num = 0ULL;
    uint8_t last_seen_gen = 0;
    uint8_t last_seen_raw = 0;
    uint8_t prev_telem_start = 0;
    int booted = 0;
    uint64_t gen_start_cyc = 0;
    int first_out = 1;
    uint64_t max_cycles = (uint64_t)(max_screens + 1) * 25000000ULL + 5000000ULL;
    uint8_t pt_min_y = 255, pt_max_x = 0;
    uint8_t pt_boss_min_y = 255;
    int pt_boss_saw_leap = 0, pt_boss_landed_shake = 0, pt_boss_spawned_ember = 0;
    int pt_boss_stage_frames = 0;
    int pt_frames = 0, title_vbl = 0, title_dumped = 0;
    int prev_in_title = 0, saw_title_exit = 0;
    uint8_t start_pl_frame = 0;
    int rec_vbl = 0, rec_frame = 0, rec_screen_vbl = 0;
    uint64_t last_inf_cycles = 0;
    int target_screens = record ? (max_screens + 1) : max_screens;
    char pending_raw_path[512] = "";
    int halted_err = 0;

    while (nes.cycles < max_cycles && nes.screen_count < target_screens) {
        /* Authentic NTSC pre-render scanline clears VBlank ($2002.7) ~2,273 CPU cycles after VBlank NMI start! */
        if (vblank_clear_at != 0ULL && nes.cycles >= vblank_clear_at) {
            nes.ppu_status &= ~0x80;
            nes.in_vblank = 0;
            vblank_clear_at = 0ULL;
        }
        /* Authentic NTSC VBlank start every 29,780.5 CPU cycles (+ hardware NMI dispatch if $2000.7 set!) */
        if (nes.cycles >= next_vblank) {
            nes.ppu_status |= 0x80;
            nes.in_vblank = 1;
            vblank_clear_at = next_vblank + 2273ULL;
            frame_num++;
            next_vblank += (frame_num & 1ULL) ? 29781ULL : 29780ULL;
            if (nes.ppu_ctrl & 0x80) {
                cpu_nmi(&nes);
            }
            if (!booted) {
                continue;
            }
            int on_title = (nes.ram[0x079E] == 1);

            if (on_title) {
                title_vbl++;
                if (!title_dumped && title_vbl == 4) {
                    char tp[512];
                    snprintf(tp, sizeof(tp), "%s_title.ppm", argv[2]);
                    if (dump_ppu_ppm(&nes, tp) != 0) { halted_err = 1; break; }
                    title_dumped = 1;
                }
                if (record) {
                    if (title_vbl == 42 || title_vbl == 78) nes.pad_state = 0x04;      /* SELECT */
                    else if (title_vbl >= 114) nes.pad_state = 0x08;                   /* START */
                    else nes.pad_state = 0x00;

                    rec_vbl++;
                    if (rec_vbl % 3 == 1) {
                        char ppm_path[512];
                        snprintf(ppm_path, sizeof(ppm_path), "%s_f%04d.ppm", argv[2], rec_frame);
                        if (dump_ppu_ppm(&nes, ppm_path) != 0) { halted_err = 1; break; }
                        uint64_t inf_cyc = (nes.ram[0xFD] == 1 && gen_start_cyc > 0) ? (nes.cycles - gen_start_cyc) : 0;
                        if (!first_out) printf(",\n");
                        first_out = 0;
                        printf("  {\"frame\": %d, \"phase\": \"title\", \"screen\": 0, \"bg_infer\": %u, \"next_ready\": %u, \"inf_cycles\": %llu, \"last_inf_cycles\": %llu, \"pl_x\": %u, \"pl_y\": %u, \"apu_writes\": %u, \"mode\": %u, \"score\": 0, \"coins\": 0, \"fx\": 0, \"boss\": 0, \"boss_hp\": 0, \"ppm\": \"%s\"}",
                               rec_frame, nes.ram[0xFD], nes.ram[0xF7],
                               (unsigned long long)inf_cyc, (unsigned long long)last_inf_cycles,
                               nes.ram[0x90], nes.ram[0x91], nes.apu_writes, nes.ram[0x078C], ppm_path);
                        rec_frame++;
                    }
                } else {
                    nes.pad_state = (title_vbl >= 5) ? 0x08 : 0x00;
                }
            } else if (playtest && nes.screen_count >= 1) {
                if (nes.screen_count == 1) {
                    pt_frames++;
                    uint8_t px = nes.ram[0x90], py = nes.ram[0x91];
                    if (py < pt_min_y) pt_min_y = py;
                    if (px > pt_max_x) pt_max_x = px;
                    /* Authentic NES controls: Hold Right ($80) + B Sprint ($02), pulse A Jump ($01) every 22 frames! */
                    nes.pad_state = (pt_frames % 22 == 5) ? 0x83 : 0x82;
                } else if (nes.screen_count == 2) {
                    /* Advance quickly to Stage #3 via START (Pause/Overlay) -> B (Next Stage!) */
                    uint8_t want = nes.ram[0x07C8] ? 0x02 : 0x08;
                    nes.pad_state = (nes.pad_state == want) ? 0x00 : want;
                } else if (nes.screen_count == 3) {
                    /* Observe Stage #3 Mecha-King Shroom / Storm-Wyvern boss cycle for 130 frames (~2.2s) before advancing! */
                    pt_boss_stage_frames++;
                    uint8_t btype = nes.ram[0x07A5];
                    uint8_t bhp = nes.ram[0x07A6];
                    uint8_t by = nes.ram[0x07A8];
                    uint8_t sh = nes.ram[0x07B0];
                    uint8_t pr = nes.ram[0x07AC];
                    if (bhp > 0) {
                        if (by < pt_boss_min_y) pt_boss_min_y = by;
                        if (btype == 1 && by < 180) pt_boss_saw_leap = 1;
                        if (btype == 1 && pt_boss_saw_leap && by == 191 && sh > 0) pt_boss_landed_shake = 1;
                        if (pr > 0) pt_boss_spawned_ember = 1;
                    }
                    if (pt_boss_stage_frames >= 130) {
                        uint8_t want = nes.ram[0x07C8] ? 0x02 : 0x08;
                        nes.pad_state = (nes.pad_state == want) ? 0x00 : want;
                    } else {
                        nes.pad_state = 0x00;
                    }
                }
            } else if (record && nes.screen_count >= 1) {
                rec_vbl++;
                int in_infer = (nes.ram[0xFD] == 1);
                uint8_t px = nes.ram[0x90], py = nes.ram[0x91], grnd = nes.ram[0x93];
                uint8_t mode = nes.ram[0x9B];
                rec_screen_vbl++;
                if (nes.screen_count == max_screens && rec_screen_vbl == 4) {
                    nes.pad_state = 0x04;
                } else if (mode == 1) {
                    nes.pad_state = 0x00;
                } else {
                    int col = (px + 8) >> 4;
                    int foot_r = (py + 1) >> 4;
                    int obstacle_1 = 0, pit_ahead = 0, enemy_near = 0, q_above = 0;
                    if (col + 1 < 16 && foot_r >= 2 && foot_r <= 13) {
                        uint8_t t1 = nes.ram[0x0100 + (foot_r - 1) * 16 + (col + 1)];
                        uint8_t t2 = (foot_r >= 3) ? nes.ram[0x0100 + (foot_r - 2) * 16 + (col + 1)] : 0;
                        if ((t1 >= 1 && t1 <= 8) || (t2 >= 5 && t2 <= 8)) obstacle_1 = 1;
                    }
                    if (col + 1 < 16) {
                        uint8_t g12 = nes.ram[0x0100 + 12 * 16 + (col + 1)];
                        uint8_t g13 = nes.ram[0x0100 + 13 * 16 + (col + 1)];
                        if (g12 == 0 && g13 == 0) pit_ahead = 1;
                    }
                    if (nes.ram[0x0790] == 1) {
                        int dx = (int)nes.ram[0x0791] - (int)px;
                        if (dx >= 12 && dx <= 40) enemy_near = 1;
                    }
                    if (nes.ram[0x07A6] > 0 && nes.ram[0x07A5] == 1) {
                        int dx = (int)nes.ram[0x07A7] - (int)px;
                        if (dx >= 10 && dx <= 44) enemy_near = 1;
                    }
                    if (nes.ram[0x07AC] == 1) {
                        int dx = (int)nes.ram[0x07AD] - (int)px;
                        if (dx >= 8 && dx <= 34) enemy_near = 1;
                    }
                    for (int rr = 6; rr <= 10; rr++) {
                        uint8_t tc = nes.ram[0x0100 + rr * 16 + col];
                        if (tc == 3 || tc == 9) { q_above = 1; break; }
                    }
                    if (nes.ram[0x07C5] >= 1) {
                        nes.pad_state = (nes.ram[0x07C6] < 95 && (rec_vbl & 1)) ? 0x08 : 0x00;
                    } else if (rec_screen_vbl <= 6) {
                        nes.pad_state = 0x00;
                    } else if (obstacle_1 && grnd && px < 224) {
                        nes.pad_state = 0x01; /* crisp vertical A-button launch before pipe/step */
                    } else if (obstacle_1 && py > 144 && px < 224) {
                        nes.pad_state = 0x00;
                    } else if ((pit_ahead || enemy_near || q_above) && grnd && px < 224) {
                        nes.pad_state = 0x83; /* B-sprint running A-button jump */
                    } else {
                        nes.pad_state = 0x82; /* B-sprint smoothly under Storm-Wyvern & across stage */
                    }
                }
                if (rec_vbl % 3 == 1) {
                    char ppm_path[512];
                    snprintf(ppm_path, sizeof(ppm_path), "%s_f%04d.ppm", argv[2], rec_frame);
                    if (dump_ppu_ppm(&nes, ppm_path) != 0) { halted_err = 1; break; }
                    uint64_t inf_cyc = in_infer && gen_start_cyc > 0 ? (nes.cycles - gen_start_cyc) : 0;
                    int score = (int)nes.ram[0x078A] * 10000 + (int)nes.ram[0x078B] * 100;
                    if (!first_out) printf(",\n");
                    first_out = 0;
                    printf("  {\"frame\": %d, \"phase\": \"play\", \"screen\": %d, \"bg_infer\": %u, \"next_ready\": %u, \"inf_cycles\": %llu, \"last_inf_cycles\": %llu, \"pl_x\": %u, \"pl_y\": %u, \"apu_writes\": %u, \"mode\": %u, \"score\": %d, \"coins\": %u, \"fx\": %u, \"boss\": %u, \"boss_hp\": %u, \"ppm\": \"%s\"}",
                           rec_frame, nes.screen_count, in_infer ? 1U : 0U, nes.ram[0xF7],
                           (unsigned long long)inf_cyc, (unsigned long long)last_inf_cycles,
                           px, py, nes.apu_writes, mode, score, nes.ram[0x9D],
                           nes.ram[0x07A1], nes.ram[0x07A5], nes.ram[0x07A6], ppm_path);
                    rec_frame++;
                }
            } else if (!playtest && !record && nes.screen_count >= 1) {
                /* Batch parity mode: open Pause/NN Overlay via START ($08), then press B ($02) to advance immediately on NT0! */
                uint8_t want = nes.ram[0x07C8] ? 0x02 : 0x08;
                nes.pad_state = (nes.pad_state == want) ? 0x00 : want;
            }
        }

        int st = cpu_step(&nes);
        if (st <= 0) {
            halted_err = 1;
            break;
        }
        /* Wait until ROM RESET completes cold-boot RAM init & enables VBlank NMI ($2000.7) before observing telemetry! */
        if (!booted) {
            if (nes.ppu_ctrl & 0x80) {
                booted = 1;
                last_seen_gen = nes.ram[0xFE];
                last_seen_raw = nes.ram[0xFC];
                prev_telem_start = nes.ram[0xFD];
                prev_in_title = (nes.ram[0x079E] == 1);
            }
            continue;
        }
        if (!saw_title_exit) {
            int cur_in_title = (nes.ram[0x079E] == 1);
            if (prev_in_title && !cur_in_title) {
                start_pl_frame = nes.ram[0x97];
                saw_title_exit = 1;
            }
            prev_in_title = cur_in_title;
        }

        /* Track exact start (0->1) and finish (1->0) of preemptive background neural inference ($00FD) */
        uint8_t cur_ts = nes.ram[0xFD];
        if (cur_ts == 1 && prev_telem_start == 0) {
            gen_start_cyc = nes.cycles;
        } else if (cur_ts == 0 && prev_telem_start == 1 && gen_start_cyc > 0) {
            last_inf_cycles = nes.cycles - gen_start_cyc;
            gen_start_cyc = 0;
        }
        prev_telem_start = cur_ts;

        /* Detect raw pre-guardrail argmax ready (RAM $00FC increments right before REPAIR_COMPLETE_6502!) */
        if (nes.ram[0xFC] != last_seen_raw) {
            last_seen_raw = nes.ram[0xFC];
            if (!playtest && !record) {
                snprintf(pending_raw_path, sizeof(pending_raw_path), "%s_raw_%02d.bin", argv[2], nes.screen_count);
                if (dump_raw_bin(pending_raw_path, &nes.ram[0x0300], 224) != 0) { halted_err = 1; break; }
            }
        }

        /* Detect finished 1-VBlank AI stage flip (RAM $00FE increments after LIVE_MAP + PPU upload) */
        if (nes.ram[0xFE] != last_seen_gen) {
            uint64_t elapsed = (last_inf_cycles > 0) ? last_inf_cycles : ((gen_start_cyc > 0) ? (nes.cycles - gen_start_cyc) : 0ULL);
            double sec_6502 = (double)elapsed / 1789773.0;
            last_seen_gen = nes.ram[0xFE];
            rec_screen_vbl = 0;

            if (!playtest && !record) {
                char ppm_path[512];
                snprintf(ppm_path, sizeof(ppm_path), "%s_screen_%02d.ppm", argv[2], nes.screen_count);
                if (dump_ppu_ppm(&nes, ppm_path) != 0) { halted_err = 1; break; }

                char bin_path[512];
                snprintf(bin_path, sizeof(bin_path), "%s_tiles_%02d.bin", argv[2], nes.screen_count);
                if (dump_raw_bin(bin_path, &nes.ram[0x0100], 224) != 0) { halted_err = 1; break; }

                if (!first_out) printf(",\n");
                first_out = 0;
                printf("  {\"screen\": %d, \"cycles\": %llu, \"sec_1_79mhz\": %.4f, \"frames_60hz\": %.1f, \"apu_writes\": %u, \"bad_ppu_writes\": %u, \"bad_oam_enables\": %u, \"min_sp\": \"0x%02X\", \"start_pl_frame\": %u, \"z_hex\": \"%02X%02X%02X%02X%02X%02X%02X%02X%02X%02X%02X%02X%02X%02X%02X%02X\", \"ppm\": \"%s\", \"raw_tiles_bin\": \"%s\", \"tiles_bin\": \"%s\"}",
                       nes.screen_count, (unsigned long long)elapsed, sec_6502, sec_6502 * 60.0, nes.apu_writes, nes.bad_ppu_writes, nes.bad_oam_enables, nes.min_sp, (unsigned)start_pl_frame,
                       nes.ram[0x07B4], nes.ram[0x07B5], nes.ram[0x07B6], nes.ram[0x07B7],
                       nes.ram[0x07B8], nes.ram[0x07B9], nes.ram[0x07BA], nes.ram[0x07BB],
                       nes.ram[0x07BC], nes.ram[0x07BD], nes.ram[0x07BE], nes.ram[0x07BF],
                       nes.ram[0x07C0], nes.ram[0x07C1], nes.ram[0x07C2], nes.ram[0x07C3],
                       ppm_path, pending_raw_path, bin_path);
            }
            nes.screen_count++;
            nes.pad_state = (playtest && nes.screen_count == 1) ? 0x80 : 0x00;
        }
    }

    if (playtest) {
        int score = (int)nes.ram[0x078A] * 10000 + (int)nes.ram[0x078B] * 100;
        char chr_path[512];
        snprintf(chr_path, sizeof(chr_path), "%s_chr.bin", argv[2]);
        if (dump_raw_bin(chr_path, nes.chr, 8192) != 0) halted_err = 1;
        printf("  {\"playtest\": true, \"screens_reached\": %d, \"frames_played\": %d, \"giovanni_min_y\": %u, \"giovanni_max_x\": %u, \"boss_min_y\": %u, \"boss_saw_leap\": %s, \"boss_landed_shake\": %s, \"boss_spawned_proj\": %s, \"bad_ppu_writes\": %u, \"bad_oam_enables\": %u, \"min_sp\": \"0x%02X\", \"chr_bin\": \"%s\", \"score\": %d, \"coins\": %u, \"apu_hw_writes\": %u}",
               nes.screen_count, pt_frames, pt_min_y, pt_max_x, pt_boss_min_y,
               pt_boss_saw_leap ? "true" : "false",
               pt_boss_landed_shake ? "true" : "false",
               pt_boss_spawned_ember ? "true" : "false",
               nes.bad_ppu_writes, nes.bad_oam_enables, nes.min_sp, chr_path,
               score, nes.ram[0x9D], nes.apu_writes);
    }
    printf("\n]}\n");

    if (halted_err) {
        fprintf(stderr, "Emulator aborted due to CPU/I/O error.\n");
        goto cleanup;
    }
    if (nes.bad_ppu_writes > 0) {
        fprintf(stderr, "Hardware violation: %u mid-frame PPU/OAM writes outside VBlank!\n", nes.bad_ppu_writes);
        goto cleanup;
    }
    if (nes.bad_oam_enables > 0) {
        fprintf(stderr, "Hardware violation: %u sprite enables ($2001.4) with uninitialized/decayed 2C02G OAM DRAM!\n", nes.bad_oam_enables);
        goto cleanup;
    }
    if (nes.min_sp < 0xE0) {
        fprintf(stderr, "Hardware violation: 6502 stack overflow into LIVE_MAP ($0100..$01DF)! min_sp=0x%02X\n", nes.min_sp);
        goto cleanup;
    }
    if (nes.screen_count < target_screens) {
        fprintf(stderr, "Emulator cycle budget exhausted before reaching target screens (%d/%d).\n",
                nes.screen_count, target_screens);
        goto cleanup;
    }
    exit_code = 0;

cleanup:
    if (f) fclose(f);
    free(nes.prg);
    return exit_code;
}
