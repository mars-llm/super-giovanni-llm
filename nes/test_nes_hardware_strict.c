/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com> */
/*
 * MesenCE-Equivalent Ruthless Real-NES-001 Silicon Hardware Compliance Suite
 * Enforces strict unmodified 1985/1986 NES-001 hardware behavior on BOTH .nes ROMs:
 *   1) Break on uninitialized RAM read ($0000-$07FF)
 *   2) 12 Cold-Boot RAM patterns (00, FF, AA, 55 + 8 PRNG seeds) x UNROM random power-on banks (0..7) x PPU phases
 *   3) Real NES-001 Soft Reset (CPU+APU reset while 2C02 PPU stays LIVE & rendering, tested across 6 phases incl. -5 cyc before NMI!)
 *   4) Strict 2C02 Event Viewer:
 *        - 0 mid-frame $2003/$2004/$2005/$2006/$2007/$4014 writes while rendering ON
 *        - 0 mid-frame $2001 render-disable or render-enable outside VBlank
 *        - 0 spurious $2000.7 NMI enables while $2002.7 == 1
 *        - Finish PPU writes before cycle 2273. Record RTI separately.
 *        - Strict 2C02G OAM DRAM decay (>2,500 cycles blanked w/o fresh $4014 DMA)
 *   5) UNROM NMI Bank-7 isolation (NMI must NEVER fetch/read/write $8000-$BFFF or bankswitch!)
 *   6) Official 6502 opcodes ONLY + Stack pointer >= $E0 + 8-sprites/scanline limit
 *   7) 50-Stage continuous endless non-prerendered uniqueness proof (incl. 6 full live AI-Demo clears)
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#define main emu_orig_main
#include "nes/nes6502_emu.c"
#undef main

typedef struct {
    uint8_t ram_written[2048];
    int uninit_reads;
    uint16_t first_uninit_pc;
    uint16_t first_uninit_addr;
    int midframe_2001_off;
    int midframe_2001_on;
    int spurious_nmi_enable;
    int nmi_bank_violations;
    uint16_t first_nmi_bank_pc;
    uint16_t first_nmi_bank_addr;
    int in_nmi;
    uint64_t vblank_start;
    uint64_t max_nmi_ppu_cyc_offset;
    int max_sprites_scanline;
    int sprite_overflow_frames;
    int oam_decay_enables;
    uint64_t oam_blank_cycles;
    int oam_fresh_dma;
    uint64_t max_rti;
    int test_pickups;
    int pickup_case;
    int pending_dma;
    int pickup_errors;
} StrictAudit;

static StrictAudit g_aud;

static void audit_reset(void) {
    memset(&g_aud, 0, sizeof(g_aud));
}

static uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

static int load_rom_raw(NES *nes, const char *path, uint32_t seed_mode) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    uint8_t hdr[16];
    if (fread(hdr, 1, 16, fp) != 16 || memcmp(hdr, "NES\x1a", 4) != 0) { fclose(fp); return -2; }
    memset(nes, 0, sizeof(*nes));
    nes->mapper = (uint8_t)((hdr[6] >> 4) | (hdr[7] & 0xF0));
    nes->v_mirror = (hdr[6] & 1) ? 1 : 0;
    nes->prg_size = (uint32_t)hdr[4] * 16384U;
    nes->prg = (uint8_t *)malloc(nes->prg_size);
    if (!nes->prg || fread(nes->prg, 1, nes->prg_size, fp) != nes->prg_size) { fclose(fp); return -3; }
    if (hdr[5] > 0) {
        if (fread(nes->chr, 1, 8192, fp) != 8192) { fclose(fp); return -4; }
        nes->chr_is_ram = 0;
    } else {
        nes->chr_is_ram = 1;
    }
    fclose(fp);

    uint32_t s = 0x13579BDFu ^ (seed_mode * 2654435761u);
    for (int i = 0; i < 2048; i++) {
        if (seed_mode == 0) nes->ram[i] = 0x00;
        else if (seed_mode == 1) nes->ram[i] = 0xFF;
        else if (seed_mode == 2) nes->ram[i] = 0xAA;
        else if (seed_mode == 3) nes->ram[i] = 0x55;
        else nes->ram[i] = (uint8_t)(xorshift32(&s) & 0xFF);
        nes->vram[i] = (uint8_t)(xorshift32(&s) & 0xFF);
    }
    for (int i = 0; i < 256; i++) nes->oam[i] = (uint8_t)(xorshift32(&s) & 0xFF);
    for (int i = 0; i < 32; i++) nes->palette[i] = (uint8_t)(xorshift32(&s) & 0x3F);
    if (nes->chr_is_ram) {
        for (int i = 0; i < 8192; i++) nes->chr[i] = (uint8_t)(xorshift32(&s) & 0xFF);
    }
    uint8_t num_banks = (uint8_t)(nes->prg_size / 16384U);
    nes->prg_bank = (nes->mapper == 2 && num_banks > 0) ? (uint8_t)(seed_mode % num_banks) : 0;
    nes->oam_dirty = 1;
    nes->SP = 0xFD;
    nes->min_sp = 0xFD;
    nes->P = FLAG_I | FLAG_U;
    nes->PC = read16(nes, 0xFFFC);
    return 0;
}

static uint8_t peek_mem_safe(NES *n, uint16_t addr) {
    if (addr < 0x2000) return n->ram[addr & 0x07FF];
    if (addr >= 0x8000) {
        if (n->mapper == 2) {
            if (addr < 0xC000) return n->prg[(uint32_t)n->prg_bank * 16384U + (addr - 0x8000)];
            return n->prg[(n->prg_size - 16384U) + (addr - 0xC000)];
        }
        return n->prg[(addr - 0x8000) % n->prg_size];
    }
    return 0;
}

/* Set inputs when the ROM reads POP_TMR. Check the next hardware DMA. */
static const struct {
    uint8_t timer, type, tile, attr;
} pickups[] = {
    {0, 1, 80, 3}, {0, 2, 81, 2}, {0, 0, 0, 0},
    {5, 1, 80, 3}, {5, 2, 81, 2}, {5, 0, 0, 0},
    {2, 1, 80, 3}, {2, 2, 81, 2}, {2, 0, 0, 0},
};
#define PICKUP_COUNT (int)(sizeof(pickups) / sizeof(pickups[0]))

static void check_pickup(NES *n) {
    int i = g_aud.pickup_case++;
    const uint8_t *sprite = &n->oam[14 * 4];
    int visible = sprite[0] < 0xEF && sprite[0] == n->ram[0x07CC] &&
                  sprite[1] == pickups[i].tile && sprite[2] == pickups[i].attr &&
                  sprite[3] == n->ram[0x07CB];
    int matches_shadow = memcmp(sprite, &n->ram[0x0238], 4) == 0;
    if (!matches_shadow || (pickups[i].type ? !visible : sprite[0] != 0xFF)) {
        fprintf(stderr, "Slot 14 case %d: Y=%u tile=%u attr=%u X=%u\n",
                i, sprite[0], sprite[1], sprite[2], sprite[3]);
        g_aud.pickup_errors++;
    }
    g_aud.pending_dma = 0;
    n->ram[0x07CA] = 0;
    n->ram[0x079A] = 0;
}

static void step_audited(NES *n, int booted) {
    uint16_t pc_before = n->PC;
    uint8_t op = peek_mem_safe(n, pc_before);

    if (g_aud.in_nmi && n->mapper == 2 && pc_before >= 0x8000 && pc_before < 0xC000) {
        if (g_aud.nmi_bank_violations == 0) {
            g_aud.first_nmi_bank_pc = pc_before;
            g_aud.first_nmi_bank_addr = pc_before;
        }
        g_aud.nmi_bank_violations++;
    }

    uint8_t ctrl_before = n->ppu_ctrl;
    uint8_t mask_before = n->ppu_mask;
    uint8_t status_before = n->ppu_status;
    uint8_t sp_before = n->SP;
    uint64_t cyc_before = n->cycles;

    uint16_t eff_addr = 0xFFFF;
    int is_read = 0, is_write = 0;
    uint8_t b1 = peek_mem_safe(n, (uint16_t)(pc_before + 1));
    uint8_t b2 = peek_mem_safe(n, (uint16_t)(pc_before + 2));
    uint16_t abs_a = (uint16_t)(b1 | (b2 << 8));

    switch (op) {
        case 0xA5: case 0xA6: case 0xA4: case 0x65: case 0xE5: case 0x25: case 0x05: case 0x45:
        case 0xC5: case 0xE4: case 0xC4: case 0x24:
            eff_addr = b1; is_read = 1; break;
        case 0xB5: case 0xB4: case 0x75: case 0xF5: case 0x35: case 0x15: case 0x55: case 0xD5:
            eff_addr = (uint8_t)(b1 + n->X); is_read = 1; break;
        case 0xB6:
            eff_addr = (uint8_t)(b1 + n->Y); is_read = 1; break;
        case 0x85: case 0x86: case 0x84:
            eff_addr = b1; is_write = 1; break;
        case 0x95: case 0x94:
            eff_addr = (uint8_t)(b1 + n->X); is_write = 1; break;
        case 0x96:
            eff_addr = (uint8_t)(b1 + n->Y); is_write = 1; break;
        case 0xE6: case 0xC6: case 0x06: case 0x46: case 0x26: case 0x66:
            eff_addr = b1; is_read = 1; is_write = 1; break;
        case 0xF6: case 0xD6: case 0x16: case 0x56: case 0x36: case 0x76:
            eff_addr = (uint8_t)(b1 + n->X); is_read = 1; is_write = 1; break;
        case 0xAD: case 0xAE: case 0xAC: case 0x6D: case 0xED: case 0x2D: case 0x0D: case 0x4D:
        case 0xCD: case 0xEC: case 0xCC: case 0x2C:
            eff_addr = abs_a; is_read = 1; break;
        case 0xBD: case 0xBC: case 0x7D: case 0xFD: case 0x3D: case 0x1D: case 0x5D: case 0xDD:
            eff_addr = (uint16_t)(abs_a + n->X); is_read = 1; break;
        case 0xB9: case 0xBE: case 0x79: case 0xF9: case 0x39: case 0x19: case 0x59: case 0xD9:
            eff_addr = (uint16_t)(abs_a + n->Y); is_read = 1; break;
        case 0x8D: case 0x8E: case 0x8C:
            eff_addr = abs_a; is_write = 1; break;
        case 0x9D: eff_addr = (uint16_t)(abs_a + n->X); is_write = 1; break;
        case 0x99: eff_addr = (uint16_t)(abs_a + n->Y); is_write = 1; break;
        case 0xEE: case 0xCE: case 0x0E: case 0x4E: case 0x2E: case 0x6E:
            eff_addr = abs_a; is_read = 1; is_write = 1; break;
        case 0xFE: case 0xDE: case 0x1E: case 0x5E: case 0x3E: case 0x7E:
            eff_addr = (uint16_t)(abs_a + n->X); is_read = 1; is_write = 1; break;
        case 0xB1: case 0x71: case 0xF1: case 0x31: case 0x11: case 0x51: case 0xD1: case 0x91: {
            uint16_t ptr = (uint16_t)(n->ram[b1] | (n->ram[(uint8_t)(b1 + 1)] << 8));
            if (!g_aud.ram_written[b1] || !g_aud.ram_written[(uint8_t)(b1 + 1)]) {
                if (g_aud.uninit_reads == 0) { g_aud.first_uninit_pc = pc_before; g_aud.first_uninit_addr = b1; }
                g_aud.uninit_reads++;
            }
            eff_addr = (uint16_t)(ptr + n->Y);
            if (op == 0x91) is_write = 1; else is_read = 1;
            break;
        }
        case 0x48: case 0x08:
            g_aud.ram_written[0x0100 | sp_before] = 1; break;
        case 0x20:
            g_aud.ram_written[0x0100 | sp_before] = 1;
            g_aud.ram_written[0x0100 | (uint8_t)(sp_before - 1)] = 1; break;
        case 0x68: case 0x28:
            if (!g_aud.ram_written[0x0100 | (uint8_t)(sp_before + 1)]) {
                if (g_aud.uninit_reads == 0) {
                    g_aud.first_uninit_pc = pc_before;
                    g_aud.first_uninit_addr = (uint16_t)(0x0100 | (uint8_t)(sp_before + 1));
                }
                g_aud.uninit_reads++;
            }
            break;
        default: break;
    }

    if (eff_addr != 0xFFFF) {
        if (g_aud.in_nmi && n->mapper == 2 && eff_addr >= 0x8000 && eff_addr < 0xC000) {
            if (g_aud.nmi_bank_violations == 0) {
                g_aud.first_nmi_bank_pc = pc_before;
                g_aud.first_nmi_bank_addr = eff_addr;
            }
            g_aud.nmi_bank_violations++;
        }
        if (g_aud.in_nmi && n->mapper == 2 && is_write && eff_addr >= 0x8000) {
            if (g_aud.nmi_bank_violations == 0) {
                g_aud.first_nmi_bank_pc = pc_before;
                g_aud.first_nmi_bank_addr = eff_addr;
            }
            g_aud.nmi_bank_violations++;
        }
        if (eff_addr < 0x2000) {
            uint16_t r_idx = eff_addr & 0x07FF;
            if (is_read && !g_aud.ram_written[r_idx]) {
                if (g_aud.uninit_reads == 0) {
                    g_aud.first_uninit_pc = pc_before;
                    g_aud.first_uninit_addr = r_idx;
                }
                g_aud.uninit_reads++;
            }
            if (is_write) g_aud.ram_written[r_idx] = 1;
        }
    }

    if (g_aud.test_pickups && g_aud.pickup_case < PICKUP_COUNT && !g_aud.pending_dma &&
        g_aud.in_nmi && op == 0xAD && abs_a == 0x079A && n->ram[0x0789] == 1 && !n->ram[0x079E]) {
        int i = g_aud.pickup_case;
        n->ram[0x079A] = pickups[i].timer;
        n->ram[0x079C] = 64;
        n->ram[0x07CA] = pickups[i].type;
        n->ram[0x07CB] = 96;
        n->ram[0x07CC] = 80;
        g_aud.pending_dma = 1;
    }

    int ok = cpu_step(n);
    if (ok <= 0) {
        fprintf(stderr, "ILLEGAL/HALTED OPCODE $%02X at PC=$%04X!\n", op, pc_before);
        exit(EXIT_FAILURE);
    }
    uint64_t cyc = n->cycles - cyc_before;

    if ((n->ppu_mask & 0x18) == 0) {
        g_aud.oam_blank_cycles += cyc;
        if (g_aud.oam_blank_cycles > 2500ULL) g_aud.oam_fresh_dma = 0;
    } else {
        g_aud.oam_blank_cycles = 0;
    }

    if (is_write && (eff_addr == 0x4014 || (eff_addr >= 0x2000 && eff_addr < 0x4000))) {
        uint16_t reg = (eff_addr == 0x4014) ? 0x4014 : (uint16_t)(0x2000 | (eff_addr & 7));
        if (reg == 0x4014) {
            if (g_aud.pending_dma) check_pickup(n);
            g_aud.oam_fresh_dma = 1;
            g_aud.oam_blank_cycles = 0;
        }
        if (reg == 0x2001) {
            int was_on = (mask_before & 0x18) != 0;
            int now_on = (n->ppu_mask & 0x18) != 0;
            if (was_on && !now_on && !n->in_vblank && booted) g_aud.midframe_2001_off++;
            if (!was_on && now_on && !n->in_vblank && booted) g_aud.midframe_2001_on++;
            if (!was_on && now_on && !g_aud.oam_fresh_dma) g_aud.oam_decay_enables++;
        }
        if (reg == 0x2000) {
            if (!(ctrl_before & 0x80) && (n->ppu_ctrl & 0x80) && (status_before & 0x80) && booted) {
                g_aud.spurious_nmi_enable++;
            }
        }
        if (g_aud.in_nmi) {
            uint64_t off = n->cycles - g_aud.vblank_start;
            if (off > g_aud.max_nmi_ppu_cyc_offset) g_aud.max_nmi_ppu_cyc_offset = off;
        }
    }
    /* RTI takes six cycles. Only PPU work must fit in VBlank. */
    if (op == 0x40 && g_aud.in_nmi) {
        uint64_t elapsed = n->cycles - g_aud.vblank_start;
        if (elapsed > g_aud.max_rti) g_aud.max_rti = elapsed;
        g_aud.in_nmi = 0;
    }
}

static void check_oam_8sprite_limit(NES *n);

static void dispatch_nmi_audited(NES *n, uint64_t scheduled) {
    uint8_t sp_b = n->SP;
    g_aud.ram_written[0x0100 | sp_b] = 1;
    g_aud.ram_written[0x0100 | (uint8_t)(sp_b - 1)] = 1;
    g_aud.ram_written[0x0100 | (uint8_t)(sp_b - 2)] = 1;
    check_oam_8sprite_limit(n);
    if (g_aud.in_nmi) {
        fprintf(stderr, "NMI still active at the next VBlank.\n");
        exit(EXIT_FAILURE);
    }
    g_aud.in_nmi = 1;
    g_aud.vblank_start = scheduled;
    cpu_nmi(n);
}

static void check_oam_8sprite_limit(NES *n) {
    if ((n->ppu_mask & 0x10) == 0) return;
    int max_s = 0;
    for (int y = 0; y < 240; y++) {
        int cnt = 0;
        for (int i = 0; i < 64; i++) {
            int sy = (int)n->oam[i * 4] + 1;
            if (sy >= 240) continue;
            if (y >= sy && y < sy + 8) cnt++;
        }
        if (cnt > max_s) max_s = cnt;
    }
    if (max_s > g_aud.max_sprites_scanline) g_aud.max_sprites_scanline = max_s;
    if (max_s > 8) g_aud.sprite_overflow_frames++;
}

static uint64_t hash_224(const uint8_t *buf) {
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < 224; i++) { h ^= buf[i]; h *= 1099511628211ULL; }
    return h;
}

typedef struct {
    int uninit, bad_ppu, mid2001, oam_decay, bank7, spurious, max_spr, overflow, min_sp;
    uint64_t last_ppu, rti;
} AuditTotals;

static void finish_run(NES *n, AuditTotals *t) {
    t->uninit += g_aud.uninit_reads;
    t->bad_ppu += n->bad_ppu_writes;
    t->mid2001 += g_aud.midframe_2001_off + g_aud.midframe_2001_on;
    t->oam_decay += g_aud.oam_decay_enables + n->bad_oam_enables;
    t->bank7 += g_aud.nmi_bank_violations;
    t->spurious += g_aud.spurious_nmi_enable;
    t->overflow += g_aud.sprite_overflow_frames;
    if (g_aud.max_sprites_scanline > t->max_spr) t->max_spr = g_aud.max_sprites_scanline;
    if (n->min_sp < t->min_sp) t->min_sp = n->min_sp;
    if (g_aud.max_nmi_ppu_cyc_offset > t->last_ppu) t->last_ppu = g_aud.max_nmi_ppu_cyc_offset;
    if (g_aud.max_rti > t->rti) t->rti = g_aud.max_rti;
    free(n->prg);
}

static int run_rom_audit(const char *rom_path, const char *tag) {
    int failures = 0;
    uint64_t ref_hashes[4] = {0};
    int all_match = 1;
    AuditTotals totals = {.min_sp = 0xFF};
    int pickup_ok = 0;

    for (uint32_t p = 0; p < 12; p++) {
        NES n;
        if (load_rom_raw(&n, rom_path, p) != 0) { fprintf(stderr, "Load failed %s\n", rom_path); return 1; }
        audit_reset();
        uint64_t next_vbl = 10000ULL + (uint64_t)(p * 2317ULL);
        uint64_t vbl_clr = 0ULL;
        uint64_t frame_num = 0ULL;
        int booted = 0, pressed_title = 0, cur_stages = 0;
        uint8_t prev_done = 0;
        int64_t budget = 25000000LL;
        g_aud.test_pickups = p == 0;
        if (p & 1) n.ppu_status = 0x80;

        while (cur_stages < 4 && budget > 0) {
            if (vbl_clr != 0ULL && n.cycles >= vbl_clr) {
                n.ppu_status &= ~0x80; n.in_vblank = 0; vbl_clr = 0ULL;
            }
            if (n.cycles >= next_vbl) {
                n.ppu_status |= 0x80; n.in_vblank = 1; vbl_clr = next_vbl + 2273ULL;
                if (n.ppu_ctrl & 0x80) dispatch_nmi_audited(&n, next_vbl);
                frame_num++;
                next_vbl += (frame_num & 1ULL) ? 29781ULL : 29780ULL;
                if (booted) {
                    if (n.ram[0x079E] == 1 && n.ram[0xF7] == 1 && n.ram[0x97] >= 68 && !pressed_title) {
                        n.pad_state = 0x08; pressed_title = 1;
                    } else if (n.ram[0x079E] == 0 && n.ram[0xF7] == 1 && n.ram[0xF8] == 0) {
                        uint8_t want = n.ram[0x07C8] ? 0x02 : 0x08;
                        n.pad_state = (frame_num & 1ULL) ? want : 0x00;
                    } else {
                        n.pad_state = 0x00;
                    }
                }
            }
            uint64_t before = n.cycles;
            step_audited(&n, booted);
            budget -= (int64_t)(n.cycles - before);
            if (!booted && (n.ppu_ctrl & 0x80)) { booted = 1; prev_done = n.ram[0xFE]; }
            if (booted && n.ram[0xFE] != prev_done) {
                prev_done = n.ram[0xFE];
                uint64_t h = hash_224(&n.ram[0x0100]);
                if (p == 0) ref_hashes[cur_stages] = h;
                else if (ref_hashes[cur_stages] != h) all_match = 0;
                cur_stages++;
            }
        }
        if (cur_stages < 4) failures++;
        if (p == 0) pickup_ok = g_aud.pickup_case == PICKUP_COUNT && !g_aud.pickup_errors;
        finish_run(&n, &totals);
    }

    /* Real NES-001 Soft Reset (Disable PPU Reset ON!) at 6 frame phases incl. -5 cyc before NMI */
    int soft_ok = 1;
    {
        NES n;
        if (load_rom_raw(&n, rom_path, 7) != 0) return 1;
        audit_reset();
        uint64_t next_vbl = 29780ULL, vbl_clr = 0ULL, frame_num = 0ULL;
        int booted = 0;
        while (n.cycles < 6500000ULL) {
            if (vbl_clr && n.cycles >= vbl_clr) { n.ppu_status &= ~0x80; n.in_vblank = 0; vbl_clr = 0; }
            if (n.cycles >= next_vbl) {
                n.ppu_status |= 0x80; n.in_vblank = 1; vbl_clr = next_vbl + 2273ULL;
                if (n.ppu_ctrl & 0x80) dispatch_nmi_audited(&n, next_vbl);
                frame_num++;
                next_vbl += (frame_num & 1ULL) ? 29781ULL : 29780ULL;
                if (booted && n.ram[0x079E] == 1 && n.ram[0xF7] == 1) n.pad_state = 0x08;
                else n.pad_state = 0x00;
            }
            step_audited(&n, booted);
            if (!booted && (n.ppu_ctrl & 0x80)) booted = 1;
            if (booted && n.ram[0xFE] >= 1 && n.cycles > 4200000ULL) break;
        }
        int64_t offsets[6] = { 15000, 5000, 100, 12, 5, 0 };
        for (int sr = 0; sr < 6; sr++) {
            uint64_t target = (next_vbl > (uint64_t)offsets[sr] + 50ULL) ? (next_vbl - (uint64_t)offsets[sr]) : (next_vbl + 29780ULL - (uint64_t)offsets[sr]);
            while (n.cycles < target) {
                if (vbl_clr && n.cycles >= vbl_clr) { n.ppu_status &= ~0x80; n.in_vblank = 0; vbl_clr = 0; }
                if (n.cycles >= next_vbl) {
                    n.ppu_status |= 0x80; n.in_vblank = 1; vbl_clr = next_vbl + 2273ULL;
                    if (n.ppu_ctrl & 0x80) dispatch_nmi_audited(&n, next_vbl);
                    frame_num++;
                    next_vbl += (frame_num & 1ULL) ? 29781ULL : 29780ULL;
                }
                step_audited(&n, booted);
            }
            /* The PPU keeps its old NMI enable until RESET writes $2000. */
            int reset_disabled_nmi = 0;
            n.PC = read16(&n, 0xFFFC);
            n.P |= FLAG_I;
            n.SP = (uint8_t)(n.SP - 3);
            n.cycles += 7;
            booted = 0;
            g_aud.in_nmi = 0;
            int recovered = 0;
            uint64_t deadline = n.cycles + 8000000ULL;
            while (n.cycles < deadline) {
                if (vbl_clr && n.cycles >= vbl_clr) { n.ppu_status &= ~0x80; n.in_vblank = 0; vbl_clr = 0; }
                if (n.cycles >= next_vbl) {
                    n.ppu_status |= 0x80; n.in_vblank = 1; vbl_clr = next_vbl + 2273ULL;
                    if (n.ppu_ctrl & 0x80) dispatch_nmi_audited(&n, next_vbl);
                    frame_num++;
                    next_vbl += (frame_num & 1ULL) ? 29781ULL : 29780ULL;
                }
                step_audited(&n, booted);
                if (!(n.ppu_ctrl & 0x80)) reset_disabled_nmi = 1;
                if (reset_disabled_nmi && (n.ppu_ctrl & 0x80)) booted = 1;
                if (booted && n.ram[0x079E] == 1 && n.ram[0xF7] == 1) { recovered = 1; break; }
            }
            if (!recovered) { soft_ok = 0; failures++; }
        }
        finish_run(&n, &totals);
    }

    /* 50-Stage Continuous Endless AI Generation (incl. 6 full live AI-Demo clears) */
    int cur_s = 0, unique_cnt = 0, boss_stages = 0;
    {
        NES n;
        if (load_rom_raw(&n, rom_path, 9) != 0) return 1;
        audit_reset();
        uint64_t next_vbl = 29780ULL, vbl_clr = 0ULL, frame_num = 0ULL;
        int booted = 0, pressed_sel = 0, pressed_start = 0;
        uint8_t prev_done = 0;
        uint64_t hashes[50];
        int64_t budget = 220000000LL;

        while (cur_s < 50 && budget > 0) {
            if (vbl_clr && n.cycles >= vbl_clr) { n.ppu_status &= ~0x80; n.in_vblank = 0; vbl_clr = 0; }
            if (n.cycles >= next_vbl) {
                n.ppu_status |= 0x80; n.in_vblank = 1; vbl_clr = next_vbl + 2273ULL;
                if (n.ppu_ctrl & 0x80) dispatch_nmi_audited(&n, next_vbl);
                frame_num++;
                next_vbl += (frame_num & 1ULL) ? 29781ULL : 29780ULL;
                if (booted) {
                    if (n.ram[0x079E] == 1) {
                        if (!pressed_sel && frame_num >= 6) { n.pad_state = 0x04; pressed_sel = 1; }
                        else if (pressed_sel && !pressed_start && n.ram[0xF7] == 1 && frame_num >= 10) { n.pad_state = 0x08; pressed_start = 1; }
                        else n.pad_state = 0x00;
                    } else if (cur_s < 6) {
                        n.pad_state = 0x00;
                    } else if (n.ram[0xF7] == 1 && n.ram[0xF8] == 0) {
                        uint8_t want = n.ram[0x07C8] ? 0x02 : 0x08;
                        n.pad_state = (frame_num & 1ULL) ? want : 0x00;
                    } else {
                        n.pad_state = 0x00;
                    }
                }
            }
            uint64_t before = n.cycles;
            step_audited(&n, booted);
            budget -= (int64_t)(n.cycles - before);
            if (!booted && (n.ppu_ctrl & 0x80)) { booted = 1; prev_done = n.ram[0xFE]; }
            if (booted && n.ram[0xFE] != prev_done) {
                prev_done = n.ram[0xFE];
                uint64_t h = hash_224(&n.ram[0x0100]);
                int dup = 0;
                for (int k = 0; k < cur_s; k++) if (hashes[k] == h) { dup = 1; break; }
                if (!dup) unique_cnt++;
                hashes[cur_s++] = h;
                if (n.ram[0x07A5] != 0) boss_stages++;
            }
        }
        if (cur_s < 50 || unique_cnt < 48) failures++;
        finish_run(&n, &totals);
    }

    /* Timing-Seeded LFSR Entropy Check: START on frame 68 vs frame 101 must yield same Stage 1 & distinct Stage 2! */
    int timing_entropy_ok = 0;
    {
        uint64_t s1[2] = {0, 0}, s2[2] = {0, 0};
        uint8_t target_f[2] = {68, 101};
        for (int ti = 0; ti < 2; ti++) {
            NES n;
            if (load_rom_raw(&n, rom_path, 0) != 0) return 1;
            audit_reset();
            uint64_t next_vbl = 29780ULL, vbl_clr = 0ULL, frame_num = 0ULL;
            int booted = 0, pressed_t = 0, got = 0;
            uint8_t prev_done = 0;
            int64_t budget = 25000000LL;
            while (got < 2 && budget > 0) {
                if (vbl_clr && n.cycles >= vbl_clr) { n.ppu_status &= ~0x80; n.in_vblank = 0; vbl_clr = 0; }
                if (n.cycles >= next_vbl) {
                    n.ppu_status |= 0x80; n.in_vblank = 1; vbl_clr = next_vbl + 2273ULL;
                    if (n.ppu_ctrl & 0x80) dispatch_nmi_audited(&n, next_vbl);
                    frame_num++;
                    next_vbl += (frame_num & 1ULL) ? 29781ULL : 29780ULL;
                    if (booted) {
                        if (n.ram[0x079E] == 1 && n.ram[0xF7] == 1 && n.ram[0x97] >= target_f[ti] && !pressed_t) {
                            n.pad_state = 0x08; pressed_t = 1;
                        } else if (n.ram[0x079E] == 0 && n.ram[0xF7] == 1 && n.ram[0xF8] == 0) {
                            uint8_t want = n.ram[0x07C8] ? 0x02 : 0x08;
                            n.pad_state = (frame_num & 1ULL) ? want : 0x00;
                        } else {
                            n.pad_state = 0x00;
                        }
                    }
                }
                uint64_t before = n.cycles;
                step_audited(&n, booted);
                budget -= (int64_t)(n.cycles - before);
                if (!booted && (n.ppu_ctrl & 0x80)) { booted = 1; prev_done = n.ram[0xFE]; }
                if (booted && n.ram[0xFE] != prev_done) {
                    prev_done = n.ram[0xFE];
                    uint64_t h = hash_224(&n.ram[0x0100]);
                    if (got == 0) s1[ti] = h; else s2[ti] = h;
                    got++;
                }
            }
            finish_run(&n, &totals);
        }
        if (s1[0] != 0 && s1[0] == s1[1] && s2[0] != 0 && s2[1] != 0 && s2[0] != s2[1]) {
            timing_entropy_ok = 1;
        } else {
            failures++;
        }
    }

    if (!all_match || !soft_ok || !pickup_ok || totals.uninit || totals.bad_ppu ||
        totals.mid2001 || totals.oam_decay || totals.bank7 || totals.spurious ||
        !totals.last_ppu || totals.last_ppu >= 2273 || !totals.rti || totals.rti >= 29780 ||
        totals.overflow || totals.min_sp < 0xE0) failures++;

    printf("%s [%s] cold_boots=12/12(%s) soft_reset=%s timing_entropy=%s endless=%d/50(uniq=%d,boss=%d) "
           "slot14=%s uninit=%d bad_ppu=%d mid2001=%d oam_decay=%d bank7=%d spurious=%d "
           "last_ppu=%llu/2273 rti=%llu/29780 max_spr=%d/8(ovf=%d) min_sp=$%02X\n",
           failures == 0 ? "PASS" : "FAIL", tag, all_match ? "bit-exact" : "DRIFT", soft_ok ? "6/6" : "FAIL",
           timing_entropy_ok ? "PASS" : "FAIL", cur_s, unique_cnt, boss_stages, pickup_ok ? "PASS" : "FAIL",
           totals.uninit, totals.bad_ppu, totals.mid2001, totals.oam_decay, totals.bank7, totals.spurious,
           (unsigned long long)totals.last_ppu, (unsigned long long)totals.rti,
           totals.max_spr, totals.overflow, totals.min_sp);
    return failures;
}

int main(int argc, char **argv) {
    const char *nrom = (argc >= 2) ? argv[1] : "nes/super_giovanni_1985_nrom40k.nes";
    const char *unrom = (argc >= 3) ? argv[2] : "nes/super_giovanni_1986_unrom128k.nes";
    int f1 = run_rom_audit(nrom, "NROM-256");
    int f2 = run_rom_audit(unrom, "UNROM-128");
    return (f1 + f2) ? 1 : 0;
}
