/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com> */
/*
 * Cycle-Accurate Ricoh 2A03 (MOS 6502 + 4-Ch APU) + NES 2C02 PPU WebAssembly Core
 * Zero libc / zero wasm-ld / zero relocations — compiles directly with:
 *   clang --target=wasm32 -O3 -fno-jump-tables -mnontrapping-fptoint -fno-math-errno \
 *         -Wall -Wextra -Werror -nostdlib -fno-builtin -c nes6502_web.c -o nes6502_web.o
 *
 * Strictly mirrors nes/nes6502_emu.c (Mapper 0 NROM, Stock Mapper 2 UNROM CHR-RAM with
 * authentic 74HC161 bus conflicts, 2,048 B stock RAM, Loopy v/t/x/w, 2,273-cycle VBlank
 * + hardware NMI, 8-sprites/scanline front-to-back priority, $E0 RGB emphasis) and adds
 * a real-time 44.1 kHz 4-channel Ricoh 2A03 APU synthesizer (Pulse1/Pulse2/Triangle/Noise).
 */

#include <stddef.h>
#include <stdint.h>

#if defined(__wasm__)
#define WASM_EXPORT(name) __attribute__((export_name(name)))
#else
#define WASM_EXPORT(name)
#endif

static void mem_zero(void *dst, uint32_t n) {
    volatile uint8_t *p = (volatile uint8_t *)dst;
    while (n > 0U && (((uintptr_t)p & 3U) != 0U)) {
        *p++ = 0;
        n--;
    }
    volatile uint32_t *p32 = (volatile uint32_t *)p;
    while (n >= 4U) {
        *p32++ = 0U;
        n -= 4U;
    }
    p = (volatile uint8_t *)p32;
    while (n-- > 0U) *p++ = 0;
}

static void mem_copy(void *dst, const void *src, uint32_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (uint32_t i = 0; i < n; i++) d[i] = s[i];
}

typedef struct {
    uint8_t enabled, duty, halt, const_vol, vol_env;
    uint8_t env_start, env_div, env_decay;
    uint8_t sweep_en, sweep_period, sweep_neg, sweep_shift, sweep_reload, sweep_div;
    uint16_t timer_period, timer_val;
    uint8_t seq_pos, length_cnt;
} ApuPulse;

typedef struct {
    uint8_t enabled, control, linear_reload_val, linear_reload_flag, linear_cnt;
    uint16_t timer_period, timer_val;
    uint8_t seq_pos, length_cnt;
} ApuTriangle;

typedef struct {
    uint8_t enabled, halt, const_vol, vol_env;
    uint8_t env_start, env_div, env_decay, mode;
    uint16_t timer_period, timer_val, lfsr;
    uint8_t length_cnt;
} ApuNoise;

typedef struct {
    ApuPulse p[2];
    ApuTriangle tri;
    ApuNoise noi;
    uint32_t sample_rate;
    uint32_t sample_accum;
    uint32_t sample_count;
    uint32_t cpu_tick_odd;
    uint32_t fc_cyc;
    uint8_t fc_mode;
    uint8_t fc_inhibit;
    uint8_t fc_irq;
    float hp_alpha;
    float lp_alpha;
    float dc_prev_in;
    float dc_prev_out;
    float lp_prev;
    float sample_sum;
    uint32_t sample_n;
} Apu2A03;

typedef struct {
    /* 6502 CPU */
    uint8_t A, X, Y, SP, P;
    uint16_t PC;
    uint64_t cycles;
    uint8_t min_sp;

    /* Stock NES Memory (2 KB RAM + up to 256 KB PRG + 8 KB CHR) */
    uint8_t ram[2048];
    uint8_t prg[262144];
    uint32_t prg_size;
    uint8_t mapper;
    uint8_t prg_bank;
    uint8_t chr[8192];
    uint8_t chr_is_ram;
    uint8_t chr_banks;

    /* 2C02 PPU */
    uint8_t vram[2048];
    uint8_t palette[32];
    uint8_t oam[256];
    uint8_t ppu_ctrl, ppu_mask, ppu_status, oam_addr;
    uint16_t ppu_v, ppu_t;
    uint8_t ppu_x, ppu_w, ppu_buf, in_vblank, v_mirror;
    uint32_t bad_ppu_writes;

    /* Controller 1 ($4016) */
    uint8_t pad_state, pad_shift, pad_strobe;

    /* Frame & Telemetry */
    uint64_t frame_num;
    uint64_t next_vblank;
    uint64_t vblank_clear_at;
    uint64_t gen_start_cyc;
    uint64_t last_inf_cycles;
    uint8_t last_seen_gen;
    uint8_t prev_telem_start;
    uint32_t apu_writes;
    uint32_t screen_count;
    uint32_t halted;

    Apu2A03 apu;

    /* LUTs initialized inside linear memory (zero .rodata relocations!) */
    uint32_t pal64[64];
    uint8_t len_lut[32];
    uint16_t noise_lut[16];

    /* Staging & Output Buffers (270,368 B fits full 16 B header + 256 KiB PRG + 8 KiB CHR!) */
    uint8_t rom_buf[270368];
    uint32_t fb_rgba[256 * 240];
    uint8_t bg_opaque[240][256];
    uint8_t sp_claimed[256];
    int32_t line_sp[8];
    float audio_buf[2048];
    uint32_t telemetry[32];
} NES;

#define FLAG_C 0x01
#define FLAG_Z 0x02
#define FLAG_I 0x04
#define FLAG_D 0x08
#define FLAG_B 0x10
#define FLAG_U 0x20
#define FLAG_V 0x40
#define FLAG_N 0x80

static inline uint32_t pack_rgba(uint8_t r, uint8_t g, uint8_t b) {
    return 0xFF000000U | ((uint32_t)b << 16) | ((uint32_t)g << 8) | (uint32_t)r;
}

static void init_luts(NES *nes) {
    uint32_t *p = nes->pal64;
    p[ 0]=pack_rgba( 84, 84, 84); p[ 1]=pack_rgba(  0, 30,116); p[ 2]=pack_rgba(  8, 16,144); p[ 3]=pack_rgba( 48,  0,136);
    p[ 4]=pack_rgba( 68,  0,100); p[ 5]=pack_rgba( 92,  0, 48); p[ 6]=pack_rgba( 84,  4,  0); p[ 7]=pack_rgba( 60, 24,  0);
    p[ 8]=pack_rgba( 32, 42,  0); p[ 9]=pack_rgba(  8, 58,  0); p[10]=pack_rgba(  0, 64,  0); p[11]=pack_rgba(  0, 60,  0);
    p[12]=pack_rgba(  0, 50, 60); p[13]=pack_rgba(  0,  0,  0); p[14]=pack_rgba(  0,  0,  0); p[15]=pack_rgba(  0,  0,  0);
    p[16]=pack_rgba(152,150,152); p[17]=pack_rgba(  8, 76,196); p[18]=pack_rgba( 48, 50,236); p[19]=pack_rgba( 92, 30,228);
    p[20]=pack_rgba(136, 20,176); p[21]=pack_rgba(160, 20,100); p[22]=pack_rgba(152, 34, 32); p[23]=pack_rgba(120, 60,  0);
    p[24]=pack_rgba( 84, 90,  0); p[25]=pack_rgba( 40,114,  0); p[26]=pack_rgba(  8,124,  0); p[27]=pack_rgba(  0,118, 40);
    p[28]=pack_rgba(  0,102,120); p[29]=pack_rgba(  0,  0,  0); p[30]=pack_rgba(  0,  0,  0); p[31]=pack_rgba(  0,  0,  0);
    p[32]=pack_rgba(236,238,236); p[33]=pack_rgba( 76,154,236); p[34]=pack_rgba(120,124,236); p[35]=pack_rgba(176, 98,236);
    p[36]=pack_rgba(228, 84,236); p[37]=pack_rgba(236, 88,180); p[38]=pack_rgba(236,106,100); p[39]=pack_rgba(212,136, 32);
    p[40]=pack_rgba(160,170,  0); p[41]=pack_rgba(116,196,  0); p[42]=pack_rgba( 76,208, 32); p[43]=pack_rgba( 56,204,108);
    p[44]=pack_rgba( 56,180,204); p[45]=pack_rgba( 60, 60, 60); p[46]=pack_rgba(  0,  0,  0); p[47]=pack_rgba(  0,  0,  0);
    p[48]=pack_rgba(236,238,236); p[49]=pack_rgba(168,204,236); p[50]=pack_rgba(188,188,236); p[51]=pack_rgba(212,178,236);
    p[52]=pack_rgba(236,174,236); p[53]=pack_rgba(236,174,212); p[54]=pack_rgba(236,180,176); p[55]=pack_rgba(228,196,144);
    p[56]=pack_rgba(204,210,120); p[57]=pack_rgba(180,222,120); p[58]=pack_rgba(168,226,144); p[59]=pack_rgba(152,226,180);
    p[60]=pack_rgba(160,214,228); p[61]=pack_rgba(160,162,160); p[62]=pack_rgba(  0,  0,  0); p[63]=pack_rgba(  0,  0,  0);

    uint8_t *l = nes->len_lut;
    l[ 0]= 10; l[ 1]=254; l[ 2]= 20; l[ 3]=  2; l[ 4]= 40; l[ 5]=  4; l[ 6]= 80; l[ 7]=  6;
    l[ 8]=160; l[ 9]=  8; l[10]= 60; l[11]= 10; l[12]= 14; l[13]= 12; l[14]= 26; l[15]= 14;
    l[16]= 12; l[17]= 16; l[18]= 24; l[19]= 18; l[20]= 48; l[21]= 20; l[22]= 96; l[23]= 22;
    l[24]=192; l[25]= 24; l[26]= 72; l[27]= 26; l[28]= 16; l[29]= 28; l[30]= 32; l[31]= 30;

    uint16_t *n = nes->noise_lut;
    n[ 0]=   4; n[ 1]=   8; n[ 2]=  16; n[ 3]=  32; n[ 4]=  64; n[ 5]=  96; n[ 6]= 128; n[ 7]= 160;
    n[ 8]= 202; n[ 9]= 254; n[10]= 380; n[11]= 508; n[12]= 762; n[13]=1016; n[14]=2034; n[15]=4068;
}

static inline uint8_t pulse_duty_bit(uint8_t duty, uint8_t pos) {
    uint8_t mask = (duty == 0) ? 0x02U : (duty == 1) ? 0x06U : (duty == 2) ? 0x1EU : 0xF9U;
    return (uint8_t)((mask >> (pos & 7U)) & 1U);
}

static inline uint8_t tri_step_val(uint8_t pos) {
    pos &= 31U;
    return (pos < 16U) ? (uint8_t)(15U - pos) : (uint8_t)(pos - 16U);
}

static inline void set_zn(NES *nes, uint8_t v) {
    nes->P = (nes->P & ~(FLAG_Z | FLAG_N)) | (v == 0 ? FLAG_Z : 0) | (v & 0x80);
}

/* ── Ricoh 2A03 APU ──────────────────────────────────────────────────────── */
static uint16_t pulse_sweep_target(const ApuPulse *p, int ch) {
    uint16_t delta = p->timer_period >> p->sweep_shift;
    if (p->sweep_neg) {
        int32_t t = (int32_t)p->timer_period - (int32_t)delta - (ch == 0 ? 1 : 0);
        return (t < 0) ? 0 : (uint16_t)t;
    }
    return (uint16_t)(p->timer_period + delta);
}

static void apu_clock_quarter(Apu2A03 *a) {
    for (int i = 0; i < 2; i++) {
        ApuPulse *p = &a->p[i];
        if (p->env_start) { p->env_start = 0; p->env_decay = 15; p->env_div = p->vol_env; }
        else if (p->env_div > 0) p->env_div--;
        else {
            p->env_div = p->vol_env;
            if (p->env_decay > 0) p->env_decay--;
            else if (p->halt) p->env_decay = 15;
        }
    }
    if (a->tri.linear_reload_flag) a->tri.linear_cnt = a->tri.linear_reload_val;
    else if (a->tri.linear_cnt > 0) a->tri.linear_cnt--;
    if (!a->tri.control) a->tri.linear_reload_flag = 0;

    ApuNoise *n = &a->noi;
    if (n->env_start) { n->env_start = 0; n->env_decay = 15; n->env_div = n->vol_env; }
    else if (n->env_div > 0) n->env_div--;
    else {
        n->env_div = n->vol_env;
        if (n->env_decay > 0) n->env_decay--;
        else if (n->halt) n->env_decay = 15;
    }
}

static void apu_clock_half(Apu2A03 *a) {
    for (int i = 0; i < 2; i++) {
        ApuPulse *p = &a->p[i];
        if (!p->halt && p->length_cnt > 0) p->length_cnt--;
        uint16_t target = pulse_sweep_target(p, i);
        int muted = (p->timer_period < 8) || (target > 0x7FF);
        if (p->sweep_div == 0 && p->sweep_en && p->sweep_shift > 0 && !muted) {
            p->timer_period = target;
        }
        if (p->sweep_div == 0 || p->sweep_reload) {
            p->sweep_div = p->sweep_period;
            p->sweep_reload = 0;
        } else {
            p->sweep_div--;
        }
    }
    if (!a->tri.control && a->tri.length_cnt > 0) a->tri.length_cnt--;
    if (!a->noi.halt && a->noi.length_cnt > 0) a->noi.length_cnt--;
}

static void apu_update_filters(Apu2A03 *a) {
    float sr = (float)(a->sample_rate ? a->sample_rate : 44100U);
    float dt = 1.0f / sr;
    float rc_hp = 1.0f / (2.0f * 3.14159265f * 90.0f);
    a->hp_alpha = rc_hp / (rc_hp + dt);
    float rc_lp = 1.0f / (2.0f * 3.14159265f * 14000.0f);
    a->lp_alpha = dt / (rc_lp + dt);
}

static void apu_write(NES *nes, uint16_t addr, uint8_t val) {
    Apu2A03 *a = &nes->apu;
    if (addr == 0x4000 || addr == 0x4004) {
        ApuPulse *p = &a->p[(addr >> 2) & 1];
        p->duty = (val >> 6) & 3; p->halt = (val >> 5) & 1; p->const_vol = (val >> 4) & 1; p->vol_env = val & 0x0F;
    } else if (addr == 0x4001 || addr == 0x4005) {
        ApuPulse *p = &a->p[(addr >> 2) & 1];
        p->sweep_en = (val >> 7) & 1; p->sweep_period = (val >> 4) & 7;
        p->sweep_neg = (val >> 3) & 1; p->sweep_shift = val & 7; p->sweep_reload = 1;
    } else if (addr == 0x4002 || addr == 0x4006) {
        ApuPulse *p = &a->p[(addr >> 2) & 1];
        p->timer_period = (p->timer_period & 0xFF00U) | val;
    } else if (addr == 0x4003 || addr == 0x4007) {
        ApuPulse *p = &a->p[(addr >> 2) & 1];
        p->timer_period = (p->timer_period & 0x00FFU) | ((uint16_t)(val & 7) << 8);
        if (p->enabled) p->length_cnt = nes->len_lut[(val >> 3) & 0x1F];
        p->seq_pos = 0; p->env_start = 1;
    } else if (addr == 0x4008) {
        a->tri.control = (val >> 7) & 1; a->tri.linear_reload_val = val & 0x7F;
    } else if (addr == 0x400A) {
        a->tri.timer_period = (a->tri.timer_period & 0xFF00U) | val;
    } else if (addr == 0x400B) {
        a->tri.timer_period = (a->tri.timer_period & 0x00FFU) | ((uint16_t)(val & 7) << 8);
        if (a->tri.enabled) a->tri.length_cnt = nes->len_lut[(val >> 3) & 0x1F];
        a->tri.linear_reload_flag = 1;
    } else if (addr == 0x400C) {
        a->noi.halt = (val >> 5) & 1; a->noi.const_vol = (val >> 4) & 1; a->noi.vol_env = val & 0x0F;
    } else if (addr == 0x400E) {
        a->noi.mode = (val >> 7) & 1; a->noi.timer_period = nes->noise_lut[val & 0x0F];
    } else if (addr == 0x400F) {
        if (a->noi.enabled) a->noi.length_cnt = nes->len_lut[(val >> 3) & 0x1F];
        a->noi.env_start = 1;
    } else if (addr == 0x4015) {
        a->p[0].enabled = val & 1;
        a->p[1].enabled = (val >> 1) & 1;
        a->tri.enabled = (val >> 2) & 1;
        a->noi.enabled = (val >> 3) & 1;
        if (!a->p[0].enabled) a->p[0].length_cnt = 0;
        if (!a->p[1].enabled) a->p[1].length_cnt = 0;
        if (!a->tri.enabled) a->tri.length_cnt = 0;
        if (!a->noi.enabled) a->noi.length_cnt = 0;
    } else if (addr == 0x4017) {
        a->fc_mode = (val >> 7) & 1;
        a->fc_inhibit = (val >> 6) & 1;
        if (a->fc_inhibit) a->fc_irq = 0;
        a->fc_cyc = 0;
        if (a->fc_mode) {
            apu_clock_quarter(a);
            apu_clock_half(a);
        }
    }
}

static inline float apu_mix_sample(const Apu2A03 *a) {
    float p_sum = 0.0f;
    for (int i = 0; i < 2; i++) {
        const ApuPulse *p = &a->p[i];
        uint16_t target = pulse_sweep_target(p, i);
        if (p->enabled && p->length_cnt > 0 && p->timer_period >= 8 && target <= 0x7FF) {
            if (pulse_duty_bit(p->duty, p->seq_pos)) {
                p_sum += (float)(p->const_vol ? p->vol_env : p->env_decay);
            }
        }
    }
    float pulse_out = (p_sum > 0.0f) ? (95.88f / ((8128.0f / p_sum) + 100.0f)) : 0.0f;

    /* Real 2A03 Triangle holds its last DAC step when silent (zero rest pops; HPF blocks DC)! */
    float tri_v = (float)tri_step_val(a->tri.seq_pos);
    float noi_v = 0.0f;
    if (a->noi.enabled && a->noi.length_cnt > 0 && ((a->noi.lfsr & 1) == 0)) {
        noi_v = (float)(a->noi.const_vol ? a->noi.vol_env : a->noi.env_decay);
    }
    float tnd_denom = (tri_v / 8227.0f) + (noi_v / 12241.0f);
    float tnd_out = (tnd_denom > 0.0f) ? (159.79f / ((1.0f / tnd_denom) + 100.0f)) : 0.0f;
    return pulse_out + tnd_out;
}

static void apu_step_cycles(NES *nes, uint32_t cpu_cycles) {
    Apu2A03 *a = &nes->apu;
    for (uint32_t c = 0; c < cpu_cycles; c++) {
        /* Authentic NTSC 2A03 Frame Counter (exact 7457 / 14913 / 22371 / 29829 or 37281 cycles!) */
        a->fc_cyc++;
        if (a->fc_cyc == 7457U || a->fc_cyc == 22371U) {
            apu_clock_quarter(a);
        } else if (a->fc_cyc == 14913U) {
            apu_clock_quarter(a);
            apu_clock_half(a);
        } else if (!a->fc_mode && a->fc_cyc == 29829U) {
            apu_clock_quarter(a);
            apu_clock_half(a);
            if (!a->fc_inhibit) a->fc_irq = 1;
            a->fc_cyc = 0;
        } else if (a->fc_mode && a->fc_cyc == 37281U) {
            apu_clock_quarter(a);
            apu_clock_half(a);
            a->fc_cyc = 0;
        }

        if (a->tri.timer_val == 0) {
            a->tri.timer_val = a->tri.timer_period;
            if (a->tri.enabled && a->tri.length_cnt > 0 && a->tri.linear_cnt > 0 && a->tri.timer_period >= 2) {
                a->tri.seq_pos = (a->tri.seq_pos + 1) & 31;
            }
        } else {
            a->tri.timer_val--;
        }
        if (a->noi.timer_val == 0) {
            a->noi.timer_val = (a->noi.timer_period > 0U) ? (uint16_t)(a->noi.timer_period - 1U) : 0U;
            uint16_t fb = (a->noi.lfsr & 1) ^ ((a->noi.lfsr >> (a->noi.mode ? 6 : 1)) & 1);
            a->noi.lfsr = (uint16_t)((a->noi.lfsr >> 1) | (fb << 14));
        } else {
            a->noi.timer_val--;
        }
        a->cpu_tick_odd ^= 1;
        if (!a->cpu_tick_odd) {
            for (int i = 0; i < 2; i++) {
                ApuPulse *p = &a->p[i];
                if (p->timer_val == 0) {
                    p->timer_val = p->timer_period;
                    p->seq_pos = (p->seq_pos + 1) & 7;
                } else {
                    p->timer_val--;
                }
            }
        }

        a->sample_sum += apu_mix_sample(a);
        a->sample_n++;
        a->sample_accum += a->sample_rate;
        if (a->sample_accum >= 1789773U) {
            a->sample_accum -= 1789773U;
            float avg = a->sample_sum / (float)a->sample_n;
            a->sample_sum = 0.0f;
            a->sample_n = 0;
            float hp = a->hp_alpha * (a->dc_prev_out + avg - a->dc_prev_in);
            a->dc_prev_in = avg;
            a->dc_prev_out = hp;
            float lp = a->lp_prev + a->lp_alpha * (hp - a->lp_prev);
            a->lp_prev = lp;
            if (a->sample_count < 2048U) {
                nes->audio_buf[a->sample_count++] = lp * 0.72f;
            }
        }
    }
}

/* ── 2C02 PPU & 6502 Bus ─────────────────────────────────────────────────── */
static inline uint16_t ppu_mirror_nt(const NES *nes, uint16_t addr) {
    addr &= 0x0FFF;
    if (nes->v_mirror) return addr & 0x07FF;
    uint16_t nt = (addr >> 10) & 3;
    return ((nt >> 1) << 10) | (addr & 0x03FF);
}

static uint8_t ppu_read_vram(const NES *nes, uint16_t addr) {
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
        uint16_t r = addr & 7;
        if (r == 2) {
            uint8_t s = nes->ppu_status;
            nes->ppu_status &= ~0x80;
            nes->ppu_w = 0;
            return s;
        }
        if (r == 4) return nes->oam[nes->oam_addr];
        if (r == 7) {
            uint16_t va = nes->ppu_v & 0x3FFF;
            uint8_t v = ppu_read_vram(nes, va);
            uint8_t ret = (va < 0x3F00) ? nes->ppu_buf : v;
            nes->ppu_buf = (va < 0x3F00) ? v : ppu_read_vram(nes, (uint16_t)(va - 0x1000));
            nes->ppu_v = (uint16_t)((nes->ppu_v + ((nes->ppu_ctrl & 0x04) ? 32 : 1)) & 0x3FFF);
            return ret;
        }
        return 0;
    }
    if (addr == 0x4015) {
        const Apu2A03 *a = &nes->apu;
        uint8_t st = (uint8_t)((a->p[0].length_cnt > 0 ? 1U : 0U)
                             | (a->p[1].length_cnt > 0 ? 2U : 0U)
                             | (a->tri.length_cnt > 0 ? 4U : 0U)
                             | (a->noi.length_cnt > 0 ? 8U : 0U)
                             | (a->fc_irq ? 0x40U : 0U));
        nes->apu.fc_irq = 0;
        return st;
    }
    if (addr == 0x4016) {
        uint8_t bit = nes->pad_shift & 1;
        if (!nes->pad_strobe) nes->pad_shift = (nes->pad_shift >> 1) | 0x80;
        return (uint8_t)(0x40U | bit);
    }
    if (addr >= 0x8000) {
        if (nes->mapper == 2) {
            if (addr < 0xC000) return nes->prg[(uint32_t)nes->prg_bank * 16384U + (uint32_t)(addr - 0x8000)];
            return nes->prg[(nes->prg_size - 16384U) + (uint32_t)(addr - 0xC000)];
        }
        return nes->prg[(uint32_t)(addr - 0x8000) % nes->prg_size];
    }
    return 0;
}

static void cpu_write(NES *nes, uint16_t addr, uint8_t val) {
    if (addr < 0x2000) { nes->ram[addr & 0x07FF] = val; return; }
    if (addr < 0x4000) {
        uint16_t r = addr & 7;
        if (r == 0) {
            uint8_t prev = nes->ppu_ctrl;
            nes->ppu_ctrl = val;
            nes->ppu_t = (uint16_t)((nes->ppu_t & 0xF3FF) | ((uint16_t)(val & 3) << 10));
            if (!(prev & 0x80) && (val & 0x80) && (nes->ppu_status & 0x80)) cpu_nmi(nes);
        } else if (r == 1) {
            nes->ppu_mask = val;
        } else if (r == 3) {
            if ((nes->ppu_mask & 0x18) && !nes->in_vblank) nes->bad_ppu_writes++;
            nes->oam_addr = val;
        } else if (r == 4) {
            if ((nes->ppu_mask & 0x18) && !nes->in_vblank) nes->bad_ppu_writes++;
            nes->oam[nes->oam_addr++] = val;
        } else if (r == 5) {
            if (!nes->ppu_w) {
                nes->ppu_x = val & 7;
                nes->ppu_t = (uint16_t)((nes->ppu_t & 0xFFE0) | (val >> 3));
            } else {
                nes->ppu_t = (uint16_t)((nes->ppu_t & 0x8C1F) | ((uint16_t)(val & 7) << 12) | ((uint16_t)(val >> 3) << 5));
            }
            nes->ppu_w ^= 1;
        } else if (r == 6) {
            if ((nes->ppu_mask & 0x18) && !nes->in_vblank) nes->bad_ppu_writes++;
            if (!nes->ppu_w) {
                nes->ppu_t = (uint16_t)((nes->ppu_t & 0x00FF) | ((uint16_t)(val & 0x3F) << 8));
            } else {
                nes->ppu_t = (uint16_t)((nes->ppu_t & 0xFF00) | val);
                nes->ppu_v = nes->ppu_t;
            }
            nes->ppu_w ^= 1;
        } else if (r == 7) {
            if ((nes->ppu_mask & 0x18) && !nes->in_vblank) nes->bad_ppu_writes++;
            ppu_write_vram(nes, nes->ppu_v & 0x3FFF, val);
            nes->ppu_v = (uint16_t)((nes->ppu_v + ((nes->ppu_ctrl & 0x04) ? 32 : 1)) & 0x3FFF);
        }
        return;
    }
    if (addr == 0x4014) {
        if ((nes->ppu_mask & 0x18) && !nes->in_vblank) nes->bad_ppu_writes++;
        uint16_t base = (uint16_t)val << 8;
        for (int i = 0; i < 256; i++) nes->oam[(nes->oam_addr + i) & 0xFF] = cpu_read(nes, (uint16_t)(base + i));
        nes->cycles += 513U + (nes->cycles & 1U);
        return;
    }
    if ((addr >= 0x4000 && addr <= 0x4013) || addr == 0x4015 || addr == 0x4017) {
        nes->apu_writes++;
        apu_write(nes, addr, val);
        return;
    }
    if (addr == 0x4016) {
        nes->pad_strobe = val & 1;
        if (nes->pad_strobe) nes->pad_shift = nes->pad_state;
        return;
    }
    if (addr >= 0x8000 && nes->mapper == 2) {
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

static inline uint16_t read16_ind_x(NES *nes, uint8_t z) {
    return read16_zp(nes, (uint8_t)(z + nes->X));
}

static int cpu_step(NES *nes) {
    uint8_t op = cpu_read(nes, nes->PC++);
    uint16_t a, base;
    uint8_t v, z;

    switch (op) {
        /* Complete 151/151 Official MOS 6502 (Ricoh 2A03) Instruction Set! */
        case 0xA9: nes->A = cpu_read(nes, nes->PC++); set_zn(nes, nes->A); nes->cycles += 2; break;
        case 0xA5: z = cpu_read(nes, nes->PC++); nes->A = nes->ram[z]; set_zn(nes, nes->A); nes->cycles += 3; break;
        case 0xB5: z = cpu_read(nes, nes->PC++); nes->A = nes->ram[(uint8_t)(z + nes->X)]; set_zn(nes, nes->A); nes->cycles += 4; break;
        case 0xAD: a = read16(nes, nes->PC); nes->PC += 2; nes->A = cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 4; break;
        case 0xBD: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->X; nes->A = cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;
        case 0xB9: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->Y; nes->A = cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;
        case 0xA1: z = cpu_read(nes, nes->PC++); a = read16_ind_x(nes, z); nes->A = cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 6; break;
        case 0xB1: z = cpu_read(nes, nes->PC++); base = read16_zp(nes, z); a = base + nes->Y; nes->A = cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 5 + (((base ^ a) & 0xFF00) ? 1 : 0); break;

        case 0xA2: nes->X = cpu_read(nes, nes->PC++); set_zn(nes, nes->X); nes->cycles += 2; break;
        case 0xA6: z = cpu_read(nes, nes->PC++); nes->X = nes->ram[z]; set_zn(nes, nes->X); nes->cycles += 3; break;
        case 0xB6: z = cpu_read(nes, nes->PC++); nes->X = nes->ram[(uint8_t)(z + nes->Y)]; set_zn(nes, nes->X); nes->cycles += 4; break;
        case 0xAE: a = read16(nes, nes->PC); nes->PC += 2; nes->X = cpu_read(nes, a); set_zn(nes, nes->X); nes->cycles += 4; break;
        case 0xBE: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->Y; nes->X = cpu_read(nes, a); set_zn(nes, nes->X); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;

        case 0xA0: nes->Y = cpu_read(nes, nes->PC++); set_zn(nes, nes->Y); nes->cycles += 2; break;
        case 0xA4: z = cpu_read(nes, nes->PC++); nes->Y = nes->ram[z]; set_zn(nes, nes->Y); nes->cycles += 3; break;
        case 0xB4: z = cpu_read(nes, nes->PC++); nes->Y = nes->ram[(uint8_t)(z + nes->X)]; set_zn(nes, nes->Y); nes->cycles += 4; break;
        case 0xAC: a = read16(nes, nes->PC); nes->PC += 2; nes->Y = cpu_read(nes, a); set_zn(nes, nes->Y); nes->cycles += 4; break;
        case 0xBC: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->X; nes->Y = cpu_read(nes, a); set_zn(nes, nes->Y); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;

        case 0x85: z = cpu_read(nes, nes->PC++); nes->ram[z] = nes->A; nes->cycles += 3; break;
        case 0x95: z = cpu_read(nes, nes->PC++); nes->ram[(uint8_t)(z + nes->X)] = nes->A; nes->cycles += 4; break;
        case 0x8D: a = read16(nes, nes->PC); nes->PC += 2; cpu_write(nes, a, nes->A); nes->cycles += 4; break;
        case 0x9D: a = read16(nes, nes->PC) + nes->X; nes->PC += 2; cpu_write(nes, a, nes->A); nes->cycles += 5; break;
        case 0x99: a = read16(nes, nes->PC) + nes->Y; nes->PC += 2; cpu_write(nes, a, nes->A); nes->cycles += 5; break;
        case 0x81: z = cpu_read(nes, nes->PC++); a = read16_ind_x(nes, z); cpu_write(nes, a, nes->A); nes->cycles += 6; break;
        case 0x91: z = cpu_read(nes, nes->PC++); a = read16_zp(nes, z) + nes->Y; cpu_write(nes, a, nes->A); nes->cycles += 6; break;
        case 0x86: z = cpu_read(nes, nes->PC++); nes->ram[z] = nes->X; nes->cycles += 3; break;
        case 0x96: z = cpu_read(nes, nes->PC++); nes->ram[(uint8_t)(z + nes->Y)] = nes->X; nes->cycles += 4; break;
        case 0x8E: a = read16(nes, nes->PC); nes->PC += 2; cpu_write(nes, a, nes->X); nes->cycles += 4; break;
        case 0x84: z = cpu_read(nes, nes->PC++); nes->ram[z] = nes->Y; nes->cycles += 3; break;
        case 0x94: z = cpu_read(nes, nes->PC++); nes->ram[(uint8_t)(z + nes->X)] = nes->Y; nes->cycles += 4; break;
        case 0x8C: a = read16(nes, nes->PC); nes->PC += 2; cpu_write(nes, a, nes->Y); nes->cycles += 4; break;

        case 0xAA: nes->X = nes->A; set_zn(nes, nes->X); nes->cycles += 2; break;
        case 0xA8: nes->Y = nes->A; set_zn(nes, nes->Y); nes->cycles += 2; break;
        case 0x8A: nes->A = nes->X; set_zn(nes, nes->A); nes->cycles += 2; break;
        case 0x98: nes->A = nes->Y; set_zn(nes, nes->A); nes->cycles += 2; break;
        case 0x9A: nes->SP = nes->X; nes->cycles += 2; break;
        case 0xBA: nes->X = nes->SP; set_zn(nes, nes->X); nes->cycles += 2; break;

        case 0x48: push8(nes, nes->A); nes->cycles += 3; break;
        case 0x68: nes->A = pull8(nes); set_zn(nes, nes->A); nes->cycles += 4; break;
        case 0x08: push8(nes, nes->P | FLAG_B | FLAG_U); nes->cycles += 3; break;
        case 0x28: nes->P = (pull8(nes) & ~FLAG_B) | FLAG_U; nes->cycles += 4; break;

        case 0x69: do_adc(nes, cpu_read(nes, nes->PC++)); nes->cycles += 2; break;
        case 0x65: z = cpu_read(nes, nes->PC++); do_adc(nes, nes->ram[z]); nes->cycles += 3; break;
        case 0x75: z = cpu_read(nes, nes->PC++); do_adc(nes, nes->ram[(uint8_t)(z + nes->X)]); nes->cycles += 4; break;
        case 0x6D: a = read16(nes, nes->PC); nes->PC += 2; do_adc(nes, cpu_read(nes, a)); nes->cycles += 4; break;
        case 0x7D: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->X; do_adc(nes, cpu_read(nes, a)); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;
        case 0x79: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->Y; do_adc(nes, cpu_read(nes, a)); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;
        case 0x61: z = cpu_read(nes, nes->PC++); a = read16_ind_x(nes, z); do_adc(nes, cpu_read(nes, a)); nes->cycles += 6; break;
        case 0x71: z = cpu_read(nes, nes->PC++); base = read16_zp(nes, z); a = base + nes->Y; do_adc(nes, cpu_read(nes, a)); nes->cycles += 5 + (((base ^ a) & 0xFF00) ? 1 : 0); break;

        case 0xE9: do_sbc(nes, cpu_read(nes, nes->PC++)); nes->cycles += 2; break;
        case 0xE5: z = cpu_read(nes, nes->PC++); do_sbc(nes, nes->ram[z]); nes->cycles += 3; break;
        case 0xF5: z = cpu_read(nes, nes->PC++); do_sbc(nes, nes->ram[(uint8_t)(z + nes->X)]); nes->cycles += 4; break;
        case 0xED: a = read16(nes, nes->PC); nes->PC += 2; do_sbc(nes, cpu_read(nes, a)); nes->cycles += 4; break;
        case 0xFD: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->X; do_sbc(nes, cpu_read(nes, a)); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;
        case 0xF9: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->Y; do_sbc(nes, cpu_read(nes, a)); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;
        case 0xE1: z = cpu_read(nes, nes->PC++); a = read16_ind_x(nes, z); do_sbc(nes, cpu_read(nes, a)); nes->cycles += 6; break;
        case 0xF1: z = cpu_read(nes, nes->PC++); base = read16_zp(nes, z); a = base + nes->Y; do_sbc(nes, cpu_read(nes, a)); nes->cycles += 5 + (((base ^ a) & 0xFF00) ? 1 : 0); break;

        case 0x29: nes->A &= cpu_read(nes, nes->PC++); set_zn(nes, nes->A); nes->cycles += 2; break;
        case 0x25: nes->A &= nes->ram[cpu_read(nes, nes->PC++)]; set_zn(nes, nes->A); nes->cycles += 3; break;
        case 0x35: z = cpu_read(nes, nes->PC++); nes->A &= nes->ram[(uint8_t)(z + nes->X)]; set_zn(nes, nes->A); nes->cycles += 4; break;
        case 0x2D: a = read16(nes, nes->PC); nes->PC += 2; nes->A &= cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 4; break;
        case 0x3D: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->X; nes->A &= cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;
        case 0x39: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->Y; nes->A &= cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;
        case 0x21: z = cpu_read(nes, nes->PC++); a = read16_ind_x(nes, z); nes->A &= cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 6; break;
        case 0x31: z = cpu_read(nes, nes->PC++); base = read16_zp(nes, z); a = base + nes->Y; nes->A &= cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 5 + (((base ^ a) & 0xFF00) ? 1 : 0); break;

        case 0x09: nes->A |= cpu_read(nes, nes->PC++); set_zn(nes, nes->A); nes->cycles += 2; break;
        case 0x05: nes->A |= nes->ram[cpu_read(nes, nes->PC++)]; set_zn(nes, nes->A); nes->cycles += 3; break;
        case 0x15: z = cpu_read(nes, nes->PC++); nes->A |= nes->ram[(uint8_t)(z + nes->X)]; set_zn(nes, nes->A); nes->cycles += 4; break;
        case 0x0D: a = read16(nes, nes->PC); nes->PC += 2; nes->A |= cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 4; break;
        case 0x1D: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->X; nes->A |= cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;
        case 0x19: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->Y; nes->A |= cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;
        case 0x01: z = cpu_read(nes, nes->PC++); a = read16_ind_x(nes, z); nes->A |= cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 6; break;
        case 0x11: z = cpu_read(nes, nes->PC++); base = read16_zp(nes, z); a = base + nes->Y; nes->A |= cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 5 + (((base ^ a) & 0xFF00) ? 1 : 0); break;

        case 0x49: nes->A ^= cpu_read(nes, nes->PC++); set_zn(nes, nes->A); nes->cycles += 2; break;
        case 0x45: nes->A ^= nes->ram[cpu_read(nes, nes->PC++)]; set_zn(nes, nes->A); nes->cycles += 3; break;
        case 0x55: z = cpu_read(nes, nes->PC++); nes->A ^= nes->ram[(uint8_t)(z + nes->X)]; set_zn(nes, nes->A); nes->cycles += 4; break;
        case 0x4D: a = read16(nes, nes->PC); nes->PC += 2; nes->A ^= cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 4; break;
        case 0x5D: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->X; nes->A ^= cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;
        case 0x59: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->Y; nes->A ^= cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;
        case 0x41: z = cpu_read(nes, nes->PC++); a = read16_ind_x(nes, z); nes->A ^= cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 6; break;
        case 0x51: z = cpu_read(nes, nes->PC++); base = read16_zp(nes, z); a = base + nes->Y; nes->A ^= cpu_read(nes, a); set_zn(nes, nes->A); nes->cycles += 5 + (((base ^ a) & 0xFF00) ? 1 : 0); break;

        case 0x24: v = nes->ram[cpu_read(nes, nes->PC++)]; nes->P = (nes->P & ~(FLAG_Z|FLAG_V|FLAG_N)) | ((nes->A & v) == 0 ? FLAG_Z : 0) | (v & (FLAG_V|FLAG_N)); nes->cycles += 3; break;
        case 0x2C: a = read16(nes, nes->PC); nes->PC += 2; v = cpu_read(nes, a); nes->P = (nes->P & ~(FLAG_Z|FLAG_V|FLAG_N)) | ((nes->A & v) == 0 ? FLAG_Z : 0) | (v & (FLAG_V|FLAG_N)); nes->cycles += 4; break;

        case 0xC9: do_cmp(nes, nes->A, cpu_read(nes, nes->PC++)); nes->cycles += 2; break;
        case 0xC5: do_cmp(nes, nes->A, nes->ram[cpu_read(nes, nes->PC++)]); nes->cycles += 3; break;
        case 0xD5: z = cpu_read(nes, nes->PC++); do_cmp(nes, nes->A, nes->ram[(uint8_t)(z + nes->X)]); nes->cycles += 4; break;
        case 0xCD: a = read16(nes, nes->PC); nes->PC += 2; do_cmp(nes, nes->A, cpu_read(nes, a)); nes->cycles += 4; break;
        case 0xDD: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->X; do_cmp(nes, nes->A, cpu_read(nes, a)); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;
        case 0xD9: base = read16(nes, nes->PC); nes->PC += 2; a = base + nes->Y; do_cmp(nes, nes->A, cpu_read(nes, a)); nes->cycles += 4 + (((base ^ a) & 0xFF00) ? 1 : 0); break;
        case 0xC1: z = cpu_read(nes, nes->PC++); a = read16_ind_x(nes, z); do_cmp(nes, nes->A, cpu_read(nes, a)); nes->cycles += 6; break;
        case 0xD1: z = cpu_read(nes, nes->PC++); base = read16_zp(nes, z); a = base + nes->Y; do_cmp(nes, nes->A, cpu_read(nes, a)); nes->cycles += 5 + (((base ^ a) & 0xFF00) ? 1 : 0); break;
        case 0xE0: do_cmp(nes, nes->X, cpu_read(nes, nes->PC++)); nes->cycles += 2; break;
        case 0xE4: do_cmp(nes, nes->X, nes->ram[cpu_read(nes, nes->PC++)]); nes->cycles += 3; break;
        case 0xEC: a = read16(nes, nes->PC); nes->PC += 2; do_cmp(nes, nes->X, cpu_read(nes, a)); nes->cycles += 4; break;
        case 0xC0: do_cmp(nes, nes->Y, cpu_read(nes, nes->PC++)); nes->cycles += 2; break;
        case 0xC4: do_cmp(nes, nes->Y, nes->ram[cpu_read(nes, nes->PC++)]); nes->cycles += 3; break;
        case 0xCC: a = read16(nes, nes->PC); nes->PC += 2; do_cmp(nes, nes->Y, cpu_read(nes, a)); nes->cycles += 4; break;

        case 0xE6: z = cpu_read(nes, nes->PC++); nes->ram[z]++; set_zn(nes, nes->ram[z]); nes->cycles += 5; break;
        case 0xF6: z = cpu_read(nes, nes->PC++); v = ++nes->ram[(uint8_t)(z + nes->X)]; set_zn(nes, v); nes->cycles += 6; break;
        case 0xEE: a = read16(nes, nes->PC); nes->PC += 2; v = (uint8_t)(cpu_read(nes, a) + 1U); cpu_write(nes, a, v); set_zn(nes, v); nes->cycles += 6; break;
        case 0xFE: a = (uint16_t)(read16(nes, nes->PC) + nes->X); nes->PC += 2; v = (uint8_t)(cpu_read(nes, a) + 1U); cpu_write(nes, a, v); set_zn(nes, v); nes->cycles += 7; break;
        case 0xC6: z = cpu_read(nes, nes->PC++); nes->ram[z]--; set_zn(nes, nes->ram[z]); nes->cycles += 5; break;
        case 0xD6: z = cpu_read(nes, nes->PC++); v = --nes->ram[(uint8_t)(z + nes->X)]; set_zn(nes, v); nes->cycles += 6; break;
        case 0xCE: a = read16(nes, nes->PC); nes->PC += 2; v = (uint8_t)(cpu_read(nes, a) - 1U); cpu_write(nes, a, v); set_zn(nes, v); nes->cycles += 6; break;
        case 0xDE: a = (uint16_t)(read16(nes, nes->PC) + nes->X); nes->PC += 2; v = (uint8_t)(cpu_read(nes, a) - 1U); cpu_write(nes, a, v); set_zn(nes, v); nes->cycles += 7; break;
        case 0xE8: nes->X++; set_zn(nes, nes->X); nes->cycles += 2; break;
        case 0xCA: nes->X--; set_zn(nes, nes->X); nes->cycles += 2; break;
        case 0xC8: nes->Y++; set_zn(nes, nes->Y); nes->cycles += 2; break;
        case 0x88: nes->Y--; set_zn(nes, nes->Y); nes->cycles += 2; break;

        case 0x0A: nes->P = (nes->P & ~FLAG_C) | ((nes->A >> 7) & 1); nes->A <<= 1; set_zn(nes, nes->A); nes->cycles += 2; break;
        case 0x06: z = cpu_read(nes, nes->PC++); nes->P = (nes->P & ~FLAG_C) | ((nes->ram[z] >> 7) & 1); nes->ram[z] <<= 1; set_zn(nes, nes->ram[z]); nes->cycles += 5; break;
        case 0x16: z = (uint8_t)(cpu_read(nes, nes->PC++) + nes->X); nes->P = (nes->P & ~FLAG_C) | ((nes->ram[z] >> 7) & 1); nes->ram[z] <<= 1; set_zn(nes, nes->ram[z]); nes->cycles += 6; break;
        case 0x0E: a = read16(nes, nes->PC); nes->PC += 2; v = cpu_read(nes, a); nes->P = (nes->P & ~FLAG_C) | ((v >> 7) & 1); v <<= 1; cpu_write(nes, a, v); set_zn(nes, v); nes->cycles += 6; break;
        case 0x1E: a = (uint16_t)(read16(nes, nes->PC) + nes->X); nes->PC += 2; v = cpu_read(nes, a); nes->P = (nes->P & ~FLAG_C) | ((v >> 7) & 1); v <<= 1; cpu_write(nes, a, v); set_zn(nes, v); nes->cycles += 7; break;

        case 0x4A: nes->P = (nes->P & ~FLAG_C) | (nes->A & 1); nes->A >>= 1; set_zn(nes, nes->A); nes->cycles += 2; break;
        case 0x46: z = cpu_read(nes, nes->PC++); nes->P = (nes->P & ~FLAG_C) | (nes->ram[z] & 1); nes->ram[z] >>= 1; set_zn(nes, nes->ram[z]); nes->cycles += 5; break;
        case 0x56: z = (uint8_t)(cpu_read(nes, nes->PC++) + nes->X); nes->P = (nes->P & ~FLAG_C) | (nes->ram[z] & 1); nes->ram[z] >>= 1; set_zn(nes, nes->ram[z]); nes->cycles += 6; break;
        case 0x4E: a = read16(nes, nes->PC); nes->PC += 2; v = cpu_read(nes, a); nes->P = (nes->P & ~FLAG_C) | (v & 1); v >>= 1; cpu_write(nes, a, v); set_zn(nes, v); nes->cycles += 6; break;
        case 0x5E: a = (uint16_t)(read16(nes, nes->PC) + nes->X); nes->PC += 2; v = cpu_read(nes, a); nes->P = (nes->P & ~FLAG_C) | (v & 1); v >>= 1; cpu_write(nes, a, v); set_zn(nes, v); nes->cycles += 7; break;

        case 0x2A: v = (nes->P & FLAG_C) ? 1 : 0; nes->P = (nes->P & ~FLAG_C) | ((nes->A >> 7) & 1); nes->A = (uint8_t)((nes->A << 1) | v); set_zn(nes, nes->A); nes->cycles += 2; break;
        case 0x26: z = cpu_read(nes, nes->PC++); v = (nes->P & FLAG_C) ? 1 : 0; nes->P = (nes->P & ~FLAG_C) | ((nes->ram[z] >> 7) & 1); nes->ram[z] = (uint8_t)((nes->ram[z] << 1) | v); set_zn(nes, nes->ram[z]); nes->cycles += 5; break;
        case 0x36: z = (uint8_t)(cpu_read(nes, nes->PC++) + nes->X); v = (nes->P & FLAG_C) ? 1 : 0; nes->P = (nes->P & ~FLAG_C) | ((nes->ram[z] >> 7) & 1); nes->ram[z] = (uint8_t)((nes->ram[z] << 1) | v); set_zn(nes, nes->ram[z]); nes->cycles += 6; break;
        case 0x2E: a = read16(nes, nes->PC); nes->PC += 2; z = cpu_read(nes, a); v = (nes->P & FLAG_C) ? 1 : 0; nes->P = (nes->P & ~FLAG_C) | ((z >> 7) & 1); z = (uint8_t)((z << 1) | v); cpu_write(nes, a, z); set_zn(nes, z); nes->cycles += 6; break;
        case 0x3E: a = (uint16_t)(read16(nes, nes->PC) + nes->X); nes->PC += 2; z = cpu_read(nes, a); v = (nes->P & FLAG_C) ? 1 : 0; nes->P = (nes->P & ~FLAG_C) | ((z >> 7) & 1); z = (uint8_t)((z << 1) | v); cpu_write(nes, a, z); set_zn(nes, z); nes->cycles += 7; break;

        case 0x6A: v = (nes->P & FLAG_C) ? 0x80 : 0; nes->P = (nes->P & ~FLAG_C) | (nes->A & 1); nes->A = (uint8_t)((nes->A >> 1) | v); set_zn(nes, nes->A); nes->cycles += 2; break;
        case 0x66: z = cpu_read(nes, nes->PC++); v = (nes->P & FLAG_C) ? 0x80 : 0; nes->P = (nes->P & ~FLAG_C) | (nes->ram[z] & 1); nes->ram[z] = (uint8_t)((nes->ram[z] >> 1) | v); set_zn(nes, nes->ram[z]); nes->cycles += 5; break;
        case 0x76: z = (uint8_t)(cpu_read(nes, nes->PC++) + nes->X); v = (nes->P & FLAG_C) ? 0x80 : 0; nes->P = (nes->P & ~FLAG_C) | (nes->ram[z] & 1); nes->ram[z] = (uint8_t)((nes->ram[z] >> 1) | v); set_zn(nes, nes->ram[z]); nes->cycles += 6; break;
        case 0x6E: a = read16(nes, nes->PC); nes->PC += 2; z = cpu_read(nes, a); v = (nes->P & FLAG_C) ? 0x80 : 0; nes->P = (nes->P & ~FLAG_C) | (z & 1); z = (uint8_t)((z >> 1) | v); cpu_write(nes, a, z); set_zn(nes, z); nes->cycles += 6; break;
        case 0x7E: a = (uint16_t)(read16(nes, nes->PC) + nes->X); nes->PC += 2; z = cpu_read(nes, a); v = (nes->P & FLAG_C) ? 0x80 : 0; nes->P = (nes->P & ~FLAG_C) | (z & 1); z = (uint8_t)((z >> 1) | v); cpu_write(nes, a, z); set_zn(nes, z); nes->cycles += 7; break;

        case 0x10: do_branch(nes, !(nes->P & FLAG_N)); break;
        case 0x30: do_branch(nes,  (nes->P & FLAG_N)); break;
        case 0x50: do_branch(nes, !(nes->P & FLAG_V)); break;
        case 0x70: do_branch(nes,  (nes->P & FLAG_V)); break;
        case 0x90: do_branch(nes, !(nes->P & FLAG_C)); break;
        case 0xB0: do_branch(nes,  (nes->P & FLAG_C)); break;
        case 0xD0: do_branch(nes, !(nes->P & FLAG_Z)); break;
        case 0xF0: do_branch(nes,  (nes->P & FLAG_Z)); break;

        case 0x4C: nes->PC = read16(nes, nes->PC); nes->cycles += 3; break;
        case 0x6C: {
            a = read16(nes, nes->PC);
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
        case 0x00: {
            nes->PC++;
            push8(nes, (uint8_t)(nes->PC >> 8));
            push8(nes, (uint8_t)(nes->PC & 0xFF));
            push8(nes, (uint8_t)(nes->P | FLAG_B | FLAG_U));
            nes->P |= FLAG_I;
            nes->PC = read16(nes, 0xFFFE);
            nes->cycles += 7;
            break;
        }

        case 0x18: nes->P &= ~FLAG_C; nes->cycles += 2; break;
        case 0x38: nes->P |=  FLAG_C; nes->cycles += 2; break;
        case 0x58: nes->P &= ~FLAG_I; nes->cycles += 2; break;
        case 0x78: nes->P |=  FLAG_I; nes->cycles += 2; break;
        case 0xB8: nes->P &= ~FLAG_V; nes->cycles += 2; break;
        case 0xD8: nes->P &= ~FLAG_D; nes->cycles += 2; break;
        case 0xF8: nes->P |=  FLAG_D; nes->cycles += 2; break;
        case 0xEA: nes->cycles += 2; break;
        default:
            nes->halted = 1;
            return -1;
    }
    return 1;
}

static void render_ppu_rgba(NES *nes) {
    mem_zero(nes->bg_opaque, sizeof(nes->bg_opaque));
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
        if (scroll_y < 240) {
            if (raw_y >= 240) { raw_y -= 240; nt_y ^= 1; }
        } else if (raw_y >= 256) {
            raw_y -= 256;
        }
        int ty = raw_y >> 3;
        uint32_t row_off = (uint32_t)y * 256U;
        for (int x = 0; x < 256; x++) {
            uint8_t ci = bg_idx & gray_mask;
            if (show_bg && (bg_left8 || x >= 8)) {
                int raw_x = x + scroll_x;
                uint8_t nt_x = base_nt_x;
                if (raw_x >= 256) { raw_x -= 256; nt_x ^= 1; }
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
                    nes->bg_opaque[y][x] = 1;
                }
            }
            nes->fb_rgba[row_off + (uint32_t)x] = nes->pal64[ci];
        }
    }

    if (show_sp) {
        int sp_h = (nes->ppu_ctrl & 0x20) ? 16 : 8;
        for (int y = 0; y < 240; y++) {
            int found = 0;
            for (int s = 0; s < 64; s++) {
                int sy = (int)nes->oam[s * 4 + 0] + 1;
                if (y >= sy && y < sy + sp_h && sy < 240) {
                    if (found < 8) nes->line_sp[found++] = s;
                    else break;
                }
            }
            mem_zero(nes->sp_claimed, 256);
            uint32_t row_off = (uint32_t)y * 256U;
            for (int k = 0; k < found; k++) {
                int s = nes->line_sp[k];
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
                    if (nes->sp_claimed[px_x]) continue;
                    int bit = (attr & 0x40) ? dx : (7 - dx);
                    uint8_t px = (uint8_t)(((lo >> bit) & 1) | (((hi >> bit) & 1) << 1));
                    if (px == 0) continue;
                    nes->sp_claimed[px_x] = 1;
                    if (behind_bg && nes->bg_opaque[y][px_x]) continue;
                    uint8_t ci = (nes->palette[16 + pal_id * 4 + px] & 0x3F) & gray_mask;
                    nes->fb_rgba[row_off + (uint32_t)px_x] = nes->pal64[ci];
                }
            }
        }
    }

    if (nes->ppu_mask & 0xE0) {
        int emp_r = (nes->ppu_mask & 0x20) ? 1 : 0;
        int emp_g = (nes->ppu_mask & 0x40) ? 1 : 0;
        int emp_b = (nes->ppu_mask & 0x80) ? 1 : 0;
        int all3 = emp_r && emp_g && emp_b;
        for (uint32_t i = 0; i < 256U * 240U; i++) {
            uint32_t c = nes->fb_rgba[i];
            uint8_t r = (uint8_t)(c & 0xFF);
            uint8_t g = (uint8_t)((c >> 8) & 0xFF);
            uint8_t b = (uint8_t)((c >> 16) & 0xFF);
            if (all3 || !emp_r) r = (uint8_t)((r * 3U) >> 2);
            if (all3 || !emp_g) g = (uint8_t)((g * 3U) >> 2);
            if (all3 || !emp_b) b = (uint8_t)((b * 3U) >> 2);
            nes->fb_rgba[i] = pack_rgba(r, g, b);
        }
    }
}

static void update_telemetry(NES *nes) {
    uint32_t *t = nes->telemetry;
    t[0] = nes->PC;
    t[1] = nes->A;
    t[2] = nes->X;
    t[3] = nes->Y;
    t[4] = nes->SP;
    t[5] = (uint32_t)(nes->cycles & 0xFFFFFFFFULL);
    t[6] = (uint32_t)(nes->cycles >> 32);
    t[7] = nes->mapper;
    t[8] = nes->prg_bank;
    t[9] = nes->chr_is_ram;
    t[10] = nes->bad_ppu_writes;
    t[11] = nes->apu_writes;
    t[12] = nes->ram[0xFD];
    t[13] = (uint32_t)nes->last_inf_cycles;
    t[14] = nes->screen_count;
    t[15] = nes->ram[0x9B];
    t[16] = (uint32_t)nes->ram[0x078A] * 10000U + (uint32_t)nes->ram[0x078B] * 100U;
    t[17] = nes->ram[0x9D];
    t[18] = nes->ram[0x9C];
    t[19] = nes->ram[0x07A1];
    t[20] = nes->ram[0x07A5];
    t[21] = nes->ram[0x07A6];
    t[22] = nes->ram[0x079E];
    t[23] = nes->ram[0x90];
    t[24] = nes->ram[0x91];
    t[25] = (nes->ram[0xFD] == 1 && nes->gen_start_cyc > 0)
        ? (uint32_t)(nes->cycles - nes->gen_start_cyc) : 0U;
    t[26] = nes->halted;
    t[27] = nes->prg_size / 1024U;
    t[28] = (uint32_t)nes->chr_banks * 8U;
    t[29] = nes->pad_state;
    t[30] = nes->apu.sample_count;
    t[31] = (uint32_t)(nes->ram[0xF7] & 1U)
          | ((uint32_t)(nes->ram[0x07C5] & 1U) << 1)
          | ((uint32_t)(nes->ram[0xF8] & 1U) << 2)
          | ((uint32_t)nes->min_sp << 8)
          | ((uint32_t)nes->ram[0x0789] << 16);
}

/* ── Exported Zero-Relocation WebAssembly Entrypoints ────────────────────── */
WASM_EXPORT("nes_layout_info") void nes_layout_info(uint32_t *out7) {
    out7[0] = (uint32_t)offsetof(NES, rom_buf);
    out7[1] = (uint32_t)offsetof(NES, fb_rgba);
    out7[2] = (uint32_t)offsetof(NES, audio_buf);
    out7[3] = (uint32_t)offsetof(NES, telemetry);
    out7[4] = (uint32_t)offsetof(NES, ram);
    out7[5] = (uint32_t)sizeof(NES);
    out7[6] = (uint32_t)sizeof(((NES *)0)->rom_buf);
}

WASM_EXPORT("nes_set_pad") void nes_set_pad(NES *nes, uint32_t mask) {
    nes->pad_state = (uint8_t)(mask & 0xFFU);
}

WASM_EXPORT("nes_set_sample_rate") void nes_set_sample_rate(NES *nes, uint32_t sr) {
    if (sr < 8000U) sr = 8000U;
    if (sr > 96000U) sr = 96000U;
    nes->apu.sample_rate = sr;
    nes->apu.sample_accum = 0;
    apu_update_filters(&nes->apu);
}

WASM_EXPORT("nes_load_rom") int32_t nes_load_rom(NES *nes, uint32_t len) {
    if (len < 16U || len > sizeof(nes->rom_buf)) return -1;
    uint8_t *rb = nes->rom_buf;
    if (rb[0] != 'N' || rb[1] != 'E' || rb[2] != 'S' || rb[3] != 0x1A) return -2;
    uint8_t prg_banks = rb[4];
    uint8_t chr_banks = rb[5];
    if (rb[6] & 0x04) return -3;
    /* Guard against legacy dirty iNES headers (bytes 12..15 non-zero) */
    uint8_t mapper = (rb[6] >> 4) & 0x0F;
    if ((rb[7] & 0x0C) == 0 && rb[12] == 0 && rb[13] == 0 && rb[14] == 0 && rb[15] == 0) {
        mapper |= (rb[7] & 0xF0);
    }
    if (prg_banks == 0 || chr_banks > 1) return -4;
    if (mapper == 0) {
        if (prg_banks != 1 && prg_banks != 2) return -4;
    } else if (mapper == 2) {
        if (prg_banks < 2 || prg_banks > 16 || (prg_banks & (prg_banks - 1)) != 0) return -4;
    } else {
        return -5;
    }
    uint32_t prg_size = (uint32_t)prg_banks * 16384U;
    uint32_t chr_size = (uint32_t)chr_banks * 8192U;
    if (prg_size > sizeof(nes->prg) || 16U + prg_size + chr_size > len) return -6;

    /* Zero everything before rom_buf so rom_buf stays intact */
    mem_zero(nes, (uint32_t)offsetof(NES, rom_buf));
    mem_zero(nes->fb_rgba, sizeof(nes->fb_rgba));
    mem_zero(nes->audio_buf, sizeof(nes->audio_buf));
    mem_zero(nes->telemetry, sizeof(nes->telemetry));
    init_luts(nes);

    nes->mapper = mapper;
    nes->v_mirror = rb[6] & 1;
    nes->prg_size = prg_size;
    nes->chr_banks = chr_banks;
    nes->chr_is_ram = (chr_banks == 0) ? 1 : 0;
    mem_copy(nes->prg, rb + 16U, prg_size);
    if (chr_size > 0) mem_copy(nes->chr, rb + 16U + prg_size, chr_size);

    nes->apu.sample_rate = 44100U;
    apu_update_filters(&nes->apu);
    nes->apu.tri.seq_pos = 15U; /* DAC step 0 at power-on */
    nes->apu.noi.lfsr = 1;
    nes->apu.noi.timer_period = nes->noise_lut[0];
    nes->SP = 0xFD;
    nes->min_sp = 0xFD;
    nes->P = FLAG_I | FLAG_U;
    nes->PC = read16(nes, 0xFFFC);
    nes->next_vblank = 29780ULL;
    update_telemetry(nes);
    return 0;
}

WASM_EXPORT("nes_step_frame") int32_t nes_step_frame(NES *nes) {
    if (nes->halted) return -1;
    nes->apu.sample_count = 0;

    uint64_t target_end = nes->next_vblank;

    while (nes->cycles < target_end) {
        if (nes->vblank_clear_at != 0ULL && nes->cycles >= nes->vblank_clear_at) {
            nes->ppu_status &= ~0x80;
            nes->in_vblank = 0;
            nes->vblank_clear_at = 0ULL;
        }
        uint64_t before = nes->cycles;
        if (cpu_step(nes) <= 0) {
            update_telemetry(nes);
            return -1;
        }
        uint32_t delta = (uint32_t)(nes->cycles - before);
        apu_step_cycles(nes, delta);

        uint8_t cur_ts = nes->ram[0xFD];
        if (cur_ts == 1 && nes->prev_telem_start == 0) {
            nes->gen_start_cyc = nes->cycles;
        } else if (cur_ts == 0 && nes->prev_telem_start == 1 && nes->gen_start_cyc > 0) {
            nes->last_inf_cycles = nes->cycles - nes->gen_start_cyc;
            nes->gen_start_cyc = 0;
        }
        nes->prev_telem_start = cur_ts;

        if (nes->ram[0xFE] != nes->last_seen_gen) {
            nes->last_seen_gen = nes->ram[0xFE];
            nes->screen_count++;
        }
    }

    nes->ppu_status |= 0x80;
    nes->in_vblank = 1;
    nes->vblank_clear_at = target_end + 2273ULL;
    nes->frame_num++;
    nes->next_vblank = target_end + ((nes->frame_num & 1ULL) ? 29781ULL : 29780ULL);
    if (nes->ppu_ctrl & 0x80) {
        uint64_t before = nes->cycles;
        cpu_nmi(nes);
        apu_step_cycles(nes, (uint32_t)(nes->cycles - before));
    }

    render_ppu_rgba(nes);
    update_telemetry(nes);
    return 0;
}
