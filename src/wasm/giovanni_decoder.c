/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com> */
/*
 * Endless Super Giovanni — Ultra-Compact Zero-Dependency Micro-WASM / Embedded C99 Decoder (v2 / GIO4)
 *
 * Exact inference kernel for QAT-trained ConditionedTileDecoder (base_ch=24, fc_bottleneck=64, 169,794 params)
 * with BatchNorm2d folded, INT4 weights on fc0/fc2/d0/d1 (2 weights/byte), INT8 weights on d2 tile head,
 * dynamic UINT8 ReLU activations, sparse one-hot prev_edge lookup, and explicit 128-bit WebAssembly SIMD
 * (16-byte / 32-INT4 weight loads, hoisted per-pixel u16x8 tap extends, `wasm_i32x4_dot_i16x8`, 4x4
 * transpose horizontal sums, inverted register-resident d2 head, and SIMD128 IEEE-754 quantization).
 *
 * Targets BOTH:
 *   1. Browser WebAssembly SIMD (< 7 KiB standalone .wasm + 91.53 KiB weights = < 98.5 KiB total AI, 0 deps!)
 *      clang --target=wasm32 -std=c99 -Os -msimd128 -mnontrapping-fptoint -fno-math-errno -nostdlib -fno-builtin -c src/wasm/giovanni_decoder.c
 *   2. Portable scalar C99 for embedded microcontrollers (e.g. RP2350 / ARM Cortex-M33: 91.53 KiB weights + 18.39 KiB RAM)
 *
 * Exact memory contract (fits inside TWO 64 KiB WebAssembly pages = 128 KiB total linear RAM):
 *   - z             : float[32]      (latent style seed; non-finite values sanitized to 0.0f)
 *   - prev_edge_ids : uint8_t[32]    (16 x 2 right edge tile IDs in 0..9 — clamped to 0 if >= 10)
 *   - difficulty    : float          (scalar clamped to [0.0, 1.0])
 *   - weights_bin   : uint8_t[93728] (91.53 KiB GIO4 binary, validated header & length)
 *   - weights_len   : uint32_t       (must be >= 93728)
 *   - scratch_bytes : uint8_t[18832] (18.39 KiB 16-byte aligned scratch RAM; telemetry at [18816..18831])
 *   - scratch_len   : uint32_t       (must be >= 18832)
 *   - out_tiles     : uint8_t[448]   (14 x 32 argmax tile IDs in 0..9)
 *   - returns       : int32_t        (0 = OK; -1 = null ptr, -2 = bad len, -3 = unaligned scratch, -4 = bad header)
 */

#include <stdint.h>

#pragma STDC FP_CONTRACT OFF

#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

#ifdef __wasm__
#define GIO_EXPORT(name) __attribute__((export_name(name)))
#else
#define GIO_EXPORT(name)
#endif

typedef char gio_assert_f32_size[(sizeof(float) == 4) ? 1 : -1];

#define GIO_WEIGHTS_BYTES 93728u
#define GIO_SCRATCH_BYTES 18832u
#define GIO_TELEM_OFFSET  18816u
#define GIO_OUT_BYTES     448u

#define NZ         32
#define EDGE_CELLS 32
#define DIFF_DIM   16
#define IN_DIM     368  /* 32 + 320 + 16 */
#define FC0_OUT    64
#define FC2_OUT    768  /* 2 * 4 * 96 NHWC */

#define C0_IN      96
#define C0_OUT     48
#define C1_OUT     24
#define C2_OUT     10

#define H0 2
#define W0 4
#define H1 4
#define W1 8
#define H2 8
#define W2 16
#define H3 16
#define W3 32

#if defined(__GNUC__) || defined(__clang__)
#define GIO_INLINE __attribute__((always_inline))
#else
#define GIO_INLINE
#endif

static inline GIO_INLINE int is_finite_f(float x) {
    return (x - x) == 0.0f;
}

static inline GIO_INLINE float sanitize_f(float x) {
    return is_finite_f(x) ? x : 0.0f;
}

static inline GIO_INLINE float relu_f(float x) {
    return (x > 0.0f) ? x : 0.0f;
}

/* Portable C99 signed 4-bit nibble unpacking (zero implementation-defined signed shifts!) */
static inline GIO_INLINE int unpack_lo_i4(uint8_t b) {
    int v = (int)(b & 0x0Fu);
    return (v >= 8) ? (v - 16) : v;
}

static inline GIO_INLINE int unpack_hi_i4(uint8_t b) {
    int v = (int)((b >> 4) & 0x0Fu);
    return (v >= 8) ? (v - 16) : v;
}

static inline GIO_INLINE uint32_t read_u32_le(const uint8_t* p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

/* Strict-aliasing-, alignment-, and endian-safe little-endian float32 read (compiles to f32.load on LE/WASM!) */
static inline GIO_INLINE float read_f32_le(const uint8_t* p) {
    union { uint32_t u; float f; } cvt;
    cvt.u = read_u32_le(p);
    return cvt.f;
}

static inline GIO_INLINE void write_u32_le(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

/* Cast-align-clean typed view into validated 16-byte-aligned scratch buffer */
static inline GIO_INLINE float* scratch_f32(uint8_t* base, uint32_t off) {
    void* p = (void*)(base + off);
    return (float*)p;
}

static inline GIO_INLINE uint16_t* scratch_u16(uint8_t* base, uint32_t off) {
    void* p = (void*)(base + off);
    return (uint16_t*)p;
}

static inline GIO_INLINE uint32_t* scratch_u32(uint8_t* base, uint32_t off) {
    void* p = (void*)(base + off);
    return (uint32_t*)p;
}

static inline GIO_INLINE int32_t* scratch_i32(uint8_t* base, uint32_t off) {
    void* p = (void*)(base + off);
    return (int32_t*)p;
}

#ifndef __wasm_simd128__
static inline GIO_INLINE int round_ties_even_u8(float x) {
    if (!(x > 0.0f)) return 0;
    if (x >= 255.0f) return 255;
#ifdef __wasm__
    int q = (int)__builtin_rintf(x);
#else
    int n = (int)x;
    float frac = x - (float)n;
    int q = (frac > 0.5f) ? (n + 1) : ((frac < 0.5f) ? n : ((n & 1) ? (n + 1) : n));
#endif
    if (q < 0) q = 0;
    if (q > 255) q = 255;
    return q;
}
#endif

/* Quantize non-negative ReLU floats into uint8 [0..255] via exact IEEE-754 x / scale (matches PyTorch torch.round(x/s)) */
static inline GIO_INLINE float quantize_f32_to_u8(
    const float* restrict src,
    uint8_t* restrict dst,
    int n,
    float max_val
) {
    if (!(max_val > 1e-8f) || !is_finite_f(max_val)) {
#ifdef __wasm_simd128__
        v128_t vz = wasm_i8x16_splat(0);
        for (int i = 0; i < n; i += 16) wasm_v128_store(dst + i, vz);
#else
        for (int i = 0; i < n; i++) dst[i] = 0;
#endif
        return 0.0f;
    }
    const float scale = max_val / 255.0f;
#ifdef __wasm_simd128__
    v128_t vscale = wasm_f32x4_splat(scale);
    v128_t vzero  = wasm_f32x4_splat(0.0f);
    v128_t v255   = wasm_f32x4_splat(255.0f);
    for (int i = 0; i < n; i += 16) {
        v128_t q0 = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_pmin(wasm_f32x4_pmax(wasm_f32x4_div(wasm_v128_load(src + i + 0),  vscale), vzero), v255)));
        v128_t q1 = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_pmin(wasm_f32x4_pmax(wasm_f32x4_div(wasm_v128_load(src + i + 4),  vscale), vzero), v255)));
        v128_t q2 = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_pmin(wasm_f32x4_pmax(wasm_f32x4_div(wasm_v128_load(src + i + 8),  vscale), vzero), v255)));
        v128_t q3 = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_pmin(wasm_f32x4_pmax(wasm_f32x4_div(wasm_v128_load(src + i + 12), vscale), vzero), v255)));
        wasm_v128_store(dst + i, wasm_u8x16_narrow_i16x8(wasm_u16x8_narrow_i32x4(q0, q1), wasm_u16x8_narrow_i32x4(q2, q3)));
    }
#else
    for (int i = 0; i < n; i++) {
        dst[i] = (uint8_t)round_ties_even_u8(src[i] / scale);
    }
#endif
    return scale;
}

static inline GIO_INLINE float dot16_f32_i4(
    const float* restrict x,
    const uint8_t* restrict w8
) {
    float acc = 0.0f;
    for (int k = 0; k < 8; k++) {
        uint8_t b = w8[k];
        acc += x[k] * (float)unpack_lo_i4(b)
             + x[k + 8] * (float)unpack_hi_i4(b);
    }
    return acc;
}

#ifdef __wasm_simd128__
static inline GIO_INLINE int32_t hsum_i32x4(v128_t v) {
    return wasm_i32x4_extract_lane(v, 0)
         + wasm_i32x4_extract_lane(v, 1)
         + wasm_i32x4_extract_lane(v, 2)
         + wasm_i32x4_extract_lane(v, 3);
}

static inline GIO_INLINE v128_t hsum4_i32x4(v128_t a0, v128_t a1, v128_t a2, v128_t a3) {
    v128_t t0 = wasm_i32x4_add(wasm_i32x4_shuffle(a0, a1, 0, 2, 4, 6),
                               wasm_i32x4_shuffle(a0, a1, 1, 3, 5, 7));
    v128_t t1 = wasm_i32x4_add(wasm_i32x4_shuffle(a2, a3, 0, 2, 4, 6),
                               wasm_i32x4_shuffle(a2, a3, 1, 3, 5, 7));
    return wasm_i32x4_add(wasm_i32x4_shuffle(t0, t1, 0, 2, 4, 6),
                          wasm_i32x4_shuffle(t0, t1, 1, 3, 5, 7));
}

static inline GIO_INLINE float hmax_f32x4(v128_t v) {
    v128_t m1 = wasm_f32x4_pmax(v, wasm_i32x4_shuffle(v, v, 2, 3, 0, 1));
    v128_t m2 = wasm_f32x4_pmax(m1, wasm_i32x4_shuffle(m1, m1, 1, 0, 3, 2));
    return wasm_f32x4_extract_lane(m2, 0);
}

static inline GIO_INLINE v128_t mac16_u16_i4(
    v128_t acc,
    v128_t alo,
    v128_t ahi,
    const uint8_t* restrict w8
) {
    v128_t p8  = wasm_v128_load64_zero(w8);
    v128_t lo8 = wasm_i8x16_shr(wasm_i8x16_shl(p8, 4), 4);
    v128_t hi8 = wasm_i8x16_shr(p8, 4);
    acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(alo, wasm_i16x8_extend_low_i8x16(lo8)));
    acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(ahi, wasm_i16x8_extend_low_i8x16(hi8)));
    return acc;
}

static inline GIO_INLINE v128_t mac32_u16_i4(
    v128_t acc,
    v128_t a0_lo, v128_t a0_hi,
    v128_t a1_lo, v128_t a1_hi,
    const uint8_t* restrict w16
) {
    v128_t p16  = wasm_v128_load(w16);
    v128_t lo16 = wasm_i8x16_shr(wasm_i8x16_shl(p16, 4), 4);
    v128_t hi16 = wasm_i8x16_shr(p16, 4);
    acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(a0_lo, wasm_i16x8_extend_low_i8x16(lo16)));
    acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(a0_hi, wasm_i16x8_extend_low_i8x16(hi16)));
    acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(a1_lo, wasm_i16x8_extend_high_i8x16(lo16)));
    acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(a1_hi, wasm_i16x8_extend_high_i8x16(hi16)));
    return acc;
}

static inline GIO_INLINE v128_t mac24_u16_i8(
    v128_t acc,
    v128_t a0, v128_t a1, v128_t a2,
    const int8_t* restrict w
) {
    v128_t w16 = wasm_v128_load(w);
    acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(a0, wasm_i16x8_extend_low_i8x16(w16)));
    acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(a1, wasm_i16x8_extend_high_i8x16(w16)));
    acc = wasm_i32x4_add(acc, wasm_i32x4_dot_i16x8(a2, wasm_i16x8_extend_low_i8x16(wasm_v128_load64_zero(w + 16))));
    return acc;
}
#endif

static inline GIO_INLINE void clear_outputs_on_error(uint8_t* scratch_bytes, uint32_t scratch_len, uint8_t* out_tiles) {
    if (out_tiles) {
        for (uint32_t i = 0; i < GIO_OUT_BYTES; i++) out_tiles[i] = 0;
    }
    if (scratch_bytes && scratch_len >= GIO_SCRATCH_BYTES) {
        write_u32_le(scratch_bytes + GIO_TELEM_OFFSET + 0u, 0u);
        write_u32_le(scratch_bytes + GIO_TELEM_OFFSET + 4u, 0u);
        write_u32_le(scratch_bytes + GIO_TELEM_OFFSET + 8u, 0u);
        write_u32_le(scratch_bytes + GIO_TELEM_OFFSET + 12u, 0u);
    }
}

GIO_EXPORT("infer_chunk")
int32_t infer_chunk(
    const float* restrict z,
    const uint8_t* restrict prev_edge_ids,
    float difficulty,
    const uint8_t* restrict weights_bin,
    uint32_t weights_len,
    uint8_t* restrict scratch_bytes,
    uint32_t scratch_len,
    uint8_t* restrict out_tiles
) {
#ifndef __wasm__
    if (!z || !prev_edge_ids || !weights_bin || !scratch_bytes || !out_tiles) {
        clear_outputs_on_error(scratch_bytes, scratch_len, out_tiles);
        return -1;
    }
#endif
    if (weights_len < GIO_WEIGHTS_BYTES || scratch_len < GIO_SCRATCH_BYTES) {
        clear_outputs_on_error(scratch_bytes, scratch_len, out_tiles);
        return -2;
    }
    if (((uintptr_t)scratch_bytes & 15u) != 0u) {
        clear_outputs_on_error(scratch_bytes, scratch_len, out_tiles);
        return -3;
    }
    if (weights_bin[0] != 'G' || weights_bin[1] != 'I' || weights_bin[2] != 'O' || weights_bin[3] != '4'
        || read_u32_le(weights_bin + 4) != 2u
        || read_u32_le(weights_bin + 8) != 24u
        || read_u32_le(weights_bin + 12) != 64u) {
        clear_outputs_on_error(scratch_bytes, scratch_len, out_tiles);
        return -4;
    }

    if (!is_finite_f(difficulty) || difficulty < 0.0f) difficulty = 0.0f;
    else if (difficulty > 1.0f) difficulty = 1.0f;

    const uint8_t* ptr = weights_bin + 16;

    const uint8_t* diff_w = ptr; ptr += DIFF_DIM * 4;
    const uint8_t* diff_b = ptr; ptr += DIFF_DIM * 4;

    const uint8_t* fc0_s  = ptr; ptr += FC0_OUT * 4;
    const uint8_t* fc0_b  = ptr; ptr += FC0_OUT * 4;
    const uint8_t* fc0_w  = ptr; ptr += FC0_OUT * (IN_DIM >> 1);

    const uint8_t* fc2_s  = ptr; ptr += FC2_OUT * 4;
    const uint8_t* fc2_b  = ptr; ptr += FC2_OUT * 4;
    const uint8_t* fc2_w  = ptr; ptr += FC2_OUT * (FC0_OUT >> 1);

    const uint8_t* d0_s   = ptr; ptr += C0_OUT * 4;
    const uint8_t* d0_b   = ptr; ptr += C0_OUT * 4;
    const uint8_t* d0_w   = ptr; ptr += C0_OUT * 16 * (C0_IN >> 1);

    const uint8_t* d1_s   = ptr; ptr += C1_OUT * 4;
    const uint8_t* d1_b   = ptr; ptr += C1_OUT * 4;
    const uint8_t* d1_w   = ptr; ptr += C1_OUT * 16 * (C0_OUT >> 1);

    const uint8_t* d2_s   = ptr; ptr += C2_OUT * 4;
    const uint8_t* d2_b   = ptr; ptr += C2_OUT * 4;
    const int8_t*  d2_w   = (const int8_t*)ptr;

    float*    tmp_f32   = scratch_f32(scratch_bytes, 0u);
    uint8_t*  buf_a     = scratch_bytes + 12288u;
    uint8_t*  buf_b     = scratch_bytes + 15360u;
    float*    diff_emb  = scratch_f32(scratch_bytes, 18432u);
    uint16_t* edge_byte = scratch_u16(scratch_bytes, 18496u);
    uint32_t* tap_off   = scratch_u32(scratch_bytes, 18592u);
    int32_t*  tap_k     = scratch_i32(scratch_bytes, 18608u);
    float*    z_clean   = scratch_f32(scratch_bytes, 18624u);

    /* 1. Sanitize z ONCE & compute 16-dim difficulty embedding */
    for (int i = 0; i < NZ; i++) z_clean[i] = sanitize_f(z[i]);
    for (int i = 0; i < DIFF_DIM; i++) {
        diff_emb[i] = relu_f(sanitize_f(difficulty * read_f32_le(diff_w + i * 4) + read_f32_le(diff_b + i * 4)));
    }
    for (int cell = 0; cell < EDGE_CELLS; cell++) {
        uint8_t tid = prev_edge_ids[cell];
        if (tid >= (uint8_t)C2_OUT) tid = 0u;
        int j = NZ + (int)tid * EDGE_CELLS + cell;
        edge_byte[cell] = (uint16_t)(((j >> 4) << 3) + (j & 7));
    }

    /* 2. FC0 (368 -> 64, INT4 weights, branchless sparse one-hot prev_edge) */
    float max_fc0 = 0.0f;
    for (int o = 0; o < FC0_OUT; o++) {
        const uint8_t* row = fc0_w + o * (IN_DIM >> 1);
        float acc = dot16_f32_i4(z_clean, row) + dot16_f32_i4(z_clean + 16, row + 8);
        int32_t edge_sum = 0;
        for (int c = 0; c < 8; c++) {
            edge_sum += unpack_lo_i4(row[edge_byte[c]])
                      + unpack_hi_i4(row[edge_byte[c + 8]])
                      + unpack_lo_i4(row[edge_byte[c + 16]])
                      + unpack_hi_i4(row[edge_byte[c + 24]]);
        }
        acc += (float)edge_sum + dot16_f32_i4(diff_emb, row + (352 >> 1));
        float val = relu_f(sanitize_f(acc * read_f32_le(fc0_s + o * 4) + read_f32_le(fc0_b + o * 4)));
        tmp_f32[o] = val;
        if (val > max_fc0) max_fc0 = val;
    }
    float s_fc0 = quantize_f32_to_u8(tmp_f32, buf_a, FC0_OUT, max_fc0);

    uint32_t fc0_energy = 0;
    uint32_t lat_hash = 0x811c9dc5u;
    for (int i = 0; i < FC0_OUT; i++) {
        uint32_t v = buf_a[i];
        fc0_energy += v;
        lat_hash = (lat_hash ^ v) * 16777619u;
    }

    /* 3. FC2 (64 -> 768 = 2x4x96 NHWC, 4-row vectorized SIMD128 with hsum4_i32x4) */
    float max_fc2 = 0.0f;
#ifdef __wasm_simd128__
    v128_t fa0 = wasm_v128_load(buf_a + 0);
    v128_t fa1 = wasm_v128_load(buf_a + 16);
    v128_t fa2 = wasm_v128_load(buf_a + 32);
    v128_t fa3 = wasm_v128_load(buf_a + 48);
    v128_t a0_lo = wasm_u16x8_extend_low_u8x16(fa0),  a0_hi = wasm_u16x8_extend_high_u8x16(fa0);
    v128_t a1_lo = wasm_u16x8_extend_low_u8x16(fa1),  a1_hi = wasm_u16x8_extend_high_u8x16(fa1);
    v128_t a2_lo = wasm_u16x8_extend_low_u8x16(fa2),  a2_hi = wasm_u16x8_extend_high_u8x16(fa2);
    v128_t a3_lo = wasm_u16x8_extend_low_u8x16(fa3),  a3_hi = wasm_u16x8_extend_high_u8x16(fa3);
    v128_t vzero = wasm_f32x4_splat(0.0f);
    v128_t vsfc0 = wasm_f32x4_splat(s_fc0);
    v128_t vmax_fc2 = vzero;

    for (int o = 0; o < FC2_OUT; o += 4) {
        const uint8_t* r0 = fc2_w + ((o + 0) << 5);
        const uint8_t* r1 = r0 + 32;
        const uint8_t* r2 = r1 + 32;
        const uint8_t* r3 = r2 + 32;
        v128_t c0 = mac32_u16_i4(wasm_i32x4_splat(0), a0_lo, a0_hi, a1_lo, a1_hi, r0);
        c0        = mac32_u16_i4(c0,                  a2_lo, a2_hi, a3_lo, a3_hi, r0 + 16);
        v128_t c1 = mac32_u16_i4(wasm_i32x4_splat(0), a0_lo, a0_hi, a1_lo, a1_hi, r1);
        c1        = mac32_u16_i4(c1,                  a2_lo, a2_hi, a3_lo, a3_hi, r1 + 16);
        v128_t c2 = mac32_u16_i4(wasm_i32x4_splat(0), a0_lo, a0_hi, a1_lo, a1_hi, r2);
        c2        = mac32_u16_i4(c2,                  a2_lo, a2_hi, a3_lo, a3_hi, r2 + 16);
        v128_t c3 = mac32_u16_i4(wasm_i32x4_splat(0), a0_lo, a0_hi, a1_lo, a1_hi, r3);
        c3        = mac32_u16_i4(c3,                  a2_lo, a2_hi, a3_lo, a3_hi, r3 + 16);

        v128_t sums = hsum4_i32x4(c0, c1, c2, c3);
        v128_t eff  = wasm_f32x4_mul(vsfc0, wasm_v128_load(fc2_s + o * 4));
        v128_t fv   = wasm_f32x4_add(wasm_f32x4_mul(wasm_f32x4_convert_i32x4(sums), eff),
                                     wasm_v128_load(fc2_b + o * 4));
        v128_t fin  = wasm_f32x4_eq(wasm_f32x4_sub(fv, fv), vzero);
        fv          = wasm_f32x4_pmax(vzero, wasm_v128_and(fv, fin));
        wasm_v128_store(tmp_f32 + o, fv);
        vmax_fc2    = wasm_f32x4_pmax(vmax_fc2, fv);
    }
    max_fc2 = hmax_f32x4(vmax_fc2);
#else
    for (int o = 0; o < FC2_OUT; o++) {
        const uint8_t* row = fc2_w + (o << 5);
        int32_t acc = 0;
        for (int blk = 0; blk < 4; blk++) {
            const uint8_t* a = buf_a + (blk << 4);
            const uint8_t* w = row + (blk << 3);
            for (int k = 0; k < 8; k++) {
                uint8_t b = w[k];
                acc += (int32_t)a[k] * unpack_lo_i4(b)
                     + (int32_t)a[k + 8] * unpack_hi_i4(b);
            }
        }
        float val = relu_f(sanitize_f((float)acc * (s_fc0 * read_f32_le(fc2_s + o * 4)) + read_f32_le(fc2_b + o * 4)));
        tmp_f32[o] = val;
        if (val > max_fc2) max_fc2 = val;
    }
#endif
    float cur_scale = quantize_f32_to_u8(tmp_f32, buf_b, FC2_OUT, max_fc2);

    /*
     * 4. Unified Deconv Stages (d0: 2x4x96 -> 4x8x48, d1: 4x8x48 -> 8x16x24)
     * Uses 32-INT4 (16-byte) weight loads + hoisted u16x8 tap activation cache + 4x4 transpose hsum!
     */
    for (int stage = 0; stage < 2; stage++) {
        const int in_h  = (stage == 0) ? H0 : H1;
        const int in_w  = (stage == 0) ? W0 : W1;
        const int in_c  = (stage == 0) ? C0_IN : C0_OUT;
        const int out_c = (stage == 0) ? C0_OUT : C1_OUT;
        const int out_h = in_h << 1;
        const int out_w = in_w << 1;
        const int half_ic = in_c >> 1;
        const int w_oc_stride = half_ic << 4;

        const uint8_t* in_u8  = (stage == 0) ? buf_b : buf_a;
        uint8_t*       out_u8 = (stage == 0) ? buf_a : buf_b;
        const uint8_t* wq     = (stage == 0) ? d0_w  : d1_w;
        const uint8_t* sc     = (stage == 0) ? d0_s  : d1_s;
        const uint8_t* bi     = (stage == 0) ? d0_b  : d1_b;

        /* Pre-extend ALL in_u8 activations ONCE into free scratch (16x fewer u8->u16 extends!) */
        float* eff_s = (stage == 0) ? scratch_f32(scratch_bytes, 6144u) : scratch_f32(scratch_bytes, 13824u);
        for (int oc = 0; oc < out_c; oc++) {
            eff_s[oc] = cur_scale * read_f32_le(sc + oc * 4);
        }
#ifdef __wasm_simd128__
        uint8_t* in_ext = (stage == 0) ? (scratch_bytes + 6400u) : buf_b;
        const int in_total = in_h * in_w * in_c;
        for (int i = 0; i < in_total; i += 16) {
            v128_t a16 = wasm_v128_load(in_u8 + i);
            wasm_v128_store(in_ext + i * 2,      wasm_u16x8_extend_low_u8x16(a16));
            wasm_v128_store(in_ext + i * 2 + 16, wasm_u16x8_extend_high_u8x16(a16));
        }
        v128_t vmax_stage = vzero;
#endif
        float stage_max = 0.0f;

        for (int oy = 0; oy < out_h; oy++) {
            const int ky0 = (oy + 1) & 1;
            const int ky1 = ky0 + 2;
            const int iy0 = (oy + 1 - ky0) >> 1;
            const int iy1 = iy0 - 1;
            const int vy0 = (iy0 >= 0 && iy0 < in_h);
            const int vy1 = (iy1 >= 0 && iy1 < in_h);

#ifdef __wasm_simd128__
            /* Process by column parity (kx0 in {0,1}): pair same-parity interior pixels (ox, ox+2) to halve INT4 weight unpacks! */
            for (int px = 0; px < 2; px++) {
                int ox = px;
                while (ox < out_w) {
                    const int kx0 = (ox + 1) & 1;
                    const int kx1 = kx0 + 2;
                    const int ix0 = (ox + 1 - kx0) >> 1;
                    const int ix1 = ix0 - 1;
                    const int vx0 = (ix0 >= 0 && ix0 < in_w);
                    const int vx1 = (ix1 >= 0 && ix1 < in_w);

                    int ntaps = 0;
                    if (vy0 && vx0) { tap_off[ntaps] = (uint32_t)((iy0 * in_w + ix0) * in_c * 2); tap_k[ntaps++] = (ky0 * 4 + kx0) * half_ic; }
                    if (vy0 && vx1) { tap_off[ntaps] = (uint32_t)((iy0 * in_w + ix1) * in_c * 2); tap_k[ntaps++] = (ky0 * 4 + kx1) * half_ic; }
                    if (vy1 && vx0) { tap_off[ntaps] = (uint32_t)((iy1 * in_w + ix0) * in_c * 2); tap_k[ntaps++] = (ky1 * 4 + kx0) * half_ic; }
                    if (vy1 && vx1) { tap_off[ntaps] = (uint32_t)((iy1 * in_w + ix1) * in_c * 2); tap_k[ntaps++] = (ky1 * 4 + kx1) * half_ic; }

                    const int can_pair = vx0 && vx1 && (ox + 2 < out_w) && (ix0 + 1 < in_w);
                    if (can_pair) {
                        const uint32_t px_stride = (uint32_t)(in_c * 2);
                        float* dstA = tmp_f32 + (oy * out_w + ox) * out_c;
                        float* dstB = tmp_f32 + (oy * out_w + ox + 2) * out_c;
                        for (int oc = 0; oc < out_c; oc += 4) {
                            const uint8_t* w0 = wq + (oc + 0) * w_oc_stride;
                            const uint8_t* w1 = w0 + w_oc_stride;
                            const uint8_t* w2 = w1 + w_oc_stride;
                            const uint8_t* w3 = w2 + w_oc_stride;
                            v128_t a0 = wasm_i32x4_splat(0), a1 = wasm_i32x4_splat(0);
                            v128_t a2 = wasm_i32x4_splat(0), a3 = wasm_i32x4_splat(0);
                            v128_t b0 = wasm_i32x4_splat(0), b1 = wasm_i32x4_splat(0);
                            v128_t b2 = wasm_i32x4_splat(0), b3 = wasm_i32x4_splat(0);

                            for (int t = 0; t < ntaps; t++) {
                                const uint8_t* teA = in_ext + tap_off[t];
                                const uint8_t* teB = teA + px_stride;
                                const int koff = tap_k[t];
                                for (int ic = 0; ic < in_c; ic += 16) {
                                    v128_t xAlo = wasm_v128_load(teA + ic * 2 + 0);
                                    v128_t xAhi = wasm_v128_load(teA + ic * 2 + 16);
                                    v128_t xBlo = wasm_v128_load(teB + ic * 2 + 0);
                                    v128_t xBhi = wasm_v128_load(teB + ic * 2 + 16);
                                    const int wo = koff + (ic >> 1);
                                    /* Unpack each INT4 weight ONCE, apply to BOTH pixels A and B! */
                                    v128_t p0 = wasm_v128_load64_zero(w0 + wo);
                                    v128_t wl0 = wasm_i16x8_extend_low_i8x16(wasm_i8x16_shr(wasm_i8x16_shl(p0, 4), 4));
                                    v128_t wh0 = wasm_i16x8_extend_low_i8x16(wasm_i8x16_shr(p0, 4));
                                    a0 = wasm_i32x4_add(a0, wasm_i32x4_add(wasm_i32x4_dot_i16x8(xAlo, wl0), wasm_i32x4_dot_i16x8(xAhi, wh0)));
                                    b0 = wasm_i32x4_add(b0, wasm_i32x4_add(wasm_i32x4_dot_i16x8(xBlo, wl0), wasm_i32x4_dot_i16x8(xBhi, wh0)));

                                    v128_t p1 = wasm_v128_load64_zero(w1 + wo);
                                    v128_t wl1 = wasm_i16x8_extend_low_i8x16(wasm_i8x16_shr(wasm_i8x16_shl(p1, 4), 4));
                                    v128_t wh1 = wasm_i16x8_extend_low_i8x16(wasm_i8x16_shr(p1, 4));
                                    a1 = wasm_i32x4_add(a1, wasm_i32x4_add(wasm_i32x4_dot_i16x8(xAlo, wl1), wasm_i32x4_dot_i16x8(xAhi, wh1)));
                                    b1 = wasm_i32x4_add(b1, wasm_i32x4_add(wasm_i32x4_dot_i16x8(xBlo, wl1), wasm_i32x4_dot_i16x8(xBhi, wh1)));

                                    v128_t p2 = wasm_v128_load64_zero(w2 + wo);
                                    v128_t wl2 = wasm_i16x8_extend_low_i8x16(wasm_i8x16_shr(wasm_i8x16_shl(p2, 4), 4));
                                    v128_t wh2 = wasm_i16x8_extend_low_i8x16(wasm_i8x16_shr(p2, 4));
                                    a2 = wasm_i32x4_add(a2, wasm_i32x4_add(wasm_i32x4_dot_i16x8(xAlo, wl2), wasm_i32x4_dot_i16x8(xAhi, wh2)));
                                    b2 = wasm_i32x4_add(b2, wasm_i32x4_add(wasm_i32x4_dot_i16x8(xBlo, wl2), wasm_i32x4_dot_i16x8(xBhi, wh2)));

                                    v128_t p3 = wasm_v128_load64_zero(w3 + wo);
                                    v128_t wl3 = wasm_i16x8_extend_low_i8x16(wasm_i8x16_shr(wasm_i8x16_shl(p3, 4), 4));
                                    v128_t wh3 = wasm_i16x8_extend_low_i8x16(wasm_i8x16_shr(p3, 4));
                                    a3 = wasm_i32x4_add(a3, wasm_i32x4_add(wasm_i32x4_dot_i16x8(xAlo, wl3), wasm_i32x4_dot_i16x8(xAhi, wh3)));
                                    b3 = wasm_i32x4_add(b3, wasm_i32x4_add(wasm_i32x4_dot_i16x8(xBlo, wl3), wasm_i32x4_dot_i16x8(xBhi, wh3)));
                                }
                            }
                            v128_t ve = wasm_v128_load(eff_s + oc);
                            v128_t vb = wasm_v128_load(bi + oc * 4);
                            v128_t fvA = wasm_f32x4_add(wasm_f32x4_mul(wasm_f32x4_convert_i32x4(hsum4_i32x4(a0, a1, a2, a3)), ve), vb);
                            v128_t fvB = wasm_f32x4_add(wasm_f32x4_mul(wasm_f32x4_convert_i32x4(hsum4_i32x4(b0, b1, b2, b3)), ve), vb);
                            fvA = wasm_f32x4_pmax(vzero, wasm_v128_and(fvA, wasm_f32x4_eq(wasm_f32x4_sub(fvA, fvA), vzero)));
                            fvB = wasm_f32x4_pmax(vzero, wasm_v128_and(fvB, wasm_f32x4_eq(wasm_f32x4_sub(fvB, fvB), vzero)));
                            wasm_v128_store(dstA + oc, fvA);
                            wasm_v128_store(dstB + oc, fvB);
                            vmax_stage = wasm_f32x4_pmax(vmax_stage, wasm_f32x4_pmax(fvA, fvB));
                        }
                        ox += 4;
                    } else {
                        float* dst = tmp_f32 + (oy * out_w + ox) * out_c;
                        for (int oc = 0; oc < out_c; oc += 4) {
                            const uint8_t* w0 = wq + (oc + 0) * w_oc_stride;
                            const uint8_t* w1 = w0 + w_oc_stride;
                            const uint8_t* w2 = w1 + w_oc_stride;
                            const uint8_t* w3 = w2 + w_oc_stride;
                            v128_t acc0 = wasm_i32x4_splat(0), acc1 = wasm_i32x4_splat(0);
                            v128_t acc2 = wasm_i32x4_splat(0), acc3 = wasm_i32x4_splat(0);
                            for (int t = 0; t < ntaps; t++) {
                                const uint8_t* te = in_ext + tap_off[t];
                                const int koff = tap_k[t];
                                int ic = 0;
                                for (; ic + 32 <= in_c; ic += 32) {
                                    v128_t a0_lo = wasm_v128_load(te + ic * 2 + 0);
                                    v128_t a0_hi = wasm_v128_load(te + ic * 2 + 16);
                                    v128_t a1_lo = wasm_v128_load(te + ic * 2 + 32);
                                    v128_t a1_hi = wasm_v128_load(te + ic * 2 + 48);
                                    const int wo = koff + (ic >> 1);
                                    acc0 = mac32_u16_i4(acc0, a0_lo, a0_hi, a1_lo, a1_hi, w0 + wo);
                                    acc1 = mac32_u16_i4(acc1, a0_lo, a0_hi, a1_lo, a1_hi, w1 + wo);
                                    acc2 = mac32_u16_i4(acc2, a0_lo, a0_hi, a1_lo, a1_hi, w2 + wo);
                                    acc3 = mac32_u16_i4(acc3, a0_lo, a0_hi, a1_lo, a1_hi, w3 + wo);
                                }
                                if (ic < in_c) {
                                    v128_t a0_lo = wasm_v128_load(te + ic * 2 + 0);
                                    v128_t a0_hi = wasm_v128_load(te + ic * 2 + 16);
                                    const int wo = koff + (ic >> 1);
                                    acc0 = mac16_u16_i4(acc0, a0_lo, a0_hi, w0 + wo);
                                    acc1 = mac16_u16_i4(acc1, a0_lo, a0_hi, w1 + wo);
                                    acc2 = mac16_u16_i4(acc2, a0_lo, a0_hi, w2 + wo);
                                    acc3 = mac16_u16_i4(acc3, a0_lo, a0_hi, w3 + wo);
                                }
                            }
                            v128_t sums = hsum4_i32x4(acc0, acc1, acc2, acc3);
                            v128_t fv   = wasm_f32x4_add(wasm_f32x4_mul(wasm_f32x4_convert_i32x4(sums), wasm_v128_load(eff_s + oc)),
                                                         wasm_v128_load(bi + oc * 4));
                            v128_t fin  = wasm_f32x4_eq(wasm_f32x4_sub(fv, fv), vzero);
                            fv          = wasm_f32x4_pmax(vzero, wasm_v128_and(fv, fin));
                            wasm_v128_store(dst + oc, fv);
                            vmax_stage = wasm_f32x4_pmax(vmax_stage, fv);
                        }
                        ox += 2;
                    }
                }
            }
#else
            for (int ox = 0; ox < out_w; ox++) {
                const int kx0 = (ox + 1) & 1;
                const int kx1 = kx0 + 2;
                const int ix0 = (ox + 1 - kx0) >> 1;
                const int ix1 = ix0 - 1;
                const int vx0 = (ix0 >= 0 && ix0 < in_w);
                const int vx1 = (ix1 >= 0 && ix1 < in_w);

                int ntaps = 0;
                if (vy0 && vx0) { tap_off[ntaps] = (uint32_t)((iy0 * in_w + ix0) * in_c); tap_k[ntaps++] = (ky0 * 4 + kx0) * half_ic; }
                if (vy0 && vx1) { tap_off[ntaps] = (uint32_t)((iy0 * in_w + ix1) * in_c); tap_k[ntaps++] = (ky0 * 4 + kx1) * half_ic; }
                if (vy1 && vx0) { tap_off[ntaps] = (uint32_t)((iy1 * in_w + ix0) * in_c); tap_k[ntaps++] = (ky1 * 4 + kx0) * half_ic; }
                if (vy1 && vx1) { tap_off[ntaps] = (uint32_t)((iy1 * in_w + ix1) * in_c); tap_k[ntaps++] = (ky1 * 4 + kx1) * half_ic; }

                float* dst = tmp_f32 + (oy * out_w + ox) * out_c;

                for (int oc = 0; oc < out_c; oc += 4) {
                    const uint8_t* w0 = wq + (oc + 0) * w_oc_stride;
                    const uint8_t* w1 = w0 + w_oc_stride;
                    const uint8_t* w2 = w1 + w_oc_stride;
                    const uint8_t* w3 = w2 + w_oc_stride;

                    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                    for (int t = 0; t < ntaps; t++) {
                        const uint8_t* ap = in_u8 + tap_off[t];
                        const int koff = tap_k[t];
                        for (int ic = 0; ic < in_c; ic += 16) {
                            const int wo = koff + (ic >> 1);
                            for (int k = 0; k < 8; k++) {
                                int32_t a_lo = (int32_t)ap[ic + k];
                                int32_t a_hi = (int32_t)ap[ic + k + 8];
                                uint8_t b0 = w0[wo + k], b1 = w1[wo + k], b2 = w2[wo + k], b3 = w3[wo + k];
                                s0 += a_lo * unpack_lo_i4(b0) + a_hi * unpack_hi_i4(b0);
                                s1 += a_lo * unpack_lo_i4(b1) + a_hi * unpack_hi_i4(b1);
                                s2 += a_lo * unpack_lo_i4(b2) + a_hi * unpack_hi_i4(b2);
                                s3 += a_lo * unpack_lo_i4(b3) + a_hi * unpack_hi_i4(b3);
                            }
                        }
                    }
                    float v0 = relu_f(sanitize_f((float)s0 * eff_s[oc + 0] + read_f32_le(bi + (oc + 0) * 4)));
                    float v1 = relu_f(sanitize_f((float)s1 * eff_s[oc + 1] + read_f32_le(bi + (oc + 1) * 4)));
                    float v2 = relu_f(sanitize_f((float)s2 * eff_s[oc + 2] + read_f32_le(bi + (oc + 2) * 4)));
                    float v3 = relu_f(sanitize_f((float)s3 * eff_s[oc + 3] + read_f32_le(bi + (oc + 3) * 4)));
                    dst[oc + 0] = v0; if (v0 > stage_max) stage_max = v0;
                    dst[oc + 1] = v1; if (v1 > stage_max) stage_max = v1;
                    dst[oc + 2] = v2; if (v2 > stage_max) stage_max = v2;
                    dst[oc + 3] = v3; if (v3 > stage_max) stage_max = v3;
                }
            }
#endif
        }
#ifdef __wasm_simd128__
        stage_max = hmax_f32x4(vmax_stage);
#endif
        cur_scale = quantize_f32_to_u8(tmp_f32, out_u8, out_h * out_w * out_c, stage_max);
    }

    /* 5. Final Tile Head (d2: 8x16x24 -> 14x32, 2-way register-resident SIMD128 accumulation + fused argmax/margin) */
    uint32_t d1_energy = 0;
#ifdef __wasm_simd128__
    v128_t e_acc = wasm_i32x4_splat(0);
    for (int i = 0; i < H2 * W2 * C1_OUT; i += 16) {
        v128_t v16 = wasm_v128_load(buf_b + i);
        v128_t s16 = wasm_u16x8_extadd_pairwise_u8x16(v16);
        e_acc = wasm_i32x4_add(e_acc, wasm_i32x4_extadd_pairwise_i16x8(s16));
    }
    d1_energy = (uint32_t)hsum_i32x4(e_acc);
#else
    for (int i = 0; i < H2 * W2 * C1_OUT; i++) d1_energy += buf_b[i];
#endif

    float* d2_eff_s = tmp_f32;
    float* d2_bf    = tmp_f32 + 16;
    for (int oc = 0; oc < C2_OUT; oc++) {
        d2_eff_s[oc] = cur_scale * read_f32_le(d2_s + oc * 4);
        d2_bf[oc]    = read_f32_le(d2_b + oc * 4);
    }

    uint32_t margin_sum = 0;
    const int w2_oc_stride = 16 * C1_OUT;
#ifdef __wasm_simd128__
    /* Pre-extend entire 8x16x24 buf_b ONCE into free tmp_f32+256 (6,144 B -> 14x fewer u8->u16 extends!) */
    uint8_t* d2_in_ext = scratch_bytes + 256u;
    for (int i = 0; i < H2 * W2 * C1_OUT; i += 16) {
        v128_t p16 = wasm_v128_load(buf_b + i);
        wasm_v128_store(d2_in_ext + i * 2,      wasm_u16x8_extend_low_u8x16(p16));
        wasm_v128_store(d2_in_ext + i * 2 + 16, wasm_u16x8_extend_high_u8x16(p16));
    }
    for (int oy = 2; oy < H3; oy++) {
        const int ky0 = (oy + 1) & 1;
        const int ky1 = ky0 + 2;
        const int iy0 = (oy + 1 - ky0) >> 1;
        const int iy1 = iy0 - 1;
        const int vy0 = (iy0 >= 0 && iy0 < H2);
        const int vy1 = (iy1 >= 0 && iy1 < H2);

        for (int px = 0; px < 2; px++) {
            int ox = px;
            while (ox < W3) {
                const int kx0 = (ox + 1) & 1;
                const int kx1 = kx0 + 2;
                const int ix0 = (ox + 1 - kx0) >> 1;
                const int ix1 = ix0 - 1;
                const int vx0 = (ix0 >= 0 && ix0 < W2);
                const int vx1 = (ix1 >= 0 && ix1 < W2);

                int ntaps = 0;
                if (vy0 && vx0) { tap_off[ntaps] = (uint32_t)((iy0 * W2 + ix0) * C1_OUT * 2); tap_k[ntaps++] = (ky0 * 4 + kx0) * C1_OUT; }
                if (vy0 && vx1) { tap_off[ntaps] = (uint32_t)((iy0 * W2 + ix1) * C1_OUT * 2); tap_k[ntaps++] = (ky0 * 4 + kx1) * C1_OUT; }
                if (vy1 && vx0) { tap_off[ntaps] = (uint32_t)((iy1 * W2 + ix0) * C1_OUT * 2); tap_k[ntaps++] = (ky1 * 4 + kx0) * C1_OUT; }
                if (vy1 && vx1) { tap_off[ntaps] = (uint32_t)((iy1 * W2 + ix1) * C1_OUT * 2); tap_k[ntaps++] = (ky1 * 4 + kx1) * C1_OUT; }

                const int can_pair = vx0 && vx1 && (ox + 2 < W3) && (ix0 + 1 < W2);
                if (can_pair) {
                    /* Pair two same-parity pixels (ox, ox+2): halve d2_w loads & i8->i16 extends! */
                    uint8_t bestA = 0, bestB = 0;
                    int hbA = 0, hsA = 0, hbB = 0, hsB = 0;
                    float bvA = 0.0f, svA = 0.0f, bvB = 0.0f, svB = 0.0f;
                    for (int oc = 0; oc < C2_OUT; oc += 2) {
                        const int8_t* w0 = d2_w + oc * w2_oc_stride;
                        const int8_t* w1 = w0 + w2_oc_stride;
                        v128_t a0 = wasm_i32x4_splat(0), a1 = wasm_i32x4_splat(0);
                        v128_t b0 = wasm_i32x4_splat(0), b1 = wasm_i32x4_splat(0);
                        for (int t = 0; t < ntaps; t++) {
                            const uint8_t* pA = d2_in_ext + tap_off[t];
                            const uint8_t* pB = pA + C1_OUT * 2;
                            v128_t xA0 = wasm_v128_load(pA + 0),  xA1 = wasm_v128_load(pA + 16), xA2 = wasm_v128_load(pA + 32);
                            v128_t xB0 = wasm_v128_load(pB + 0),  xB1 = wasm_v128_load(pB + 16), xB2 = wasm_v128_load(pB + 32);
                            const int tk = tap_k[t];
                            v128_t wb0 = wasm_v128_load(w0 + tk);
                            v128_t w00 = wasm_i16x8_extend_low_i8x16(wb0);
                            v128_t w01 = wasm_i16x8_extend_high_i8x16(wb0);
                            v128_t w02 = wasm_i16x8_extend_low_i8x16(wasm_v128_load64_zero(w0 + tk + 16));
                            a0 = wasm_i32x4_add(a0, wasm_i32x4_add(wasm_i32x4_dot_i16x8(xA0, w00), wasm_i32x4_add(wasm_i32x4_dot_i16x8(xA1, w01), wasm_i32x4_dot_i16x8(xA2, w02))));
                            b0 = wasm_i32x4_add(b0, wasm_i32x4_add(wasm_i32x4_dot_i16x8(xB0, w00), wasm_i32x4_add(wasm_i32x4_dot_i16x8(xB1, w01), wasm_i32x4_dot_i16x8(xB2, w02))));

                            v128_t wb1 = wasm_v128_load(w1 + tk);
                            v128_t w10 = wasm_i16x8_extend_low_i8x16(wb1);
                            v128_t w11 = wasm_i16x8_extend_high_i8x16(wb1);
                            v128_t w12 = wasm_i16x8_extend_low_i8x16(wasm_v128_load64_zero(w1 + tk + 16));
                            a1 = wasm_i32x4_add(a1, wasm_i32x4_add(wasm_i32x4_dot_i16x8(xA0, w10), wasm_i32x4_add(wasm_i32x4_dot_i16x8(xA1, w11), wasm_i32x4_dot_i16x8(xA2, w12))));
                            b1 = wasm_i32x4_add(b1, wasm_i32x4_add(wasm_i32x4_dot_i16x8(xB0, w10), wasm_i32x4_add(wasm_i32x4_dot_i16x8(xB1, w11), wasm_i32x4_dot_i16x8(xB2, w12))));
                        }
                        v128_t sums = hsum4_i32x4(a0, a1, b0, b1);
                        v128_t scv = wasm_f32x4_make(d2_eff_s[oc], d2_eff_s[oc + 1], d2_eff_s[oc], d2_eff_s[oc + 1]);
                        v128_t biv = wasm_f32x4_make(d2_bf[oc],    d2_bf[oc + 1],    d2_bf[oc],    d2_bf[oc + 1]);
                        v128_t fv = wasm_f32x4_add(wasm_f32x4_mul(wasm_f32x4_convert_i32x4(sums), scv), biv);
                        wasm_v128_store(tmp_f32 + 32, fv);
                        for (int j = 0; j < 2; j++) {
                            float vA = tmp_f32[32 + j];
                            if (is_finite_f(vA)) {
                                if (!hbA || vA > bvA) { if (hbA) { svA = bvA; hsA = 1; } bvA = vA; bestA = (uint8_t)(oc + j); hbA = 1; }
                                else if (!hsA || vA > svA) { svA = vA; hsA = 1; }
                            }
                            float vB = tmp_f32[34 + j];
                            if (is_finite_f(vB)) {
                                if (!hbB || vB > bvB) { if (hbB) { svB = bvB; hsB = 1; } bvB = vB; bestB = (uint8_t)(oc + j); hbB = 1; }
                                else if (!hsB || vB > svB) { svB = vB; hsB = 1; }
                            }
                        }
                    }
                    if (hbA && hsA) { float g = bvA - svA; if (g > 0.0f && is_finite_f(g)) margin_sum += (uint32_t)((g > 1000.0f ? 1000.0f : g) * 16.0f); }
                    if (hbB && hsB) { float g = bvB - svB; if (g > 0.0f && is_finite_f(g)) margin_sum += (uint32_t)((g > 1000.0f ? 1000.0f : g) * 16.0f); }
                    out_tiles[(oy - 2) * W3 + ox]     = bestA;
                    out_tiles[(oy - 2) * W3 + ox + 2] = bestB;
                    ox += 4;
                } else {
                    uint8_t best_id = 0;
                    int has_best = 0, has_second = 0;
                    float best_val = 0.0f, second_val = 0.0f;
                    for (int grp = 0; grp < C2_OUT; grp += 5) {
                        v128_t da0 = wasm_i32x4_splat(0), da1 = wasm_i32x4_splat(0);
                        v128_t da2 = wasm_i32x4_splat(0), da3 = wasm_i32x4_splat(0);
                        v128_t da4 = wasm_i32x4_splat(0);
                        const int8_t* wg = d2_w + grp * w2_oc_stride;
                        for (int t = 0; t < ntaps; t++) {
                            const uint8_t* src_t = d2_in_ext + tap_off[t];
                            const int8_t* wt = wg + tap_k[t];
                            v128_t a0 = wasm_v128_load(src_t + 0);
                            v128_t a1 = wasm_v128_load(src_t + 16);
                            v128_t a2 = wasm_v128_load(src_t + 32);
                            da0 = mac24_u16_i8(da0, a0, a1, a2, wt + 0 * w2_oc_stride);
                            da1 = mac24_u16_i8(da1, a0, a1, a2, wt + 1 * w2_oc_stride);
                            da2 = mac24_u16_i8(da2, a0, a1, a2, wt + 2 * w2_oc_stride);
                            da3 = mac24_u16_i8(da3, a0, a1, a2, wt + 3 * w2_oc_stride);
                            da4 = mac24_u16_i8(da4, a0, a1, a2, wt + 4 * w2_oc_stride);
                        }
                        v128_t fv03 = wasm_f32x4_add(
                            wasm_f32x4_mul(wasm_f32x4_convert_i32x4(hsum4_i32x4(da0, da1, da2, da3)), wasm_v128_load(d2_eff_s + grp)),
                            wasm_v128_load(d2_bf + grp)
                        );
                        wasm_v128_store(tmp_f32 + 32, fv03);
                        tmp_f32[36] = (float)hsum_i32x4(da4) * d2_eff_s[grp + 4] + d2_bf[grp + 4];
                        for (int j = 0; j < 5; j++) {
                            float val = tmp_f32[32 + j];
                            if (is_finite_f(val)) {
                                if (!has_best || val > best_val) {
                                    if (has_best) { second_val = best_val; has_second = 1; }
                                    best_val = val;
                                    best_id = (uint8_t)(grp + j);
                                    has_best = 1;
                                } else if (!has_second || val > second_val) {
                                    second_val = val;
                                    has_second = 1;
                                }
                            }
                        }
                    }
                    if (has_best && has_second) {
                        float gap = best_val - second_val;
                        if (gap > 0.0f && is_finite_f(gap)) {
                            margin_sum += (uint32_t)((gap > 1000.0f ? 1000.0f : gap) * 16.0f);
                        }
                    }
                    out_tiles[(oy - 2) * W3 + ox] = best_id;
                    ox += 2;
                }
            }
        }
    }
#else
    for (int oy = 2; oy < H3; oy++) {
        const int ky0 = (oy + 1) & 1;
        const int ky1 = ky0 + 2;
        const int iy0 = (oy + 1 - ky0) >> 1;
        const int iy1 = iy0 - 1;
        const int vy0 = (iy0 >= 0 && iy0 < H2);
        const int vy1 = (iy1 >= 0 && iy1 < H2);

        for (int ox = 0; ox < W3; ox++) {
            const int kx0 = (ox + 1) & 1;
            const int kx1 = kx0 + 2;
            const int ix0 = (ox + 1 - kx0) >> 1;
            const int ix1 = ix0 - 1;
            const int vx0 = (ix0 >= 0 && ix0 < W2);
            const int vx1 = (ix1 >= 0 && ix1 < W2);

            int ntaps = 0;
            if (vy0 && vx0) { tap_off[ntaps] = (uint32_t)((iy0 * W2 + ix0) * C1_OUT); tap_k[ntaps++] = (ky0 * 4 + kx0) * C1_OUT; }
            if (vy0 && vx1) { tap_off[ntaps] = (uint32_t)((iy0 * W2 + ix1) * C1_OUT); tap_k[ntaps++] = (ky0 * 4 + kx1) * C1_OUT; }
            if (vy1 && vx0) { tap_off[ntaps] = (uint32_t)((iy1 * W2 + ix0) * C1_OUT); tap_k[ntaps++] = (ky1 * 4 + kx0) * C1_OUT; }
            if (vy1 && vx1) { tap_off[ntaps] = (uint32_t)((iy1 * W2 + ix1) * C1_OUT); tap_k[ntaps++] = (ky1 * 4 + kx1) * C1_OUT; }

            uint8_t best_id = 0;
            int has_best = 0;
            int has_second = 0;
            float best_val = 0.0f;
            float second_val = 0.0f;

            for (int oc = 0; oc < C2_OUT; oc++) {
                const int8_t* wbase = d2_w + oc * w2_oc_stride;
                int32_t acc = 0;
                for (int t = 0; t < ntaps; t++) {
                    const uint8_t* ap = buf_b + tap_off[t];
                    const int8_t* w = wbase + tap_k[t];
                    for (int ic = 0; ic < C1_OUT; ic++) acc += (int32_t)ap[ic] * (int32_t)w[ic];
                }
                float val = (float)acc * d2_eff_s[oc] + d2_bf[oc];
                if (is_finite_f(val)) {
                    if (!has_best || val > best_val) {
                        if (has_best) { second_val = best_val; has_second = 1; }
                        best_val = val;
                        best_id = (uint8_t)oc;
                        has_best = 1;
                    } else if (!has_second || val > second_val) {
                        second_val = val;
                        has_second = 1;
                    }
                }
            }
            if (has_best && has_second) {
                float gap = best_val - second_val;
                if (gap > 0.0f && is_finite_f(gap)) {
                    float bounded = gap > 1000.0f ? 1000.0f : gap;
                    margin_sum += (uint32_t)(bounded * 16.0f);
                }
            }
            out_tiles[(oy - 2) * W3 + ox] = best_id;
        }
    }
#endif

    write_u32_le(scratch_bytes + GIO_TELEM_OFFSET + 0u, fc0_energy);
    write_u32_le(scratch_bytes + GIO_TELEM_OFFSET + 4u, d1_energy);
    write_u32_le(scratch_bytes + GIO_TELEM_OFFSET + 8u, margin_sum);
    write_u32_le(scratch_bytes + GIO_TELEM_OFFSET + 12u, lat_hash ^ (d1_energy * 2654435761u) ^ margin_sum);
    return 0;
}
