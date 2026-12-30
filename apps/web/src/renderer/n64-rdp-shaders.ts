// SPDX-License-Identifier: MIT
// Embedded SHADER_N64_RDP sources (WebGPU Compute LLE + WebGPU HLE WGSL + WebGL2 HLE GLSL ES 3.00
// + VI AA/Divot/Gamma display composite shaders) synchronized byte-for-byte with
// src/renderer/shaders/n64_rdp_lle.compute.wgsl, n64_rdp.wgsl, and n64_rdp.glsl.

export const N64_RDP_LLE_COMPUTE_WGSL = `// SPDX-License-Identifier: MIT
// Phase 14 Nintendo 64 Clean-Room WebGPU Compute Parallel LLE RDP (\`ShaderPipelineId = 4\`).
// Executes locked "RDP1" 64-bit RDP command lists directly into GPU-resident Virtual RDRAM
// color + Z/coverage buffers at 1x native or 2x/3x/4x compute supersampling:
// - Full triangle edge walking (Fill/Shade/Texture/Zbuf triangles 0x08..0x0F)
// - Complete 4 KiB TMEM lookup (RGBA16, RGBA32, CI4/CI8 + upper-TMEM TLUT, IA4/IA8/IA16, I4/I8)
//   with tile clamp / wrap / mirror / mask / shift
// - Exact 2-cycle Color Combiner ((A - B) * C + D for RGB & Alpha)
// - 16-bit Z-buffer depth compare/update + 3-bit coverage + alpha compare + 1/2-cycle blender
// - FillRectangle, TextureRectangle, TextureRectangleFlip, Copy, Fill, 1-cycle & 2-cycle modes.

struct N64LleDispatchUniforms {
  target_w: u32,
  target_h: u32,
  row_stride_px: u32,
  scale: u32,
};

struct RdpTile {
  fmt: u32,
  size: u32,
  line: u32,
  tmem_addr: u32,
  palette: u32,
  clamp_t: u32,
  mirror_t: u32,
  mask_t: u32,
  shift_t: u32,
  clamp_s: u32,
  mirror_s: u32,
  mask_s: u32,
  shift_s: u32,
  sl: f32,
  tl: f32,
  sh: f32,
  th: f32,
};

@group(0) @binding(0) var<storage, read> rdp_stream: array<u32>;
@group(0) @binding(1) var<storage, read> tmem: array<u32>;
@group(0) @binding(2) var<storage, read_write> rdram_color: array<u32>;
@group(0) @binding(3) var<storage, read_write> rdram_z: array<u32>;
@group(0) @binding(4) var<uniform> u_cfg: N64LleDispatchUniforms;

const RDP1_MAGIC: u32 = 0x31504452u;
const TMEM_MARKER_LO: u32 = 0x544d454du;

fn unpack_rgba8(c: u32) -> vec4<f32> {
  return vec4<f32>(
    f32(c & 255u) / 255.0,
    f32((c >> 8u) & 255u) / 255.0,
    f32((c >> 16u) & 255u) / 255.0,
    f32((c >> 24u) & 255u) / 255.0,
  );
}

fn pack_rgba8(c: vec4<f32>) -> u32 {
  let r = u32(floor(clamp(c.r, 0.0, 1.0) * 255.0 + 0.5)) & 255u;
  let g = u32(floor(clamp(c.g, 0.0, 1.0) * 255.0 + 0.5)) & 255u;
  let b = u32(floor(clamp(c.b, 0.0, 1.0) * 255.0 + 0.5)) & 255u;
  let a = u32(floor(clamp(c.a, 0.0, 1.0) * 255.0 + 0.5)) & 255u;
  return r | (g << 8u) | (b << 16u) | (a << 24u);
}

fn unpack_rdp_color_be(word: u32) -> vec4<f32> {
  return vec4<f32>(
    f32((word >> 24u) & 255u) / 255.0,
    f32((word >> 16u) & 255u) / 255.0,
    f32((word >> 8u) & 255u) / 255.0,
    f32(word & 255u) / 255.0,
  );
}

fn decode_rgba16(px: u32) -> vec4<f32> {
  let r = f32((px >> 11u) & 31u) / 31.0;
  let g = f32((px >> 6u) & 31u) / 31.0;
  let b = f32((px >> 1u) & 31u) / 31.0;
  let a = select(0.0, 1.0, (px & 1u) != 0u);
  return vec4<f32>(r, g, b, a);
}

fn pack_rgba16(c: vec3<f32>) -> u32 {
  let r5 = u32(floor(clamp(c.r, 0.0, 1.0) * 31.0 + 0.5)) & 31u;
  let g5 = u32(floor(clamp(c.g, 0.0, 1.0) * 31.0 + 0.5)) & 31u;
  let b5 = u32(floor(clamp(c.b, 0.0, 1.0) * 31.0 + 0.5)) & 31u;
  return (r5 << 11u) | (g5 << 6u) | (b5 << 1u) | 1u;
}

fn decode_z_word(raw16: u32) -> u32 {
  let z14 = (raw16 >> 2u) & 0x3fffu;
  let exp = (z14 >> 11u) & 7u;
  let mant = z14 & 0x7ffu;
  if (exp == 0u) { return mant << 6u; }
  if (exp == 1u) { return 0x20000u + (mant << 5u); }
  if (exp == 2u) { return 0x30000u + (mant << 4u); }
  if (exp == 3u) { return 0x38000u + (mant << 3u); }
  if (exp == 4u) { return 0x3c000u + (mant << 2u); }
  if (exp == 5u) { return 0x3e000u + (mant << 1u); }
  if (exp == 6u) { return 0x3f000u + mant; }
  return 0x3f800u + mant;
}

fn tmem_read_u8(byte_addr: u32, tmem_word_offset: u32) -> u32 {
  let a = byte_addr & 4095u;
  let word_idx = tmem_word_offset + (a >> 2u);
  if (word_idx >= arrayLength(&tmem)) {
    return 0u;
  }
  let word = tmem[word_idx];
  return (word >> ((a & 3u) * 8u)) & 255u;
}

fn tmem_read_u16_be(byte_addr: u32, tmem_word_offset: u32) -> u32 {
  return (tmem_read_u8(byte_addr, tmem_word_offset) << 8u) | tmem_read_u8(byte_addr + 1u, tmem_word_offset);
}

fn tmem_read_u32_be(byte_addr: u32, tmem_word_offset: u32) -> u32 {
  return (tmem_read_u16_be(byte_addr, tmem_word_offset) << 16u) | tmem_read_u16_be(byte_addr + 2u, tmem_word_offset);
}

fn apply_tile_shift(coord: f32, shift: u32) -> f32 {
  if (shift == 0u) {
    return coord;
  }
  if (shift <= 10u) {
    return coord / f32(1u << shift);
  }
  return coord * f32(1u << (16u - shift));
}

fn wrap_tile_coord(raw_in: f32, lo: f32, hi: f32, clamp_en: u32, mirror_en: u32, mask: u32) -> i32 {
  var c = raw_in;
  if (clamp_en != 0u || mask == 0u) {
    c = clamp(c, lo, hi);
  }
  var ti = i32(floor(c - lo));
  if (mask != 0u) {
    let m_bits = min(mask, 10u);
    let wrap_mask = i32((1u << m_bits) - 1u);
    let mirror_bit = i32(1u << m_bits);
    if (mirror_en != 0u && ((ti & mirror_bit) != 0)) {
      ti = (~ti) & wrap_mask;
    } else {
      ti = ti & wrap_mask;
    }
  } else {
    ti = max(0, ti);
  }
  return ti;
}

fn sample_tmem_tile(tile: RdpTile, s_in: f32, t_in: f32, tlut_ia: bool, tmem_word_offset: u32) -> vec4<f32> {
  let s_shifted = apply_tile_shift(s_in, tile.shift_s);
  let t_shifted = apply_tile_shift(t_in, tile.shift_t);
  let si = u32(max(0, wrap_tile_coord(s_shifted, tile.sl, tile.sh, tile.clamp_s, tile.mirror_s, tile.mask_s)));
  let ti = u32(max(0, wrap_tile_coord(t_shifted, tile.tl, tile.th, tile.clamp_t, tile.mirror_t, tile.mask_t)));

  let row_bytes = max(8u, tile.line * 8u);
  let base = (tile.tmem_addr * 8u) + ti * row_bytes;
  // N64 TMEM hardware swaps 32-bit word pairs (^ 4) on odd scanlines (non-TLUT reads).
  let odd_xor = select(0u, 4u, (ti & 1u) != 0u);

  // Format: 0=RGBA, 1=YUV, 2=CI, 3=IA, 4=I
  // Size:   0=4b, 1=8b, 2=16b, 3=32b
  if (tile.fmt == 0u) {
    if (tile.size == 2u) {
      return decode_rgba16(tmem_read_u16_be((base + si * 2u) ^ odd_xor, tmem_word_offset));
    } else if (tile.size == 3u) {
      // RGBA32 splits RG in lower 2 KiB and BA in upper 2 KiB, or linear 4B/texel
      let addr_lo = ((base + si * 2u) ^ odd_xor) & 2047u;
      let rg = tmem_read_u16_be(addr_lo, tmem_word_offset);
      let ba = tmem_read_u16_be(addr_lo + 2048u, tmem_word_offset);
      return vec4<f32>(
        f32((rg >> 8u) & 255u) / 255.0,
        f32(rg & 255u) / 255.0,
        f32((ba >> 8u) & 255u) / 255.0,
        f32(ba & 255u) / 255.0,
      );
    }
  } else if (tile.fmt == 2u) {
    // CI4 / CI8 + upper-TMEM TLUT lookup (0x800 + idx * 8; TLUT bank stays unswapped)
    var ci_idx = 0u;
    if (tile.size == 0u) {
      let b = tmem_read_u8((base + (si >> 1u)) ^ odd_xor, tmem_word_offset);
      let nib = select((b >> 4u) & 15u, b & 15u, (si & 1u) != 0u);
      ci_idx = ((tile.palette & 15u) << 4u) | nib;
    } else {
      ci_idx = tmem_read_u8((base + si) ^ odd_xor, tmem_word_offset);
    }
    let tlut_val = tmem_read_u16_be(2048u + (ci_idx & 255u) * 8u, tmem_word_offset);
    if (tlut_ia) {
      let i_f = f32((tlut_val >> 8u) & 255u) / 255.0;
      let a_f = f32(tlut_val & 255u) / 255.0;
      return vec4<f32>(i_f, i_f, i_f, a_f);
    }
    return decode_rgba16(tlut_val);
  } else if (tile.fmt == 3u) {
    // IA4 / IA8 / IA16
    if (tile.size == 0u) {
      let b = tmem_read_u8((base + (si >> 1u)) ^ odd_xor, tmem_word_offset);
      let nib = select((b >> 4u) & 15u, b & 15u, (si & 1u) != 0u);
      let i_f = f32((nib >> 1u) & 7u) / 7.0;
      let a_f = select(0.0, 1.0, (nib & 1u) != 0u);
      return vec4<f32>(i_f, i_f, i_f, a_f);
    } else if (tile.size == 1u) {
      let b = tmem_read_u8((base + si) ^ odd_xor, tmem_word_offset);
      let i_f = f32((b >> 4u) & 15u) / 15.0;
      let a_f = f32(b & 15u) / 15.0;
      return vec4<f32>(i_f, i_f, i_f, a_f);
    } else {
      let w = tmem_read_u16_be((base + si * 2u) ^ odd_xor, tmem_word_offset);
      let i_f = f32((w >> 8u) & 255u) / 255.0;
      let a_f = f32(w & 255u) / 255.0;
      return vec4<f32>(i_f, i_f, i_f, a_f);
    }
  } else if (tile.fmt == 4u) {
    // I4 / I8
    if (tile.size == 0u) {
      let b = tmem_read_u8((base + (si >> 1u)) ^ odd_xor, tmem_word_offset);
      let nib = select((b >> 4u) & 15u, b & 15u, (si & 1u) != 0u);
      let i_f = f32(nib) / 15.0;
      return vec4<f32>(i_f, i_f, i_f, i_f);
    } else {
      let i_f = f32(tmem_read_u8((base + si) ^ odd_xor, tmem_word_offset)) / 255.0;
      return vec4<f32>(i_f, i_f, i_f, i_f);
    }
  }
  return vec4<f32>(1.0, 1.0, 1.0, 1.0);
}

fn cc_rgb_a(sel: u32, comb: vec4<f32>, tex0: vec4<f32>, tex1: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>, noise: f32) -> vec3<f32> {
  if (sel == 0u) { return comb.rgb; }
  if (sel == 1u) { return tex0.rgb; }
  if (sel == 2u) { return tex1.rgb; }
  if (sel == 3u) { return prim.rgb; }
  if (sel == 4u) { return shade.rgb; }
  if (sel == 5u) { return env.rgb; }
  if (sel == 6u) { return vec3<f32>(1.0); }
  if (sel == 7u) { return vec3<f32>(noise); }
  return vec3<f32>(0.0);
}

fn cc_rgb_b(sel: u32, comb: vec4<f32>, tex0: vec4<f32>, tex1: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>) -> vec3<f32> {
  if (sel == 0u) { return comb.rgb; }
  if (sel == 1u) { return tex0.rgb; }
  if (sel == 2u) { return tex1.rgb; }
  if (sel == 3u) { return prim.rgb; }
  if (sel == 4u) { return shade.rgb; }
  if (sel == 5u) { return env.rgb; }
  if (sel == 6u) { return vec3<f32>(1.0); }
  if (sel == 7u) { return vec3<f32>(1.0); }
  return vec3<f32>(0.0);
}

fn cc_rgb_c(sel: u32, comb: vec4<f32>, tex0: vec4<f32>, tex1: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>, lod_frac: f32, prim_lod: f32) -> vec3<f32> {
  if (sel == 0u) { return comb.rgb; }
  if (sel == 1u) { return tex0.rgb; }
  if (sel == 2u) { return tex1.rgb; }
  if (sel == 3u) { return prim.rgb; }
  if (sel == 4u) { return shade.rgb; }
  if (sel == 5u) { return env.rgb; }
  if (sel == 6u) { return vec3<f32>(1.0); }
  if (sel == 7u) { return vec3<f32>(comb.a); }
  if (sel == 8u) { return vec3<f32>(tex0.a); }
  if (sel == 9u) { return vec3<f32>(tex1.a); }
  if (sel == 10u) { return vec3<f32>(prim.a); }
  if (sel == 11u) { return vec3<f32>(shade.a); }
  if (sel == 12u) { return vec3<f32>(env.a); }
  if (sel == 13u) { return vec3<f32>(lod_frac); }
  if (sel == 14u) { return vec3<f32>(prim_lod); }
  if (sel == 15u) { return vec3<f32>(1.0); }
  return vec3<f32>(0.0);
}

fn cc_rgb_d(sel: u32, comb: vec4<f32>, tex0: vec4<f32>, tex1: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>) -> vec3<f32> {
  if (sel == 0u) { return comb.rgb; }
  if (sel == 1u) { return tex0.rgb; }
  if (sel == 2u) { return tex1.rgb; }
  if (sel == 3u) { return prim.rgb; }
  if (sel == 4u) { return shade.rgb; }
  if (sel == 5u) { return env.rgb; }
  if (sel == 6u) { return vec3<f32>(1.0); }
  return vec3<f32>(0.0);
}

fn cc_alpha_abd(sel: u32, comb: vec4<f32>, tex0: vec4<f32>, tex1: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>) -> f32 {
  if (sel == 0u) { return comb.a; }
  if (sel == 1u) { return tex0.a; }
  if (sel == 2u) { return tex1.a; }
  if (sel == 3u) { return prim.a; }
  if (sel == 4u) { return shade.a; }
  if (sel == 5u) { return env.a; }
  if (sel == 6u) { return 1.0; }
  return 0.0;
}

fn cc_alpha_c(sel: u32, tex0: vec4<f32>, tex1: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>, lod_frac: f32, prim_lod: f32) -> f32 {
  if (sel == 0u) { return lod_frac; }
  if (sel == 1u) { return tex0.a; }
  if (sel == 2u) { return tex1.a; }
  if (sel == 3u) { return prim.a; }
  if (sel == 4u) { return shade.a; }
  if (sel == 5u) { return env.a; }
  if (sel == 6u) { return prim_lod; }
  return 0.0;
}

fn eval_combiner_2cycle(
  combine_hi: u32,
  combine_lo: u32,
  cycle_type: u32,
  tex0: vec4<f32>,
  tex1: vec4<f32>,
  prim: vec4<f32>,
  shade: vec4<f32>,
  env: vec4<f32>,
  lod_frac: f32,
  prim_lod: f32,
  noise: f32,
) -> vec4<f32> {
  let a_rgb0 = (combine_hi >> 20u) & 15u;
  let c_rgb0 = (combine_hi >> 15u) & 31u;
  let a_a0 = (combine_hi >> 12u) & 7u;
  let c_a0 = (combine_hi >> 9u) & 7u;
  let a_rgb1 = (combine_hi >> 5u) & 15u;
  let c_rgb1 = combine_hi & 31u;

  let b_rgb0 = (combine_lo >> 28u) & 15u;
  let b_rgb1 = (combine_lo >> 24u) & 15u;
  let a_a1 = (combine_lo >> 21u) & 7u;
  let c_a1 = (combine_lo >> 18u) & 7u;
  let d_rgb0 = (combine_lo >> 15u) & 7u;
  let b_a0 = (combine_lo >> 12u) & 7u;
  let d_a0 = (combine_lo >> 9u) & 7u;
  let d_rgb1 = (combine_lo >> 6u) & 7u;
  let b_a1 = (combine_lo >> 3u) & 7u;
  let d_a1 = combine_lo & 7u;

  let zero4 = vec4<f32>(0.0);
  if (cycle_type != 1u) {
    // Hardware 1-Cycle mode evaluates Cycle 1 (sub_a_rgb1..add_a1), NOT Cycle 0
    let rgb1 = (cc_rgb_a(a_rgb1, zero4, tex0, tex1, prim, shade, env, noise) -
      cc_rgb_b(b_rgb1, zero4, tex0, tex1, prim, shade, env)) *
      cc_rgb_c(c_rgb1, zero4, tex0, tex1, prim, shade, env, lod_frac, prim_lod) +
      cc_rgb_d(d_rgb1, zero4, tex0, tex1, prim, shade, env);
    let a1 = (cc_alpha_abd(a_a1, zero4, tex0, tex1, prim, shade, env) -
      cc_alpha_abd(b_a1, zero4, tex0, tex1, prim, shade, env)) *
      cc_alpha_c(c_a1, tex0, tex1, prim, shade, env, lod_frac, prim_lod) +
      cc_alpha_abd(d_a1, zero4, tex0, tex1, prim, shade, env);
    return clamp(vec4<f32>(rgb1, a1), vec4<f32>(0.0), vec4<f32>(1.0));
  }

  let rgb0 = (cc_rgb_a(a_rgb0, zero4, tex0, tex1, prim, shade, env, noise) -
    cc_rgb_b(b_rgb0, zero4, tex0, tex1, prim, shade, env)) *
    cc_rgb_c(c_rgb0, zero4, tex0, tex1, prim, shade, env, lod_frac, prim_lod) +
    cc_rgb_d(d_rgb0, zero4, tex0, tex1, prim, shade, env);
  let a0 = (cc_alpha_abd(a_a0, zero4, tex0, tex1, prim, shade, env) -
    cc_alpha_abd(b_a0, zero4, tex0, tex1, prim, shade, env)) *
    cc_alpha_c(c_a0, tex0, tex1, prim, shade, env, lod_frac, prim_lod) +
    cc_alpha_abd(d_a0, zero4, tex0, tex1, prim, shade, env);
  let comb0 = clamp(vec4<f32>(rgb0, a0), vec4<f32>(0.0), vec4<f32>(1.0));

  let rgb1 = (cc_rgb_a(a_rgb1, comb0, tex1, tex0, prim, shade, env, noise) -
    cc_rgb_b(b_rgb1, comb0, tex1, tex0, prim, shade, env)) *
    cc_rgb_c(c_rgb1, comb0, tex1, tex0, prim, shade, env, lod_frac, prim_lod) +
    cc_rgb_d(d_rgb1, comb0, tex1, tex0, prim, shade, env);
  let a1 = (cc_alpha_abd(a_a1, comb0, tex1, tex0, prim, shade, env) -
    cc_alpha_abd(b_a1, comb0, tex1, tex0, prim, shade, env)) *
    cc_alpha_c(c_a1, tex1, tex0, prim, shade, env, lod_frac, prim_lod) +
    cc_alpha_abd(d_a1, comb0, tex1, tex0, prim, shade, env);
  return clamp(vec4<f32>(rgb1, a1), vec4<f32>(0.0), vec4<f32>(1.0));
}

fn select_blend_p(
  p_sel: u32,
  in_rgb: vec3<f32>,
  mem_rgb: vec3<f32>,
  blend_col: vec4<f32>,
  fog_col: vec4<f32>,
) -> vec3<f32> {
  if (p_sel == 1u) { return mem_rgb; }
  if (p_sel == 2u) { return blend_col.rgb; }
  if (p_sel == 3u) { return fog_col.rgb; }
  return in_rgb;
}

fn eval_blender_cycle(
  p_sel: u32,
  a_sel: u32,
  m_sel: u32,
  b_sel: u32,
  in_rgb: vec3<f32>,
  in_a: f32,
  mem_rgb: vec3<f32>,
  mem_a: f32,
  blend_col: vec4<f32>,
  fog_col: vec4<f32>,
  shade_a: f32,
) -> vec3<f32> {
  let p = select_blend_p(p_sel, in_rgb, mem_rgb, blend_col, fog_col);

  var m = in_rgb;
  if (m_sel == 1u) { m = mem_rgb; }
  else if (m_sel == 2u) { m = blend_col.rgb; }
  else if (m_sel == 3u) { m = fog_col.rgb; }

  var a = in_a;
  if (a_sel == 1u) { a = fog_col.a; }
  else if (a_sel == 2u) { a = shade_a; }
  else if (a_sel == 3u) { a = 0.0; }

  var b = 1.0 - a;
  if (b_sel == 1u) { b = mem_a; }
  else if (b_sel == 2u) { b = 1.0; }
  else if (b_sel == 3u) { b = 0.0; }

  let denom = a + b;
  if (denom <= 0.0001) {
    return clamp(p, vec3<f32>(0.0), vec3<f32>(1.0));
  }
  return clamp((p * a + m * b) / denom, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn apply_rdp_blender(
  cycle_type: u32,
  other_lo: u32,
  cc: vec4<f32>,
  mem_color: vec4<f32>,
  blend_col: vec4<f32>,
  fog_col: vec4<f32>,
  shade_a: f32,
) -> vec3<f32> {
  let force_blend = (other_lo & 0x4000u) != 0u;
  let p0 = (other_lo >> 30u) & 3u;
  let a0 = (other_lo >> 26u) & 3u;
  let m0 = (other_lo >> 22u) & 3u;
  let b0 = (other_lo >> 18u) & 3u;
  if (cycle_type == 1u) {
    let c0 = eval_blender_cycle(p0, a0, m0, b0, cc.rgb, cc.a, mem_color.rgb, mem_color.a, blend_col, fog_col, shade_a);
    let p1 = (other_lo >> 28u) & 3u;
    if (force_blend) {
      let a1 = (other_lo >> 24u) & 3u;
      let m1 = (other_lo >> 20u) & 3u;
      let b1 = (other_lo >> 16u) & 3u;
      return eval_blender_cycle(p1, a1, m1, b1, c0, cc.a, mem_color.rgb, mem_color.a, blend_col, fog_col, shade_a);
    }
    return select_blend_p(p1, c0, mem_color.rgb, blend_col, fog_col);
  }
  if (force_blend) {
    return eval_blender_cycle(p0, a0, m0, b0, cc.rgb, cc.a, mem_color.rgb, mem_color.a, blend_col, fog_col, shade_a);
  }
  return select_blend_p(p0, cc.rgb, mem_color.rgb, blend_col, fog_col);
}

fn sign_extend_14(v: u32) -> i32 {
  let masked = v & 0x3fffu;
  return select(i32(masked), i32(masked) - 16384, (masked & 0x2000u) != 0u);
}

fn sign_extend_16(v: u32) -> i32 {
  let masked = v & 0xffffu;
  return select(i32(masked), i32(masked) - 65536, (masked & 0x8000u) != 0u);
}

fn combine_s16_u16_fixed(int_part: u32, frac_part: u32) -> f32 {
  let raw = (int_part << 16u) | (frac_part & 0xffffu);
  return f32(bitcast<i32>(raw)) / 65536.0;
}

@compute @workgroup_size(8, 8, 1)
fn cs_n64_rdp_lle(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= u_cfg.target_w || gid.y >= u_cfg.target_h) {
    return;
  }
  if (arrayLength(&rdp_stream) < 8u || rdp_stream[0] != RDP1_MAGIC) {
    return;
  }

  let cmd_count = rdp_stream[1];
  let fb_w = max(1u, rdp_stream[2]);
  let fb_h = max(1u, rdp_stream[3]);
  let fb_origin = rdp_stream[4] & 0x00ffffffu;
  let fb_format_size = rdp_stream[5];
  var zb_origin: u32 = rdp_stream[6] & 0x00ffffffu;
  let stream_flags = rdp_stream[7];
  let scale = max(1u, min(4u, select(u_cfg.scale, stream_flags & 15u, (stream_flags & 15u) != 0u)));

  let fx = (f32(gid.x) + 0.5) / f32(scale);
  let fy = (f32(gid.y) + 0.5) / f32(scale);
  let nat_x = u32(max(0.0, floor(fx)));
  let pidx = gid.y * u_cfg.row_stride_px + gid.x;

  var mem_color = unpack_rgba8(rdram_color[pidx]);
  var z_packed = rdram_z[pidx];
  var mem_z: u32 = z_packed & 0x3ffffu;
  var mem_cvg: u32 = (z_packed >> 18u) & 7u;

  var color_dram_addr: u32 = fb_origin;
  var color_is_zbuf: bool = false;
  let tmem_len_words: u32 = arrayLength(&tmem);
  let tmem_max_word_offset: u32 = select(0u, tmem_len_words - 1024u, tmem_len_words >= 1024u);
  var active_tmem_word_offset: u32 = 0u;

  var scissor_xl: f32 = 0.0;
  var scissor_yl: f32 = 0.0;
  var scissor_xh: f32 = f32(fb_w);
  var scissor_yh: f32 = f32(fb_h);
  var combine_hi: u32 = 0u;
  var combine_lo: u32 = 0u;
  var other_hi: u32 = 0u;
  var other_lo: u32 = 0u;
  var fill_color_raw: u32 = 0u;
  var prim_color = vec4<f32>(1.0);
  var prim_lod_frac: f32 = 0.0;
  var env_color = vec4<f32>(1.0);
  var fog_color = vec4<f32>(0.0);
  var blend_color = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  var prim_z: u32 = 0x3ffffu;
  var color_img_size: u32 = fb_format_size & 3u;

  var tiles: array<RdpTile, 8>;
  for (var t: u32 = 0u; t < 8u; t = t + 1u) {
    tiles[t] = RdpTile(0u, 2u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0.0, 0.0, 0.0, 0.0);
  }

  // Deterministic per-pixel noise for N64 combiner NOISE & alpha dither
  let noise_hash = ((gid.x * 374761393u + gid.y * 668265263u) ^ (cmd_count * 1274126177u)) & 255u;
  let noise_f = f32(noise_hash) / 255.0;

  let max_words = (arrayLength(&rdp_stream) - 8u) / 2u;
  let limit = min(cmd_count, max_words);
  var idx: u32 = 0u;

  loop {
    if (idx >= limit) {
      break;
    }
    let hi = rdp_stream[8u + idx * 2u];
    let lo = rdp_stream[8u + idx * 2u + 1u];
    let op = (hi >> 24u) & 0x3fu;

    if (op == 0x00u) {
      // Nop / locked multi-snapshot "TMEM" switch marker
      if ((hi >> 16u) == 0x0054u && lo == TMEM_MARKER_LO) {
        let snap_idx = hi & 0xffffu;
        active_tmem_word_offset = min(snap_idx * 1024u, tmem_max_word_offset);
      }
      idx = idx + 1u;
    } else if (op == 0x3eu) {
      // SetZImage
      zb_origin = lo & 0x00ffffffu;
      color_is_zbuf = (zb_origin != 0u) && (color_dram_addr == zb_origin) && (zb_origin != fb_origin);
      idx = idx + 1u;
    } else if (op == 0x3fu) {
      // SetColorImage
      color_img_size = (hi >> 19u) & 3u;
      color_dram_addr = lo & 0x00ffffffu;
      color_is_zbuf = (zb_origin != 0u) && (color_dram_addr == zb_origin) && (zb_origin != fb_origin);
      idx = idx + 1u;
    } else if (op == 0x3cu) {
      // SetCombine
      combine_hi = hi & 0x00ffffffu;
      combine_lo = lo;
      idx = idx + 1u;
    } else if (op == 0x3bu) {
      // SetEnvColor
      env_color = unpack_rdp_color_be(lo);
      idx = idx + 1u;
    } else if (op == 0x3au) {
      // SetPrimColor
      prim_lod_frac = f32(hi & 255u) / 255.0;
      prim_color = unpack_rdp_color_be(lo);
      idx = idx + 1u;
    } else if (op == 0x39u) {
      // SetBlendColor
      blend_color = unpack_rdp_color_be(lo);
      idx = idx + 1u;
    } else if (op == 0x38u) {
      // SetFogColor
      fog_color = unpack_rdp_color_be(lo);
      idx = idx + 1u;
    } else if (op == 0x37u) {
      // SetFillColor
      fill_color_raw = lo;
      idx = idx + 1u;
    } else if (op == 0x2fu) {
      // SetOtherModes
      other_hi = hi & 0x00ffffffu;
      other_lo = lo;
      idx = idx + 1u;
    } else if (op == 0x2eu) {
      // SetPrimDepth
      prim_z = ((lo >> 16u) & 0xffffu) << 2u;
      idx = idx + 1u;
    } else if (op == 0x2du) {
      // SetScissor
      scissor_xl = f32((hi >> 12u) & 0xfffu) * 0.25;
      scissor_yl = f32(hi & 0xfffu) * 0.25;
      scissor_xh = f32((lo >> 12u) & 0xfffu) * 0.25;
      scissor_yh = f32(lo & 0xfffu) * 0.25;
      idx = idx + 1u;
    } else if (op == 0x35u) {
      // SetTile
      let tid = (lo >> 24u) & 7u;
      tiles[tid].fmt = (hi >> 21u) & 7u;
      tiles[tid].size = (hi >> 19u) & 3u;
      tiles[tid].line = (hi >> 9u) & 0x1ffu;
      tiles[tid].tmem_addr = hi & 0x1ffu;
      tiles[tid].palette = (lo >> 20u) & 15u;
      tiles[tid].clamp_t = (lo >> 19u) & 1u;
      tiles[tid].mirror_t = (lo >> 18u) & 1u;
      tiles[tid].mask_t = (lo >> 14u) & 15u;
      tiles[tid].shift_t = (lo >> 10u) & 15u;
      tiles[tid].clamp_s = (lo >> 9u) & 1u;
      tiles[tid].mirror_s = (lo >> 8u) & 1u;
      tiles[tid].mask_s = (lo >> 4u) & 15u;
      tiles[tid].shift_s = lo & 15u;
      idx = idx + 1u;
    } else if (op == 0x32u || op == 0x34u) {
      // SetTileSize (0x32) / LoadTile (0x34)
      let tid = (lo >> 24u) & 7u;
      tiles[tid].sl = f32((hi >> 12u) & 0xfffu) * 0.25;
      tiles[tid].tl = f32(hi & 0xfffu) * 0.25;
      tiles[tid].sh = f32((lo >> 12u) & 0xfffu) * 0.25;
      tiles[tid].th = f32(lo & 0xfffu) * 0.25;
      idx = idx + 1u;
    } else if (op == 0x36u) {
      // FillRectangle
      let cycle_type = (other_hi >> 20u) & 3u;
      let xh_raw = f32((hi >> 12u) & 0xfffu) * 0.25;
      let yh_raw = f32(hi & 0xfffu) * 0.25;
      let xl_raw = f32((lo >> 12u) & 0xfffu) * 0.25;
      let yl_raw = f32(lo & 0xfffu) * 0.25;
      let pad_x = select(0.0, 1.0, cycle_type >= 2u);
      let pad_y = select(0.0, 1.0, cycle_type >= 2u);

      if (
        fx >= max(xl_raw, scissor_xl) &&
        fx < min(xh_raw + pad_x, scissor_xh) &&
        fy >= max(yl_raw, scissor_yl) &&
        fy < min(yh_raw + pad_y, scissor_yh)
      ) {
        if (cycle_type == 3u) {
          // Hardware Fill mode writes fill_color directly (16-bit pair or 32-bit RGBA)
          let px16 = select(fill_color_raw & 0xffffu, (fill_color_raw >> 16u) & 0xffffu, (nat_x & 1u) == 0u);
          if (color_is_zbuf) {
            mem_z = decode_z_word(px16);
          } else {
            if (color_img_size == 3u) {
              mem_color = unpack_rdp_color_be(fill_color_raw);
            } else {
              mem_color = decode_rgba16(px16);
            }
            mem_color.a = 1.0;
            mem_cvg = 7u;
          }
        } else {
          let tex_lod_en = ((other_hi >> 16u) & 1u) != 0u;
          let lod_frac = select(1.0, 0.0, tex_lod_en);
          let cc = eval_combiner_2cycle(
            combine_hi, combine_lo, cycle_type,
            vec4<f32>(1.0), vec4<f32>(1.0), prim_color, vec4<f32>(1.0), env_color, lod_frac, prim_lod_frac, noise_f,
          );
          let alpha_cmp_en = (other_lo & 1u) != 0u;
          let thresh = select(blend_color.a, noise_f, (other_lo & 2u) != 0u);
          let cvg_x_alpha = (other_lo & 0x1000u) != 0u;
          if ((!alpha_cmp_en || cc.a >= thresh) && (!cvg_x_alpha || cc.a > 0.004)) {
            let out_rgb = apply_rdp_blender(cycle_type, other_lo, cc, mem_color, blend_color, fog_color, 1.0);
            if (color_is_zbuf) {
              mem_z = decode_z_word(pack_rgba16(out_rgb));
            } else {
              mem_color = vec4<f32>(out_rgb, 1.0);
              mem_cvg = 7u;
            }
          }
        }
      }
      idx = idx + 1u;
    } else if (op == 0x24u || op == 0x25u) {
      // TextureRectangle / TextureRectangleFlip (2 64-bit words)
      if (idx + 1u < limit) {
        let hi2 = rdp_stream[8u + (idx + 1u) * 2u];
        let lo2 = rdp_stream[8u + (idx + 1u) * 2u + 1u];
        let cycle_type = (other_hi >> 20u) & 3u;
        let xh_raw = f32((hi >> 12u) & 0xfffu) * 0.25;
        let yh_raw = f32(hi & 0xfffu) * 0.25;
        let tid = (lo >> 24u) & 7u;
        let xl_raw = f32((lo >> 12u) & 0xfffu) * 0.25;
        let yl_raw = f32(lo & 0xfffu) * 0.25;
        let pad = select(0.0, 1.0, cycle_type >= 2u);

        if (
          fx >= max(xl_raw, scissor_xl) &&
          fx < min(xh_raw + pad, scissor_xh) &&
          fy >= max(yl_raw, scissor_yl) &&
          fy < min(yh_raw + pad, scissor_yh)
        ) {
          if (cycle_type == 3u) {
            let px16 = select(fill_color_raw & 0xffffu, (fill_color_raw >> 16u) & 0xffffu, (nat_x & 1u) == 0u);
            if (color_is_zbuf) {
              mem_z = decode_z_word(px16);
            } else {
              if (color_img_size == 3u) {
                mem_color = unpack_rdp_color_be(fill_color_raw);
              } else {
                mem_color = decode_rgba16(px16);
              }
              mem_color.a = 1.0;
              mem_cvg = 7u;
            }
          } else {
            let s0 = f32(sign_extend_16((hi2 >> 16u) & 0xffffu)) / 32.0;
            let t0 = f32(sign_extend_16(hi2 & 0xffffu)) / 32.0;
            let dsdx = f32(sign_extend_16((lo2 >> 16u) & 0xffffu)) / 1024.0;
            let dtdy = f32(sign_extend_16(lo2 & 0xffffu)) / 1024.0;
            let dx = fx - xl_raw;
            let dy = fy - yl_raw;
            let s_step = select(dsdx, dsdx * 0.25, cycle_type == 2u);
            let s_coord = select(s0 + dx * s_step, s0 + dy * s_step, op == 0x25u);
            let t_coord = select(t0 + dy * dtdy, t0 + dx * dtdy, op == 0x25u);
            let tlut_ia = ((other_hi >> 14u) & 1u) != 0u;
            let tex0 = sample_tmem_tile(tiles[tid], s_coord, t_coord, tlut_ia, active_tmem_word_offset);
            let tex1 = sample_tmem_tile(tiles[(tid + 1u) & 7u], s_coord, t_coord, tlut_ia, active_tmem_word_offset);

            if (cycle_type == 2u) {
              let alpha_cmp_en = (other_lo & 1u) != 0u;
              let cvg_x_alpha = (other_lo & 0x1000u) != 0u;
              if ((!alpha_cmp_en || tex0.a >= blend_color.a) && (!cvg_x_alpha || tex0.a > 0.004)) {
                if (color_is_zbuf) {
                  mem_z = decode_z_word(pack_rgba16(tex0.rgb));
                } else {
                  mem_color = vec4<f32>(tex0.rgb, 1.0);
                  mem_cvg = 7u;
                }
              }
            } else {
              let tex_lod_en = ((other_hi >> 16u) & 1u) != 0u;
              let lod_frac = select(1.0, 0.0, tex_lod_en);
              let cc = eval_combiner_2cycle(
                combine_hi, combine_lo, cycle_type,
                tex0, tex1, prim_color, vec4<f32>(1.0), env_color, lod_frac, prim_lod_frac, noise_f,
              );
              let alpha_cmp_en = (other_lo & 1u) != 0u;
              let thresh = select(blend_color.a, noise_f, (other_lo & 2u) != 0u);
              let cvg_x_alpha = (other_lo & 0x1000u) != 0u;
              if ((!alpha_cmp_en || cc.a >= thresh) && (!cvg_x_alpha || cc.a > 0.004)) {
                let out_rgb = apply_rdp_blender(cycle_type, other_lo, cc, mem_color, blend_color, fog_color, 1.0);
                if (color_is_zbuf) {
                  mem_z = decode_z_word(pack_rgba16(out_rgb));
                } else {
                  mem_color = vec4<f32>(out_rgb, 1.0);
                  mem_cvg = 7u;
                }
              }
            }
          }
        }
      }
      idx = idx + 2u;
    } else if (op >= 0x08u && op <= 0x0fu) {
      // N64 Triangle opcodes (0x08..0x0F): edge + optional shade (8w) + tex (8w) + zbuf (2w)
      let has_shade = (op & 4u) != 0u;
      let has_tex = (op & 2u) != 0u;
      let has_z = (op & 1u) != 0u;
      let word_len = 4u + select(0u, 8u, has_shade) + select(0u, 8u, has_tex) + select(0u, 2u, has_z);

      if (idx + word_len <= limit && fx >= scissor_xl && fx < scissor_xh && fy >= scissor_yl && fy < scissor_yh) {
        let lft = (hi >> 23u) & 1u;
        let tid = (hi >> 16u) & 7u;
        let yl = f32(sign_extend_14(hi & 0x3fffu)) * 0.25;
        let ym = f32(sign_extend_14((lo >> 16u) & 0x3fffu)) * 0.25;
        let yh = f32(sign_extend_14(lo & 0x3fffu)) * 0.25;

        if (fy >= yh && fy < yl) {
          let w1_hi = rdp_stream[8u + (idx + 1u) * 2u];
          let w1_lo = rdp_stream[8u + (idx + 1u) * 2u + 1u];
          let w2_hi = rdp_stream[8u + (idx + 2u) * 2u];
          let w2_lo = rdp_stream[8u + (idx + 2u) * 2u + 1u];
          let w3_hi = rdp_stream[8u + (idx + 3u) * 2u];
          let w3_lo = rdp_stream[8u + (idx + 3u) * 2u + 1u];

          let xl = f32(bitcast<i32>(w1_hi)) / 65536.0;
          let dxldy = f32(bitcast<i32>(w1_lo)) / 65536.0;
          let xh = f32(bitcast<i32>(w2_hi)) / 65536.0;
          let dxhdy = f32(bitcast<i32>(w2_lo)) / 65536.0;
          let xm = f32(bitcast<i32>(w3_hi)) / 65536.0;
          let dxmdy = f32(bitcast<i32>(w3_lo)) / 65536.0;

          let dy_top = fy - yh;
          let dy_mid = fy - ym;
          let x_major = xh + dxhdy * dy_top;
          let x_minor = select(xm + dxmdy * dy_top, xl + dxldy * dy_mid, fy >= ym);
          let x_left = select(x_minor, x_major, lft != 0u);
          let x_right = select(x_major, x_minor, lft != 0u);

          if (fx >= x_left && fx <= x_right) {
            let cycle_type = (other_hi >> 20u) & 3u;
            if (cycle_type == 3u) {
              // Hardware FillTriangle writes fill_color directly (even/odd 16-bit halfword or 32-bit RGBA)
              let px16 = select(fill_color_raw & 0xffffu, (fill_color_raw >> 16u) & 0xffffu, (nat_x & 1u) == 0u);
              if (color_is_zbuf) {
                mem_z = decode_z_word(px16);
              } else {
                if (color_img_size == 3u) {
                  mem_color = unpack_rdp_color_be(fill_color_raw);
                } else {
                  mem_color = decode_rgba16(px16);
                }
                mem_color.a = 1.0;
                mem_cvg = 7u;
              }
            } else {
              let dx_span = fx - x_major;
              var cursor = idx + 4u;

              // 1. Shade coefficients (R, G, B, A + dX, dE, dY)
              var shade = vec4<f32>(1.0);
              if (has_shade) {
                let s0_hi = rdp_stream[8u + cursor * 2u];
                let s0_lo = rdp_stream[8u + cursor * 2u + 1u];
                let s1_hi = rdp_stream[8u + (cursor + 1u) * 2u];
                let s1_lo = rdp_stream[8u + (cursor + 1u) * 2u + 1u];
                let s2_hi = rdp_stream[8u + (cursor + 2u) * 2u];
                let s2_lo = rdp_stream[8u + (cursor + 2u) * 2u + 1u];
                let s3_hi = rdp_stream[8u + (cursor + 3u) * 2u];
                let s3_lo = rdp_stream[8u + (cursor + 3u) * 2u + 1u];
                let s4_hi = rdp_stream[8u + (cursor + 4u) * 2u];
                let s4_lo = rdp_stream[8u + (cursor + 4u) * 2u + 1u];
                let s5_hi = rdp_stream[8u + (cursor + 5u) * 2u];
                let s5_lo = rdp_stream[8u + (cursor + 5u) * 2u + 1u];

                let r0 = combine_s16_u16_fixed((s0_hi >> 16u) & 0xffffu, (s2_hi >> 16u) & 0xffffu);
                let g0 = combine_s16_u16_fixed(s0_hi & 0xffffu, s2_hi & 0xffffu);
                let b0 = combine_s16_u16_fixed((s0_lo >> 16u) & 0xffffu, (s2_lo >> 16u) & 0xffffu);
                let a0 = combine_s16_u16_fixed(s0_lo & 0xffffu, s2_lo & 0xffffu);

                let drdx = combine_s16_u16_fixed((s1_hi >> 16u) & 0xffffu, (s3_hi >> 16u) & 0xffffu);
                let dgdx = combine_s16_u16_fixed(s1_hi & 0xffffu, s3_hi & 0xffffu);
                let dbdx = combine_s16_u16_fixed((s1_lo >> 16u) & 0xffffu, (s3_lo >> 16u) & 0xffffu);
                let dadx = combine_s16_u16_fixed(s1_lo & 0xffffu, s3_lo & 0xffffu);

                let drde = combine_s16_u16_fixed((s4_hi >> 16u) & 0xffffu, (rdp_stream[8u + (cursor + 6u) * 2u] >> 16u) & 0xffffu);
                let dgde = combine_s16_u16_fixed(s4_hi & 0xffffu, rdp_stream[8u + (cursor + 6u) * 2u] & 0xffffu);
                let dbde = combine_s16_u16_fixed((s4_lo >> 16u) & 0xffffu, (rdp_stream[8u + (cursor + 6u) * 2u + 1u] >> 16u) & 0xffffu);
                let dade = combine_s16_u16_fixed(s4_lo & 0xffffu, rdp_stream[8u + (cursor + 6u) * 2u + 1u] & 0xffffu);

                let _keep_dy = f32(s5_hi & 0u) + f32(s5_lo & 0u);
                shade = clamp(
                  vec4<f32>(
                    r0 + drde * dy_top + drdx * dx_span + _keep_dy,
                    g0 + dgde * dy_top + dgdx * dx_span,
                    b0 + dbde * dy_top + dbdx * dx_span,
                    a0 + dade * dy_top + dadx * dx_span,
                  ) / 255.0,
                  vec4<f32>(0.0),
                  vec4<f32>(1.0),
                );
                cursor = cursor + 8u;
              }

              // 2. Texture coefficients (S, T, W + dX, dE, dY) & TMEM lookup
              var tex0 = vec4<f32>(1.0);
              var tex1 = vec4<f32>(1.0);
              if (has_tex) {
                let t0_hi = rdp_stream[8u + cursor * 2u];
                let t0_lo = rdp_stream[8u + cursor * 2u + 1u];
                let t1_hi = rdp_stream[8u + (cursor + 1u) * 2u];
                let t1_lo = rdp_stream[8u + (cursor + 1u) * 2u + 1u];
                let t2_hi = rdp_stream[8u + (cursor + 2u) * 2u];
                let t2_lo = rdp_stream[8u + (cursor + 2u) * 2u + 1u];
                let t3_hi = rdp_stream[8u + (cursor + 3u) * 2u];
                let t3_lo = rdp_stream[8u + (cursor + 3u) * 2u + 1u];
                let t4_hi = rdp_stream[8u + (cursor + 4u) * 2u];
                let t4_lo = rdp_stream[8u + (cursor + 4u) * 2u + 1u];
                let t6_hi = rdp_stream[8u + (cursor + 6u) * 2u];
                let t6_lo = rdp_stream[8u + (cursor + 6u) * 2u + 1u];

                let s_base = combine_s16_u16_fixed((t0_hi >> 16u) & 0xffffu, (t2_hi >> 16u) & 0xffffu);
                let t_base = combine_s16_u16_fixed(t0_hi & 0xffffu, t2_hi & 0xffffu);
                let w_base = combine_s16_u16_fixed((t0_lo >> 16u) & 0xffffu, (t2_lo >> 16u) & 0xffffu);

                let dsdx = combine_s16_u16_fixed((t1_hi >> 16u) & 0xffffu, (t3_hi >> 16u) & 0xffffu);
                let dtdx = combine_s16_u16_fixed(t1_hi & 0xffffu, t3_hi & 0xffffu);
                let dwdx = combine_s16_u16_fixed((t1_lo >> 16u) & 0xffffu, (t3_lo >> 16u) & 0xffffu);

                let dsde = combine_s16_u16_fixed((t4_hi >> 16u) & 0xffffu, (t6_hi >> 16u) & 0xffffu);
                let dtde = combine_s16_u16_fixed(t4_hi & 0xffffu, t6_hi & 0xffffu);
                let dwde = combine_s16_u16_fixed((t4_lo >> 16u) & 0xffffu, (t6_lo >> 16u) & 0xffffu);

                let s_raw = s_base + dsde * dy_top + dsdx * dx_span;
                let t_raw = t_base + dtde * dy_top + dtdx * dx_span;
                let w_raw = w_base + dwde * dy_top + dwdx * dx_span;

                let persp_en = ((other_hi >> 19u) & 1u) != 0u;
                var s_tex = s_raw / 32.0;
                var t_tex = t_raw / 32.0;
                if (persp_en && abs(w_raw) > 0.0001) {
                  let inv_w = 32768.0 / w_raw;
                  s_tex = (s_raw * inv_w) / 32.0;
                  t_tex = (t_raw * inv_w) / 32.0;
                }
                let tlut_ia = ((other_hi >> 14u) & 1u) != 0u;
                tex0 = sample_tmem_tile(tiles[tid], s_tex, t_tex, tlut_ia, active_tmem_word_offset);
                tex1 = sample_tmem_tile(tiles[(tid + 1u) & 7u], s_tex, t_tex, tlut_ia, active_tmem_word_offset);
                cursor = cursor + 8u;
              }

              // 3. Z-buffer interpolation & depth compare
              var cur_z: u32 = prim_z;
              let z_source_prim = ((other_lo >> 2u) & 1u) != 0u;
              if (has_z && !z_source_prim) {
                let z0_hi = rdp_stream[8u + cursor * 2u];
                let z0_lo = rdp_stream[8u + cursor * 2u + 1u];
                let z1_hi = rdp_stream[8u + (cursor + 1u) * 2u];
                let z_val = (f32(bitcast<i32>(z0_hi)) + f32(bitcast<i32>(z1_hi)) * dy_top + f32(bitcast<i32>(z0_lo)) * dx_span) / 65536.0;
                cur_z = u32(clamp(z_val * 8.0, 0.0, 262143.0));
              }

              let z_compare_en = ((other_lo >> 4u) & 1u) != 0u;
              let z_update_en = ((other_lo >> 5u) & 1u) != 0u;
              let z_pass = !z_compare_en || (cur_z <= mem_z);

              if (z_pass) {
                let tex_lod_en = ((other_hi >> 16u) & 1u) != 0u;
                let lod_frac = select(1.0, 0.0, tex_lod_en);
                let cc = eval_combiner_2cycle(
                  combine_hi, combine_lo, cycle_type,
                  tex0, tex1, prim_color, shade, env_color, lod_frac, prim_lod_frac, noise_f,
                );
                let alpha_cmp_en = (other_lo & 1u) != 0u;
                let thresh = select(blend_color.a, noise_f, (other_lo & 2u) != 0u);
                let cvg_x_alpha = (other_lo & 0x1000u) != 0u;
                let alpha_pass = (!alpha_cmp_en || cc.a >= thresh) && (!cvg_x_alpha || cc.a > 0.004);

                if (alpha_pass) {
                  let out_rgb = apply_rdp_blender(cycle_type, other_lo, cc, mem_color, blend_color, fog_color, shade.a);
                  if (color_is_zbuf) {
                    mem_z = decode_z_word(pack_rgba16(out_rgb));
                  } else {
                    mem_color = vec4<f32>(out_rgb, 1.0);
                    if (z_update_en) {
                      mem_z = cur_z;
                    }
                    mem_cvg = min(7u, mem_cvg + u32(clamp(cc.a * 7.0 + 0.5, 1.0, 7.0)));
                  }
                }
              }
            }
          }
        }
      }
      idx = idx + word_len;
    } else {
      // SyncLoad, SyncPipe, SyncTile, SyncFull, LoadBlock, LoadTile, LoadTlut, SetKey, SetConvert
      idx = idx + 1u;
    }
  }

  rdram_color[pidx] = pack_rgba8(vec4<f32>(mem_color.rgb, 1.0));
  rdram_z[pidx] = (mem_z & 0x3ffffu) | ((mem_cvg & 7u) << 18u);
}
`;

export const N64_RDP_WGSL = `// SPDX-License-Identifier: MIT
// Dedicated Phase 14 WebGPU WGSL HLE SHADER_N64_RDP pipeline (ShaderPipelineId = 4):
// - Locked 48-byte vertex layout (pos: vec4, color: vec4, uv: vec2, fog_z: vec2)
// - Locked Uniform Slot 0 (96 B): prim_color, env_color, fog_color, blend_color,
//   combine_regs [combine_hi, combine_lo, other_hi, other_lo], vi_flags [fb_w, fb_h, tex_flags, vi_ctrl]
// - Supports full 2-cycle N64 Color Combiner, clamp/mirror/wrap texture addressing, fog,
//   alpha compare & coverage discard, 1x-4x internal resolution scaling, and Virtual RTT sampling.

struct N64RdpUniformSlot0 {
  prim_color: vec4<f32>,
  env_color: vec4<f32>,
  fog_color: vec4<f32>,
  blend_color: vec4<f32>,
  combine_regs: vec4<u32>,
  vi_flags: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u0: N64RdpUniformSlot0;
@group(0) @binding(1) var u_sampler: sampler;
@group(0) @binding(2) var u_tex: texture_2d<f32>;

struct VsIn {
  @location(0) pos: vec4<f32>,
  @location(1) color: vec4<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) fog_z: vec2<f32>,
};

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) color: vec4<f32>,
  @location(1) uv: vec2<f32>,
  @location(2) fog_z: vec2<f32>,
};

fn n64_wrap_uv_axis(coord: f32, clamp_en: bool, mirror_en: bool) -> f32 {
  if (clamp_en) {
    return clamp(coord, 0.0, 1.0);
  }
  if (mirror_en) {
    let f = floor(coord);
    let frac = coord - f;
    let odd = (i32(f) & 1) != 0;
    return select(frac, 1.0 - frac, odd);
  }
  return fract(coord);
}

fn cc_rgb_a(sel: u32, comb: vec4<f32>, tex0: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>) -> vec3<f32> {
  if (sel == 0u) { return comb.rgb; }
  if (sel == 1u) { return tex0.rgb; }
  if (sel == 2u) { return tex0.rgb; }
  if (sel == 3u) { return prim.rgb; }
  if (sel == 4u) { return shade.rgb; }
  if (sel == 5u) { return env.rgb; }
  if (sel == 6u) { return vec3<f32>(1.0); }
  if (sel == 7u) { return vec3<f32>(0.5); }
  return vec3<f32>(0.0);
}

fn cc_rgb_b(sel: u32, comb: vec4<f32>, tex0: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>) -> vec3<f32> {
  if (sel == 0u) { return comb.rgb; }
  if (sel == 1u) { return tex0.rgb; }
  if (sel == 2u) { return tex0.rgb; }
  if (sel == 3u) { return prim.rgb; }
  if (sel == 4u) { return shade.rgb; }
  if (sel == 5u) { return env.rgb; }
  if (sel == 6u || sel == 7u) { return vec3<f32>(1.0); }
  return vec3<f32>(0.0);
}

fn cc_rgb_c(sel: u32, comb: vec4<f32>, tex0: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>, lod_frac: f32, prim_lod: f32) -> vec3<f32> {
  if (sel == 0u) { return comb.rgb; }
  if (sel == 1u) { return tex0.rgb; }
  if (sel == 2u) { return tex0.rgb; }
  if (sel == 3u) { return prim.rgb; }
  if (sel == 4u) { return shade.rgb; }
  if (sel == 5u) { return env.rgb; }
  if (sel == 6u) { return vec3<f32>(1.0); }
  if (sel == 7u) { return vec3<f32>(comb.a); }
  if (sel == 8u || sel == 9u) { return vec3<f32>(tex0.a); }
  if (sel == 10u) { return vec3<f32>(prim.a); }
  if (sel == 11u) { return vec3<f32>(shade.a); }
  if (sel == 12u) { return vec3<f32>(env.a); }
  if (sel == 13u) { return vec3<f32>(lod_frac); }
  if (sel == 14u) { return vec3<f32>(prim_lod); }
  if (sel == 15u) { return vec3<f32>(1.0); }
  return vec3<f32>(0.0);
}

fn cc_rgb_d(sel: u32, comb: vec4<f32>, tex0: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>) -> vec3<f32> {
  if (sel == 0u) { return comb.rgb; }
  if (sel == 1u || sel == 2u) { return tex0.rgb; }
  if (sel == 3u) { return prim.rgb; }
  if (sel == 4u) { return shade.rgb; }
  if (sel == 5u) { return env.rgb; }
  if (sel == 6u) { return vec3<f32>(1.0); }
  return vec3<f32>(0.0);
}

fn cc_alpha_abd(sel: u32, comb: vec4<f32>, tex0: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>) -> f32 {
  if (sel == 0u) { return comb.a; }
  if (sel == 1u || sel == 2u) { return tex0.a; }
  if (sel == 3u) { return prim.a; }
  if (sel == 4u) { return shade.a; }
  if (sel == 5u) { return env.a; }
  if (sel == 6u) { return 1.0; }
  return 0.0;
}

fn cc_alpha_c(sel: u32, tex0: vec4<f32>, prim: vec4<f32>, shade: vec4<f32>, env: vec4<f32>, lod_frac: f32, prim_lod: f32) -> f32 {
  if (sel == 0u) { return lod_frac; }
  if (sel == 1u || sel == 2u) { return tex0.a; }
  if (sel == 3u) { return prim.a; }
  if (sel == 4u) { return shade.a; }
  if (sel == 5u) { return env.a; }
  if (sel == 6u) { return prim_lod; }
  return 0.0;
}

@vertex
fn vs_n64_rdp(in: VsIn) -> VsOut {
  var out: VsOut;
  var pos = in.pos;
  let safe_w = select(pos.w, 1.0, abs(pos.w) < 0.00001);
  // Map OpenGL-style clip Z in [-w, w] cleanly into WebGPU [0, w] depth range
  pos.z = (pos.z + safe_w) * 0.5;
  out.pos = pos;
  out.color = in.color;
  out.uv = in.uv;
  out.fog_z = in.fog_z;
  return out;
}

@fragment
fn fs_n64_rdp(in: VsOut) -> @location(0) vec4<f32> {
  let tex_flags = u32(max(0.0, floor(u0.vi_flags.z + 0.5)));
  let v_textured = (tex_flags & 1u) != 0u;
  let clamp_s = (tex_flags & 2u) != 0u;
  let clamp_t = (tex_flags & 4u) != 0u;
  let mirror_s = (tex_flags & 8u) != 0u;
  let mirror_t = (tex_flags & 16u) != 0u;
  let fog_en = (tex_flags & 64u) != 0u;

  let sample_uv = vec2<f32>(
    n64_wrap_uv_axis(in.uv.x, clamp_s, mirror_s),
    n64_wrap_uv_axis(in.uv.y, clamp_t, mirror_t),
  );
  // Sample in uniform control flow prior to any conditional discard
  let sampled_tex = textureSample(u_tex, u_sampler, sample_uv);
  let tex0 = select(vec4<f32>(1.0), sampled_tex, v_textured);

  let combine_hi = u0.combine_regs.x;
  let combine_lo = u0.combine_regs.y;
  let other_hi = u0.combine_regs.z;
  let other_lo = u0.combine_regs.w;
  let cycle_type = (other_hi >> 20u) & 3u;
  let tex_lod_en = ((other_hi >> 16u) & 1u) != 0u;
  let prim_lod = clamp(in.fog_z.y, 0.0, 1.0);
  let lod_frac = select(1.0, 0.0, tex_lod_en);

  var combined = in.color;
  if (cycle_type == 2u) {
    // Copy mode outputs sampled texel directly
    combined = tex0;
  } else if (cycle_type == 3u) {
    // Fill mode outputs shade/fill color directly
    combined = vec4<f32>(in.color.rgb, 1.0);
  } else if (combine_hi != 0u || combine_lo != 0u) {
    let a_rgb0 = (combine_hi >> 20u) & 15u;
    let c_rgb0 = (combine_hi >> 15u) & 31u;
    let a_a0 = (combine_hi >> 12u) & 7u;
    let c_a0 = (combine_hi >> 9u) & 7u;
    let a_rgb1 = (combine_hi >> 5u) & 15u;
    let c_rgb1 = combine_hi & 31u;

    let b_rgb0 = (combine_lo >> 28u) & 15u;
    let b_rgb1 = (combine_lo >> 24u) & 15u;
    let a_a1 = (combine_lo >> 21u) & 7u;
    let c_a1 = (combine_lo >> 18u) & 7u;
    let d_rgb0 = (combine_lo >> 15u) & 7u;
    let b_a0 = (combine_lo >> 12u) & 7u;
    let d_a0 = (combine_lo >> 9u) & 7u;
    let d_rgb1 = (combine_lo >> 6u) & 7u;
    let b_a1 = (combine_lo >> 3u) & 7u;
    let d_a1 = combine_lo & 7u;

    let z4 = vec4<f32>(0.0);
    if (cycle_type != 1u) {
      // Hardware 1-Cycle mode evaluates Cycle 1 (sub_a_rgb1..add_a1), NOT Cycle 0
      let rgb1 = (cc_rgb_a(a_rgb1, z4, tex0, u0.prim_color, in.color, u0.env_color) -
        cc_rgb_b(b_rgb1, z4, tex0, u0.prim_color, in.color, u0.env_color)) *
        cc_rgb_c(c_rgb1, z4, tex0, u0.prim_color, in.color, u0.env_color, lod_frac, prim_lod) +
        cc_rgb_d(d_rgb1, z4, tex0, u0.prim_color, in.color, u0.env_color);
      let a1 = (cc_alpha_abd(a_a1, z4, tex0, u0.prim_color, in.color, u0.env_color) -
        cc_alpha_abd(b_a1, z4, tex0, u0.prim_color, in.color, u0.env_color)) *
        cc_alpha_c(c_a1, tex0, u0.prim_color, in.color, u0.env_color, lod_frac, prim_lod) +
        cc_alpha_abd(d_a1, z4, tex0, u0.prim_color, in.color, u0.env_color);
      combined = clamp(vec4<f32>(rgb1, a1), vec4<f32>(0.0), vec4<f32>(1.0));
    } else {
      let rgb0 = (cc_rgb_a(a_rgb0, z4, tex0, u0.prim_color, in.color, u0.env_color) -
        cc_rgb_b(b_rgb0, z4, tex0, u0.prim_color, in.color, u0.env_color)) *
        cc_rgb_c(c_rgb0, z4, tex0, u0.prim_color, in.color, u0.env_color, lod_frac, prim_lod) +
        cc_rgb_d(d_rgb0, z4, tex0, u0.prim_color, in.color, u0.env_color);
      let a0 = (cc_alpha_abd(a_a0, z4, tex0, u0.prim_color, in.color, u0.env_color) -
        cc_alpha_abd(b_a0, z4, tex0, u0.prim_color, in.color, u0.env_color)) *
        cc_alpha_c(c_a0, tex0, u0.prim_color, in.color, u0.env_color, lod_frac, prim_lod) +
        cc_alpha_abd(d_a0, z4, tex0, u0.prim_color, in.color, u0.env_color);
      let c0 = clamp(vec4<f32>(rgb0, a0), vec4<f32>(0.0), vec4<f32>(1.0));

      let rgb1 = (cc_rgb_a(a_rgb1, c0, tex0, u0.prim_color, in.color, u0.env_color) -
        cc_rgb_b(b_rgb1, c0, tex0, u0.prim_color, in.color, u0.env_color)) *
        cc_rgb_c(c_rgb1, c0, tex0, u0.prim_color, in.color, u0.env_color, lod_frac, prim_lod) +
        cc_rgb_d(d_rgb1, c0, tex0, u0.prim_color, in.color, u0.env_color);
      let a1 = (cc_alpha_abd(a_a1, c0, tex0, u0.prim_color, in.color, u0.env_color) -
        cc_alpha_abd(b_a1, c0, tex0, u0.prim_color, in.color, u0.env_color)) *
        cc_alpha_c(c_a1, tex0, u0.prim_color, in.color, u0.env_color, lod_frac, prim_lod) +
        cc_alpha_abd(d_a1, c0, tex0, u0.prim_color, in.color, u0.env_color);
      combined = clamp(vec4<f32>(rgb1, a1), vec4<f32>(0.0), vec4<f32>(1.0));
    }
  } else if (v_textured) {
    combined = clamp(tex0 * in.color, vec4<f32>(0.0), vec4<f32>(1.0));
  }

  // Alpha compare & coverage discard (other_lo bit 0 = ALPHA_COMPARE_EN, bit 12 = CVG_X_ALPHA)
  let alpha_compare_en = (other_lo & 1u) != 0u;
  let cvg_x_alpha = (other_lo & 0x1000u) != 0u;
  if (cycle_type != 3u && alpha_compare_en && combined.a < u0.blend_color.a) {
    discard;
  }
  if (cycle_type != 3u && cvg_x_alpha && combined.a < 0.004) {
    discard;
  }

  // 1-Cycle Blender (force_blend == 0): select Operand P via blend_m1a_0()
  let force_blend = (other_lo & 0x4000u) != 0u;
  var out_rgb = combined.rgb;
  var out_a = combined.a;
  if (cycle_type == 0u && !force_blend) {
    let p0 = (other_lo >> 30u) & 3u;
    if (p0 == 1u) {
      out_a = 0.0;
    } else if (p0 == 2u) {
      out_rgb = u0.blend_color.rgb;
      out_a = 1.0;
    } else if (p0 == 3u) {
      out_rgb = u0.fog_color.rgb;
      out_a = 1.0;
    }
  }

  // Distance fog (tex_flags bit 6)
  if (fog_en && cycle_type < 2u) {
    let fog_f = clamp(in.fog_z.x, 0.0, 1.0);
    out_rgb = mix(out_rgb, u0.fog_color.rgb, fog_f);
  }

  // Keep locked 96-byte Uniform Slot 0 layout statically live
  let _keep = (u0.vi_flags.x + u0.vi_flags.y + u0.vi_flags.w + u0.fog_color.a) * 0.0;
  return vec4<f32>(clamp(out_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(out_a + _keep, 0.0, 1.0));
}
`;

export const N64_RDP_GLSL = `#version 300 es
// SPDX-License-Identifier: MIT
// Dedicated Phase 14 WebGL2 GLSL ES 3.00 Approximate HLE SHADER_N64_RDP pipeline (ShaderPipelineId = 4):
// - Locked 48-byte vertex layout (a_pos: vec4, a_color: vec4, a_uv: vec2, a_fog_z: vec2)
// - Locked Uniform Slot 0 (96 B std140 UBO): prim_color, env_color, fog_color, blend_color,
//   combine_regs [combine_hi, combine_lo, other_hi, other_lo], vi_flags [fb_w, fb_h, tex_flags, vi_ctrl]
// - Exact HLE parity with n64_rdp.wgsl: 2-cycle N64 Color Combiner, clamp/mirror/wrap UV, fog,
//   alpha compare & coverage discard, 1x-4x internal resolution scaling, and Virtual RTT sampling.
precision highp float;
precision highp int;

layout(std140) uniform N64RdpUniformSlot0 {
  vec4 prim_color;
  vec4 env_color;
  vec4 fog_color;
  vec4 blend_color;
  uvec4 combine_regs;
  vec4 vi_flags;
} u0;

#ifdef VERTEX_SHADER

layout(location = 0) in vec4 a_pos;
layout(location = 1) in vec4 a_color;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec2 a_fog_z;

out vec4 v_color;
out vec2 v_uv;
out vec2 v_fog_z;

void main() {
  gl_Position = a_pos;
  v_color = a_color;
  v_uv = a_uv;
  v_fog_z = a_fog_z;
}

#else

uniform sampler2D u_tex;

in vec4 v_color;
in vec2 v_uv;
in vec2 v_fog_z;

out vec4 fragColor;

float n64WrapUvAxis(float coord, bool clampEn, bool mirrorEn) {
  if (clampEn) {
    return clamp(coord, 0.0, 1.0);
  }
  if (mirrorEn) {
    float f = floor(coord);
    float frac = coord - f;
    bool odd = (int(f) & 1) != 0;
    return odd ? (1.0 - frac) : frac;
  }
  return fract(coord);
}

vec3 ccRgbA(uint sel, vec4 comb, vec4 tex0, vec4 prim, vec4 shade, vec4 env) {
  if (sel == 0u) return comb.rgb;
  if (sel == 1u || sel == 2u) return tex0.rgb;
  if (sel == 3u) return prim.rgb;
  if (sel == 4u) return shade.rgb;
  if (sel == 5u) return env.rgb;
  if (sel == 6u) return vec3(1.0);
  if (sel == 7u) return vec3(0.5);
  return vec3(0.0);
}

vec3 ccRgbB(uint sel, vec4 comb, vec4 tex0, vec4 prim, vec4 shade, vec4 env) {
  if (sel == 0u) return comb.rgb;
  if (sel == 1u || sel == 2u) return tex0.rgb;
  if (sel == 3u) return prim.rgb;
  if (sel == 4u) return shade.rgb;
  if (sel == 5u) return env.rgb;
  if (sel == 6u || sel == 7u) return vec3(1.0);
  return vec3(0.0);
}

vec3 ccRgbC(uint sel, vec4 comb, vec4 tex0, vec4 prim, vec4 shade, vec4 env, float lodFrac, float primLod) {
  if (sel == 0u) return comb.rgb;
  if (sel == 1u || sel == 2u) return tex0.rgb;
  if (sel == 3u) return prim.rgb;
  if (sel == 4u) return shade.rgb;
  if (sel == 5u) return env.rgb;
  if (sel == 6u) return vec3(1.0);
  if (sel == 7u) return vec3(comb.a);
  if (sel == 8u || sel == 9u) return vec3(tex0.a);
  if (sel == 10u) return vec3(prim.a);
  if (sel == 11u) return vec3(shade.a);
  if (sel == 12u) return vec3(env.a);
  if (sel == 13u) return vec3(lodFrac);
  if (sel == 14u) return vec3(primLod);
  if (sel == 15u) return vec3(1.0);
  return vec3(0.0);
}

vec3 ccRgbD(uint sel, vec4 comb, vec4 tex0, vec4 prim, vec4 shade, vec4 env) {
  if (sel == 0u) return comb.rgb;
  if (sel == 1u || sel == 2u) return tex0.rgb;
  if (sel == 3u) return prim.rgb;
  if (sel == 4u) return shade.rgb;
  if (sel == 5u) return env.rgb;
  if (sel == 6u) return vec3(1.0);
  return vec3(0.0);
}

float ccAlphaAbd(uint sel, vec4 comb, vec4 tex0, vec4 prim, vec4 shade, vec4 env) {
  if (sel == 0u) return comb.a;
  if (sel == 1u || sel == 2u) return tex0.a;
  if (sel == 3u) return prim.a;
  if (sel == 4u) return shade.a;
  if (sel == 5u) return env.a;
  if (sel == 6u) return 1.0;
  return 0.0;
}

float ccAlphaC(uint sel, vec4 tex0, vec4 prim, vec4 shade, vec4 env, float lodFrac, float primLod) {
  if (sel == 0u) return lodFrac;
  if (sel == 1u || sel == 2u) return tex0.a;
  if (sel == 3u) return prim.a;
  if (sel == 4u) return shade.a;
  if (sel == 5u) return env.a;
  if (sel == 6u) return primLod;
  return 0.0;
}

void main() {
  uint tex_flags = uint(max(0.0, floor(u0.vi_flags.z + 0.5)));
  bool v_textured = (tex_flags & 1u) != 0u;
  bool clamp_s = (tex_flags & 2u) != 0u;
  bool clamp_t = (tex_flags & 4u) != 0u;
  bool mirror_s = (tex_flags & 8u) != 0u;
  bool mirror_t = (tex_flags & 16u) != 0u;
  bool fog_en = (tex_flags & 64u) != 0u;

  vec2 sample_uv = vec2(
    n64WrapUvAxis(v_uv.x, clamp_s, mirror_s),
    n64WrapUvAxis(v_uv.y, clamp_t, mirror_t)
  );
  vec4 sampled_tex = texture(u_tex, sample_uv);
  vec4 tex0 = v_textured ? sampled_tex : vec4(1.0);

  uint combine_hi = u0.combine_regs.x;
  uint combine_lo = u0.combine_regs.y;
  uint other_hi = u0.combine_regs.z;
  uint other_lo = u0.combine_regs.w;
  uint cycle_type = (other_hi >> 20u) & 3u;
  bool tex_lod_en = ((other_hi >> 16u) & 1u) != 0u;
  float prim_lod = clamp(v_fog_z.y, 0.0, 1.0);
  float lod_frac = tex_lod_en ? 0.0 : 1.0;

  vec4 combined = v_color;
  if (cycle_type == 2u) {
    combined = tex0;
  } else if (cycle_type == 3u) {
    combined = vec4(v_color.rgb, 1.0);
  } else if (combine_hi != 0u || combine_lo != 0u) {
    uint a_rgb0 = (combine_hi >> 20u) & 15u;
    uint c_rgb0 = (combine_hi >> 15u) & 31u;
    uint a_a0 = (combine_hi >> 12u) & 7u;
    uint c_a0 = (combine_hi >> 9u) & 7u;
    uint a_rgb1 = (combine_hi >> 5u) & 15u;
    uint c_rgb1 = combine_hi & 31u;

    uint b_rgb0 = (combine_lo >> 28u) & 15u;
    uint b_rgb1 = (combine_lo >> 24u) & 15u;
    uint a_a1 = (combine_lo >> 21u) & 7u;
    uint c_a1 = (combine_lo >> 18u) & 7u;
    uint d_rgb0 = (combine_lo >> 15u) & 7u;
    uint b_a0 = (combine_lo >> 12u) & 7u;
    uint d_a0 = (combine_lo >> 9u) & 7u;
    uint d_rgb1 = (combine_lo >> 6u) & 7u;
    uint b_a1 = (combine_lo >> 3u) & 7u;
    uint d_a1 = combine_lo & 7u;

    vec4 z4 = vec4(0.0);
    if (cycle_type != 1u) {
      // Hardware 1-Cycle mode evaluates Cycle 1 (sub_a_rgb1..add_a1), NOT Cycle 0
      vec3 rgb1 = (ccRgbA(a_rgb1, z4, tex0, u0.prim_color, v_color, u0.env_color) -
        ccRgbB(b_rgb1, z4, tex0, u0.prim_color, v_color, u0.env_color)) *
        ccRgbC(c_rgb1, z4, tex0, u0.prim_color, v_color, u0.env_color, lod_frac, prim_lod) +
        ccRgbD(d_rgb1, z4, tex0, u0.prim_color, v_color, u0.env_color);
      float a1 = (ccAlphaAbd(a_a1, z4, tex0, u0.prim_color, v_color, u0.env_color) -
        ccAlphaAbd(b_a1, z4, tex0, u0.prim_color, v_color, u0.env_color)) *
        ccAlphaC(c_a1, tex0, u0.prim_color, v_color, u0.env_color, lod_frac, prim_lod) +
        ccAlphaAbd(d_a1, z4, tex0, u0.prim_color, v_color, u0.env_color);
      combined = clamp(vec4(rgb1, a1), vec4(0.0), vec4(1.0));
    } else {
      vec3 rgb0 = (ccRgbA(a_rgb0, z4, tex0, u0.prim_color, v_color, u0.env_color) -
        ccRgbB(b_rgb0, z4, tex0, u0.prim_color, v_color, u0.env_color)) *
        ccRgbC(c_rgb0, z4, tex0, u0.prim_color, v_color, u0.env_color, lod_frac, prim_lod) +
        ccRgbD(d_rgb0, z4, tex0, u0.prim_color, v_color, u0.env_color);
      float a0 = (ccAlphaAbd(a_a0, z4, tex0, u0.prim_color, v_color, u0.env_color) -
        ccAlphaAbd(b_a0, z4, tex0, u0.prim_color, v_color, u0.env_color)) *
        ccAlphaC(c_a0, tex0, u0.prim_color, v_color, u0.env_color, lod_frac, prim_lod) +
        ccAlphaAbd(d_a0, z4, tex0, u0.prim_color, v_color, u0.env_color);
      vec4 c0 = clamp(vec4(rgb0, a0), vec4(0.0), vec4(1.0));

      vec3 rgb1 = (ccRgbA(a_rgb1, c0, tex0, u0.prim_color, v_color, u0.env_color) -
        ccRgbB(b_rgb1, c0, tex0, u0.prim_color, v_color, u0.env_color)) *
        ccRgbC(c_rgb1, c0, tex0, u0.prim_color, v_color, u0.env_color, lod_frac, prim_lod) +
        ccRgbD(d_rgb1, c0, tex0, u0.prim_color, v_color, u0.env_color);
      float a1 = (ccAlphaAbd(a_a1, c0, tex0, u0.prim_color, v_color, u0.env_color) -
        ccAlphaAbd(b_a1, c0, tex0, u0.prim_color, v_color, u0.env_color)) *
        ccAlphaC(c_a1, tex0, u0.prim_color, v_color, u0.env_color, lod_frac, prim_lod) +
        ccAlphaAbd(d_a1, c0, tex0, u0.prim_color, v_color, u0.env_color);
      combined = clamp(vec4(rgb1, a1), vec4(0.0), vec4(1.0));
    }
  } else if (v_textured) {
    combined = clamp(tex0 * v_color, vec4(0.0), vec4(1.0));
  }

  bool alpha_compare_en = (other_lo & 1u) != 0u;
  bool cvg_x_alpha = (other_lo & 0x1000u) != 0u;
  if (cycle_type != 3u && alpha_compare_en && combined.a < u0.blend_color.a) {
    discard;
  }
  if (cycle_type != 3u && cvg_x_alpha && combined.a < 0.004) {
    discard;
  }

  bool force_blend = (other_lo & 0x4000u) != 0u;
  vec3 out_rgb = combined.rgb;
  float out_a = combined.a;
  if (cycle_type == 0u && !force_blend) {
    uint p0 = (other_lo >> 30u) & 3u;
    if (p0 == 1u) {
      out_a = 0.0;
    } else if (p0 == 2u) {
      out_rgb = u0.blend_color.rgb;
      out_a = 1.0;
    } else if (p0 == 3u) {
      out_rgb = u0.fog_color.rgb;
      out_a = 1.0;
    }
  }

  if (fog_en && cycle_type < 2u) {
    float fog_f = clamp(v_fog_z.x, 0.0, 1.0);
    out_rgb = mix(out_rgb, u0.fog_color.rgb, fog_f);
  }

  float _keep = (u0.vi_flags.x + u0.vi_flags.y + u0.vi_flags.w + u0.fog_color.a) * 0.0;
  fragColor = vec4(clamp(out_rgb, vec3(0.0), vec3(1.0)), clamp(out_a + _keep, 0.0, 1.0));
}

#endif
`;

export function buildN64RdpGlslVertexSource(): string {
  return N64_RDP_GLSL.replace("#version 300 es\n", "#version 300 es\n#define VERTEX_SHADER\n");
}

export function buildN64RdpGlslFragmentSource(): string {
  return N64_RDP_GLSL;
}

/**
 * 1x-4x SHADER_N64_RDP display composite shader for WebGPU `present2D`:
 * presents Compute LLE or HLE N64 color targets with optional VI AA/divot filtering
 * (`u.u_mode & 1u`) and VI hardware gamma correction (`u.u_mode & 2u`).
 */
export const N64_RDP_COMPOSITE_WGSL = `// SPDX-License-Identifier: MIT
struct WmulUniforms {
  u_resolution: vec2<f32>,
  u_source_size: vec2<f32>,
  u_params: vec4<f32>,
  u_uv_rect: vec4<f32>,
  u_frame: u32,
  u_mode: u32,
  u_lcd_gamma: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> u: WmulUniforms;
@group(0) @binding(1) var u_sampler: sampler;
@group(0) @binding(2) var u_tex: texture_2d<f32>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  let p = positions[vid];
  var out: VsOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
  return out;
}

fn median3(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec3<f32> {
  return max(min(a, b), min(max(a, b), c));
}

fn apply_vi_gamma(color: vec3<f32>) -> vec3<f32> {
  // Clean-room N64 VI hardware gamma LUT approximation (sqrt-like bright lift)
  return pow(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(0.8));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let uv = mix(u.u_uv_rect.xy, u.u_uv_rect.zw, in.uv);
  let src_dim = max(u.u_source_size, vec2<f32>(1.0, 1.0));
  let step_uv = vec2<f32>(1.0, 1.0) / src_dim;
  let center = textureSample(u_tex, u_sampler, uv).rgb;
  let left = textureSample(u_tex, u_sampler, clamp(uv - vec2<f32>(step_uv.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0))).rgb;
  let right = textureSample(u_tex, u_sampler, clamp(uv + vec2<f32>(step_uv.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0))).rgb;
  let up = textureSample(u_tex, u_sampler, clamp(uv - vec2<f32>(0.0, step_uv.y), vec2<f32>(0.0), vec2<f32>(1.0))).rgb;
  let down = textureSample(u_tex, u_sampler, clamp(uv + vec2<f32>(0.0, step_uv.y), vec2<f32>(0.0), vec2<f32>(1.0))).rgb;

  var color = center;
  if ((u.u_mode & 1u) != 0u) {
    // VI Divot (horizontal 3-tap median) + subtle VI edge anti-aliasing
    let divot = median3(left, center, right);
    let aa_avg = (divot * 2.0 + left + right + up + down) / 6.0;
    let edge = length(left - right) + length(up - down);
    let blend_w = clamp(edge * 0.35, 0.0, 0.45);
    color = mix(divot, aa_avg, blend_w);
  }
  if ((u.u_mode & 2u) != 0u) {
    color = apply_vi_gamma(color);
  }
  let _keep = (u.u_resolution.x + u.u_params.x + f32(u.u_frame) + f32(u.u_lcd_gamma)) * 0.0;
  return vec4<f32>(clamp(color + vec3<f32>(_keep), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
`;

/**
 * 1x-4x SHADER_N64_RDP display composite fragment shader for WebGL2 `present2D`:
 * supports VI AA/divot (`u_mode & 1u`) and VI gamma (`u_mode & 2u`).
 */
export const N64_RDP_COMPOSITE_GLSL_FRAG = `#version 300 es
// SPDX-License-Identifier: MIT
precision highp float;

uniform sampler2D u_tex;
uniform vec2 u_source_size;
uniform vec4 u_uv_rect;
uniform uint u_mode;
uniform uint u_lcd_gamma;

in vec2 v_uv;
out vec4 fragColor;

vec3 median3(vec3 a, vec3 b, vec3 c) {
  return max(min(a, b), min(max(a, b), c));
}

vec3 applyViGamma(vec3 color) {
  return pow(clamp(color, vec3(0.0), vec3(1.0)), vec3(0.8));
}

void main() {
  vec2 uv = mix(u_uv_rect.xy, u_uv_rect.zw, v_uv);
  vec2 src_dim = max(u_source_size, vec2(1.0, 1.0));
  vec2 step_uv = vec2(1.0, 1.0) / src_dim;
  vec3 center = texture(u_tex, uv).rgb;
  vec3 left = texture(u_tex, clamp(uv - vec2(step_uv.x, 0.0), vec2(0.0), vec2(1.0))).rgb;
  vec3 right = texture(u_tex, clamp(uv + vec2(step_uv.x, 0.0), vec2(0.0), vec2(1.0))).rgb;
  vec3 up = texture(u_tex, clamp(uv - vec2(0.0, step_uv.y), vec2(0.0), vec2(1.0))).rgb;
  vec3 down = texture(u_tex, clamp(uv + vec2(0.0, step_uv.y), vec2(0.0), vec2(1.0))).rgb;

  vec3 color = center;
  if ((u_mode & 1u) != 0u) {
    vec3 divot = median3(left, center, right);
    vec3 aa_avg = (divot * 2.0 + left + right + up + down) / 6.0;
    float edge = length(left - right) + length(up - down);
    float blend_w = clamp(edge * 0.35, 0.0, 0.45);
    color = mix(divot, aa_avg, blend_w);
  }
  if ((u_mode & 2u) != 0u) {
    color = applyViGamma(color);
  }
  float _keep = float(u_lcd_gamma) * 0.0;
  fragColor = vec4(clamp(color + vec3(_keep), vec3(0.0), vec3(1.0)), 1.0);
}
`;
