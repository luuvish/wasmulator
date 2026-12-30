// SPDX-License-Identifier: MIT
// Embedded SHADER_DC_PVR2 sources (WebGPU First-Class OIT + Modifier Volumes WGSL +
// Approximate WebGL2 Fallback GLSL ES 3.00) synchronized byte-for-byte with
// src/renderer/shaders/dc_pvr2.wgsl and src/renderer/shaders/dc_pvr2.glsl
// for both Vite and Node unit tests.

export const DC_PVR2_WGSL = `// SPDX-License-Identifier: MIT
// Dedicated Phase 15 WebGPU First-Class WGSL SHADER_DC_PVR2 pipeline (ShaderPipelineId = 5):
// - Locked 64-byte DcPvr2Vertex layout (pos: vec4, base_color: vec4, offset_color: vec4, uv_flags: vec4)
// - Locked Uniform Slot 0 (96 B): fog_color, fog_vertex_color, blend_modes, pvr_params, fog_params, flags_ext
// - Locked Uniform Slot 1 (512 B): 128-entry PowerVR2 hardware fog table (32 x vec4<f32> = 128 x f32 LE)
// - WebGPU First-Class Per-Pixel Order-Independent Transparency (OIT) fragment linked list &
//   back-to-front depth-sorted resolve pass + 2-Volume Modifier Volume shadow mask + shadow_scale
// - Supports 1x-4x internal scaling, punch-through alpha test, offset/specular RGB,
//   tex_env_mode (0..3), DC_TEX_FLAG (CLAMP/FLIP/BILINEAR/IGNORE_TEX_ALPHA), and 8 Virtual RTTs.

struct DcPvr2UniformSlot0 {
  fog_color: vec4<f32>,
  fog_vertex_color: vec4<f32>,
  blend_modes: vec4<u32>,
  pvr_params: vec4<f32>,
  fog_params: vec4<f32>,
  flags_ext: vec4<u32>,
};

struct DcPvr2FogTable {
  entries: array<vec4<f32>, 32>,
};

struct DcOitNode {
  color_packed: u32,
  depth_bits: u32,
  blend_packed: u32,
  next: u32,
};

@group(0) @binding(0) var<uniform> u0: DcPvr2UniformSlot0;
@group(0) @binding(1) var<uniform> u_fog: DcPvr2FogTable;
@group(0) @binding(2) var u_sampler: sampler;
@group(0) @binding(3) var u_tex: texture_2d<f32>;

@group(1) @binding(0) var<storage, read_write> oit_heads: array<atomic<u32>>;
@group(1) @binding(1) var<storage, read_write> oit_counter: array<atomic<u32>>;
@group(1) @binding(2) var<storage, read_write> oit_nodes: array<DcOitNode>;
@group(1) @binding(3) var<storage, read_write> mv_mask: array<atomic<u32>>;
@group(1) @binding(4) var<storage, read_write> opaque_depth: array<atomic<u32>>;

struct VsIn {
  @location(0) pos: vec4<f32>,
  @location(1) base_color: vec4<f32>,
  @location(2) offset_color: vec4<f32>,
  @location(3) uv_flags: vec4<f32>,
};

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) base_color: vec4<f32>,
  @location(1) offset_color: vec4<f32>,
  @location(2) uv_flags: vec4<f32>,
};

fn dc_wrap_uv_axis(coord: f32, clamp_en: bool, flip_en: bool) -> f32 {
  if (clamp_en) {
    return clamp(coord, 0.0, 1.0);
  }
  if (flip_en) {
    let f = floor(coord);
    let frac = coord - f;
    let odd = (i32(f) & 1) != 0;
    return select(frac, 1.0 - frac, odd);
  }
  return fract(coord);
}

fn dc_fog_table_lookup(idx: u32) -> f32 {
  let clamped = min(idx, 127u);
  let v = u_fog.entries[clamped >> 2u];
  let lane = clamped & 3u;
  if (lane == 0u) { return v.x; }
  if (lane == 1u) { return v.y; }
  if (lane == 2u) { return v.z; }
  return v.w;
}

fn dc_eval_table_fog(z_norm: f32) -> f32 {
  let z_c = clamp(z_norm, 0.0, 0.999999);
  let inv_w = z_c / max(1.0 - z_c, 0.000001);
  let density = max(u0.fog_params.x, 0.000001);
  let val = clamp(inv_w * density, 1.0, 255.9999);
  let e = clamp(floor(log2(val)), 0.0, 7.0);
  let m_f = (val / exp2(e) - 1.0) * 16.0;
  let idx0 = u32(clamp(i32(e) * 16 + i32(floor(m_f)), 0, 127));
  let idx1 = min(idx0 + 1u, 127u);
  let raw = mix(dc_fog_table_lookup(idx0), dc_fog_table_lookup(idx1), fract(m_f));
  return clamp(raw, u0.fog_params.y, u0.fog_params.z);
}

fn dc_shade_fragment(in: VsOut, sampled_tex: vec4<f32>) -> vec4<f32> {
  let list_flags = u0.flags_ext.x;
  let tex_flags = u0.flags_ext.y;
  let use_alpha = (list_flags & 128u) != 0u;
  let textured = (list_flags & 256u) != 0u;
  let offset_en = (list_flags & 512u) != 0u;
  let fog_mode = (list_flags >> 10u) & 3u;
  let ignore_tex_alpha = (tex_flags & 32u) != 0u;

  var tex = sampled_tex;
  if (ignore_tex_alpha) {
    tex.a = 1.0;
  }

  let base = vec4<f32>(in.base_color.rgb, select(1.0, in.base_color.a, use_alpha));
  var col = base;
  if (textured) {
    let env_mode = u32(max(0.0, floor(in.uv_flags.z + 0.5))) & 3u;
    if (env_mode == 0u) {
      // Decal
      col = tex;
    } else if (env_mode == 1u) {
      // Modulate
      col = vec4<f32>(tex.rgb * base.rgb, tex.a);
    } else if (env_mode == 2u) {
      // DecalAlpha
      col = vec4<f32>(mix(base.rgb, tex.rgb, tex.a), base.a);
    } else {
      // ModulateAlpha
      col = vec4<f32>(tex.rgb * base.rgb, tex.a * base.a);
    }
  }

  if (offset_en) {
    col = vec4<f32>(clamp(col.rgb + in.offset_color.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), col.a);
  }

  if (fog_mode == 0u || fog_mode == 3u) {
    let fog_a = dc_eval_table_fog(in.pos.z);
    let out_a = select(col.a, fog_a, fog_mode == 3u);
    col = vec4<f32>(mix(col.rgb, u0.fog_color.rgb, fog_a), out_a);
  } else if (fog_mode == 1u) {
    let fog_a = clamp(in.offset_color.a, u0.fog_params.y, u0.fog_params.z);
    col = vec4<f32>(mix(col.rgb, u0.fog_vertex_color.rgb, fog_a), col.a);
  }

  return clamp(col, vec4<f32>(0.0), vec4<f32>(1.0));
}

fn dc_pack_rgba8(c: vec4<f32>) -> u32 {
  let cl = clamp(c, vec4<f32>(0.0), vec4<f32>(1.0));
  let r = u32(floor(cl.r * 255.0 + 0.5)) & 255u;
  let g = u32(floor(cl.g * 255.0 + 0.5)) & 255u;
  let b = u32(floor(cl.b * 255.0 + 0.5)) & 255u;
  let a = u32(floor(cl.a * 255.0 + 0.5)) & 255u;
  return r | (g << 8u) | (b << 16u) | (a << 24u);
}

fn dc_unpack_rgba8(p: u32) -> vec4<f32> {
  return vec4<f32>(
    f32(p & 255u) / 255.0,
    f32((p >> 8u) & 255u) / 255.0,
    f32((p >> 16u) & 255u) / 255.0,
    f32((p >> 24u) & 255u) / 255.0,
  );
}

fn dc_blend_factor(mode: u32, is_src: bool, src: vec4<f32>, dst: vec4<f32>) -> vec4<f32> {
  if (mode == 0u) { return vec4<f32>(0.0); }
  if (mode == 1u) { return vec4<f32>(1.0); }
  if (mode == 2u) { return select(src, dst, is_src); }
  if (mode == 3u) { return vec4<f32>(1.0) - select(src, dst, is_src); }
  if (mode == 4u) { return vec4<f32>(src.a); }
  if (mode == 5u) { return vec4<f32>(1.0 - src.a); }
  if (mode == 6u) { return vec4<f32>(dst.a); }
  return vec4<f32>(1.0 - dst.a);
}

fn dc_depth_test_pass(func: u32, incoming: f32, existing: f32) -> bool {
  let f = func & 7u;
  if (f == 0u) { return false; }
  if (f == 1u) { return incoming < existing; }
  if (f == 2u) { return abs(incoming - existing) <= 0.000001; }
  if (f == 3u) { return incoming <= existing + 0.000001; }
  if (f == 4u) { return incoming > existing; }
  if (f == 5u) { return abs(incoming - existing) > 0.000001; }
  if (f == 6u) { return incoming >= existing - 0.000001; }
  return true;
}

fn dc_update_opaque_depth(pidx: u32, depth_func: u32, depth_write: bool, raw_z: f32) -> bool {
  if (pidx >= arrayLength(&opaque_depth)) {
    return true;
  }
  let cur_z = select(raw_z, 0.0, raw_z <= 0.0);
  let cur_bits = bitcast<u32>(cur_z);
  let f = depth_func & 7u;
  if (depth_write) {
    if (f == 4u || f == 6u) {
      let prev_bits = atomicMax(&opaque_depth[pidx], cur_bits);
      return dc_depth_test_pass(depth_func, cur_z, bitcast<f32>(prev_bits));
    }
    if (f == 1u || f == 3u) {
      let prev_bits = atomicMin(&opaque_depth[pidx], cur_bits);
      return dc_depth_test_pass(depth_func, cur_z, bitcast<f32>(prev_bits));
    }
  }
  let existing_bits = atomicLoad(&opaque_depth[pidx]);
  let existing_z = bitcast<f32>(existing_bits);
  if (!dc_depth_test_pass(depth_func, cur_z, existing_z)) {
    return false;
  }
  if (depth_write) {
    atomicStore(&opaque_depth[pidx], cur_bits);
  }
  return true;
}

@vertex
fn vs_dc_pvr2(in: VsIn) -> VsOut {
  var out: VsOut;
  let inv_w = max(in.pos.w, 0.000001);
  let w_clip = 1.0 / inv_w;
  let depth_z = clamp(in.pos.z, 0.0, 1.0);
  out.pos = vec4<f32>(in.pos.x * w_clip, in.pos.y * w_clip, depth_z * w_clip, w_clip);
  out.base_color = in.base_color;
  out.offset_color = in.offset_color;
  out.uv_flags = in.uv_flags;
  return out;
}

@fragment
fn fs_dc_pvr2_opaque(in: VsOut) -> @location(0) vec4<f32> {
  let tex_flags = u0.flags_ext.y;
  let clamp_u = (tex_flags & 1u) != 0u;
  let clamp_v = (tex_flags & 2u) != 0u;
  let flip_u = (tex_flags & 4u) != 0u;
  let flip_v = (tex_flags & 8u) != 0u;
  let sample_uv = vec2<f32>(
    dc_wrap_uv_axis(in.uv_flags.x, clamp_u, flip_u),
    dc_wrap_uv_axis(in.uv_flags.y, clamp_v, flip_v),
  );
  let sampled_tex = textureSample(u_tex, u_sampler, sample_uv);
  let shaded = dc_shade_fragment(in, sampled_tex);

  let list_type = u0.flags_ext.x & 7u;
  let depth_write = (u0.flags_ext.x & 8u) != 0u;
  let depth_func = (u0.flags_ext.x >> 4u) & 7u;
  let target_w = max(1u, u32(floor(u0.pvr_params.x * max(1.0, u0.fog_params.w) + 0.5)));
  let px = u32(max(0.0, floor(in.pos.x)));
  let py = u32(max(0.0, floor(in.pos.y)));
  let pidx = py * target_w + px;
  let passed_z = dc_update_opaque_depth(pidx, depth_func, depth_write, clamp(in.pos.z, 0.0, 1.0));
  if (passed_z && (list_type == 0u || list_type == 4u) && pidx < arrayLength(&mv_mask)) {
    if ((u0.flags_ext.x & 8192u) != 0u) {
      atomicOr(&mv_mask[pidx], 8u);
    } else {
      atomicAnd(&mv_mask[pidx], ~8u);
    }
  }

  // Opaque passes (list_type == 0) always write alpha = 1.0 (consistent with PVR2 opaque
  // accumulation output), while non-OIT translucent Blend passes (list_type == 2) preserve
  // shaded.a for hardware alpha blending. Punch-through alpha-test runs exclusively in
  // fs_dc_pvr2_punch_through (list_type == 4).
  let out_a = select(shaded.a, 1.0, list_type == 0u);
  let _keep = (u0.pvr_params.x + u0.pvr_params.y + f32(u0.blend_modes.x + u0.flags_ext.z)) * 0.0;
  return vec4<f32>(shaded.rgb, clamp(out_a + _keep, 0.0, 1.0));
}

@fragment
fn fs_dc_pvr2_punch_through(in: VsOut) -> @location(0) vec4<f32> {
  let tex_flags = u0.flags_ext.y;
  let clamp_u = (tex_flags & 1u) != 0u;
  let clamp_v = (tex_flags & 2u) != 0u;
  let flip_u = (tex_flags & 4u) != 0u;
  let flip_v = (tex_flags & 8u) != 0u;
  let sample_uv = vec2<f32>(
    dc_wrap_uv_axis(in.uv_flags.x, clamp_u, flip_u),
    dc_wrap_uv_axis(in.uv_flags.y, clamp_v, flip_v),
  );
  // Sample in uniform control flow prior to conditional punch-through discard
  let sampled_tex = textureSample(u_tex, u_sampler, sample_uv);
  let shaded = dc_shade_fragment(in, sampled_tex);

  let pt_ref = select(u0.pvr_params.z, in.uv_flags.w, in.uv_flags.w > 0.0);
  if (shaded.a < pt_ref) {
    discard;
  }

  let depth_write = (u0.flags_ext.x & 8u) != 0u;
  let depth_func = (u0.flags_ext.x >> 4u) & 7u;
  let target_w = max(1u, u32(floor(u0.pvr_params.x * max(1.0, u0.fog_params.w) + 0.5)));
  let px = u32(max(0.0, floor(in.pos.x)));
  let py = u32(max(0.0, floor(in.pos.y)));
  let pidx = py * target_w + px;
  let passed_z = dc_update_opaque_depth(pidx, depth_func, depth_write, clamp(in.pos.z, 0.0, 1.0));
  if (passed_z && pidx < arrayLength(&mv_mask)) {
    if ((u0.flags_ext.x & 8192u) != 0u) {
      atomicOr(&mv_mask[pidx], 8u);
    } else {
      atomicAnd(&mv_mask[pidx], ~8u);
    }
  }

  let _keep = (u0.pvr_params.x + u0.pvr_params.y + f32(u0.blend_modes.x + u0.flags_ext.z)) * 0.0;
  return vec4<f32>(shaded.rgb, clamp(shaded.a + _keep, 0.0, 1.0));
}

@fragment
fn fs_dc_pvr2_modvol(in: VsOut) -> @location(0) vec4<f32> {
  let target_w = max(1u, u32(floor(u0.pvr_params.x * max(1.0, u0.fog_params.w) + 0.5)));
  let px = u32(max(0.0, floor(in.pos.x)));
  let py = u32(max(0.0, floor(in.pos.y)));
  let pidx = py * target_w + px;
  let depth_func = (u0.flags_ext.x >> 4u) & 7u;
  if (pidx < arrayLength(&opaque_depth)) {
    let existing_z = bitcast<f32>(atomicLoad(&opaque_depth[pidx]));
    if (!dc_depth_test_pass(depth_func, clamp(in.pos.z, 0.0, 1.0), existing_z)) {
      return vec4<f32>(0.0);
    }
  }
  if (pidx < arrayLength(&mv_mask)) {
    let list_type = u0.flags_ext.x & 7u;
    let vol_bit = select(1u, 2u, list_type == 3u);
    let mv_tag = in.offset_color.a;
    if (mv_tag >= 1.5) {
      // LastPolygonExclude (2.0): mark excluded
      atomicOr(&mv_mask[pidx], 4u);
    } else if (mv_tag >= 0.5) {
      // FirstPolygonInclude (1.0): mark inside modifier volume
      atomicOr(&mv_mask[pidx], vol_bit);
    } else {
      // Other (0.0): parity toggle for general volume faces
      atomicXor(&mv_mask[pidx], vol_bit);
    }
  }
  return vec4<f32>(0.0);
}

@fragment
fn fs_dc_pvr2_oit_accum(in: VsOut) -> @location(0) vec4<f32> {
  let tex_flags = u0.flags_ext.y;
  let clamp_u = (tex_flags & 1u) != 0u;
  let clamp_v = (tex_flags & 2u) != 0u;
  let flip_u = (tex_flags & 4u) != 0u;
  let flip_v = (tex_flags & 8u) != 0u;
  let sample_uv = vec2<f32>(
    dc_wrap_uv_axis(in.uv_flags.x, clamp_u, flip_u),
    dc_wrap_uv_axis(in.uv_flags.y, clamp_v, flip_v),
  );
  let sampled_tex = textureSample(u_tex, u_sampler, sample_uv);
  let shaded = dc_shade_fragment(in, sampled_tex);

  let target_w = max(1u, u32(floor(u0.pvr_params.x * max(1.0, u0.fog_params.w) + 0.5)));
  let px = u32(max(0.0, floor(in.pos.x)));
  let py = u32(max(0.0, floor(in.pos.y)));
  let pidx = py * target_w + px;
  let depth_func = (u0.flags_ext.x >> 4u) & 7u;
  if (pidx < arrayLength(&opaque_depth)) {
    let existing_z = bitcast<f32>(atomicLoad(&opaque_depth[pidx]));
    if (!dc_depth_test_pass(depth_func, clamp(in.pos.z, 0.0, 1.0), existing_z)) {
      return vec4<f32>(0.0);
    }
  }

  let max_nodes = atomicLoad(&oit_counter[1]);
  let node_idx = atomicAdd(&oit_counter[0], 1u);
  if (node_idx < max_nodes && pidx < arrayLength(&oit_heads)) {
    let prev = atomicExchange(&oit_heads[pidx], node_idx);
    let shadow_bit = select(0u, 256u, (u0.flags_ext.x & 8192u) != 0u);
    let blend_packed = (u0.blend_modes.x & 7u) | ((u0.blend_modes.y & 7u) << 4u) | shadow_bit;
    oit_nodes[node_idx] = DcOitNode(
      dc_pack_rgba8(shaded),
      bitcast<u32>(in.pos.z),
      blend_packed,
      prev,
    );
  }
  return vec4<f32>(0.0);
}

struct ResolveVsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_dc_pvr2_resolve(@builtin(vertex_index) vid: u32) -> ResolveVsOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  let p = positions[vid];
  var out: ResolveVsOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
  return out;
}

@fragment
fn fs_dc_pvr2_resolve(in: ResolveVsOut) -> @location(0) vec4<f32> {
  let target_w = max(1u, u32(floor(u0.pvr_params.x * max(1.0, u0.fog_params.w) + 0.5)));
  let px = u32(max(0.0, floor(in.pos.x)));
  let py = u32(max(0.0, floor(in.pos.y)));
  let pidx = py * target_w + px;

  var accum = textureSample(u_tex, u_sampler, in.uv);

  // Apply 2-volume modifier shadow darkening and clear per-pixel mask for next frame
  var mask: u32 = 0u;
  if (pidx < arrayLength(&mv_mask)) {
    mask = atomicExchange(&mv_mask[pidx], 0u);
  }
  let modvol_on = (u0.flags_ext.w & 8u) != 0u;
  let in_shadow = modvol_on && ((mask & 3u) != 0u) && ((mask & 4u) == 0u);
  let opaque_shadow_affected = (mask & 8u) != 0u;
  let shadow_scale = clamp(u0.pvr_params.w, 0.0, 1.0);
  if (in_shadow && opaque_shadow_affected) {
    accum = vec4<f32>(accum.rgb * shadow_scale, accum.a);
  }

  // Drain per-pixel OIT linked list (up to 16 fragments). Prepending via atomicExchange
  // visits nodes newest -> oldest; record each node's monotonic allocation index (head)
  // so equal-depth fragments resolve in original submission order (oldest -> newest).
  var head: u32 = 0xffffffffu;
  if (pidx < arrayLength(&oit_heads)) {
    head = atomicExchange(&oit_heads[pidx], 0xffffffffu);
  }
  var frags: array<DcOitNode, 16>;
  var frag_ids: array<u32, 16>;
  var count: u32 = 0u;
  while (head != 0xffffffffu && count < 16u) {
    let n = oit_nodes[head];
    frags[count] = n;
    frag_ids[count] = head;
    count = count + 1u;
    head = n.next;
  }

  // Insertion sort back-to-front by (depth ascending, node_idx ascending):
  // smaller depth = farther (blended first); equal-depth ties preserve painter's
  // submission order (smaller node_idx = older blended first, newest blended on top).
  for (var i: u32 = 1u; i < count; i = i + 1u) {
    let key = frags[i];
    let key_id = frag_ids[i];
    let key_z = bitcast<f32>(key.depth_bits);
    var j: u32 = i;
    while (j > 0u) {
      let prev_z = bitcast<f32>(frags[j - 1u].depth_bits);
      if (prev_z > key_z || (prev_z == key_z && frag_ids[j - 1u] > key_id)) {
        frags[j] = frags[j - 1u];
        frag_ids[j] = frag_ids[j - 1u];
        j = j - 1u;
      } else {
        break;
      }
    }
    frags[j] = key;
    frag_ids[j] = key_id;
  }

  for (var k: u32 = 0u; k < count; k = k + 1u) {
    let node = frags[k];
    var src = dc_unpack_rgba8(node.color_packed);
    if (in_shadow && (node.blend_packed & 256u) != 0u) {
      src = vec4<f32>(src.rgb * shadow_scale, src.a);
    }
    let src_mode = node.blend_packed & 7u;
    let dst_mode = (node.blend_packed >> 4u) & 7u;
    let sf = dc_blend_factor(src_mode, true, src, accum);
    let df = dc_blend_factor(dst_mode, false, src, accum);
    accum = clamp(src * sf + accum * df, vec4<f32>(0.0), vec4<f32>(1.0));
  }

  let _keep = (u_fog.entries[0].x + u0.fog_color.a + f32(u0.flags_ext.z)) * 0.0;
  return vec4<f32>(accum.rgb, clamp(accum.a + _keep, 0.0, 1.0));
}
`;

export const DC_PVR2_GLSL = `#version 300 es
// SPDX-License-Identifier: MIT
// Dedicated Phase 15 WebGL2 GLSL ES 3.00 Approximate Fallback SHADER_DC_PVR2 (ShaderPipelineId = 5):
// - Locked 64-byte DcPvr2Vertex layout (a_pos, a_base_color, a_offset_color, a_uv_flags)
// - Locked Uniform Slot 0 (96 B std140 UBO): fog_color, fog_vertex_color, blend_modes,
//   pvr_params, fog_params, flags_ext
// - Locked Uniform Slot 1 (512 B std140 UBO): 128-entry PowerVR2 hardware fog table (32 x vec4)
// - Approximate WebGL2 fallback: depth-sorted / multi-pass alpha blend for translucent lists,
//   stencil / shadow-tint approximation for modifier volumes, punch-through alpha test,
//   128-entry logarithmic fog table, offset/specular RGB, 1x-4x internal scaling, and 8 Virtual RTTs.
precision highp float;
precision highp int;

layout(std140) uniform DcPvr2UniformSlot0 {
  vec4 fog_color;
  vec4 fog_vertex_color;
  uvec4 blend_modes;
  vec4 pvr_params;
  vec4 fog_params;
  uvec4 flags_ext;
} u0;

layout(std140) uniform DcPvr2FogTable {
  vec4 entries[32];
} u_fog;

#ifdef VERTEX_SHADER

layout(location = 0) in vec4 a_pos;
layout(location = 1) in vec4 a_base_color;
layout(location = 2) in vec4 a_offset_color;
layout(location = 3) in vec4 a_uv_flags;

out vec4 v_base_color;
out vec4 v_offset_color;
out vec4 v_uv_flags;

void main() {
  float inv_w = max(a_pos.w, 0.000001);
  float w_clip = 1.0 / inv_w;
  float depth_z = clamp(a_pos.z, 0.0, 1.0);
  // Map [0, 1] PVR2 1/w depth into WebGL2 [-1, 1] clip Z so gl_FragCoord.z equals linear depth_z
  gl_Position = vec4(a_pos.x * w_clip, a_pos.y * w_clip, (depth_z * 2.0 - 1.0) * w_clip, w_clip);
  v_base_color = a_base_color;
  v_offset_color = a_offset_color;
  v_uv_flags = a_uv_flags;
}

#else

uniform sampler2D u_tex;

in vec4 v_base_color;
in vec4 v_offset_color;
in vec4 v_uv_flags;

out vec4 fragColor;

float dcWrapUvAxis(float coord, bool clampEn, bool flipEn) {
  if (clampEn) {
    return clamp(coord, 0.0, 1.0);
  }
  if (flipEn) {
    float f = floor(coord);
    float frac = coord - f;
    bool odd = (int(f) & 1) != 0;
    return odd ? (1.0 - frac) : frac;
  }
  return fract(coord);
}

float dcFogTableLookup(uint idx) {
  uint clamped = min(idx, 127u);
  vec4 v = u_fog.entries[clamped >> 2u];
  uint lane = clamped & 3u;
  if (lane == 0u) return v.x;
  if (lane == 1u) return v.y;
  if (lane == 2u) return v.z;
  return v.w;
}

float dcEvalTableFog(float zNorm) {
  float z_c = clamp(zNorm, 0.0, 0.999999);
  float invW = z_c / max(1.0 - z_c, 0.000001);
  float density = max(u0.fog_params.x, 0.000001);
  float val = clamp(invW * density, 1.0, 255.9999);
  float e = clamp(floor(log2(val)), 0.0, 7.0);
  float m_f = (val / exp2(e) - 1.0) * 16.0;
  uint idx0 = uint(clamp(int(e) * 16 + int(floor(m_f)), 0, 127));
  uint idx1 = min(idx0 + 1u, 127u);
  float raw = mix(dcFogTableLookup(idx0), dcFogTableLookup(idx1), fract(m_f));
  return clamp(raw, u0.fog_params.y, u0.fog_params.z);
}

void main() {
  uint list_flags = u0.flags_ext.x;
  uint tex_flags = u0.flags_ext.y;
  uint list_type = list_flags & 7u;

  // Approximate modifier volume darkening pass in WebGL2 fallback
  if (list_type == 1u || list_type == 3u) {
    bool modvol_on = (u0.flags_ext.w & 8u) != 0u;
    if (!modvol_on || v_offset_color.a >= 1.5) {
      discard;
    }
    float shadow_scale = clamp(u0.pvr_params.w, 0.0, 1.0);
    fragColor = vec4(0.0, 0.0, 0.0, clamp(1.0 - shadow_scale, 0.0, 1.0));
    return;
  }

  bool clamp_u = (tex_flags & 1u) != 0u;
  bool clamp_v = (tex_flags & 2u) != 0u;
  bool flip_u = (tex_flags & 4u) != 0u;
  bool flip_v = (tex_flags & 8u) != 0u;
  bool ignore_tex_alpha = (tex_flags & 32u) != 0u;

  vec2 sample_uv = vec2(
    dcWrapUvAxis(v_uv_flags.x, clamp_u, flip_u),
    dcWrapUvAxis(v_uv_flags.y, clamp_v, flip_v)
  );
  vec4 tex = texture(u_tex, sample_uv);
  if (ignore_tex_alpha) {
    tex.a = 1.0;
  }

  bool use_alpha = (list_flags & 128u) != 0u;
  bool textured = (list_flags & 256u) != 0u;
  bool offset_en = (list_flags & 512u) != 0u;
  uint fog_mode = (list_flags >> 10u) & 3u;

  vec4 base = vec4(v_base_color.rgb, use_alpha ? v_base_color.a : 1.0);
  vec4 col = base;
  if (textured) {
    uint env_mode = uint(max(0.0, floor(v_uv_flags.z + 0.5))) & 3u;
    if (env_mode == 0u) {
      col = tex;
    } else if (env_mode == 1u) {
      col = vec4(tex.rgb * base.rgb, tex.a);
    } else if (env_mode == 2u) {
      col = vec4(mix(base.rgb, tex.rgb, tex.a), base.a);
    } else {
      col = vec4(tex.rgb * base.rgb, tex.a * base.a);
    }
  }

  if (offset_en) {
    col.rgb = clamp(col.rgb + v_offset_color.rgb, vec3(0.0), vec3(1.0));
  }

  if (fog_mode == 0u || fog_mode == 3u) {
    float fog_a = dcEvalTableFog(gl_FragCoord.z);
    col.rgb = mix(col.rgb, u0.fog_color.rgb, fog_a);
    if (fog_mode == 3u) {
      col.a = fog_a;
    }
  } else if (fog_mode == 1u) {
    float fog_a = clamp(v_offset_color.a, u0.fog_params.y, u0.fog_params.z);
    col.rgb = mix(col.rgb, u0.fog_vertex_color.rgb, fog_a);
  }

  col = clamp(col, vec4(0.0), vec4(1.0));

  if (list_type == 4u) {
    float pt_ref = v_uv_flags.w > 0.0 ? v_uv_flags.w : u0.pvr_params.z;
    if (col.a < pt_ref) {
      discard;
    }
  }

  float out_a = (list_type == 0u) ? 1.0 : col.a;
  float _keep = (u0.pvr_params.x + u0.pvr_params.y + float(u0.blend_modes.x + u0.flags_ext.z)) * 0.0;
  fragColor = vec4(col.rgb, clamp(out_a + _keep, 0.0, 1.0));
}

#endif
`;

export function buildDcPvr2GlslVertexSource(): string {
  return DC_PVR2_GLSL.replace("#version 300 es\n", "#version 300 es\n#define VERTEX_SHADER\n");
}

export function buildDcPvr2GlslFragmentSource(): string {
  return DC_PVR2_GLSL;
}

/**
 * 1x-4x SHADER_DC_PVR2 display composite shader for WebGPU `present2D`:
 * presents the scaled PowerVR2 color target (after WebGPU OIT & modifier shadow resolve)
 * cleanly onto the 4:3 / 16:9 viewport.
 */
export const DC_PVR2_COMPOSITE_WGSL = `// SPDX-License-Identifier: MIT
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

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let uv = mix(u.u_uv_rect.xy, u.u_uv_rect.zw, in.uv);
  let texel = textureSample(u_tex, u_sampler, uv);
  let _keep = (u.u_resolution.x + u.u_source_size.x + u.u_params.x + f32(u.u_frame + u.u_mode + u.u_lcd_gamma)) * 0.0;
  return vec4<f32>(clamp(texel.rgb + vec3<f32>(_keep), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
`;

/**
 * 1x-4x SHADER_DC_PVR2 display composite fragment shader for WebGL2 `present2D`.
 */
export const DC_PVR2_COMPOSITE_GLSL_FRAG = `#version 300 es
// SPDX-License-Identifier: MIT
precision highp float;

uniform sampler2D u_tex;
uniform vec4 u_uv_rect;
uniform uint u_lcd_gamma;

in vec2 v_uv;
out vec4 fragColor;

void main() {
  vec2 uv = mix(u_uv_rect.xy, u_uv_rect.zw, v_uv);
  vec4 texel = texture(u_tex, uv);
  float _keep = float(u_lcd_gamma) * 0.0;
  fragColor = vec4(clamp(texel.rgb + vec3(_keep), vec3(0.0), vec3(1.0)), 1.0);
}
`;
