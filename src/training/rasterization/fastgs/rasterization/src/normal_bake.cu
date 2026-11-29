/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "../../../../kernels/kernel_stream.hpp"
#include "buffer_utils.h"
#include "forward.h"
#include "gaussian_evaluation.cuh"
#include "helper_math.h"
#include "kernel_utils.cuh"
#include "lfs/core/warp_reduce.cuh"
#include "normal_bake.h"
#include "rasterization_config.h"
#include <algorithm>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

namespace fast_lfs::rasterization {
    namespace {
        // Same tile walk as pop_scores / the backward blend: 4 warps x 2 pixels cover a
        // 16x16 tile, each warp owns two 8x4 sub-tiles, and splats are reduced per warp.
        constexpr int kBakeBlock = 128;
        constexpr int kBakeWarps = kBakeBlock / 32;
        static_assert(config::tile_width == 16 && config::tile_height == 16, "normal bake assumes 16x16 tiles");
        static_assert(config::warp_subtile_width == 8 && config::warp_subtile_height == 4, "normal bake assumes 8x4 sub-tiles");
        static_assert(config::block_size_blend == 2 * kBakeBlock, "each thread owns two pixels");

        __global__ void __launch_bounds__(kBakeBlock) normal_bake_cu(
            const uint2* __restrict__ tile_instance_ranges,
            const uint* __restrict__ instance_primitive_indices,
            const unsigned char* __restrict__ contributor_masks,
            const uint* __restrict__ contributor_positions,
            const uint* __restrict__ primitive_work_indices,
            const ProjectedRecord* __restrict__ projected,
            const uint* __restrict__ tile_n_contributions,
            const float* __restrict__ tile_final_transmittance,
            const float* __restrict__ prior,
            const float* __restrict__ weight,
            const float4* __restrict__ w2c,
            float* __restrict__ accum,
            const uint n_instances,
            const uint n_primitives,
            const uint n_visible,
            const uint width,
            const uint height,
            const uint grid_width) {
            auto block = cg::this_thread_block();
            const uint tile_idx = block.group_index().x;
            const uint thread_rank = block.thread_rank();
            const uint2 range = tile_instance_ranges[tile_idx];
            if (range.x >= range.y || range.y > n_instances)
                return;
            const int tile_n_primitives = static_cast<int>(range.y - range.x);

            const uint lane_id = thread_rank & 31u;
            const uint warp_id = thread_rank >> 5;
            const uint local_x = lane_id & 7u;
            const uint local_y = lane_id >> 3;
            const uint st0 = warp_id;
            const uint st1 = warp_id + 4;
            const uint st0_ox = (st0 & 1u) * config::warp_subtile_width;
            const uint st0_oy = (st0 >> 1) * config::warp_subtile_height;
            const uint st1_ox = (st1 & 1u) * config::warp_subtile_width;
            const uint st1_oy = (st1 >> 1) * config::warp_subtile_height;
            const uint tile_x0 = (tile_idx % grid_width) * config::tile_width;
            const uint tile_y0 = (tile_idx / grid_width) * config::tile_height;
            const uint2 pix0 = {tile_x0 + st0_ox + local_x, tile_y0 + st0_oy + local_y};
            const uint2 pix1 = {tile_x0 + st1_ox + local_x, tile_y0 + st1_oy + local_y};
            const bool inside0 = pix0.x < width && pix0.y < height;
            const bool inside1 = pix1.x < width && pix1.y < height;
            const uint n_pixels = width * height;
            const uint pixel_idx0 = inside0 ? width * pix0.y + pix0.x : 0u;
            const uint pixel_idx1 = inside1 ? width * pix1.y + pix1.x : 0u;
            const float2 pixel0 = make_float2(static_cast<float>(pix0.x) + 0.5f, static_cast<float>(pix0.y) + 0.5f);
            const float2 pixel1 = make_float2(static_cast<float>(pix1.x) + 0.5f, static_cast<float>(pix1.y) + 0.5f);
            const uint rank0 = (st0_oy + local_y) * config::tile_width + st0_ox + local_x;
            const uint rank1 = (st1_oy + local_y) * config::tile_width + st1_ox + local_x;

            const float sub_w = static_cast<float>(config::warp_subtile_width);
            const float sub_h = static_cast<float>(config::warp_subtile_height);
            const uint sub0_ix0 = tile_x0 + st0_ox, sub0_iy0 = tile_y0 + st0_oy;
            const uint sub1_ix0 = tile_x0 + st1_ox, sub1_iy0 = tile_y0 + st1_oy;
            const uint sub0_ix1 = sub0_ix0 + config::warp_subtile_width, sub0_iy1 = sub0_iy0 + config::warp_subtile_height;
            const uint sub1_ix1 = sub1_ix0 + config::warp_subtile_width, sub1_iy1 = sub1_iy0 + config::warp_subtile_height;

            const uint last0 = inside0 ? tile_n_contributions[pixel_idx0] : 0u;
            const uint last1 = inside1 ? tile_n_contributions[pixel_idx1] : 0u;
            float T0 = inside0 ? tile_final_transmittance[tile_idx * config::block_size_blend + rank0] : 1.0f;
            float T1 = inside1 ? tile_final_transmittance[tile_idx * config::block_size_blend + rank1] : 1.0f;

            // Per-pixel sample: xyz = weight * normal, w = weight. Non-finite or zero
            // normals carry no vote.
            const auto sample_at = [&](const uint pixel_idx) {
                const float3 n = make_float3(prior[pixel_idx], prior[n_pixels + pixel_idx], prior[2 * n_pixels + pixel_idx]);
                const float len2 = dot(n, n);
                float w = weight ? weight[pixel_idx] : 1.0f;
                if (!(len2 > 1e-12f) || !(len2 < 1e12f) || !(w > 0.0f))
                    w = 0.0f;
                return w > 0.0f ? make_float4(w * n.x, w * n.y, w * n.z, w) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            };
            const float4 sample0 = inside0 ? sample_at(pixel_idx0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float4 sample1 = inside1 ? sample_at(pixel_idx1) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            uint max_last = ::max(last0, last1);
#pragma unroll
            for (int offset = 16; offset > 0; offset /= 2)
                max_last = ::max(max_last, __shfl_xor_sync(0xffffffffu, max_last, offset));
            __shared__ uint s_warp_last[kBakeWarps];
            __shared__ int s_count;
            if (lane_id == 0u)
                s_warp_last[warp_id] = max_last;
            block.sync();
            if (thread_rank == 0u) {
                uint m = 0u;
#pragma unroll
                for (int w = 0; w < kBakeWarps; ++w)
                    m = ::max(m, s_warp_last[w]);
                s_count = min(tile_n_primitives, static_cast<int>(m));
            }
            block.sync();
            const int count = s_count;
            if (count <= 0)
                return;

            // Rows of the world-to-camera rotation; world = R^T * camera.
            const bool rotate = w2c != nullptr;
            const float4 r1 = rotate ? w2c[0] : make_float4(1.0f, 0.0f, 0.0f, 0.0f);
            const float4 r2 = rotate ? w2c[1] : make_float4(0.0f, 1.0f, 0.0f, 0.0f);
            const float4 r3 = rotate ? w2c[2] : make_float4(0.0f, 0.0f, 1.0f, 0.0f);

            __shared__ uint s_prim_idx[kBakeBlock];
            __shared__ uint s_original_position[kBakeBlock];
            __shared__ unsigned char s_coverage[kBakeBlock];
            __shared__ float2 s_mean2d[kBakeBlock];
            __shared__ ushort4 s_bbox[kBakeBlock];
            __shared__ float4 s_conic_opacity[kBakeBlock];
            __shared__ float3 s_conic_base2[kBakeBlock];
            __shared__ unsigned char s_valid[kBakeBlock];

            // Back to front, recovering the transmittance in front of each splat from the
            // final transmittance the forward pass stored.
            for (int batch_base = 0; batch_base < count; batch_base += kBakeBlock) {
                const int n_batch = min(kBakeBlock, count - batch_base);
                if (static_cast<int>(thread_rank) < n_batch) {
                    const int tile_primitive_idx = count - 1 - (batch_base + static_cast<int>(thread_rank));
                    const uint instance_idx = range.x + static_cast<uint>(tile_primitive_idx);
                    const uint primitive_idx = instance_primitive_indices[instance_idx];
                    s_original_position[thread_rank] = contributor_positions ? contributor_positions[instance_idx] : tile_primitive_idx;
                    s_coverage[thread_rank] = contributor_masks ? contributor_masks[instance_idx] : 0;
                    const uint work_idx = primitive_idx < n_primitives ? primitive_work_indices[primitive_idx] : n_visible;
                    const bool valid = work_idx < n_visible;
                    s_valid[thread_rank] = valid ? 1u : 0u;
                    s_prim_idx[thread_rank] = valid ? primitive_idx : 0u;
                    if (valid) {
                        const PackedMeanBBox geom = projected[work_idx].geometry;
                        s_mean2d[thread_rank] = geom.mean2d;
                        s_bbox[thread_rank] = geom.pixel_bbox;
                        s_conic_opacity[thread_rank] = projected[work_idx].conic_opacity;
                        s_conic_base2[thread_rank] = kernels::base2_conic(make_float3(projected[work_idx].conic_opacity));
                    }
                }
                block.sync();

                for (int j_base = 0; j_base < n_batch; j_base += 32) {
                    const int j_test = j_base + static_cast<int>(lane_id);
                    bool hit0 = false, hit1 = false;
                    if (j_test < n_batch && s_valid[j_test] && contributor_masks != nullptr) {
                        hit0 = (s_coverage[j_test] & (1u << warp_id)) != 0;
                        hit1 = (s_coverage[j_test] & (1u << (warp_id + 4))) != 0;
                    } else if (j_test < n_batch && s_valid[j_test]) {
                        const ushort4 bb = s_bbox[j_test];
                        const float4 co = s_conic_opacity[j_test];
                        const float3 conic = make_float3(co);
                        if (bb.x < sub0_ix1 && bb.y > sub0_ix0 && bb.z < sub0_iy1 && bb.w > sub0_iy0)
                            hit0 = kernels::splat_overlaps_subtile_ellipse(s_mean2d[j_test], conic, co.w,
                                                                           static_cast<float>(sub0_ix0), static_cast<float>(sub0_iy0), sub_w, sub_h);
                        if (bb.x < sub1_ix1 && bb.y > sub1_ix0 && bb.z < sub1_iy1 && bb.w > sub1_iy0)
                            hit1 = kernels::splat_overlaps_subtile_ellipse(s_mean2d[j_test], conic, co.w,
                                                                           static_cast<float>(sub1_ix0), static_cast<float>(sub1_iy0), sub_w, sub_h);
                    }
                    const unsigned mask0 = __ballot_sync(0xffffffffu, hit0);
                    const unsigned mask1 = __ballot_sync(0xffffffffu, hit1);
                    unsigned live = mask0 | mask1;
                    while (live != 0u) {
                        const int k = __ffs(live) - 1;
                        live &= live - 1u;
                        const int j = j_base + k;
                        const uint tile_primitive_idx = s_original_position[j];
                        const float2 mean2d = s_mean2d[j];
                        const float3 conic_base2 = s_conic_base2[j];
                        const auto column = kernels::AlphaColumn::at(conic_base2, s_conic_opacity[j].w, mean2d.x - pixel0.x);
                        bool contributed = false;
                        const auto blend_weight = [&](const bool use, const bool inside, const uint last,
                                                      const float2 pixel, float& T) -> float {
                            if (!use || !inside || static_cast<uint>(tile_primitive_idx) >= last)
                                return 0.0f;
                            const float unclamped = column.alpha(conic_base2.z, mean2d.y - pixel.y);
                            if (!kernels::alpha_accepted(unclamped))
                                return 0.0f;
                            const float alpha = kernels::clamped_alpha(unclamped);
                            contributed = true;
                            T *= kernels::rcp_approx(1.0f - alpha);
                            return T * alpha;
                        };
                        const float w0 = blend_weight(((mask0 >> k) & 1u) != 0u, inside0, last0, pixel0, T0);
                        const float w1 = blend_weight(((mask1 >> k) & 1u) != 0u, inside1, last1, pixel1, T1);
                        const unsigned contributors = __ballot_sync(0xffffffffu, contributed);
                        if (contributors == 0u)
                            continue;
                        float sx = w0 * sample0.x + w1 * sample1.x;
                        float sy = w0 * sample0.y + w1 * sample1.y;
                        float sz = w0 * sample0.z + w1 * sample1.z;
                        float sw = w0 * sample0.w + w1 * sample1.w;
                        if (__popc(contributors) == 1u) {
                            const int src = __ffs(contributors) - 1;
                            sx = __shfl_sync(0xffffffffu, sx, src);
                            sy = __shfl_sync(0xffffffffu, sy, src);
                            sz = __shfl_sync(0xffffffffu, sz, src);
                            sw = __shfl_sync(0xffffffffu, sw, src);
                        } else {
                            sx = lfs::core::warp_ops::warp_reduce_sum(sx);
                            sy = lfs::core::warp_ops::warp_reduce_sum(sy);
                            sz = lfs::core::warp_ops::warp_reduce_sum(sz);
                            sw = lfs::core::warp_ops::warp_reduce_sum(sw);
                        }
                        if (lane_id == 0u && sw > 0.0f) {
                            float* const dst = accum + 4u * static_cast<size_t>(s_prim_idx[j]);
                            atomicAdd(dst + 0, r1.x * sx + r2.x * sy + r3.x * sz);
                            atomicAdd(dst + 1, r1.y * sx + r2.y * sy + r3.y * sz);
                            atomicAdd(dst + 2, r1.z * sx + r2.z * sy + r3.z * sz);
                            atomicAdd(dst + 3, sw);
                        }
                    }
                }
                block.sync();
            }
        }
    } // namespace

    void accumulate_normal_prior(const ForwardContext& ctx, int width, int height,
                                 const float* prior, const float* weight, const float* w2c,
                                 float* accum, size_t n_primitives, cudaStream_t stream) {
        stream = lfs::resolve_stream(stream);
        if (ctx.n_instances == 0)
            return;
        char* primitive_blob = static_cast<char*>(ctx.per_primitive_buffers);
        char* tile_blob = static_cast<char*>(ctx.per_tile_buffers);
        const auto primitive = PerPrimitiveBuffers::from_persistent_blob(
            primitive_blob,
            ctx.visible_capacity > 0 ? ctx.visible_capacity : std::max(ctx.n_visible, 1));
        const uint grid_width = (width + config::tile_width - 1) / config::tile_width;
        const uint grid_height = (height + config::tile_height - 1) / config::tile_height;
        const auto tile = PerTileBuffers::from_blob(tile_blob, static_cast<int>(grid_width * grid_height));
        normal_bake_cu<<<grid_width * grid_height, kBakeBlock, 0, stream>>>(
            tile.instance_ranges, static_cast<const uint*>(ctx.sorted_primitive_indices), ctx.contributor_masks, ctx.contributor_positions, ctx.primitive_work_indices,
            primitive.projected, tile.n_contributions, tile.final_transmittance,
            prior, weight, reinterpret_cast<const float4*>(w2c), accum,
            static_cast<uint>(ctx.n_instances), static_cast<uint>(n_primitives),
            static_cast<uint>(ctx.n_visible), static_cast<uint>(width), static_cast<uint>(height), grid_width);
        LFS_CUDA_LAUNCH_CHECK(stream, "fastgs.normal_bake");
    }
} // namespace fast_lfs::rasterization
