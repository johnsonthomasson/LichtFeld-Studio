/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "rasterization_api.h"
namespace fast_lfs::rasterization {
    // Adds one view of a per-pixel normal map into a per-primitive sum, weighted by each
    // primitive's blend contribution (alpha * transmittance) at every pixel it covers.
    //   prior  [3*H*W] CHW normals; weight [H*W] per-pixel weight or nullptr (= 1)
    //   w2c    [16] row-major world-to-camera, used to rotate camera-space priors to world;
    //          nullptr when the prior is already in world space
    //   accum  [N*4] xyz = sum(w * normal_world), w = sum(w); never cleared here
    void accumulate_normal_prior(const ForwardContext& ctx, int width, int height,
                                 const float* prior, const float* weight, const float* w2c,
                                 float* accum, size_t n_primitives, cudaStream_t stream);
} // namespace fast_lfs::rasterization
