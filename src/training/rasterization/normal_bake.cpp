/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "fastgs/rasterization/include/normal_bake.h"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "fast_rasterizer.hpp"
#include <format>

namespace lfs::training {
    namespace {
        lfs::Status invalid_bake(std::string detail) {
            return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = "Normal bake inputs do not match the live forward context.",
                .detail = std::move(detail),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }

        bool is_cuda_float(const core::Tensor& tensor) {
            return tensor.is_valid() && tensor.device() == core::Device::CUDA &&
                   tensor.dtype() == core::DataType::Float32 && tensor.is_contiguous();
        }
    } // namespace

    lfs::Status fast_accumulate_normal_prior(const FastRasterizeContext& ctx,
                                             const core::Tensor& prior,
                                             const core::Tensor& weight,
                                             const bool prior_is_world_space,
                                             core::Tensor& accum) try {
        const size_t n = ctx.means.is_valid() && ctx.means.ndim() > 0 ? ctx.means.shape()[0] : 0;
        const auto width = static_cast<size_t>(ctx.width);
        const auto height = static_cast<size_t>(ctx.height);
        if (!is_cuda_float(accum) || accum.ndim() != 2 || accum.shape()[0] != n || accum.shape()[1] != 4)
            return invalid_bake(std::format("accum must be contiguous CUDA Float32 [{},4]", n));
        if (!is_cuda_float(prior) || prior.ndim() != 3 || prior.shape()[0] != 3 ||
            prior.shape()[1] != height || prior.shape()[2] != width)
            return invalid_bake(std::format("prior must be contiguous CUDA Float32 [3,{},{}]", height, width));
        const bool has_weight = weight.is_valid() && !weight.is_empty();
        if (has_weight && (!is_cuda_float(weight) || weight.numel() != width * height))
            return invalid_bake(std::format("weight must be contiguous CUDA Float32 [{},{}]", height, width));
        if (!ctx.forward_ctx.success || ctx.forward_ctx.n_instances < 0 || ctx.forward_ctx.n_visible < 0 ||
            static_cast<size_t>(ctx.forward_ctx.n_visible) > n ||
            (ctx.forward_ctx.n_instances > 0 &&
             (!ctx.forward_ctx.per_primitive_buffers || !ctx.forward_ctx.per_tile_buffers ||
              !ctx.forward_ctx.sorted_primitive_indices || !ctx.forward_ctx.primitive_work_indices)))
            return invalid_bake(std::format("FastGS context must be live (success={}, instances={}, visible={})",
                                            ctx.forward_ctx.success, ctx.forward_ctx.n_instances, ctx.forward_ctx.n_visible));
        if (!prior_is_world_space && ctx.w2c_ptr == nullptr)
            return invalid_bake("camera-space prior needs the forward context's world-to-camera matrix");

        const auto stream = core::prepare_inputs_for_stream(
            {&accum}, ctx.forward_ctx.stream ? ctx.forward_ctx.stream : core::getCurrentCUDAStream());
        prior.sync_to_stream(stream);
        if (has_weight)
            weight.sync_to_stream(stream);
        fast_lfs::rasterization::accumulate_normal_prior(
            ctx.forward_ctx, ctx.width, ctx.height, prior.ptr<float>(),
            has_weight ? weight.ptr<float>() : nullptr,
            prior_is_world_space ? nullptr : ctx.w2c_ptr,
            accum.ptr<float>(), n, stream);
        accum.set_stream(stream);
        return {};
    } catch (const lfs::Exception& e) {
        return lfs::Status::failure(e.error());
    } catch (const std::exception& e) {
        // LFS-CENSUS-OK(empty-catch): returns a typed rendering error with the exception detail.
        return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
            .code = lfs::ErrorCode::Internal,
            .domain = lfs::ErrorDomain::Rendering,
            .user_message = "Normal bake accumulation failed.",
            .detail = e.what(),
            .detection = LFS_SOURCE_SITE_CURRENT(),
        }));
    }
} // namespace lfs::training
