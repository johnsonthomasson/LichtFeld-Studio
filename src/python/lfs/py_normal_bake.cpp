/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "py_normal_bake.hpp"

#include "core/camera.hpp"
#include "core/splat_data.hpp"
#include "py_splat_data.hpp"
#include "py_tensor.hpp"
#include "training/rasterization/fast_rasterizer.hpp"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace lfs::python {

    namespace {

        std::string describe(const lfs::Error& error) {
            return std::format("{} ({})", error.user_message(), error.detail());
        }

        int accumulate_normal_prior(PySplatData& splat,
                                    const std::vector<float>& rotation,
                                    const std::vector<float>& translation,
                                    const float focal_x, const float focal_y,
                                    const float center_x, const float center_y,
                                    const int width, const int height,
                                    const PyTensor& prior,
                                    PyTensor& accum,
                                    const std::optional<PyTensor>& weight,
                                    const bool world_space,
                                    const bool mip_filter) {
            if (rotation.size() != 9 || translation.size() != 3)
                throw std::invalid_argument("rotation must hold 9 values (row-major world-to-camera) and translation 3");
            if (width <= 0 || height <= 0)
                throw std::invalid_argument("width and height must be positive");
            core::SplatData* const model = splat.data();
            if (model == nullptr)
                throw std::invalid_argument("splat data is no longer valid");

            const core::Tensor prior_tensor = prior.tensor();
            core::Tensor accum_tensor = accum.tensor();
            const core::Tensor weight_tensor = weight ? weight->tensor() : core::Tensor{};

            int n_visible = 0;
            {
                nb::gil_scoped_release release;
                core::Camera camera(
                    core::Tensor::from_vector(rotation, core::TensorShape({3, 3}), core::Device::CPU),
                    core::Tensor::from_vector(translation, core::TensorShape({3}), core::Device::CPU),
                    focal_x, focal_y, center_x, center_y,
                    core::Tensor{}, core::Tensor{}, core::CameraModelType::PINHOLE,
                    "normal_bake", {}, {}, width, height, 0);

                auto background = core::Tensor::empty({3}, core::Device::CPU, core::DataType::Float32);
                for (int c = 0; c < 3; ++c)
                    background.ptr<float>()[c] = 0.0f;
                background = background.to(core::Device::CUDA);

                auto rendered = training::fast_rasterize_forward(
                    camera, *model, background, 0, 0, 0, 0, mip_filter, {},
                    /*render_normal=*/false, /*render_depth=*/false, 1.0f, /*update_screen_share=*/false);
                if (!rendered)
                    throw std::runtime_error(describe(rendered.error()));
                n_visible = rendered->second.forward_ctx.n_visible;
                const auto status = training::fast_accumulate_normal_prior(
                    rendered->second, prior_tensor, weight_tensor, world_space, accum_tensor);
                rendered->second.release_forward_context();
                if (!status)
                    throw std::runtime_error(describe(status.error()));
            }
            return n_visible;
        }

    } // namespace

    void register_normal_bake(nb::module_& m) {
        m.def(
            "accumulate_normal_prior",
            &accumulate_normal_prior,
            nb::arg("splat"),
            nb::arg("rotation"),
            nb::arg("translation"),
            nb::arg("focal_x"),
            nb::arg("focal_y"),
            nb::arg("center_x"),
            nb::arg("center_y"),
            nb::arg("width"),
            nb::arg("height"),
            nb::arg("prior"),
            nb::arg("accum"),
            nb::arg("weight") = nb::none(),
            nb::arg("world_space") = false,
            nb::arg("mip_filter") = false,
            "Add one view of a normal map into a per-Gaussian sum, weighted by each Gaussian's blend\n"
            "contribution (alpha * transmittance) at every pixel it covers, using the training rasterizer.\n\n"
            "rotation/translation are the row-major world-to-camera rotation (9 values) and translation (3).\n"
            "prior is a CUDA float32 [3,H,W] normal map, camera space (+X right, +Y down, +Z forward) unless\n"
            "world_space; weight is an optional CUDA float32 [H,W] per-pixel weight. accum is a CUDA float32\n"
            "[N,4] tensor the caller zeros once: xyz accumulates the weighted world-space normal, w the weight.\n"
            "Returns the number of Gaussians visible in this view.");
    }

} // namespace lfs::python
