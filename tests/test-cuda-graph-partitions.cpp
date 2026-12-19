#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <array>
#include <cstdio>
#include <memory>

int main() {
    ggml_backend_load_all();
    auto reg = ggml_backend_reg_by_name("CUDA");
    if (!reg || ggml_backend_reg_dev_count(reg) == 0) {
        return 77;
    }
    auto get_api = reinterpret_cast<ggml_backend_get_graph_partition_v1_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_graph_partition_v1"));
    if (!get_api) {
        std::fprintf(stderr, "CUDA graph partition interface is missing\n");
        return 1;
    }
    auto api = get_api();
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
        ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr), ggml_backend_free);
    if (!backend) {
        return 77;
    }

    constexpr int width = 8;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> context(
        ggml_init({ggml_graph_overhead() + 16 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    auto ctx = context.get();
    auto input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
    auto state = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_set_input(input);
    ggml_set_input(state);
    auto fixed = ggml_scale(ctx, input, 2.0f);
    auto prefix = ggml_view_1d(ctx, fixed, width, 0);
    auto sum = ggml_sum(ctx, prefix);
    auto result = ggml_add_inplace(ctx, state, sum);
    ggml_set_output(result);

    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, fixed);
    const int fixed_end = ggml_graph_n_nodes(graph);
    ggml_build_forward_expand(graph, sum);
    const int dynamic_end = ggml_graph_n_nodes(graph);
    ggml_build_forward_expand(graph, result);
    const int end = ggml_graph_n_nodes(graph);
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> alloc(
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())), ggml_gallocr_free);
    if (!ggml_gallocr_alloc_graph(alloc.get(), graph)) {
        return 1;
    }

    const ggml_backend_graph_range ranges[] = {
        {fixed_end, GGML_BACKEND_GRAPH_RANGE_DEFAULT},
        {dynamic_end, GGML_BACKEND_GRAPH_RANGE_DYNAMIC},
        {end, GGML_BACKEND_GRAPH_RANGE_DEFAULT},
    };
    std::unique_ptr<void, decltype(api->free)> incomplete(api->create(backend.get(), graph, ranges, 2), api->free);
    if (incomplete) {
        std::fprintf(stderr, "Accepted an incomplete partition\n");
        return 1;
    }

    float expected = 0;
    ggml_backend_tensor_set(state, &expected, 0, sizeof(expected));
    for (int pass = 0; pass < 2; ++pass) {
        std::unique_ptr<void, decltype(api->free)> plan(api->create(backend.get(), graph, ranges, 3), api->free);
        if (!plan) {
            return 1;
        }
        for (int length = 1; length <= width; ++length) {
            prefix->ne[0] = length;
            prefix->nb[1] = prefix->nb[2] = prefix->nb[3] = length * sizeof(float);
            std::array<float, width> values;
            values.fill(float(pass + length));
            ggml_backend_tensor_set(input, values.data(), 0, sizeof(values));
            const auto status = api->compute_async(plan.get());
            ggml_backend_synchronize(backend.get());
            if (status != GGML_STATUS_SUCCESS) {
                return 1;
            }
            expected += 2.0f * length * (pass + length);
            float actual = 0;
            ggml_backend_tensor_get(result, &actual, 0, sizeof(actual));
            if (actual != expected) {
                std::fprintf(stderr, "Pass %d, prefix %d: expected %g, got %g\n", pass, length, expected, actual);
                return 1;
            }
        }
    }
}
