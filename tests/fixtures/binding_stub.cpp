// A CPU-only C ABI fixture for array marshalling and scene lifetime tests.
#include <algorithm>
#include <cstdint>
#include <vector>

struct Config {
    uint32_t max_nodes, max_rounds;
    double step_size, goal_bias;
};
struct Result { uint32_t status, node_count, rounds, path_length; };
struct ShortcutConfig {
    uint32_t max_steps, max_empty_steps;
    double range_ratio, snap_to_vertex;
};
struct Context {
    Config config;
    uint32_t problems, environments;
    std::vector<double> starts, goals;
    std::vector<std::vector<double>> paths;
};
static int alive = 0;
static const char* error = "";

extern "C" const char* rrt_error() { return error; }
extern "C" int live_contexts() { return alive; }

extern "C" int rrtc_create_scene(const Config* config, uint32_t problems, uint32_t,
                          uint32_t environments, const void*, const void*, uint32_t,
                          const void*, uint32_t, const void*, uint32_t, const void*,
                          const double*, const double*, const double*, uint32_t,
                          void** output) {
    *output = new Context{*config, problems, environments, {}, {}, {}};
    ++alive;
    return 0;
}
extern "C" void rrt_destroy(void* handle) {
    delete static_cast<Context*>(handle);
    --alive;
}
extern "C" int rrt_solve(void* handle, const double* starts, const double* goals,
                        const uint32_t* ids, const uint64_t* seeds, Result* output,
                        const ShortcutConfig* shortcut) {
    auto& context = *static_cast<Context*>(handle);
    context.starts.assign(starts, starts + context.problems * 2);
    context.goals.assign(goals, goals + context.problems * 2);
    context.paths.resize(context.problems);
    for (uint32_t i = 0; i < context.problems; ++i) {
        if (ids[i] >= context.environments) return -1;
        output[i] = {0, uint32_t(seeds[i] ^ (seeds[i] >> 32)),
                     context.config.max_rounds, 3};
        auto& path = context.paths[i];
        path.resize(6);
        const double ratio = context.config.step_size * context.config.goal_bias;
        for (uint32_t d = 0; d < 2; ++d) {
            const double start = starts[i * 2 + d];
            const double goal = goals[i * 2 + d];
            path[d] = start;
            path[2 + d] = start + ratio * (goal - start);
            path[4 + d] = goal;
        }
        if (shortcut && shortcut->max_steps && shortcut->max_empty_steps) {
            path.insert(path.begin() + 2,
                {shortcut->range_ratio * double(seeds[i] ^ (seeds[i] >> 32)),
                 shortcut->snap_to_vertex * ids[i]});
        }
        output[i].path_length = path.size() / 2;
    }
    return 0;
}
extern "C" int ertc_solve(void* handle, const double* starts, const double* goals,
                         const uint32_t* ids, const uint64_t* seeds, Result* output,
                         const ShortcutConfig* shortcut, const float* experience,
                         uint32_t last, uint32_t min_inc, uint32_t max_inc, double eps) {
    int status = rrt_solve(handle, starts, goals, ids, seeds, output, shortcut);
    auto& context = *static_cast<Context*>(handle);
    for (uint32_t i = 0; i < context.problems; ++i) {
        auto& path = context.paths[i];
        path.assign(experience, experience + (last + 1) * 2);
        path.insert(path.end(), {double(min_inc), double(max_inc), eps, double(ids[i])});
        output[i].path_length = path.size() / 2;
    }
    return status;
}
extern "C" int rrt_path(void* handle, uint32_t problem, double* output,
                       uint32_t capacity, uint32_t* length) {
    auto& context = *static_cast<Context*>(handle);
    if (context.paths.empty() || problem >= context.problems ||
        capacity < context.paths[problem].size() / 2) {
        error = "path unavailable";
        return -1;
    }
    const auto& path = context.paths[problem];
    std::copy(path.begin(), path.end(), output);
    *length = path.size() / 2;
    return 0;
}

extern "C" int rrt_paths(void* handle, double* output, uint64_t capacity) {
    const auto& context = *static_cast<Context*>(handle);
    uint64_t length = 0;
    for (const auto& path : context.paths) length += path.size() / 2;
    if (context.paths.empty() || length > capacity) {
        error = "path unavailable";
        return -1;
    }
    for (const auto& path : context.paths)
        output = std::copy(path.begin(), path.end(), output);
    return 0;
}

static int scenes = 0;
extern "C" int live_scenes() { return scenes; }
extern "C" const char* collision_error() { return error; }
extern "C" int collision_create_scene(uint32_t environments, const void*, const void*, uint32_t,
                                     const void*, uint32_t, const void*, uint32_t, const void*,
                                     void** output) {
    *output = new uint32_t(environments);
    ++scenes;
    return 0;
}
extern "C" void collision_destroy(void* handle) {
    delete static_cast<uint32_t*>(handle);
    --scenes;
}
extern "C" int collision_check(const uint32_t* environments, const double* configurations,
                              const uint32_t* ids, uint32_t count, unsigned char* output) {
    const auto rows = ids ? 1 : *environments;
    for (uint32_t row = 0; row < rows; ++row)
        for (uint32_t i = 0; i < count; ++i)
            output[row * count + i] = configurations[i * 3 + 2] < double(ids ? ids[i] : row);
    return 0;
}
extern "C" int rrt_check(void* handle, const double* configurations, const uint32_t* ids,
                        uint32_t count, unsigned char* output) {
    return collision_check(&static_cast<Context*>(handle)->environments, configurations,
                           ids, count, output);
}

extern "C" int ik_solve(const uint32_t* environments, uint32_t batch, uint32_t,
                        uint32_t stride, uint32_t, uint32_t limit, float, float, float,
                        const float*, const float* initial, const uint32_t* ids,
                        float* output, uint32_t* counts) {
    for (uint32_t i = 0; i < batch; ++i) {
        if (ids[i] >= *environments) return -1;
        counts[i] = ids[i] == 0 ? 1 : 0;
        std::copy_n(initial + i * stride * 2, 2, output + i * limit * 2);
    }
    return 0;
}
