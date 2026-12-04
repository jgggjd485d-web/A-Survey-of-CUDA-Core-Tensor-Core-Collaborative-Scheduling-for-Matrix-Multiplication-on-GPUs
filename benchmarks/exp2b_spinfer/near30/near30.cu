// Matched GPU comparisons using the released SpInfer input generator, packer and kernels.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include "spmm_test_utils.h"
#include "SpMM_API.cuh"

extern "C" void near30_set_tile_capacity(int capacity);

// Fingerprint the exact FP16 input bytes before timing on either GPU.
static unsigned long long fingerprint(const std::vector<half>& input) {
    const auto* bytes = reinterpret_cast<const unsigned char*>(input.data());
    unsigned long long hash = 14695981039346656037ULL;
    for (size_t i = 0; i < input.size() * sizeof(half); ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

template<typename T>
T* device_copy(const T* host, size_t count) {
    T* device = nullptr;
    CHECK_CUDA(cudaMalloc(&device, count * sizeof(T)));
    CHECK_CUDA(cudaMemcpy(device, host, count * sizeof(T), cudaMemcpyHostToDevice));
    return device;
}

template<typename T>
T* device_buffer(size_t count) {
    T* device = nullptr;
    CHECK_CUDA(cudaMalloc(&device, count * sizeof(T)));
    return device;
}

template<typename Launch>
float time_calls(cudaEvent_t start, cudaEvent_t stop, Launch launch) {
    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < BENCHMARK_ITERATION; ++i) launch();
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float elapsed_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&elapsed_ms, start, stop));
    return elapsed_ms / BENCHMARK_ITERATION;
}

int main(int argc, char** argv) {
    if (argc < 6 || argc > 8) {
        std::fprintf(stderr, "usage: near30 M K N sparsity-percent split-K [repeats [seed]]\n");
        return 2;
    }
    const int m = std::atoi(argv[1]), k = std::atoi(argv[2]), n = std::atoi(argv[3]);
    const int sparsity = std::atoi(argv[4]), split = std::atoi(argv[5]);
    const int repeats = argc > 6 ? std::atoi(argv[6]) : 5;
    const int seed = argc > 7 ? std::atoi(argv[7]) : 1;
    if ((m != 8192 && m != 28672) || k != 8192 || (n != 8 && n != 16 && n != 32) ||
        sparsity <= 0 || sparsity >= 100 || (split != 7 && !(m == 28672 && n == 16 && split == 4)) ||
        repeats < 5 || seed < 0) {
        std::fprintf(stderr, "Unsupported shape, split factor, or sampling parameters.\n");
        return 2;
    }
    cudaDeviceProp props{};
    CHECK_CUDA(cudaGetDeviceProperties(&props, 0));
    const char* expected_cc = std::getenv("SPINFER_EXPECTED_CC");
    const char* expected_model = std::getenv("SPINFER_EXPECTED_MODEL");
    if ((expected_cc && std::atoi(expected_cc) != 10 * props.major + props.minor) ||
        (expected_model && std::string(props.name).find(expected_model) == std::string::npos)) {
        std::fprintf(stderr, "Unexpected CUDA device %s, capability %d.%d\n", props.name, props.major, props.minor);
        return 2;
    }
    std::fprintf(stderr, "DEVICE %s cc=%d.%d warmup=20 timed=%d seed=%d\n",
                 props.name, props.major, props.minor, BENCHMARK_ITERATION, seed);

    std::vector<half> host_a(size_t(m) * k), host_b(size_t(k) * n);
    std::srand(seed);
    init_host_matrices(host_a.data(), host_b.data(), m, k, n, sparsity);
    std::fprintf(stderr, "INPUT m=%d k=%d n=%d sparsity=%d split_k=%d seed=%d a_fnv64=%016llx b_fnv64=%016llx\n",
                 m, k, n, sparsity, split, seed, fingerprint(host_a), fingerprint(host_b));
    half* packed = nullptr;
    int *local = nullptr, *median = nullptr, *global = nullptr;
    uint64_t* bitmap = nullptr;
    int tile_max = 0;
    const int tiles = InitSparseMatrixA_bitmap_v6(host_a.data(), m, k, 8, 16, 64, 8, 64, 64,
                                                  &packed, &local, &median, &global, &bitmap, tile_max);
    if (tiles != (m / 64) * (k / 64) || !global || !median || !bitmap || !packed ||
        tile_max <= 0 || tile_max > 4096) {
        std::fprintf(stderr, "Invalid packed tile dimensions or capacity.\n");
        return 3;
    }
    const int capacity = ((tile_max + 63) / 64) * 64;
    unsigned long long population = 0;
    for (int i = 0; i < tiles * 64; ++i) population += __builtin_popcountll(bitmap[i]);
    const double actual = 100.0 * (1.0 - double(population) / (double(m) * k));
    const int packed_size = global[tiles];
    for (int i = 0; i < tiles; ++i) {
        const int entries = global[i + 1] - global[i];
        if (entries < 0 || entries > capacity || entries % 8 != 0) {
            std::fprintf(stderr, "Packed tile %d exceeds verified capacity.\n", i);
            return 3;
        }
    }
    // The kernel looks two offsets beyond the final tile while draining its
    // prefetch loop. Repeated terminal offsets describe zero-length tiles.
    std::vector<int> global_pad(global, global + tiles + 1);
    global_pad.resize(tiles + 3, packed_size);
    std::vector<int> median_pad(median, median + 4 * tiles);
    median_pad.resize(4 * tiles + 4, 0);
    near30_set_tile_capacity(capacity);
    int *dg = device_copy(global_pad.data(), global_pad.size()),
        *dm = device_copy(median_pad.data(), median_pad.size()),
        *dcap = device_copy(&capacity, 1);
    uint64_t* dmap = device_copy(bitmap, size_t(tiles) * 64);
    half *da = device_copy(host_a.data(), host_a.size()), *db = device_copy(host_b.data(), host_b.size());
    half* dp = device_copy(packed, packed_size);
    std::free(packed); std::free(local); std::free(median); std::free(global); std::free(bitmap);

    const size_t outputs = size_t(m) * n;
    half *dc = device_buffer<half>(outputs), *ds = device_buffer<half>(outputs);
    half* workspace = device_buffer<half>(outputs * split);
    cublasHandle_t handle;
    checkCublasError(cublasCreate(&handle), __LINE__);
    int cublas_version = 0;
    checkCublasError(cublasGetVersion(handle, &cublas_version), __LINE__);
    std::fprintf(stderr, "CUBLAS version=%d\n", cublas_version);
    checkCublasError(cublasSetStream(handle, 0), __LINE__);
    checkCublasError(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH), __LINE__);
    const float alpha = 1.f, beta = 0.f;
    auto dense = [&]() {
        checkCublasError(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k,
                                     &alpha, da, CUDA_R_16F, k, db, CUDA_R_16F, k,
                                     &beta, dc, CUDA_R_16F, m, CUDA_R_32F,
                                     static_cast<cublasGemmAlgo_t>(0)), __LINE__);
    };
    auto sparse = [&]() {
        CHECK_CUDA(SpMM_SplitK_API_bitmap_v3(0, da, dp, dg, dm, dmap, dcap, db, ds,
                                             m, n, k, workspace, split));
    };
    for (int i = 0; i < 20; ++i) { dense(); sparse(); }
    CHECK_CUDA(cudaDeviceSynchronize());
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    std::vector<half> reference(outputs), computed(outputs);
    for (int repeat = 1; repeat <= repeats; ++repeat) {
        // A quiet NaN in each unwritten cell ensures partial writes fail validation.
        CHECK_CUDA(cudaMemset(dc, 0x7f, outputs * sizeof(half)));
        CHECK_CUDA(cudaMemset(ds, 0x7f, outputs * sizeof(half)));
        float dense_ms, sparse_ms;
        if (repeat % 2) {
            dense_ms = time_calls(start, stop, dense);
            sparse_ms = time_calls(start, stop, sparse);
        } else {
            sparse_ms = time_calls(start, stop, sparse);
            dense_ms = time_calls(start, stop, dense);
        }
        CHECK_CUDA(cudaMemcpy(reference.data(), dc, outputs * sizeof(half), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(computed.data(), ds, outputs * sizeof(half), cudaMemcpyDeviceToHost));
        double diff2 = 0.0, ref2 = 0.0, max_abs = 0.0, max_ref = 0.0;
        for (size_t i = 0; i < outputs; ++i) {
            const double a = __half2float(reference[i]), b = __half2float(computed[i]);
            if (!std::isfinite(a) || !std::isfinite(b)) {
                std::fprintf(stderr, "Non-finite result at output %zu.\n", i);
                return 4;
            }
            const double diff = a - b;
            diff2 += diff * diff; ref2 += a * a;
            max_abs = std::max(max_abs, std::abs(diff)); max_ref = std::max(max_ref, std::abs(a));
        }
        const double rel_l2 = std::sqrt(diff2 / ref2);
        // FP16 output plus FP16 split-K partials allow small rounding differences.
        if (!(ref2 > 0 && rel_l2 <= 1e-3 && max_abs <= 0.005 * max_ref &&
              std::isfinite(dense_ms) && dense_ms > 0 &&
              std::isfinite(sparse_ms) && sparse_ms > 0)) {
            std::fprintf(stderr, "Validation failed: rel_l2=%.8g max_abs=%.8g max_ref=%.8g\n",
                         rel_l2, max_abs, max_ref);
            return 4;
        }
        std::printf("RESULT,%d,%d,%d,%.9g,%.9g,%.9g,%.9g,%.9g,%d,%d,%.9g\n",
                    n, sparsity, repeat, sparse_ms, dense_ms, rel_l2, max_abs, actual,
                    seed, capacity, max_ref);
        std::fflush(stdout);
    }
    return 0;
}
