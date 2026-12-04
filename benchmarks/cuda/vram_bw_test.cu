#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>

#define CHECK_CUDA(call) do {                                           \
    cudaError_t err__ = (call);                                         \
    if (err__ != cudaSuccess) {                                         \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,   \
                cudaGetErrorString(err__));                             \
        exit(1);                                                        \
    }                                                                   \
} while (0)

__global__ void init_buf_kernel(float4* __restrict__ dst, size_t n4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n4; i += stride) {
        float v = (float)((i & 255) + 1) * 0.001f;
        dst[i] = make_float4(v, v + 0.1f, v + 0.2f, v + 0.3f);
    }
}

__global__ void read_float4_kernel(const float4* __restrict__ src, size_t n4, float* __restrict__ block_out) {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n4; i += stride) {
        float4 v = src[i];
        acc0 += v.x;
        acc1 += v.y;
        acc2 += v.z;
        acc3 += v.w;
    }
    float sum = acc0 + acc1 + acc2 + acc3;
    // Warp reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        float wsum = (lane < nwarps) ? smem[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            wsum += __shfl_down_sync(0xffffffffu, wsum, offset);
        }
        if (lane == 0) block_out[blockIdx.x] = wsum;
    }
}

__global__ void copy_float4_kernel(const float4* __restrict__ src, float4* __restrict__ dst, size_t n4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n4; i += stride) {
        dst[i] = src[i];
    }
}

static void bench_read(const char* label, const float4* d_src, size_t bytes, float* d_out, int grid, int block, int warmup, int iters) {
    size_t n4 = bytes / sizeof(float4);
    for (int i = 0; i < warmup; ++i) {
        read_float4_kernel<<<grid, block>>>(d_src, n4, d_out);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    CHECK_CUDA(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) {
        read_float4_kernel<<<grid, block>>>(d_src, n4, d_out);
    }
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));

    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
    double sec = (double)ms / 1000.0;
    double total_bytes = (double)bytes * (double)iters;
    double gbps_1000 = total_bytes / (sec * 1e9);
    double gibps = total_bytes / (sec * (double)(1024ULL * 1024ULL * 1024ULL));

    float h_check = 0.0f;
    CHECK_CUDA(cudaMemcpy(&h_check, d_out, sizeof(float), cudaMemcpyDeviceToHost));

    printf("%-24s | %.2f ms (%d iters) | %.2f GB/s (%.2f GiB/s) | chk=%.4f\n",
           label, ms, iters, gbps_1000, gibps, h_check);
    fflush(stdout);

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
}

static void bench_copy(const char* label, const float4* d_src, float4* d_dst, size_t bytes, int grid, int block, int warmup, int iters) {
    size_t n4 = bytes / sizeof(float4);
    for (int i = 0; i < warmup; ++i) {
        copy_float4_kernel<<<grid, block>>>(d_src, d_dst, n4);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    CHECK_CUDA(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) {
        copy_float4_kernel<<<grid, block>>>(d_src, d_dst, n4);
    }
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));

    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
    double sec = (double)ms / 1000.0;
    // Read + Write = 2x bytes
    double total_bytes = 2.0 * (double)bytes * (double)iters;
    double gbps_1000 = total_bytes / (sec * 1e9);
    double gibps = total_bytes / (sec * (double)(1024ULL * 1024ULL * 1024ULL));

    printf("%-24s | %.2f ms (%d iters) | %.2f GB/s (%.2f GiB/s)\n",
           label, ms, iters, gbps_1000, gibps);
    fflush(stdout);

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
}

int main(int argc, char** argv) {
    double sustain_sec = 4.0;
    if (argc > 1) sustain_sec = atof(argv[1]);

    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s (SM %d.%d, SMs=%d, L2=%.1f MiB, memBus=%d-bit)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.l2CacheSize / (1024.0 * 1024.0), prop.memoryBusWidth);

    const size_t MB256 = 256ULL * 1024ULL * 1024ULL;
    const size_t MB512 = 512ULL * 1024ULL * 1024ULL;

    float4* d_a = nullptr;
    float4* d_b = nullptr;
    float* d_out = nullptr;
    const int block = 256;
    const int grid = prop.multiProcessorCount * 32; // high occupancy grid-stride

    CHECK_CUDA(cudaMalloc(&d_a, MB512));
    CHECK_CUDA(cudaMalloc(&d_b, MB256));
    CHECK_CUDA(cudaMalloc(&d_out, (size_t)grid * sizeof(float)));

    init_buf_kernel<<<grid, block>>>(d_a, MB512 / sizeof(float4));
    init_buf_kernel<<<grid, block>>>(d_b, MB256 / sizeof(float4));
    CHECK_CUDA(cudaDeviceSynchronize());

    bench_read("Read 256 MiB (float4)", d_a, MB256, d_out, grid, block, 50, 200);
    bench_read("Read 512 MiB (float4)", d_a, MB512, d_out, grid, block, 50, 200);
    bench_copy("Copy 256->256 MiB (512M)", d_a, d_b, MB256, grid, block, 50, 200);

    if (sustain_sec > 0.0) {
        printf("Starting sustained 512 MiB read loop for ~%.1f s...\n", sustain_sec);
        fflush(stdout);
        size_t n4 = MB512 / sizeof(float4);
        int batch_iters = 50;
        cudaEvent_t ev0, ev1;
        CHECK_CUDA(cudaEventCreate(&ev0));
        CHECK_CUDA(cudaEventCreate(&ev1));
        auto t_start = std::chrono::steady_clock::now();
        double total_ms = 0.0;
        long long total_iters = 0;
        while (true) {
            CHECK_CUDA(cudaEventRecord(ev0));
            for (int i = 0; i < batch_iters; ++i) {
                read_float4_kernel<<<grid, block>>>(d_a, n4, d_out);
            }
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            total_ms += ms;
            total_iters += batch_iters;
            auto now = std::chrono::steady_clock::now();
            double elapsed = std::chrono::duration<double>(now - t_start).count();
            if (elapsed >= sustain_sec) break;
        }
        double sec = total_ms / 1000.0;
        double total_bytes = (double)MB512 * (double)total_iters;
        printf("%-24s | %.2f ms (%lld iters) | %.2f GB/s (%.2f GiB/s)\n",
               "Sustained 512 MiB Read", total_ms, total_iters,
               total_bytes / (sec * 1e9),
               total_bytes / (sec * (double)(1024ULL * 1024ULL * 1024ULL)));
        CHECK_CUDA(cudaEventDestroy(ev0));
        CHECK_CUDA(cudaEventDestroy(ev1));
    }

    CHECK_CUDA(cudaFree(d_a));
    CHECK_CUDA(cudaFree(d_b));
    CHECK_CUDA(cudaFree(d_out));
    return 0;
}
