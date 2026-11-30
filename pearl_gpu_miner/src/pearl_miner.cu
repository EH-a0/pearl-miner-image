// ============================================================================
// PearlHash Apex Standalone CUDA/PTX Miner v5.0 (`pearl_miner.cu`)
// ============================================================================
// Zero-Dev-Fee (0.0%) Next-Gen INT8 Tensor Core Miner for PearlChain V3:
//   1. `384`-Thread (`12`-Warp = `3` Warps / Sub-Partition) `192x256` v5 Engine:
//      - Distributed 3-Subpartition Uniform `elect.sync` TMA Ring (`wid_u = 0..2`
//        own `stage = wid_u` in Uniform Registers -> `0` `R2UR.BROADCAST` & `0`
//        `BRA.U.ANY` peeling loops, `1,190` SASS lines, `163–164` GPRs, `0` spill!)
//      - `1`-Register Precomputed `packed_ab_off` + `XOR 0x20u` Swizzle Flip
//        (eliminates `22` per-`kt` address-recompute ALU instructions)
//      - `512`-Cycle Mid-Step `prev` L2 Prefetch + Co-Pinned `[d_tr_l2 | dA_tilde]`
//        Persisting-L2 Arena + `2.0`-cyc/`LOP3` 4-Way `fold32_tree4`
//   2. `512`-Thread 2D-Grid `PRMT` (`__byte_perm`) Fused Perturbation Pass:
//      - `512 B` warp-coalesced `STG.128` + hardware `PRMT` byte gather cuts
//        slab perturbation overhead down to `< 0.45%`!
//   3. Compact `(h=8, w=16)` Consensus Sub-Tile (`PeriodicPattern` V3):
//      - `rows_pattern = [(8, 8), (64, 1), (64, 1)]` (`2x` fewer `A` leaves!)
//      - `cols_pattern = [(1, 2), (8, 8), (64, 1)]` (`58`-col window vs `322`!)
//   4. Peryn.ai 17-Relay Parallel TCP RTT Auto-Selector + `< 5 ms` Self-Audit
// ============================================================================

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>
#include <nvml.h>

#include "pearl_protocol.hpp"
#include "stratum_client.hpp"

#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "PearlHash host requires little-endian byte order");
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
static constexpr const char *PEARL_HOST_ARCH = "aarch64";
#elif defined(__x86_64__) || defined(_M_X64)
static constexpr const char *PEARL_HOST_ARCH = "x86_64";
#else
static constexpr const char *PEARL_HOST_ARCH = "unknown";
#endif

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::fprintf(stderr, "[CUDA Error] %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        std::exit(1); \
    } \
} while(0)

#define CHECK_CU(call) do { \
    CUresult r = (call); \
    if (r != CUDA_SUCCESS) { \
        const char *s = nullptr; cuGetErrorString(r, &s); \
        std::fprintf(stderr, "[CU Error] %s:%d: %s\n", __FILE__, __LINE__, s ? s : ""); \
        std::exit(1); \
    } \
} while(0)

static std::atomic<bool> g_stop{false};
static void sigint_handler(int) { g_stop.store(true); }

static constexpr uint32_t MAX_WINS_PER_BURST = 8;

struct WinRecord {
    uint32_t win_pass;
    uint32_t win_t_rows;
    uint32_t win_t_cols;
    uint32_t win_hash_msw;
};

struct WinBuffer {
    uint32_t found_count;
    WinRecord records[MAX_WINS_PER_BURST];
};

__constant__ uint32_t c_pool_bound[8];
__constant__ uint32_t *c_tr_l2_ptr;
__constant__ WinBuffer *c_win_ptr;
__constant__ uint32_t c_iv[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
};
__constant__ uint32_t c_salt_a[8] = {
    0x6c404982u, 0x1615eda0u, 0x92f61696u, 0xf876f0fcu,
    0x2adbdb92u, 0x52b82370u, 0x1977d4f0u, 0x7b0190c3u
};
__constant__ uint32_t c_label_a[8] = { 0x65745f41u, 0x726f736eu, 0u,0u,0u,0u,0u,0u };
__constant__ uint32_t c_label_b[8] = { 0x65745f42u, 0x726f736eu, 0u,0u,0u,0u,0u,0u };

// ============================================================================
// Device PTX & BLAKE3 Primitives
// ============================================================================
__device__ __forceinline__ uint32_t smem_u32_ptr(const void *ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x4_reuse(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3) : "r"(addr));
}
__device__ __forceinline__ void imma_16832_s8(
    int32_t &d0, int32_t &d1, int32_t &d2, int32_t &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t lop3_xor3(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
__device__ __forceinline__ uint32_t rotl32(uint32_t x, uint32_t n) { return __funnelshift_l(x, x, n); }
__device__ __forceinline__ uint32_t rotr32(uint32_t x, uint32_t n) { return __funnelshift_r(x, x, n); }

// 4-way balanced LOP3 reduction of all `4 x 8 = 32` quads (`128` int32s) -> ZERO `?WAIT4` stalls & ZERO spills!
__device__ __forceinline__ uint32_t fold32_tree4(const int32_t acc[4][8][4]) {
    uint32_t s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            int nbase = g * 4;
            uint32_t t0 = lop3_xor3((uint32_t)acc[m][nbase+0][0], (uint32_t)acc[m][nbase+0][1], (uint32_t)acc[m][nbase+0][2]);
            uint32_t t1 = lop3_xor3((uint32_t)acc[m][nbase+1][0], (uint32_t)acc[m][nbase+1][1], (uint32_t)acc[m][nbase+1][2]);
            uint32_t t2 = lop3_xor3((uint32_t)acc[m][nbase+2][0], (uint32_t)acc[m][nbase+2][1], (uint32_t)acc[m][nbase+2][2]);
            uint32_t t3 = lop3_xor3((uint32_t)acc[m][nbase+3][0], (uint32_t)acc[m][nbase+3][1], (uint32_t)acc[m][nbase+3][2]);
            s0 = lop3_xor3(s0, t0, (uint32_t)acc[m][nbase+0][3]);
            s1 = lop3_xor3(s1, t1, (uint32_t)acc[m][nbase+1][3]);
            s2 = lop3_xor3(s2, t2, (uint32_t)acc[m][nbase+2][3]);
            s3 = lop3_xor3(s3, t3, (uint32_t)acc[m][nbase+3][3]);
        }
    }
    return lop3_xor3(lop3_xor3(s0, s1, s2), s3, 0u);
}

#define B3_G(v, a, b, c, d, mx, my) do { \
    v[a] = v[a] + v[b] + (mx); \
    v[d] = rotr32(v[d] ^ v[a], 16); \
    v[c] = v[c] + v[d]; \
    v[b] = rotr32(v[b] ^ v[c], 12); \
    v[a] = v[a] + v[b] + (my); \
    v[d] = rotr32(v[d] ^ v[a], 8); \
    v[c] = v[c] + v[d]; \
    v[b] = rotr32(v[b] ^ v[c], 7); \
} while(0)

__device__ __forceinline__ void blake3_compress_64b(
    const uint32_t cv[8], const uint32_t m_in[16],
    uint32_t counter_lo, uint32_t flags, uint32_t out[8])
{
    uint32_t v[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = cv[i];
    v[8]  = 0x6A09E667u; v[9]  = 0xBB67AE85u;
    v[10] = 0x3C6EF372u; v[11] = 0xA54FF53Au;
    v[12] = counter_lo;  v[13] = 0u;
    v[14] = 64u;         v[15] = flags;

    uint32_t m0=m_in[0],  m1=m_in[1],  m2=m_in[2],  m3=m_in[3];
    uint32_t m4=m_in[4],  m5=m_in[5],  m6=m_in[6],  m7=m_in[7];
    uint32_t m8=m_in[8],  m9=m_in[9],  m10=m_in[10],m11=m_in[11];
    uint32_t m12=m_in[12],m13=m_in[13],m14=m_in[14],m15=m_in[15];

    #pragma unroll
    for (int r = 0; r < 7; ++r) {
        B3_G(v, 0, 4,  8, 12, m0,  m1);
        B3_G(v, 1, 5,  9, 13, m2,  m3);
        B3_G(v, 2, 6, 10, 14, m4,  m5);
        B3_G(v, 3, 7, 11, 15, m6,  m7);
        B3_G(v, 0, 5, 10, 15, m8,  m9);
        B3_G(v, 1, 6, 11, 12, m10, m11);
        B3_G(v, 2, 7,  8, 13, m12, m13);
        B3_G(v, 3, 4,  9, 14, m14, m15);
        if (r < 6) {
            uint32_t t0=m2, t1=m6, t2=m3, t3=m10, t4=m7, t5=m0, t6=m4, t7=m13;
            uint32_t t8=m1, t9=m11,t10=m12,t11=m5, t12=m9,t13=m14,t14=m15,t15=m8;
            m0=t0; m1=t1; m2=t2; m3=t3; m4=t4; m5=t5; m6=t6; m7=t7;
            m8=t8; m9=t9; m10=t10;m11=t11;m12=t12;m13=t13;m14=t14;m15=t15;
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = v[i] ^ v[i + 8];
}

__device__ __forceinline__ bool device_top64_le_bound(uint32_t h7, uint32_t h6) {
    uint32_t b7 = c_pool_bound[7];
    if (h7 < b7) return true;
    if (h7 > b7) return false;
    return h6 <= c_pool_bound[6];
}

__device__ __forceinline__ void record_winning_coords(
    WinBuffer * __restrict__ win_out,
    uint32_t pass_idx, uint32_t t_rows, uint32_t t_cols, uint32_t h7)
{
    uint32_t slot = atomicAdd(&win_out->found_count, 1u);
    if (slot < MAX_WINS_PER_BURST) {
        win_out->records[slot].win_pass     = pass_idx;
        win_out->records[slot].win_t_rows   = t_rows;
        win_out->records[slot].win_t_cols   = t_cols;
        win_out->records[slot].win_hash_msw = h7;
    }
}

// ============================================================================
// Zero-VRAM Constant-`+64` (`0x40404040u`) GPU Merkle Tree Kernels
// ============================================================================
__global__ void merkle_leaves_const64_kernel(
    const uint32_t * __restrict__ job_key,
    uint32_t nonce_leaf_idx,
    const int8_t   * __restrict__ optional_nonce8,
    uint32_t * __restrict__ leaf_cvs,
    uint32_t num_leaves)
{
    uint32_t leaf = blockIdx.x * blockDim.x + threadIdx.x;
    if (leaf >= num_leaves) return;
    uint32_t cv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) cv[i] = job_key[i];

    const bool has_nonce = (optional_nonce8 != nullptr && leaf == nonce_leaf_idx);
    uint32_t nw0 = 0x40404040u, nw1 = 0x40404040u;
    if (has_nonce) {
        memcpy(&nw0, optional_nonce8 + 0, 4);
        memcpy(&nw1, optional_nonce8 + 4, 4);
    }

    for (int b = 0; b < 16; ++b) {
        uint32_t m[16];
        #pragma unroll
        for (int w = 0; w < 16; ++w) m[w] = 0x40404040u;
        if (has_nonce && b == 0) {
            m[0] = nw0; m[1] = nw1;
        }
        uint32_t fl = 16u | (b == 0 ? 1u : 0u) | (b == 15 ? 2u : 0u);
        blake3_compress_64b(cv, m, leaf, fl, cv);
    }
    uint32_t *dst = leaf_cvs + (size_t)leaf * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = cv[i];
}

__global__ void merkle_parent_layer_kernel(
    const uint32_t * __restrict__ prev_layer,
    const uint32_t * __restrict__ job_key,
    uint32_t * __restrict__ next_layer,
    uint32_t prev_len, bool is_root)
{
    uint32_t out_idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t next_len = (prev_len + 1u) >> 1;
    if (out_idx >= next_len) return;
    uint32_t left_idx = out_idx << 1;
    if (left_idx + 1u < prev_len) {
        uint32_t m[16], out[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            m[i]     = prev_layer[left_idx * 8 + i];
            m[i + 8] = prev_layer[(left_idx + 1u) * 8 + i];
        }
        uint32_t fl = is_root ? (16u | 4u | 8u) : (16u | 4u);
        blake3_compress_64b(job_key, m, 0u, fl, out);
        #pragma unroll
        for (int i = 0; i < 8; ++i) next_layer[out_idx * 8 + i] = out[i];
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) next_layer[out_idx * 8 + i] = prev_layer[left_idx * 8 + i];
    }
}

struct GpuConst64MerkleTree {
    std::vector<uint32_t*> d_layers;
    std::vector<uint32_t>  level_lens;
    uint32_t num_leaves = 0;

    void allocate(size_t rows, size_t cols) {
        free_all();
        size_t total_bytes = rows * cols;
        num_leaves = static_cast<uint32_t>((total_bytes + 1023) / 1024);
        uint32_t cur = num_leaves;
        while (true) {
            uint32_t *ptr = nullptr;
            CHECK_CUDA(cudaMalloc(&ptr, (size_t)cur * 32));
            d_layers.push_back(ptr);
            level_lens.push_back(cur);
            if (cur <= 1u) break;
            cur = (cur + 1u) >> 1;
        }
    }

    void build_on_gpu(const uint32_t *d_job_key, uint32_t nonce_leaf_idx, const int8_t *d_optional_nonce8, cudaStream_t stream = 0) {
        merkle_leaves_const64_kernel<<<(num_leaves + 255) / 256, 256, 0, stream>>>(
            d_job_key, nonce_leaf_idx, d_optional_nonce8, d_layers[0], num_leaves);
        for (size_t l = 0; l + 1 < d_layers.size(); ++l) {
            uint32_t prev_len = level_lens[l];
            uint32_t next_len = level_lens[l + 1];
            bool is_root = (l + 2 == d_layers.size());
            merkle_parent_layer_kernel<<<(next_len + 255) / 256, 256, 0, stream>>>(
                d_layers[l], d_job_key, d_layers[l + 1], prev_len, is_root);
        }
    }

    void copy_root_to_host(uint8_t out_root[32]) const {
        CHECK_CUDA(cudaMemcpy(out_root, d_layers.back(), 32, cudaMemcpyDeviceToHost));
    }

    void extract_leaf_spine_to_host(
        uint32_t target_leaf,
        std::vector<uint32_t> &sib_cvs,
        std::vector<uint8_t>  &sib_mode) const
    {
        sib_cvs.clear();
        sib_mode.clear();
        uint32_t cur_idx = target_leaf;
        for (size_t l = 0; l + 1 < d_layers.size(); ++l) {
            uint32_t lvl_len = level_lens[l];
            if ((cur_idx & 1u) == 1u) {
                sib_mode.push_back(2u);
                uint32_t s[8];
                CHECK_CUDA(cudaMemcpy(s, d_layers[l] + (size_t)(cur_idx - 1u) * 8, 32, cudaMemcpyDeviceToHost));
                sib_cvs.insert(sib_cvs.end(), s, s + 8);
            } else if (cur_idx + 1u < lvl_len) {
                sib_mode.push_back(1u);
                uint32_t s[8];
                CHECK_CUDA(cudaMemcpy(s, d_layers[l] + (size_t)(cur_idx + 1u) * 8, 32, cudaMemcpyDeviceToHost));
                sib_cvs.insert(sib_cvs.end(), s, s + 8);
            } else {
                sib_mode.push_back(0u);
                uint32_t z[8] = {0};
                sib_cvs.insert(sib_cvs.end(), z, z + 8);
            }
            cur_idx >>= 1;
        }
    }

    std::vector<std::vector<uint8_t>> copy_all_layers_to_host() const {
        std::vector<std::vector<uint8_t>> out(d_layers.size());
        for (size_t l = 0; l < d_layers.size(); ++l) {
            out[l].resize((size_t)level_lens[l] * 32);
            CHECK_CUDA(cudaMemcpy(out[l].data(), d_layers[l], out[l].size(), cudaMemcpyDeviceToHost));
        }
        return out;
    }

    void free_all() {
        for (auto *p : d_layers) if (p) cudaFree(p);
        d_layers.clear();
        level_lens.clear();
    }
    ~GpuConst64MerkleTree() { free_all(); }
};

// ============================================================================
// Batched Spine & Fused On-Chip SMEM `1`-Cycle `IADD3` SWAR Perturbation
//   Generates 6-bit row noise directly into `s_e[32][132]` (`0` global noise
//   VRAM reads/writes!) and applies `0x40404040u + ef - es` in 1 cycle!
// ============================================================================
__global__ void batched_spine_and_seed_const64_kernel(
    uint32_t nonce_leaf_idx,
    const uint32_t * __restrict__ sib_cvs,
    const uint8_t  * __restrict__ sib_mode,
    const uint32_t * __restrict__ job_key,
    const uint32_t * __restrict__ b_noise_seed,
    uint32_t * __restrict__ out_a_noise_seeds,
    uint64_t session_salt64,
    uint32_t base_pass_idx, uint32_t num_passes, int M_committed, int num_levels)
{
    uint32_t lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= num_passes) return;

    uint64_t mixed = session_salt64 + (uint64_t)(base_pass_idx + lane);
    int8_t nb[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        nb[i] = (int8_t)(((mixed >> (i * 6)) & 0x3Fu) - 16); // 48-bit bijective counter in [-16 .. +47]!
    }
    uint32_t nw0, nw1;
    memcpy(&nw0, &nb[0], 4);
    memcpy(&nw1, &nb[4], 4);

    uint32_t cv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) cv[i] = job_key[i];
    for (int b = 0; b < 16; ++b) {
        uint32_t m[16];
        #pragma unroll
        for (int w = 0; w < 16; ++w) m[w] = 0x40404040u;
        if (b == 0) { m[0] = nw0; m[1] = nw1; }
        uint32_t fl = 16u | (b == 0 ? 1u : 0u) | (b == 15 ? 2u : 0u);
        blake3_compress_64b(cv, m, nonce_leaf_idx, fl, cv);
    }

    for (int lvl = 0; lvl < num_levels; ++lvl) {
        uint8_t mode = sib_mode[lvl];
        if (mode != 0u) {
            uint32_t m[16];
            if (mode == 1u) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) { m[i] = cv[i]; m[i + 8] = sib_cvs[lvl * 8 + i]; }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) { m[i] = sib_cvs[lvl * 8 + i]; m[i + 8] = cv[i]; }
            }
            uint32_t fl = (lvl == num_levels - 1) ? (16u | 4u | 8u) : (16u | 4u);
            blake3_compress_64b(job_key, m, 0u, fl, cv);
        }
    }

    uint32_t m_bind[16] = {0};
    #pragma unroll
    for (int i = 0; i < 8; ++i) m_bind[i] = cv[i];
    m_bind[8] = (uint32_t)M_committed;
    uint32_t hash_a[8];
    blake3_compress_64b(c_salt_a, m_bind, 0u, 27u, hash_a);

    uint32_t m_seed[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) { m_seed[i] = b_noise_seed[i]; m_seed[i + 8] = hash_a[i]; }
    blake3_compress_64b(c_iv, m_seed, 0u, 11u, out_a_noise_seeds + lane * 8);
}

template <bool IS_B>
__global__ void gen_fs_perm_only_kernel(
    const uint32_t * __restrict__ noise_seed,
    uint16_t * __restrict__ fs_packed,
    int K)
{
    uint32_t pidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (pidx >= (uint32_t)(K / 8)) return;
    uint32_t key[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) key[i] = noise_seed[i];
    const uint32_t *lbl = IS_B ? c_label_b : c_label_a;
    uint32_t m[16] = {0};
    m[1] = pidx + 1u; m[8] = lbl[0]; m[9] = lbl[1];
    uint32_t h[8];
    blake3_compress_64b(key, m, 0u, 27u, h);
    uint16_t fs[8];
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        uint32_t u = h[w], f = u & 127u, s = f ^ (1u + __umulhi(127u, u));
        fs[w] = (uint16_t)(f | (s << 8));
    }
    *reinterpret_cast<uint4*>(fs_packed + pidx * 8) = *reinterpret_cast<uint4*>(fs);
}

// ============================================================================
// `512`-Thread 2D-Grid `PRMT` (`__byte_perm`) Fused Perturbation Pass (`v4.0`)
//   - Generates 6-bit row noise in `s_e[16][132]` (`0` global noise VRAM!)
//   - Hardware `PRMT` (`0x1140u / 0x5410u`) byte gather + `512 B` warp-coalesced
//     `STG.128` cuts slab perturbation overhead down to `0.5%` (`< 65 us/pass`)!
// ============================================================================
template <bool IS_B>
__global__ __launch_bounds__(512, 2)
void fused_gen16_prmt_v4_kernel(
    const uint32_t * __restrict__ noise_seed,
    const uint16_t * __restrict__ fs_packed,
    int8_t * __restrict__ M_tilde,
    int row_offset, int slab_rows, int K)
{
    __shared__ uint8_t s_e[16][132];
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int local_base = blockIdx.x * 16;

    if (tid < 64) {
        int r = tid >> 2, q = tid & 3;
        if (local_base + r < slab_rows) {
            uint32_t key[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) key[i] = noise_seed[i];
            const uint32_t *lbl = IS_B ? c_label_b : c_label_a;
            uint32_t m[16] = {0};
            m[0] = (uint32_t)(row_offset + local_base + r) * 4u + (uint32_t)q + 1u;
            m[8] = lbl[0]; m[9] = lbl[1];
            uint32_t h[8];
            blake3_compress_64b(key, m, 0u, 27u, h);
            uint32_t *dst = reinterpret_cast<uint32_t*>(&s_e[r][q * 32]);
            #pragma unroll
            for (int w = 0; w < 8; ++w) dst[w] = h[w] & 0x3F3F3F3Fu;
        }
    }
    __syncthreads();

    const int lrow = local_base + warp_id;
    if (lrow >= slab_rows) return;
    const int k16_total = K >> 4;
    for (int k16 = blockIdx.y * 32 + lane; k16 < k16_total; k16 += gridDim.y * 32) {
        const int k0 = k16 << 4;
        uint32_t ow[4];
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint2 p = *reinterpret_cast<const uint2*>(fs_packed + k0 + w * 4);
            uint32_t f0 = s_e[warp_id][p.x & 127u],         s0 = s_e[warp_id][(p.x >> 8) & 127u];
            uint32_t f1 = s_e[warp_id][(p.x >> 16) & 127u], s1 = s_e[warp_id][p.x >> 24];
            uint32_t f2 = s_e[warp_id][p.y & 127u],         s2 = s_e[warp_id][(p.y >> 8) & 127u];
            uint32_t f3 = s_e[warp_id][(p.y >> 16) & 127u], s3 = s_e[warp_id][p.y >> 24];
            uint32_t ef = __byte_perm(__byte_perm(f0, f1, 0x1140u), __byte_perm(f2, f3, 0x1140u), 0x5410u);
            uint32_t es = __byte_perm(__byte_perm(s0, s1, 0x1140u), __byte_perm(s2, s3, 0x1140u), 0x5410u);
            ow[w] = 0x40404040u + ef - es; // 1-cycle carry-free SWAR -> strictly in [+1..+127]!
        }
        reinterpret_cast<uint4*>(M_tilde + (size_t)lrow * K)[k16] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
}

// ============================================================================
// Hardware TMA `384t` (`12` Warps = `3` Warps/SP) `192x256` Apex v5.0 Engine
//   (`SM 9.0 / 12.0+`: Distributed 3-Subpartition Uniform `elect.sync` TMA,
//    `1`-GPR Packed `XOR 0x20` Swizzle, `512`-Cycle Mid-Step `prev` Prefetch,
//    `aE/aO` Double-Buffered `LDSM`, `fold32_tree4`, `164` Regs, `0` Spill!)
// ============================================================================
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ void mbar_init(uint32_t bar_smem, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar_smem), "r"(count));
}
__device__ __forceinline__ void mbar_arrive_elect(uint32_t bar_smem) {
    asm volatile(
        "{\n\t"
        ".reg .pred P_ARR;\n\t"
        "elect.sync _|P_ARR, 0xffffffff;\n\t"
        "@P_ARR mbarrier.arrive.shared::cta.b64 _, [%0];\n\t"
        "}\n" :: "r"(bar_smem));
}
__device__ __forceinline__ void mbar_wait(uint32_t bar_smem, uint32_t phase) {
    asm volatile(
        "{\n\t"
        ".reg .pred P_DONE;\n\t"
        "WAIT_LOOP_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P_DONE, [%0], %1;\n\t"
        "@!P_DONE bra WAIT_LOOP_%=;\n\t"
        "}\n" :: "r"(bar_smem), "r"(phase));
}
__device__ __forceinline__ void tma_issue_elect_2d(
    uint32_t fb_smem, uint32_t tx_bytes,
    uint32_t dst_a, const CUtensorMap *tmA_ptr, uint32_t c_x, uint32_t c_ya,
    uint32_t dst_b, const CUtensorMap *tmB_ptr, uint32_t c_yb)
{
    asm volatile(
        "{\n\t"
        ".reg .pred P_ONE;\n\t"
        "elect.sync _|P_ONE, 0xffffffff;\n\t"
        "@P_ONE mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n\t"
        "@P_ONE cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%2], [%3, {%4, %5}], [%0];\n\t"
        "@P_ONE cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%6], [%7, {%4, %8}], [%0];\n\t"
        "}\n"
        :: "r"(fb_smem), "r"(tx_bytes),
           "r"(dst_a), "l"(tmA_ptr), "r"(c_x), "r"(c_ya),
           "r"(dst_b), "l"(tmB_ptr), "r"(c_yb)
        : "memory");
}

#define PEARL_RUN_KS_V5(ADDR_A, ADDR_B) do { \
    uint32_t fB[4][4], aE0, aE1, aE2, aE3, aO0, aO1, aO2, aO3; \
    ldmatrix_x4(aE0, aE1, aE2, aE3, (ADDR_A)); \
    ldmatrix_x4(fB[0][0], fB[0][1], fB[0][2], fB[0][3], (ADDR_B) + 0x000); \
    ldmatrix_x4(fB[1][0], fB[1][1], fB[1][2], fB[1][3], (ADDR_B) + 0x400); \
    ldmatrix_x4(fB[2][0], fB[2][1], fB[2][2], fB[2][3], (ADDR_B) + 0x800); \
    ldmatrix_x4(fB[3][0], fB[3][1], fB[3][2], fB[3][3], (ADDR_B) + 0xc00); \
    ldmatrix_x4(aO0, aO1, aO2, aO3, (ADDR_A) + 0x400); \
    _Pragma("unroll") \
    for (int ni2 = 0; ni2 < 4; ++ni2) { \
        imma_16832_s8(acc[0][ni2*2+0][0],acc[0][ni2*2+0][1],acc[0][ni2*2+0][2],acc[0][ni2*2+0][3], aE0,aE1,aE2,aE3, fB[ni2][0],fB[ni2][1]); \
        imma_16832_s8(acc[0][ni2*2+1][0],acc[0][ni2*2+1][1],acc[0][ni2*2+1][2],acc[0][ni2*2+1][3], aE0,aE1,aE2,aE3, fB[ni2][2],fB[ni2][3]); \
    } \
    ldmatrix_x4_reuse(aE0, aE1, aE2, aE3, (ADDR_A) + 0x800); \
    _Pragma("unroll") \
    for (int ni2 = 0; ni2 < 4; ++ni2) { \
        imma_16832_s8(acc[1][ni2*2+0][0],acc[1][ni2*2+0][1],acc[1][ni2*2+0][2],acc[1][ni2*2+0][3], aO0,aO1,aO2,aO3, fB[ni2][0],fB[ni2][1]); \
        imma_16832_s8(acc[1][ni2*2+1][0],acc[1][ni2*2+1][1],acc[1][ni2*2+1][2],acc[1][ni2*2+1][3], aO0,aO1,aO2,aO3, fB[ni2][2],fB[ni2][3]); \
    } \
    ldmatrix_x4_reuse(aO0, aO1, aO2, aO3, (ADDR_A) + 0xc00); \
    _Pragma("unroll") \
    for (int ni2 = 0; ni2 < 4; ++ni2) { \
        imma_16832_s8(acc[2][ni2*2+0][0],acc[2][ni2*2+0][1],acc[2][ni2*2+0][2],acc[2][ni2*2+0][3], aE0,aE1,aE2,aE3, fB[ni2][0],fB[ni2][1]); \
        imma_16832_s8(acc[2][ni2*2+1][0],acc[2][ni2*2+1][1],acc[2][ni2*2+1][2],acc[2][ni2*2+1][3], aE0,aE1,aE2,aE3, fB[ni2][2],fB[ni2][3]); \
    } \
    _Pragma("unroll") \
    for (int ni2 = 0; ni2 < 4; ++ni2) { \
        imma_16832_s8(acc[3][ni2*2+0][0],acc[3][ni2*2+0][1],acc[3][ni2*2+0][2],acc[3][ni2*2+0][3], aO0,aO1,aO2,aO3, fB[ni2][0],fB[ni2][1]); \
        imma_16832_s8(acc[3][ni2*2+1][0],acc[3][ni2*2+1][1],acc[3][ni2*2+1][2],acc[3][ni2*2+1][3], aO0,aO1,aO2,aO3, fB[ni2][2],fB[ni2][3]); \
    } \
} while(0)
#endif

template <int FIXED_GM, int FIXED_WAVE>
__global__ __launch_bounds__(384, 1)
void pearl_tma_384t_192x256_v5_kernel(
    const __grid_constant__ CUtensorMap tmA,
    const __grid_constant__ CUtensorMap tmB,
    const uint32_t * __restrict__ a_noise_seed_ptr,
    int gn_tot, int nkt, int row_offset, int runtime_gm, uint32_t pass_idx)
{
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 900)
    constexpr int STAGES = 3;
    constexpr int SM_A   = 192 * 64;           // 12,288 B
    constexpr int SM_STG = (192 + 256) * 64;   // 28,672 B (`3 * 28,672 + 128 = 86,144 B`)

    extern __shared__ __align__(128) uint8_t smem[];
    const uint32_t sb   = smem_u32_ptr(smem);
    const uint32_t fb_b = sb + STAGES * SM_STG;
    const uint32_t eb_b = fb_b + STAGES * 8;

    const int gm_div   = (FIXED_GM > 0) ? FIXED_GM : runtime_gm;
    const int gn_wave  = (FIXED_WAVE > 0) ? FIXED_WAVE : (gridDim.x / gm_div);
    const int bm       = (FIXED_GM > 0) ? (blockIdx.x % FIXED_GM) : (blockIdx.x % gm_div);
    const int bn_start = (FIXED_GM > 0) ? (blockIdx.x / FIXED_GM) : (blockIdx.x / gm_div);
    if (bn_start >= gn_tot) return;

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int wid_u  = __shfl_sync(0xffffffffu, wid, 0);
    const int lane   = tid & 31;
    const int warp_m = wid >> 2; // 0..2 (`3` warps in M -> `192` rows)
    const int warp_n = wid & 3;  // 0..3 (`4` warps in N -> `256` cols)

    const int a_row_base = warp_m * 64 + (lane & 15), a_col16 = lane >> 4;
    const int b_row_base = warp_n * 64 + (((lane >> 4) << 3) | (lane & 7)), b_col16 = (lane >> 3) & 1;

    // 1-GPR precomputed thread SMEM offset (`offA` in low 16b, `SM_A + offB` in high 16b; `ks=1` flips bit `0x20`!)
    const uint32_t swA0 = a_col16 ^ ((a_row_base >> 1) & 3);
    const uint32_t swB0 = b_col16 ^ ((b_row_base >> 1) & 3);
    const uint32_t packed_ab_off = (uint32_t)(a_row_base * 64 + (swA0 << 4))
                                 | ((uint32_t)(SM_A + b_row_base * 64 + (swB0 << 4)) << 16);

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(fb_b + s * 8, 1);
            mbar_init(eb_b + s * 8, 12);
        }
    }
    __syncthreads();

    // Distributed 3-Subpartition Uniform TMA (`wid_u = 0, 1, 2` on `SP0, SP1, SP2` own `stage = wid_u` in `UR`!)
    int my_kt = wid_u;
    int my_bn = bn_start;
    uint32_t my_ep = 0u;
    const uint32_t c_ya = (uint32_t)(bm * 192);

    if (wid_u < 3) {
        if (my_kt >= nkt) { my_kt -= nkt; my_bn += gn_wave; }
        if (my_bn < gn_tot) {
            uint32_t my_dst = sb + wid_u * SM_STG;
            tma_issue_elect_2d(fb_b + wid_u * 8, SM_STG,
                               my_dst,        &tmA, (uint32_t)(my_kt * 64), c_ya,
                               my_dst + SM_A, &tmB, (uint32_t)(my_bn * 256));
            my_kt += 3;
            if (my_kt >= nkt) { my_kt -= nkt; my_bn += gn_wave; }
        }
    }

    int st = 0, gkt = 0;
    uint32_t fpb = 0u;

    for (int bn = bn_start; bn < gn_tot; bn += gn_wave) {
        int32_t acc[4][8][4] = {0};

        #pragma unroll 1
        for (int kt = 0; kt < nkt; ++kt, ++gkt) {
            uint32_t fp = (fpb >> st) & 1u;
            mbar_wait(fb_b + st * 8, fp);
            fpb ^= (1u << st);
            uint32_t sta    = sb + st * SM_STG;
            uint32_t addrA0 = sta + (packed_ab_off & 0xffffu);
            uint32_t addrB0 = sta + (packed_ab_off >> 16);

            // ks = 0 (`aE/aO` double-buffered `LDSM`: `164` regs, `0` spill!)
            PEARL_RUN_KS_V5(addrA0, addrB0);

            // Mid-stage zero-peeling uniform TMA refill (`rotates across SP0, SP1, SP2`!)
            int prev_s = (st == 0) ? 2 : (st - 1);
            if (gkt >= 1 && wid_u == prev_s && my_bn < gn_tot) {
                mbar_wait(eb_b + wid_u * 8, my_ep);
                my_ep ^= 1u;
                uint32_t my_dst = sb + wid_u * SM_STG;
                tma_issue_elect_2d(fb_b + wid_u * 8, SM_STG,
                                   my_dst,        &tmA, (uint32_t)(my_kt * 64), c_ya,
                                   my_dst + SM_A, &tmB, (uint32_t)(my_bn * 256));
                my_kt += 3;
                if (my_kt >= nkt) { my_kt -= nkt; my_bn += gn_wave; }
            }

            // Mid-step `512`-cycle (`1,536` TC clock) L2 prefetch of `prev` trace word!
            uint32_t prev_mid = 0u;
            if ((kt & 1) == 1 && kt >= 32) {
                int sl = (kt >> 1) & 15;
                prev_mid = c_tr_l2_ptr[((size_t)blockIdx.x << 13) + (sl << 9) + tid];
            }

            // ks = 1 (`XOR 0x20u` swizzle flip, `0` address-recompute instructions!)
            PEARL_RUN_KS_V5(addrA0 ^ 0x20u, addrB0 ^ 0x20u);

            __syncwarp();
            mbar_arrive_elect(eb_b + st * 8);

            // End of 128-K turn (`2.0`-cyc/`LOP3` 4-way tree + zero-wait `prev_mid` XOR!)
            if ((kt & 1) == 1) {
                int sl = (kt >> 1) & 15;
                uint32_t xs = fold32_tree4(acc);
                c_tr_l2_ptr[((size_t)blockIdx.x << 13) + (sl << 9) + tid] = rotl32(prev_mid, 13) ^ xs;
            }
            if (++st == STAGES) st = 0;
        }

        uint32_t * const cta_tr = c_tr_l2_ptr + ((size_t)blockIdx.x << 13);
        uint32_t seed_regs[8], m_b3[16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) seed_regs[i] = __ldg(&a_noise_seed_ptr[i]);
        #pragma unroll
        for (int s = 0; s < 16; ++s) m_b3[s] = cta_tr[(s << 9) + tid];

        uint32_t jhash[8];
        blake3_compress_64b(seed_regs, m_b3, 0u, 27u, jhash);
        if (device_top64_le_bound(jhash[7], jhash[6])) {
            uint32_t t_rows = (uint32_t)(row_offset + bm * 192 + warp_m * 64 + (lane >> 2));
            uint32_t t_cols = (uint32_t)(bn * 256 + warp_n * 64 + ((lane & 3) << 1));
            record_winning_coords(c_win_ptr, pass_idx, t_rows, t_cols, jhash[7]);
        }
    }
#else
    (void)tmA; (void)tmB; (void)a_noise_seed_ptr;
    (void)gn_tot; (void)nkt; (void)row_offset; (void)runtime_gm; (void)pass_idx;
#endif
}

// ============================================================================
// Portable `cp.async.cg` `384t` `192x256` Fallback (`SM 8.0 / 8.6 / 8.9`)
//   Upgraded in v4.0 with `aE/aO` Double-Buffered `LDSM` + `fold32_tree4`!
// ============================================================================
__device__ __forceinline__ void cp_async_cg_16b(uint32_t dst_smem, const void *src_gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_smem), "l"(src_gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__global__ __launch_bounds__(384, 1)
void pearl_portable_384t_192x256_kernel(
    const int8_t * __restrict__ dA,
    const int8_t * __restrict__ dB,
    uint32_t * __restrict__ d_tr_l2,
    const uint32_t * __restrict__ a_noise_seed_ptr,
    WinBuffer * __restrict__ win_out,
    int M_mined, int N_mined, int K, uint32_t pass_idx)
{
    constexpr int SM_A = 192 * 64, SM_STG = (192 + 256) * 64;
    extern __shared__ __align__(128) uint8_t smem[];
    const uint32_t sb = smem_u32_ptr(smem);
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int warp_m = wid >> 2, warp_n = wid & 3;
    uint32_t * const cta_tr = d_tr_l2 + (size_t)blockIdx.x * (16 * 384);
    const int a_row_base = warp_m * 64 + (lane & 15), a_col16 = lane >> 4;
    const int b_row_base = warp_n * 64 + (((lane >> 4) << 3) | (lane & 7)), b_col16 = (lane >> 3) & 1;

    const int grid_m = M_mined / 192, grid_n = N_mined / 256, total_tiles = grid_m * grid_n, nkt = K / 64;

    auto issue_cp_stage = [&](int s, int bm, int bn, int kt) {
        uint32_t dst_a = sb + s * SM_STG, dst_b = dst_a + SM_A;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            int idx = tid + u * 384;
            int r = idx >> 2, c16 = idx & 3, swz = c16 ^ ((r >> 1) & 3);
            cp_async_cg_16b(dst_a + r * 64 + (swz << 4), dA + (size_t)(bm * 192 + r) * K + kt * 64 + (c16 << 4));
        }
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            int idx = tid + u * 384;
            int r = idx >> 2, c16 = idx & 3, swz = c16 ^ ((r >> 1) & 3);
            cp_async_cg_16b(dst_b + r * 64 + (swz << 4), dB + (size_t)(bn * 256 + r) * K + kt * 64 + (c16 << 4));
        }
        if (tid < 256) {
            int idx = tid + 768;
            int r = idx >> 2, c16 = idx & 3, swz = c16 ^ ((r >> 1) & 3);
            cp_async_cg_16b(dst_b + r * 64 + (swz << 4), dB + (size_t)(bn * 256 + r) * K + kt * 64 + (c16 << 4));
        }
        cp_async_commit();
    };

    for (int bid = blockIdx.x; bid < total_tiles; bid += gridDim.x) {
        int bm = bid % grid_m, bn = bid / grid_m;
        issue_cp_stage(0, bm, bn, 0);
        issue_cp_stage(1, bm, bn, 1);

        int32_t acc[4][8][4] = {0};

        #pragma unroll 1
        for (int kt = 0; kt < nkt; ++kt) {
            int st = kt % 3;
            if (kt + 2 < nkt) issue_cp_stage((kt + 2) % 3, bm, bn, kt + 2);
            if (kt + 2 < nkt) cp_async_wait<2>();
            else if (kt + 1 < nkt) cp_async_wait<1>();
            else cp_async_wait<0>();
            __syncthreads();

            uint32_t sta = sb + st * SM_STG, stb = sta + SM_A;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int cbase = ks * 2;
                uint32_t fB[4][4], aE0, aE1, aE2, aE3, aO0, aO1, aO2, aO3;
                int rA0 = a_row_base, swA0 = (cbase + a_col16) ^ ((rA0 >> 1) & 3);
                ldmatrix_x4(aE0, aE1, aE2, aE3, sta + rA0 * 64 + (swA0 << 4));
                #pragma unroll
                for (int ni2 = 0; ni2 < 4; ++ni2) {
                    int r = b_row_base + ni2 * 16, sw = (cbase + b_col16) ^ ((r >> 1) & 3);
                    ldmatrix_x4(fB[ni2][0], fB[ni2][1], fB[ni2][2], fB[ni2][3], stb + r * 64 + (sw << 4));
                }
                int rA1 = a_row_base + 16, swA1 = (cbase + a_col16) ^ ((rA1 >> 1) & 3);
                ldmatrix_x4(aO0, aO1, aO2, aO3, sta + rA1 * 64 + (swA1 << 4));

                #pragma unroll
                for (int ni2 = 0; ni2 < 4; ++ni2) {
                    imma_16832_s8(acc[0][ni2*2+0][0],acc[0][ni2*2+0][1],acc[0][ni2*2+0][2],acc[0][ni2*2+0][3], aE0,aE1,aE2,aE3, fB[ni2][0],fB[ni2][1]);
                    imma_16832_s8(acc[0][ni2*2+1][0],acc[0][ni2*2+1][1],acc[0][ni2*2+1][2],acc[0][ni2*2+1][3], aE0,aE1,aE2,aE3, fB[ni2][2],fB[ni2][3]);
                }
                int rA2 = a_row_base + 32, swA2 = (cbase + a_col16) ^ ((rA2 >> 1) & 3);
                ldmatrix_x4_reuse(aE0, aE1, aE2, aE3, sta + rA2 * 64 + (swA2 << 4));

                #pragma unroll
                for (int ni2 = 0; ni2 < 4; ++ni2) {
                    imma_16832_s8(acc[1][ni2*2+0][0],acc[1][ni2*2+0][1],acc[1][ni2*2+0][2],acc[1][ni2*2+0][3], aO0,aO1,aO2,aO3, fB[ni2][0],fB[ni2][1]);
                    imma_16832_s8(acc[1][ni2*2+1][0],acc[1][ni2*2+1][1],acc[1][ni2*2+1][2],acc[1][ni2*2+1][3], aO0,aO1,aO2,aO3, fB[ni2][2],fB[ni2][3]);
                }
                int rA3 = a_row_base + 48, swA3 = (cbase + a_col16) ^ ((rA3 >> 1) & 3);
                ldmatrix_x4_reuse(aO0, aO1, aO2, aO3, sta + rA3 * 64 + (swA3 << 4));

                #pragma unroll
                for (int ni2 = 0; ni2 < 4; ++ni2) {
                    imma_16832_s8(acc[2][ni2*2+0][0],acc[2][ni2*2+0][1],acc[2][ni2*2+0][2],acc[2][ni2*2+0][3], aE0,aE1,aE2,aE3, fB[ni2][0],fB[ni2][1]);
                    imma_16832_s8(acc[2][ni2*2+1][0],acc[2][ni2*2+1][1],acc[2][ni2*2+1][2],acc[2][ni2*2+1][3], aE0,aE1,aE2,aE3, fB[ni2][2],fB[ni2][3]);
                }
                #pragma unroll
                for (int ni2 = 0; ni2 < 4; ++ni2) {
                    imma_16832_s8(acc[3][ni2*2+0][0],acc[3][ni2*2+0][1],acc[3][ni2*2+0][2],acc[3][ni2*2+0][3], aO0,aO1,aO2,aO3, fB[ni2][0],fB[ni2][1]);
                    imma_16832_s8(acc[3][ni2*2+1][0],acc[3][ni2*2+1][1],acc[3][ni2*2+1][2],acc[3][ni2*2+1][3], aO0,aO1,aO2,aO3, fB[ni2][2],fB[ni2][3]);
                }
            }
            if ((kt & 1) == 1) {
                int sl = (kt >> 1) & 15;
                uint32_t prev = (kt >= 32) ? cta_tr[sl * 384 + tid] : 0u;
                uint32_t xs = fold32_tree4(acc);
                cta_tr[sl * 384 + tid] = rotl32(prev, 13) ^ xs;
            }
            __syncthreads();
        }

        uint32_t seed_regs[8], m_b3[16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) seed_regs[i] = __ldg(&a_noise_seed_ptr[i]);
        #pragma unroll
        for (int s = 0; s < 16; ++s) m_b3[s] = cta_tr[s * 384 + tid];

        uint32_t jhash[8];
        blake3_compress_64b(seed_regs, m_b3, 0u, 27u, jhash);
        if (device_top64_le_bound(jhash[7], jhash[6])) {
            uint32_t t_rows = (uint32_t)(bm * 192 + warp_m * 64 + (lane >> 2));
            uint32_t t_cols = (uint32_t)(bn * 256 + warp_n * 64 + ((lane & 3) << 1));
            record_winning_coords(win_out, pass_idx, t_rows, t_cols, jhash[7]);
        }
        __syncthreads();
    }
}

static CUtensorMap make_tmap_2d(const void *ptr, int rows, int cols_k, int box_rows, int box_k) {
    CUtensorMap tmap{};
    uint64_t gDim[2]    = {(uint64_t)cols_k, (uint64_t)rows};
    uint64_t gStride[1] = {(uint64_t)cols_k};
    uint32_t boxDim[2]  = {(uint32_t)box_k, (uint32_t)box_rows};
    uint32_t eStride[2] = {1u, 1u};
    CHECK_CU(cuTensorMapEncodeTiled(&tmap, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(ptr),
                                    gDim, gStride, boxDim, eStride,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return tmap;
}

struct MinerOptions {
    std::string pool_host = "auto"; // "auto" probes all 17 peryn.ai global relays & picks lowest RTT!
    int pool_port = 3333;
    std::string wallet = "";
    std::string worker = "apex_v5";
    std::string password = "x";
    int device_id = 0;
    int M = 768;        // Default MAX-APEX v5.0 (`4 * 192` -> auto-tuned to exact SM divisor on 170-SM 5090, 84-SM 5080, 48-SM GB10)
    int N = 138240;     // Mined cols (`540 * 256`, wave-aligned automatically unless --n is set)
    int K = 24576;      // Common dim (`192` turns -> minimal BLAKE3 epilogue overhead)
    int group_m = 4;    // L2 `B`-sharing group factor (auto-selected exact divisor of sm_count unless --gm is set)
    bool user_set_m = false;
    bool user_set_n = false;
    bool user_set_gm = false;
    int burst_passes = 0; // `0` = auto-tune ~145 ms burst window
    bool eco_mode = false;
    bool sweet_mode = false;
    bool balanced_mode = false;
    bool turbo_mode = false;
    bool benchmark_only = false;
    double bench_seconds = 0.0;
    std::string export_share_path = "";
    uint64_t target_shares = 0;
    double max_seconds = 0.0;
};

static MinerOptions parse_args(int argc, char **argv) {
    MinerOptions opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--pool" || a == "-o") {
            std::string hp = next();
            size_t col = hp.rfind(':');
            if (col != std::string::npos) {
                opt.pool_host = hp.substr(0, col);
                opt.pool_port = std::stoi(hp.substr(col + 1));
            } else {
                opt.pool_host = hp;
            }
        } else if (a == "--wallet" || a == "-u") { opt.wallet = next(); }
        else if (a == "--worker" || a == "-w")   { opt.worker = next(); }
        else if (a == "--pass" || a == "-p")     { opt.password = next(); }
        else if (a == "--device" || a == "-d")   { opt.device_id = std::stoi(next()); }
        else if (a == "--eco") {
            opt.eco_mode = true;
            opt.M = 3456; opt.N = 10240; opt.K = 2048; opt.group_m = 18;
        } else if (a == "--sweet") {
            opt.sweet_mode = true;
            opt.M = 2304; opt.N = 122880; opt.K = 8192; opt.group_m = 12;
        } else if (a == "--balanced") {
            opt.balanced_mode = true;
            opt.M = 1728; opt.N = 184320; opt.K = 10240; opt.group_m = 9;
        } else if (a == "--turbo") {
            opt.turbo_mode = true;
            opt.M = 576; opt.N = 122880; opt.K = 32768; opt.group_m = 3;
        } else if (a == "--m")                   { opt.M = std::stoi(next()); opt.user_set_m = true; }
        else if (a == "--n")                     { opt.N = std::stoi(next()); opt.user_set_n = true; }
        else if (a == "--k")                     { opt.K = std::stoi(next()); }
        else if (a == "--gm")                    { opt.group_m = std::stoi(next()); opt.user_set_gm = true; }
        else if (a == "--burst")                 { opt.burst_passes = std::stoi(next()); }
        else if (a == "--benchmark")             { opt.benchmark_only = true; }
        else if (a == "--bench-seconds")         { opt.benchmark_only = true; opt.bench_seconds = std::stod(next()); }
        else if (a == "--export-share")          { opt.benchmark_only = true; opt.export_share_path = next(); }
        else if (a == "--target-shares")         { opt.target_shares = std::stoull(next()); }
        else if (a == "--max-seconds")           { opt.max_seconds = std::stod(next()); }
        else if (a == "--help" || a == "-h") {
            std::printf("Usage: %s [--pool auto|host:port] [--wallet addr] [--worker name] [--device ID] [--turbo | --balanced | --sweet | --eco] [--m 768] [--n 138240] [--k 24576] [--gm 4] [--burst N] [--benchmark] [--bench-seconds S] [--export-share out.json] [--target-shares N] [--max-seconds S]\n", argv[0]);
            std::exit(0);
        }
    }
    return opt;
}

static void encode_nonce8_from_pass(uint64_t session_salt64, uint32_t pass_idx, int8_t out_nb[8]) {
    uint64_t mixed = session_salt64 + (uint64_t)pass_idx;
    for (int i = 0; i < 8; ++i) {
        out_nb[i] = static_cast<int8_t>(((mixed >> (i * 6)) & 0x3Fu) - 16);
    }
}

struct TmaGeometry {
    int group_m = 4;
    int active_ctas = 36;
    int gn_wave = 9;
    int M = 768;
    int N = 138240;
    int M_slab = 768;
    int num_slabs = 1;
    bool adjusted_gm = false;
    bool adjusted_m = false;
    bool adjusted_n = false;
};

// Optimal SM-divisor geometry selector for TMA GPUs (SM 9.0 / 10.0 / 12.0 / 12.1 GB10):
// Eliminates SM stranding on non-36-multiple GPUs (e.g. 170-SM RTX 5090 -> GM=5/10/17 = 170/170 SMs
// instead of 162/170; 84-SM RTX 5080 -> GM=4/7/12 = 84/84 SMs; 48-SM GB10 -> GM=4/8/12/16 = 48/48 SMs).
static TmaGeometry resolve_tma_geometry(
    const MinerOptions &opt,
    int sm_count,
    size_t l2_bytes,
    size_t vram_bytes)
{
    TmaGeometry g;
    g.M = opt.M;
    g.N = opt.N;
    g.group_m = opt.group_m;

    const int desired_gm = std::max(1, opt.group_m);
    const int orig_m_tiles = opt.M / 192;
    const size_t tr_full_bytes = static_cast<size_t>(sm_count) * 16ULL * 512ULL * sizeof(uint32_t);
    const size_t l2_cap = (l2_bytes > 0)
        ? std::max<size_t>(static_cast<size_t>(l2_bytes * 0.85), 16ULL << 20)
        : (32ULL << 20);

    auto fits_l2 = [&](int cand_gm) -> bool {
        size_t a_slab = static_cast<size_t>(cand_gm) * 192ULL * static_cast<size_t>(opt.K);
        return (a_slab + tr_full_bytes) <= l2_cap;
    };

    if (opt.user_set_gm) {
        if (orig_m_tiles % g.group_m != 0 || g.group_m > sm_count) {
            int best = 1;
            for (int d = 1; d <= std::min(orig_m_tiles, sm_count); ++d) {
                if (orig_m_tiles % d == 0 && sm_count % d == 0) best = d;
            }
            if (best == 1) {
                for (int d = 1; d <= std::min(orig_m_tiles, sm_count); ++d) {
                    if (orig_m_tiles % d == 0) best = d;
                }
            }
            g.group_m = best;
            g.adjusted_gm = true;
        }
    } else {
        const int max_cand = opt.user_set_m ? std::min(orig_m_tiles, sm_count) : std::min(sm_count, 32);
        int best_exact_l2 = -1;
        int best_exact_any = -1;
        auto better_gm = [&](int a, int b) -> bool {
            if (b < 0) return true;
            int da = std::abs(a - desired_gm);
            int db = std::abs(b - desired_gm);
            if (da != db) return da < db;
            return a > b;
        };

        for (int d = 2; d <= max_cand; ++d) {
            if (sm_count % d != 0) continue;
            if (opt.user_set_m && (orig_m_tiles % d != 0)) continue;
            if (fits_l2(d) && better_gm(d, best_exact_l2)) best_exact_l2 = d;
            if (better_gm(d, best_exact_any)) best_exact_any = d;
        }

        int chosen = (best_exact_l2 > 0) ? best_exact_l2 : best_exact_any;
        if (chosen < 0) {
            int best_ctas = 0, best_d = 1;
            for (int d = 1; d <= max_cand; ++d) {
                if (opt.user_set_m && (orig_m_tiles % d != 0)) continue;
                int ctas = (sm_count / d) * d;
                if (ctas > best_ctas || (ctas == best_ctas && better_gm(d, best_d))) {
                    best_ctas = ctas;
                    best_d = d;
                }
            }
            chosen = best_d;
        }
        if (chosen != g.group_m) {
            g.group_m = chosen;
            g.adjusted_gm = true;
        }
    }

    const int slab_rows = g.group_m * 192;
    if (!opt.user_set_m && (g.M % slab_rows != 0 || g.adjusted_gm)) {
        g.M = slab_rows;
        g.adjusted_m = (g.M != opt.M);
    } else if (g.M % slab_rows != 0) {
        int mt = g.M / 192;
        int best = 1;
        for (int d = 1; d <= std::min(mt, sm_count); ++d) {
            if (mt % d == 0 && sm_count % d == 0) best = d;
        }
        g.group_m = best;
        g.adjusted_gm = true;
    }

    g.M_slab = g.group_m * 192;
    g.num_slabs = g.M / g.M_slab;
    g.active_ctas = std::max(g.group_m, (sm_count / g.group_m) * g.group_m);
    g.gn_wave = g.active_ctas / g.group_m;

    if (!opt.user_set_n && g.gn_wave > 0) {
        int gn_tot = g.N / 256;
        if (gn_tot % g.gn_wave != 0) {
            int waves = std::max(1, (gn_tot + g.gn_wave / 2) / g.gn_wave);
            int cand_n = waves * g.gn_wave * 256;
            size_t cand_bt = static_cast<size_t>(cand_n) * static_cast<size_t>(opt.K);
            size_t max_bt = (vram_bytes > 0) ? static_cast<size_t>(vram_bytes * 0.65) : (4ULL << 30);
            while (waves > 1 && cand_bt > max_bt) {
                --waves;
                cand_n = waves * g.gn_wave * 256;
                cand_bt = static_cast<size_t>(cand_n) * static_cast<size_t>(opt.K);
            }
            if (cand_n >= 256 && cand_n != g.N) {
                g.N = cand_n;
                g.adjusted_n = true;
            }
        }
    }
    return g;
}

int main(int argc, char **argv) {
    std::signal(SIGINT, sigint_handler);
    std::signal(SIGTERM, sigint_handler);

    MinerOptions opt = parse_args(argc, argv);
    if (opt.M <= 0 || opt.N <= 0 || opt.group_m <= 0 ||
        opt.M % 192 != 0 || opt.N % 256 != 0 || opt.K % 2048 != 0 || opt.K > 65536)
    {
        std::fprintf(stderr, "Invalid shape (%d x %d x %d, gm=%d): M must be multiple of 192, N multiple of 256, K multiple of 2048 (<= 65536).\n",
                     opt.M, opt.N, opt.K, opt.group_m);
        return 1;
    }

    int device_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&device_count));
    if (opt.device_id < 0 || opt.device_id >= device_count) {
        std::fprintf(stderr, "[CUDA Error] Invalid --device %d (available CUDA devices: %d).\n", opt.device_id, device_count);
        return 1;
    }

    CHECK_CUDA(cudaSetDevice(opt.device_id));
    CHECK_CUDA(cudaFree(0));

    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, opt.device_id));
    const bool use_tma = (prop.major >= 9); // Covers Hopper SM 9.0, B200 SM 10.0, RTX 50 SM 12.0, GB10 SM 12.1

    int active_ctas = prop.multiProcessorCount;
    int M_slab = opt.M;
    int num_slabs = 1;
    int gn_wave = 1;
    if (use_tma) {
        TmaGeometry geom = resolve_tma_geometry(
            opt, prop.multiProcessorCount,
            static_cast<size_t>(prop.l2CacheSize),
            static_cast<size_t>(prop.totalGlobalMem));
        opt.group_m = geom.group_m;
        opt.M       = geom.M;
        opt.N       = geom.N;
        active_ctas = geom.active_ctas;
        M_slab      = geom.M_slab;
        num_slabs   = geom.num_slabs;
        gn_wave     = geom.gn_wave;
    }

    bool nvml_inited = (nvmlInit_v2() == NVML_SUCCESS);
    nvmlDevice_t nvml_dev{};
    bool has_nvml = false;
    if (nvml_inited) {
        char pci_bus_id[64] = {0};
        if (cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), opt.device_id) == cudaSuccess) {
            has_nvml = (nvmlDeviceGetHandleByPciBusId_v2(pci_bus_id, &nvml_dev) == NVML_SUCCESS);
        }
        if (!has_nvml) {
            has_nvml = (nvmlDeviceGetHandleByIndex_v2(opt.device_id, &nvml_dev) == NVML_SUCCESS);
        }
    }

    int base_clk_khz = 0;
    double fallback_sm_mhz = 2490.0;
    if (cudaDeviceGetAttribute(&base_clk_khz, cudaDevAttrClockRate, opt.device_id) == cudaSuccess && base_clk_khz > 200000) {
        fallback_sm_mhz = base_clk_khz / 1000.0;
    }

    const double macs_per_sm_clk = (prop.major == 9 || prop.major == 10) ? 2048.0 : 1024.0;
    const int M_committed = opt.M + 2; // Nonce sits in unmined row `opt.M` -> 100% of mined rows are pure `+64`!
    const uint32_t nonce_leaf_idx = static_cast<uint32_t>((size_t)opt.M * (opt.K / 1024));
    const double th_per_pass = ((double)opt.M * opt.N * opt.K) / 1e12;

    if (opt.burst_passes <= 0) {
        opt.burst_passes = std::max(4, std::min(256, static_cast<int>(12.5 / th_per_pass + 0.5)));
    }

    const char *profile_tag = opt.eco_mode ? "ECO Zero-DRAM L2" : (opt.sweet_mode ? "SWEET Low-Bus/198KB-Proof" : (opt.balanced_mode ? "BALANCED 247KB-Proof" : (opt.turbo_mode ? "TURBO" : "MAX-APEX v5.1")));
    const double sm_util_pct = (100.0 * active_ctas) / std::max(1, prop.multiProcessorCount);
    std::printf("============================================================================================================\n");
    std::printf("  PEARL APEX MINER v5.1 (Peryn.ai Edition | %s) | 0.0%% Dev Fee | 384t Uniform-TMA + L2-CoPin [%s]\n", PEARL_HOST_ARCH, profile_tag);
    std::printf("============================================================================================================\n");
    std::printf("  GPU Device   : [%d] %s (SM %d.%d, %d SMs, %.1f MB L2, %.1f GB VRAM, %s)\n",
                opt.device_id, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.l2CacheSize / (1024.0 * 1024.0), prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
                use_tma ? "TMA-v5" : "Portable-cp.async");
    std::printf("  Matrix Shape : M=%d (committed %d) x N=%d x K=%d (%.4f TH/pass | GM=%d | CTAs=%d/%d [%.1f%%] Wave=%d | Burst=%d)\n",
                opt.M, M_committed, opt.N, opt.K, th_per_pass, opt.group_m, active_ctas, prop.multiProcessorCount, sm_util_pct, gn_wave, opt.burst_passes);
    std::printf("  Sub-Tile Pat : 384t 192x256 (h=8 `[(8,8),(64,1),(64,1)]`, w=16 `[(1,2),(8,8),(64,1)]`, `[+1..+127]` SWAR)\n");
    if (!opt.benchmark_only) {
        std::printf("  Pool Mode    : %s | Wallet: %s.%s\n",
                    (opt.pool_host == "auto" ? "Peryn.ai Global Auto-Latency Selector (17 Relays)" : (opt.pool_host + ":" + std::to_string(opt.pool_port)).c_str()),
                    opt.wallet.c_str(), opt.worker.c_str());
    }
    std::printf("============================================================================================================\n");
    std::fflush(stdout);

    // Unique 64-bit session nonce salt so multi-GPU fleets search 100% disjoint spaces
    std::random_device rd;
    uint64_t session_salt64 = ((uint64_t)rd() << 32) ^ (uint64_t)rd() ^
        (uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() ^
        ((uint64_t)opt.device_id * 0x9e3779b97f4a7c15ULL);
    for (char c : opt.worker) session_salt64 = (session_salt64 * 131ULL) ^ (uint8_t)c;

    const size_t bytes_A      = (size_t)(use_tma ? M_slab : opt.M) * opt.K;
    const size_t bytes_BT     = (size_t)opt.N * opt.K;
    const size_t bt_aligned   = (bytes_BT + 4095ULL) & ~4095ULL;
    const size_t bytes_tr     = (size_t)active_ctas * 16 * 512 * sizeof(uint32_t);
    const size_t tr_aligned   = (bytes_tr + 4095ULL) & ~4095ULL;
    int8_t   *d_arena = nullptr, *dA_tilde = nullptr, *dBT_tilde = nullptr, *d_win_nonce8 = nullptr;
    uint8_t  *d_sib_mode = nullptr;
    uint16_t *d_fsa = nullptr, *d_fsb = nullptr;
    uint32_t *d_jk = nullptr, *d_bseed = nullptr, *d_aseeds = nullptr, *d_sibs = nullptr, *d_tr_l2 = nullptr;
    WinBuffer *d_win = nullptr;

    // Co-allocate `[dBT_tilde | d_tr_l2 | dA_tilde]` so `[d_tr_l2 + dA_tilde]` is contiguously pinned in Persisting L2!
    CHECK_CUDA(cudaMalloc(&d_arena, bt_aligned + tr_aligned + bytes_A));
    dBT_tilde = d_arena;
    d_tr_l2   = reinterpret_cast<uint32_t*>(d_arena + bt_aligned);
    dA_tilde  = d_arena + bt_aligned + tr_aligned;
    CHECK_CUDA(cudaMalloc(&d_fsa, (size_t)opt.K * 2));
    CHECK_CUDA(cudaMalloc(&d_fsb, (size_t)opt.K * 2));
    CHECK_CUDA(cudaMalloc(&d_jk, 32));
    CHECK_CUDA(cudaMalloc(&d_bseed, 32));
    CHECK_CUDA(cudaMalloc(&d_aseeds, 256 * 32));
    CHECK_CUDA(cudaMalloc(&d_win_nonce8, 8));
    CHECK_CUDA(cudaMalloc(&d_sibs, 32 * 32));
    CHECK_CUDA(cudaMalloc(&d_sib_mode, 32));
    CHECK_CUDA(cudaMalloc(&d_win, sizeof(WinBuffer)));

    CHECK_CUDA(cudaMemcpyToSymbol(c_tr_l2_ptr, &d_tr_l2, sizeof(void*)));
    CHECK_CUDA(cudaMemcpyToSymbol(c_win_ptr,   &d_win,   sizeof(void*)));

    cudaStream_t s_mine;
    CHECK_CUDA(cudaStreamCreate(&s_mine));

    if (prop.persistingL2CacheMaxSize > 0) {
        const bool pin_bt = (bytes_BT <= (size_t)prop.persistingL2CacheMaxSize && bytes_BT >= bytes_A);
        void  *pin_ptr    = pin_bt ? (void*)dBT_tilde : (void*)d_tr_l2;
        size_t want_bytes = pin_bt ? (bt_aligned + tr_aligned) : (tr_aligned + bytes_A);
        size_t max_win    = (prop.accessPolicyMaxWindowSize > 0)
            ? static_cast<size_t>(prop.accessPolicyMaxWindowSize)
            : static_cast<size_t>(prop.persistingL2CacheMaxSize);
        size_t pin_bytes  = std::min<size_t>(std::min<size_t>(prop.persistingL2CacheMaxSize, max_win), want_bytes);
        if (pin_bytes > 0) {
            cudaError_t l2_rc = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin_bytes);
            if (l2_rc == cudaSuccess) {
                cudaStreamAttrValue attr{};
                attr.accessPolicyWindow.base_ptr  = pin_ptr;
                attr.accessPolicyWindow.num_bytes = pin_bytes;
                attr.accessPolicyWindow.hitRatio  = 1.0f;
                attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
                attr.accessPolicyWindow.missProp  = pin_bt ? cudaAccessPropertyNormal : cudaAccessPropertyStreaming;
                l2_rc = cudaStreamSetAttribute(s_mine, cudaStreamAttributeAccessPolicyWindow, &attr);
            }
            if (l2_rc != cudaSuccess) {
                std::fprintf(stderr, "[L2Pin] Non-fatal: persisting L2 window unavailable (%s); continuing normally.\n",
                             cudaGetErrorString(l2_rc));
                cudaGetLastError();
            }
        }
    }

    GpuConst64MerkleTree tree_A, tree_BT;
    tree_A.allocate(M_committed, opt.K);
    tree_BT.allocate(opt.N, opt.K);

    constexpr int SMEM_V5 = 3 * ((192 + 256) * 64) + 128; // `86,144 Bytes` (`<= 101,376 B`)
    if (use_tma) {
        CHECK_CUDA(cudaFuncSetAttribute(pearl_tma_384t_192x256_v5_kernel<0,  0>,  cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_V5));
        // 36-SM (RTX 5060 Ti)
        CHECK_CUDA(cudaFuncSetAttribute(pearl_tma_384t_192x256_v5_kernel<3,  12>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_V5));
        CHECK_CUDA(cudaFuncSetAttribute(pearl_tma_384t_192x256_v5_kernel<4,  9>,  cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_V5));
        CHECK_CUDA(cudaFuncSetAttribute(pearl_tma_384t_192x256_v5_kernel<6,  6>,  cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_V5));
        CHECK_CUDA(cudaFuncSetAttribute(pearl_tma_384t_192x256_v5_kernel<9,  4>,  cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_V5));
        CHECK_CUDA(cudaFuncSetAttribute(pearl_tma_384t_192x256_v5_kernel<12, 3>,  cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_V5));
        CHECK_CUDA(cudaFuncSetAttribute(pearl_tma_384t_192x256_v5_kernel<18, 2>,  cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_V5));
        // 48-SM (NVIDIA GB10 SM 12.1 / RTX 5070)
        CHECK_CUDA(cudaFuncSetAttribute(pearl_tma_384t_192x256_v5_kernel<4,  12>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_V5));
        CHECK_CUDA(cudaFuncSetAttribute(pearl_tma_384t_192x256_v5_kernel<8,  6>,  cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_V5));
        CHECK_CUDA(cudaFuncSetAttribute(pearl_tma_384t_192x256_v5_kernel<12, 4>,  cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_V5));
        // 84-SM (RTX 5080)
        CHECK_CUDA(cudaFuncSetAttribute(pearl_tma_384t_192x256_v5_kernel<4,  21>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_V5));
        CHECK_CUDA(cudaFuncSetAttribute(pearl_tma_384t_192x256_v5_kernel<7,  12>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_V5));
        // 170-SM (RTX 5090)
        CHECK_CUDA(cudaFuncSetAttribute(pearl_tma_384t_192x256_v5_kernel<5,  34>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_V5));
        CHECK_CUDA(cudaFuncSetAttribute(pearl_tma_384t_192x256_v5_kernel<10, 17>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_V5));
        CHECK_CUDA(cudaFuncSetAttribute(pearl_tma_384t_192x256_v5_kernel<17, 10>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_V5));
    } else {
        CHECK_CUDA(cudaFuncSetAttribute(pearl_portable_384t_192x256_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_V5));
    }

    CUtensorMap tmapA{}, tmapBT{};
    if (use_tma) {
        tmapA  = make_tmap_2d(dA_tilde,  M_slab, opt.K, 192, 64);
        tmapBT = make_tmap_2d(dBT_tilde, opt.N,  opt.K, 256, 64);
    }

    const int perturb_gy = std::max(1, opt.K / 1024);
    auto launch_perturb_and_gemm_pass = [&](const uint32_t *seed_ptr, uint32_t p_idx, cudaStream_t strm) {
        gen_fs_perm_only_kernel<false><<<(opt.K / 8 + 255) / 256, 256, 0, strm>>>(seed_ptr, d_fsa, opt.K);
        if (use_tma) {
            const int gn_tot = opt.N / 256, nkt = opt.K / 64;
            for (int sl = 0; sl < num_slabs; ++sl) {
                const int roff = sl * M_slab;
                fused_gen16_prmt_v4_kernel<false><<<dim3((M_slab + 15) / 16, perturb_gy), 512, 0, strm>>>(
                    seed_ptr, d_fsa, dA_tilde, roff, M_slab, opt.K);
                if      (active_ctas == 36  && opt.group_m == 3)  pearl_tma_384t_192x256_v5_kernel<3,  12><<<36,  384, SMEM_V5, strm>>>(tmapA, tmapBT, seed_ptr, gn_tot, nkt, roff, 3,  p_idx);
                else if (active_ctas == 36  && opt.group_m == 4)  pearl_tma_384t_192x256_v5_kernel<4,  9> <<<36,  384, SMEM_V5, strm>>>(tmapA, tmapBT, seed_ptr, gn_tot, nkt, roff, 4,  p_idx);
                else if (active_ctas == 36  && opt.group_m == 6)  pearl_tma_384t_192x256_v5_kernel<6,  6> <<<36,  384, SMEM_V5, strm>>>(tmapA, tmapBT, seed_ptr, gn_tot, nkt, roff, 6,  p_idx);
                else if (active_ctas == 36  && opt.group_m == 9)  pearl_tma_384t_192x256_v5_kernel<9,  4> <<<36,  384, SMEM_V5, strm>>>(tmapA, tmapBT, seed_ptr, gn_tot, nkt, roff, 9,  p_idx);
                else if (active_ctas == 36  && opt.group_m == 12) pearl_tma_384t_192x256_v5_kernel<12, 3> <<<36,  384, SMEM_V5, strm>>>(tmapA, tmapBT, seed_ptr, gn_tot, nkt, roff, 12, p_idx);
                else if (active_ctas == 36  && opt.group_m == 18) pearl_tma_384t_192x256_v5_kernel<18, 2> <<<36,  384, SMEM_V5, strm>>>(tmapA, tmapBT, seed_ptr, gn_tot, nkt, roff, 18, p_idx);
                else if (active_ctas == 48  && opt.group_m == 4)  pearl_tma_384t_192x256_v5_kernel<4,  12><<<48,  384, SMEM_V5, strm>>>(tmapA, tmapBT, seed_ptr, gn_tot, nkt, roff, 4,  p_idx);
                else if (active_ctas == 48  && opt.group_m == 8)  pearl_tma_384t_192x256_v5_kernel<8,  6> <<<48,  384, SMEM_V5, strm>>>(tmapA, tmapBT, seed_ptr, gn_tot, nkt, roff, 8,  p_idx);
                else if (active_ctas == 48  && opt.group_m == 12) pearl_tma_384t_192x256_v5_kernel<12, 4> <<<48,  384, SMEM_V5, strm>>>(tmapA, tmapBT, seed_ptr, gn_tot, nkt, roff, 12, p_idx);
                else if (active_ctas == 84  && opt.group_m == 4)  pearl_tma_384t_192x256_v5_kernel<4,  21><<<84,  384, SMEM_V5, strm>>>(tmapA, tmapBT, seed_ptr, gn_tot, nkt, roff, 4,  p_idx);
                else if (active_ctas == 84  && opt.group_m == 7)  pearl_tma_384t_192x256_v5_kernel<7,  12><<<84,  384, SMEM_V5, strm>>>(tmapA, tmapBT, seed_ptr, gn_tot, nkt, roff, 7,  p_idx);
                else if (active_ctas == 170 && opt.group_m == 5)  pearl_tma_384t_192x256_v5_kernel<5,  34><<<170, 384, SMEM_V5, strm>>>(tmapA, tmapBT, seed_ptr, gn_tot, nkt, roff, 5,  p_idx);
                else if (active_ctas == 170 && opt.group_m == 10) pearl_tma_384t_192x256_v5_kernel<10, 17><<<170, 384, SMEM_V5, strm>>>(tmapA, tmapBT, seed_ptr, gn_tot, nkt, roff, 10, p_idx);
                else if (active_ctas == 170 && opt.group_m == 17) pearl_tma_384t_192x256_v5_kernel<17, 10><<<170, 384, SMEM_V5, strm>>>(tmapA, tmapBT, seed_ptr, gn_tot, nkt, roff, 17, p_idx);
                else                                              pearl_tma_384t_192x256_v5_kernel<0,  0> <<<active_ctas, 384, SMEM_V5, strm>>>(tmapA, tmapBT, seed_ptr, gn_tot, nkt, roff, opt.group_m, p_idx);
            }
        } else {
            fused_gen16_prmt_v4_kernel<false><<<dim3((opt.M + 15) / 16, perturb_gy), 512, 0, strm>>>(seed_ptr, d_fsa, dA_tilde, 0, opt.M, opt.K);
            pearl_portable_384t_192x256_kernel<<<active_ctas, 384, SMEM_V5, strm>>>(dA_tilde, dBT_tilde, d_tr_l2, seed_ptr, d_win, opt.M, opt.N, opt.K, p_idx);
        }
    };

    // MiningConfiguration for `192x256` (`h=8, w=16`):
    //   `rows_pattern = [(8, 8), (64, 1), (64, 1)]`
    //   `cols_pattern = [(1, 2), (8, 8), (64, 1)]`
    const pearl::DimStrideLen pat_a_shape[3] = {{8, 8}, {64, 1}, {64, 1}};
    const pearl::DimStrideLen pat_b_shape[3] = {{1, 2}, {8, 8},  {64, 1}};
    const auto cfg_bytes = pearl::build_mining_config_bytes(
        opt.K, 128, pearl::encode_periodic_pattern(pat_a_shape), pearl::encode_periodic_pattern(pat_b_shape));
    const uint64_t penalty_factor = (8ULL * 16ULL) * (opt.K / 128ULL) * 128ULL; // h * w * K = 128 * K

    // Helper: Reconstruct, CPU-Self-Audit, and Serialize `PlainProof` for a Winning Share!
    auto build_and_audit_share = [&](
        const WinRecord &rec,
        const std::array<uint8_t, 32> &b_noise_seed,
        const std::array<uint32_t, 8> &pool_bound_le,
        const std::vector<std::vector<uint8_t>> &bt_layers_host,
        std::string &out_proof_b64,
        double &out_ms) -> bool
    {
        auto t0 = std::chrono::steady_clock::now();
        int8_t win_nonce[8];
        encode_nonce8_from_pass(session_salt64, rec.win_pass, win_nonce);
        CHECK_CUDA(cudaMemcpy(d_win_nonce8, win_nonce, 8, cudaMemcpyHostToDevice));

        tree_A.build_on_gpu(d_jk, nonce_leaf_idx, d_win_nonce8);
        auto a_layers_host = tree_A.copy_all_layers_to_host();

        const uint8_t *raw_hash_a_win = a_layers_host.back().data();
        auto hash_a_win = pearl::bind_root_v3(raw_hash_a_win, M_committed, pearl::SEED_SALT_A);
        uint8_t as_in[64];
        std::memcpy(as_in, b_noise_seed.data(), 32);
        std::memcpy(as_in + 32, hash_a_win.data(), 32);
        auto a_noise_seed_win = pearl::blake3_hash_small(as_in, 64);

        std::vector<size_t> a_rows(8), b_cols(16);
        for (int i = 0; i < 8; ++i) a_rows[i] = rec.win_t_rows + 8 * i;
        for (int p = 0; p < 8; ++p) {
            b_cols[2 * p + 0] = rec.win_t_cols + 8 * p + 0;
            b_cols[2 * p + 1] = rec.win_t_cols + 8 * p + 1;
        }

        // All mined rows `0 .. opt.M - 1` and cols `0 .. opt.N - 1` are 100% constant `+64` (`0x40`)!
        std::vector<int8_t> s_a_rows((size_t)8 * opt.K, 64);
        std::vector<int8_t> s_bt_cols((size_t)16 * opt.K, 64);

        bool audit_ok = pearl::cpu_self_audit_winning_subtile(
            s_a_rows, s_bt_cols, a_rows, b_cols, opt.K,
            a_noise_seed_win.data(), b_noise_seed.data(),
            nullptr, nullptr, pool_bound_le);
        if (!audit_ok) return false;

        auto req_leaves_a  = pearl::compute_required_leaves(M_committed, opt.K, a_rows);
        auto req_leaves_bt = pearl::compute_required_leaves(opt.N, opt.K, b_cols);
        std::vector<uint8_t> leaf_chunks_a(req_leaves_a.size() * 1024, 0x40u);
        std::vector<uint8_t> leaf_chunks_bt(req_leaves_bt.size() * 1024, 0x40u);

        std::vector<uint8_t> proof_raw;
        proof_raw.reserve((req_leaves_a.size() + req_leaves_bt.size()) * 1040 + 4096);
        pearl::append_u64_le(proof_raw, M_committed);
        pearl::append_u64_le(proof_raw, opt.N);
        pearl::append_u64_le(proof_raw, opt.K);
        pearl::append_u64_le(proof_raw, 128ULL);
        pearl::append_matrix_merkle_proof_sparse(proof_raw, M_committed, opt.K, req_leaves_a, leaf_chunks_a, a_layers_host, a_rows);
        pearl::append_matrix_merkle_proof_sparse(proof_raw, opt.N, opt.K, req_leaves_bt, leaf_chunks_bt, bt_layers_host, b_cols);
        proof_raw.push_back(0u); // moe = None

        out_proof_b64 = pearl::base64_encode(proof_raw.data(), proof_raw.size());
        out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[SelfAudit] PASSED 100%% bit-exact zk-pow verification & built %.1f KB PlainProof in %.2f ms (pass=%u, r=%u, c=%u, hash_msw=0x%08x)\n",
                    proof_raw.size() / 1024.0, out_ms, rec.win_pass, rec.win_t_rows, rec.win_t_cols, rec.win_hash_msw);
        std::fflush(stdout);
        return true;
    };

    // ========================================================================
    // Offline Benchmark + Optional Official Rust Verifier Share Export Mode
    //   Uses unthrottled CUDA-event ring (`0` `usleep` stalls!)
    // ========================================================================
    if (opt.benchmark_only) {
        pearl::StratumJob bench_job{
            "bench_job_v3",
            "000000206378209d14080aec50c141b4eda78fe1dd68eaffc5a3d32b4da2f0b212c76f8b21debd19695b29d1452c775fbe4f2f2dbac050c0c9308b5578e43b34647b14cb5e50d76a75606b17",
            !opt.export_share_path.empty()
                ? "00000000000fffff000000000000000000000000000000000000000000000000"
                : "00000000000001ff000000000000000000000000000000000000000000000000",
            146874, 2097152, 3, 1
        };
        auto hdr = pearl::hex_to_bytes(bench_job.header_hex);
        std::vector<uint8_t> jk_in = hdr;
        jk_in.insert(jk_in.end(), cfg_bytes.begin(), cfg_bytes.end());
        auto job_key = pearl::blake3_hash_small(jk_in.data(), jk_in.size());
        CHECK_CUDA(cudaMemcpy(d_jk, job_key.data(), 32, cudaMemcpyHostToDevice));

        tree_BT.build_on_gpu(d_jk, 0xFFFFFFFFu, nullptr, s_mine);
        tree_A.build_on_gpu(d_jk, nonce_leaf_idx, nullptr, s_mine);
        CHECK_CUDA(cudaStreamSynchronize(s_mine));
        uint8_t raw_hash_b[32];
        tree_BT.copy_root_to_host(raw_hash_b);

        std::vector<uint32_t> leaf_sibs; std::vector<uint8_t> sib_mode;
        tree_A.extract_leaf_spine_to_host(nonce_leaf_idx, leaf_sibs, sib_mode);
        CHECK_CUDA(cudaMemcpy(d_sibs, leaf_sibs.data(), leaf_sibs.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sib_mode, sib_mode.data(), sib_mode.size(), cudaMemcpyHostToDevice));

        auto hash_b = pearl::bind_root_v3(raw_hash_b, opt.N, pearl::SEED_SALT_B);
        uint8_t bs_in[64];
        std::memcpy(bs_in, job_key.data(), 32); std::memcpy(bs_in + 32, hash_b.data(), 32);
        auto b_noise_seed = pearl::blake3_hash_small(bs_in, 64);
        CHECK_CUDA(cudaMemcpy(d_bseed, b_noise_seed.data(), 32, cudaMemcpyHostToDevice));

        gen_fs_perm_only_kernel<true><<<(opt.K / 8 + 255) / 256, 256, 0, s_mine>>>(d_bseed, d_fsb, opt.K);
        fused_gen16_prmt_v4_kernel<true><<<dim3((opt.N + 15) / 16, perturb_gy), 512, 0, s_mine>>>(d_bseed, d_fsb, dBT_tilde, 0, opt.N, opt.K);

        auto bound_le = pearl::compute_pool_bound_u32_le(bench_job.target_hex, penalty_factor);
        CHECK_CUDA(cudaMemcpyToSymbol(c_pool_bound, bound_le.data(), 32));
        CHECK_CUDA(cudaMemsetAsync(d_win, 0, sizeof(WinBuffer), s_mine));
        CHECK_CUDA(cudaStreamSynchronize(s_mine));

        const int chunk_sz = std::max(2, std::min(64, static_cast<int>(12.0 / th_per_pass)));

        // Warmup to lock boost clock & thermal pipeline before timed measurement
        double warm_sec = (opt.bench_seconds > 0.0) ? 2.0 : 0.4;
        auto tw0 = std::chrono::steady_clock::now();
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count() < warm_sec) {
            batched_spine_and_seed_const64_kernel<<<1, 64, 0, s_mine>>>(
                nonce_leaf_idx, d_sibs, d_sib_mode, d_jk, d_bseed, d_aseeds, session_salt64,
                0, chunk_sz, M_committed, (int)sib_mode.size());
            for (int p = 0; p < chunk_sz; ++p) {
                launch_perturb_and_gemm_pass(d_aseeds + p * 8, p, s_mine);
            }
            CHECK_CUDA(cudaStreamSynchronize(s_mine));
        }

        CHECK_CUDA(cudaMemsetAsync(d_win, 0, sizeof(WinBuffer), s_mine));
        CHECK_CUDA(cudaStreamSynchronize(s_mine));

        double target_sec = (opt.bench_seconds > 0.0) ? opt.bench_seconds : 3.0;
        cudaEvent_t ev_start, ev_stop, ev_chunk;
        CHECK_CUDA(cudaEventCreate(&ev_start));
        CHECK_CUDA(cudaEventCreate(&ev_stop));
        CHECK_CUDA(cudaEventCreateWithFlags(&ev_chunk, cudaEventDisableTiming));

        uint64_t passes = 0;
        double sum_w = 0, sum_mhz = 0, sum_mb = 0;
        int nv_n = 0, chunk_idx = 0;
        unsigned int max_temp_c = 0;

        CHECK_CUDA(cudaEventRecord(ev_start, s_mine));
        auto t_wall0 = std::chrono::steady_clock::now();

        while (true) {
            uint32_t *chunk_seeds = d_aseeds + ((chunk_idx & 3) * 64) * 8;
            batched_spine_and_seed_const64_kernel<<<1, 64, 0, s_mine>>>(
                nonce_leaf_idx, d_sibs, d_sib_mode, d_jk, d_bseed, chunk_seeds, session_salt64,
                (uint32_t)passes, chunk_sz, M_committed, (int)sib_mode.size());
            for (int q = 0; q < chunk_sz; ++q) {
                launch_perturb_and_gemm_pass(chunk_seeds + q * 8, (uint32_t)passes + q, s_mine);
            }
            passes += chunk_sz;

            if (chunk_idx >= 1) {
                CHECK_CUDA(cudaEventSynchronize(ev_chunk));
                if (has_nvml) {
                    unsigned int mhz = 0, mw = 0, tc = 0;
                    nvmlUtilization_t ut{};
                    nvmlDeviceGetClockInfo(nvml_dev, NVML_CLOCK_SM, &mhz);
                    nvmlDeviceGetPowerUsage(nvml_dev, &mw);
                    nvmlDeviceGetTemperature(nvml_dev, NVML_TEMPERATURE_GPU, &tc);
                    nvmlDeviceGetUtilizationRates(nvml_dev, &ut);
                    if (chunk_idx >= 2 && mhz > 200) {
                        sum_w += mw / 1000.0;
                        sum_mhz += mhz;
                        sum_mb += ut.memory;
                        nv_n++;
                    }
                    if (tc > max_temp_c) max_temp_c = tc;
                }
            }
            CHECK_CUDA(cudaEventRecord(ev_chunk, s_mine));
            chunk_idx++;

            if (!opt.export_share_path.empty() && chunk_idx >= 2) {
                CHECK_CUDA(cudaStreamSynchronize(s_mine));
                uint32_t fc = 0;
                CHECK_CUDA(cudaMemcpy(&fc, &d_win->found_count, 4, cudaMemcpyDeviceToHost));
                if (fc > 0) break;
            }
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();
            if (el >= target_sec && chunk_idx >= 4) break;
        }

        CHECK_CUDA(cudaEventRecord(ev_stop, s_mine));
        CHECK_CUDA(cudaEventSynchronize(ev_stop));
        float elapsed_ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&elapsed_ms, ev_start, ev_stop));
        CHECK_CUDA(cudaEventDestroy(ev_chunk));
        CHECK_CUDA(cudaEventDestroy(ev_start));
        CHECK_CUDA(cudaEventDestroy(ev_stop));

        double sec = elapsed_ms * 1e-3;
        if (has_nvml && max_temp_c == 0) nvmlDeviceGetTemperature(nvml_dev, NVML_TEMPERATURE_GPU, &max_temp_c);
        double avg_mhz = (nv_n > 0) ? (sum_mhz / nv_n) : fallback_sm_mhz;
        double avg_w   = (nv_n > 0) ? (sum_w / nv_n)   : 0.0;
        double avg_mb  = (nv_n > 0) ? (sum_mb / nv_n)  : 0.0;

        double ths = ((double)passes * th_per_pass) / sec;
        double ceil_ths = (prop.multiProcessorCount * macs_per_sm_clk * avg_mhz * 1e6) / 1e12;
        std::printf("[Benchmark v5.1 %s GM=%d %dx%dx%d] %llu passes in %.2fs (%.3f ms/pass) | %.2f TH/s (%.2f TOPS) | eta_TC=%.2f%% @ %.0f MHz | %.1f W (%.3f TH/s/W) MemBus=%.1f%% %uC\n",
                    profile_tag, opt.group_m, opt.M, opt.N, opt.K,
                    (unsigned long long)passes, sec, elapsed_ms / passes,
                    ths, 2.0 * ths, (ths / ceil_ths) * 100.0, avg_mhz, avg_w, (avg_w > 1.0 ? ths / avg_w : 0.0), avg_mb, max_temp_c);

        if (!opt.export_share_path.empty()) {
            WinBuffer h_win{};
            CHECK_CUDA(cudaMemcpy(&h_win, d_win, sizeof(WinBuffer), cudaMemcpyDeviceToHost));
            if (h_win.found_count == 0) {
                std::fprintf(stderr, "[Export] No share found in benchmark window; re-run or raise target.\n");
                return 1;
            }
            auto bt_layers_host = tree_BT.copy_all_layers_to_host();
            std::string proof_b64; double pms = 0;
            if (!build_and_audit_share(h_win.records[0], b_noise_seed, bound_le, bt_layers_host, proof_b64, pms)) {
                std::fprintf(stderr, "[Export] ERROR: Self-audit failed!\n");
                return 1;
            }
            std::ofstream ofs(opt.export_share_path);
            ofs << "{\n"
                << "  \"job_id\": \"" << bench_job.job_id << "\",\n"
                << "  \"header_hex\": \"" << bench_job.header_hex << "\",\n"
                << "  \"target_hex\": \"" << bench_job.target_hex << "\",\n"
                << "  \"cert_version\": 3,\n"
                << "  \"plain_proof_b64\": \"" << proof_b64 << "\"\n"
                << "}\n";
            ofs.close();
            std::printf("[Export] Saved verified v5.1 share JSON to %s!\n", opt.export_share_path.c_str());
        }
        CHECK_CUDA(cudaStreamDestroy(s_mine));
        if (nvml_inited) nvmlShutdown();
        return 0;
    }

    // ========================================================================
    // Live Stratum Pool Mining Loop (Peryn.ai Multi-Region Auto-Selector!)
    // ========================================================================
    std::vector<pearl::RankedEndpoint> endpoints;
    if (opt.pool_host == "auto" || opt.pool_host == "peryn" || opt.pool_host == "peryn.ai") {
        std::printf("[Peryn] Scanning all 17 global peryn.ai Stratum servers & relays in parallel...\n");
        std::fflush(stdout);
        endpoints = pearl::rank_peryn_global_endpoints();
        if (endpoints.empty()) {
            std::fprintf(stderr, "[Peryn] ERROR: Could not reach any peryn.ai relay on TCP 3333.\n");
            return 1;
        }
        size_t show_n = std::min<size_t>(5, endpoints.size());
        for (size_t i = 0; i < show_n; ++i) {
            std::printf("  %s #%zu: %6.2f ms | %-28s | %s:%d\n",
                        (i == 0 ? "-->" : "   "), i + 1,
                        endpoints[i].rtt_ms, endpoints[i].region.c_str(),
                        endpoints[i].host.c_str(), endpoints[i].port);
        }
        std::printf("[Peryn] Selected primary endpoint: %s (%s:%d, %.2f ms) with %zu failover relays!\n",
                    endpoints[0].region.c_str(), endpoints[0].host.c_str(), endpoints[0].port,
                    endpoints[0].rtt_ms, endpoints.size() - 1);
    } else {
        double rtt = pearl::measure_tcp_rtt_ms(opt.pool_host, opt.pool_port, 2000);
        endpoints.push_back(pearl::RankedEndpoint{"Custom Endpoint", opt.pool_host, opt.pool_port, rtt});
        // Skip global 17-relay probe when pointed at local Stratum bridge (bridge itself manages failover/Peer-Hub)
        if (opt.pool_host != "127.0.0.1" && opt.pool_host != "localhost") {
            auto backups = pearl::rank_peryn_global_endpoints();
            for (const auto &b : backups) {
                if (b.host != opt.pool_host || b.port != opt.pool_port) endpoints.push_back(b);
            }
        }
    }
    std::fflush(stdout);

    pearl::StratumClient stratum(endpoints, opt.wallet, opt.worker, opt.password);
    if (!stratum.connect_and_authorize(20.0)) {
        std::fprintf(stderr, "[Peryn] Failed to receive initial job within 20s.\n");
        return 1;
    }

    uint64_t active_epoch = 0;
    pearl::StratumJob active_job;
    std::array<uint8_t, 32> active_job_key{};
    std::array<uint8_t, 32> active_b_noise_seed{};
    std::array<uint32_t, 8> active_pool_bound_le{};
    std::vector<uint32_t> leaf_sibs;
    std::vector<uint8_t>  sib_mode;
    uint32_t pass_cursor = 0;
    std::set<std::tuple<std::string, uint32_t, uint32_t, uint32_t>> submitted_set;

    cudaEvent_t ev_mid;
    CHECK_CUDA(cudaEventCreateWithFlags(&ev_mid, cudaEventDisableTiming));

    const auto session_start = std::chrono::steady_clock::now();
    auto last_report_time = session_start;
    uint64_t window_passes = 0;
    uint64_t total_passes  = 0;

    while (!g_stop.load()) {
        if (opt.max_seconds > 0.0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - session_start).count();
            if (el >= opt.max_seconds) break;
        }
        if (opt.target_shares > 0 && stratum.accepted_shares() >= opt.target_shares) {
            break;
        }

        // 1. Ultra-Fast Zero-VRAM Job Switch (`< 4 ms`!)
        uint64_t latest_ep = stratum.current_epoch();
        if (latest_ep != active_epoch) {
            auto t_setup0 = std::chrono::steady_clock::now();
            active_job = stratum.get_latest_job();
            active_epoch = active_job.received_epoch;
            pass_cursor = 0;

            auto hdr_bytes = pearl::hex_to_bytes(active_job.header_hex);
            std::vector<uint8_t> jk_in = hdr_bytes;
            jk_in.insert(jk_in.end(), cfg_bytes.begin(), cfg_bytes.end());
            active_job_key = pearl::blake3_hash_small(jk_in.data(), jk_in.size());
            CHECK_CUDA(cudaMemcpyAsync(d_jk, active_job_key.data(), 32, cudaMemcpyHostToDevice, s_mine));

            tree_BT.build_on_gpu(d_jk, 0xFFFFFFFFu, nullptr, s_mine);
            tree_A.build_on_gpu(d_jk, nonce_leaf_idx, nullptr, s_mine);
            CHECK_CUDA(cudaStreamSynchronize(s_mine));
            uint8_t raw_hash_b[32];
            tree_BT.copy_root_to_host(raw_hash_b);

            tree_A.extract_leaf_spine_to_host(nonce_leaf_idx, leaf_sibs, sib_mode);
            CHECK_CUDA(cudaMemcpyAsync(d_sibs, leaf_sibs.data(), leaf_sibs.size() * 4, cudaMemcpyHostToDevice, s_mine));
            CHECK_CUDA(cudaMemcpyAsync(d_sib_mode, sib_mode.data(), sib_mode.size(), cudaMemcpyHostToDevice, s_mine));

            auto hash_b = pearl::bind_root_v3(raw_hash_b, opt.N, pearl::SEED_SALT_B);
            uint8_t bs_in[64];
            std::memcpy(bs_in, active_job_key.data(), 32);
            std::memcpy(bs_in + 32, hash_b.data(), 32);
            active_b_noise_seed = pearl::blake3_hash_small(bs_in, 64);
            CHECK_CUDA(cudaMemcpyAsync(d_bseed, active_b_noise_seed.data(), 32, cudaMemcpyHostToDevice, s_mine));

            gen_fs_perm_only_kernel<true><<<(opt.K / 8 + 255) / 256, 256, 0, s_mine>>>(d_bseed, d_fsb, opt.K);
            fused_gen16_prmt_v4_kernel<true><<<dim3((opt.N + 15) / 16, perturb_gy), 512, 0, s_mine>>>(d_bseed, d_fsb, dBT_tilde, 0, opt.N, opt.K);

            active_pool_bound_le = pearl::compute_pool_bound_u32_le(active_job.target_hex, penalty_factor);
            CHECK_CUDA(cudaMemcpyToSymbolAsync(c_pool_bound, active_pool_bound_le.data(), 32, 0, cudaMemcpyHostToDevice, s_mine));
            CHECK_CUDA(cudaStreamSynchronize(s_mine));

            double setup_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_setup0).count();
            std::printf("[JobSetup] Armed job_id=%s (height=%llu) on GPU in %.2f ms! (bound_msw=0x%08x)\n",
                        active_job.job_id.c_str(), (unsigned long long)active_job.height, setup_ms, active_pool_bound_le[7]);
            std::fflush(stdout);
        }

        // 2. Execute Mining Burst (`B` passes, `0` `usleep` stalls!)
        const int B = std::min(opt.burst_passes, 256);
        auto now_pre = std::chrono::steady_clock::now();
        bool report_due = (std::chrono::duration<double>(now_pre - last_report_time).count() >= 4.0);

        CHECK_CUDA(cudaMemsetAsync(d_win, 0, sizeof(uint32_t), s_mine));
        batched_spine_and_seed_const64_kernel<<<1, 256, 0, s_mine>>>(
            nonce_leaf_idx, d_sibs, d_sib_mode, d_jk, d_bseed, d_aseeds, session_salt64,
            pass_cursor, B, M_committed, (int)sib_mode.size());

        const int mid_p = B >> 1;
        for (int s = 0; s < B; ++s) {
            launch_perturb_and_gemm_pass(d_aseeds + s * 8, pass_cursor + s, s_mine);
            if (report_due && has_nvml && s == mid_p) {
                CHECK_CUDA(cudaEventRecord(ev_mid, s_mine));
            }
        }

        unsigned int live_mhz = 0, live_mw = 0, live_tc = 0;
        nvmlUtilization_t live_ut{};
        if (report_due && has_nvml) {
            CHECK_CUDA(cudaEventSynchronize(ev_mid)); // Sample right in the middle of active GPU burst (`0` idle sleep!)
            if (nvmlDeviceGetClockInfo(nvml_dev, NVML_CLOCK_SM, &live_mhz) != NVML_SUCCESS) live_mhz = 0;
            if (nvmlDeviceGetPowerUsage(nvml_dev, &live_mw) != NVML_SUCCESS) live_mw = 0;
            if (nvmlDeviceGetTemperature(nvml_dev, NVML_TEMPERATURE_GPU, &live_tc) != NVML_SUCCESS) live_tc = 0;
            if (nvmlDeviceGetUtilizationRates(nvml_dev, &live_ut) != NVML_SUCCESS) live_ut = {};
        }

        uint32_t found_count = 0;
        CHECK_CUDA(cudaMemcpyAsync(&found_count, &d_win->found_count, sizeof(uint32_t), cudaMemcpyDeviceToHost, s_mine));
        CHECK_CUDA(cudaStreamSynchronize(s_mine));

        pass_cursor   += B;
        window_passes += B;
        total_passes  += B;

        // 3. Reconstruct, Self-Audit, and Submit Every Winning Share Found in Burst!
        if (found_count > 0 && stratum.current_epoch() == active_epoch) {
            WinBuffer h_win{};
            CHECK_CUDA(cudaMemcpy(&h_win, d_win, sizeof(WinBuffer), cudaMemcpyDeviceToHost));
            uint32_t n_recs = std::min<uint32_t>(found_count, MAX_WINS_PER_BURST);
            auto bt_layers_host = tree_BT.copy_all_layers_to_host();

            for (uint32_t wi = 0; wi < n_recs; ++wi) {
                const WinRecord &rec = h_win.records[wi];
                auto fp = std::make_tuple(active_job.job_id, rec.win_pass, rec.win_t_rows, rec.win_t_cols);
                if (submitted_set.count(fp)) continue;
                submitted_set.insert(fp);

                std::string proof_b64; double prf_ms = 0.0;
                if (!build_and_audit_share(rec, active_b_noise_seed, active_pool_bound_le, bt_layers_host, proof_b64, prf_ms)) {
                    std::fprintf(stderr, "[SelfAudit] ERROR: CPU self-audit failed for pass=%u! Suppressing submit.\n", rec.win_pass);
                    continue;
                }
                if (stratum.current_epoch() == active_epoch) {
                    stratum.submit_share_async(active_job.job_id, proof_b64);
                }
            }
        }

        // 4. Live Telemetry Dashboard Every ~4 Seconds
        // Stable format for `pearl_telemetry_vault.py`: `[Telemetry <sec>s] <TH/s> TH/s ... | GPU<id> | ... | Apex`
        auto now = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(now - last_report_time).count();
        if (report_due && dt >= 4.0) {
            double ths = ((double)window_passes * th_per_pass) / dt;
            double mhz_use = (live_mhz > 200) ? live_mhz : fallback_sm_mhz;
            double ceil_ths = (prop.multiProcessorCount * macs_per_sm_clk * mhz_use * 1e6) / 1e12;
            double watts = live_mw / 1000.0;
            double eff = (watts > 1.0) ? (ths / watts) : 0.0;
            double up_sec = std::chrono::duration<double>(now - session_start).count();

            std::printf("[Telemetry %5.0fs] %6.2f TH/s (%6.2f INT8 TOPS) | GPU%d | eta_TC=%5.2f%% @ %4.0f MHz | %5.1f W (%.3f TH/s/W) MemBus=%2u%% %2uC | Shares A:%llu R:%llu | Passes:%llu | Apex\n",
                        up_sec, ths, 2.0 * ths, opt.device_id, (ths / ceil_ths) * 100.0, mhz_use, watts, eff, live_ut.memory, live_tc,
                        (unsigned long long)stratum.accepted_shares(), (unsigned long long)stratum.rejected_shares(),
                        (unsigned long long)total_passes);
            std::fflush(stdout);

            window_passes = 0;
            last_report_time = now;
        }
    }

    auto t_wait = std::chrono::steady_clock::now();
    while ((stratum.accepted_shares() + stratum.rejected_shares()) < stratum.submitted_shares()) {
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wait).count() > 5.0) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    std::printf("\n[Miner] Session Complete | Accepted Shares: %llu | Rejected Shares: %llu | Total Passes: %llu\n",
                (unsigned long long)stratum.accepted_shares(),
                (unsigned long long)stratum.rejected_shares(),
                (unsigned long long)total_passes);
    CHECK_CUDA(cudaEventDestroy(ev_mid));
    CHECK_CUDA(cudaStreamDestroy(s_mine));
    if (nvml_inited) nvmlShutdown();
    return 0;
}
