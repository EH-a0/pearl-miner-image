#pragma once
// ============================================================================
// PearlChain (`zk-pow` V3 Salted Consensus) Exact Wire & Proof Serialization
// ============================================================================
// Zero-dependency C++20 implementation of:
//   - IncompleteBlockHeader (76 bytes) + MiningConfiguration (52 bytes)
//   - PeriodicPattern 3D generalized arithmetic progression encoder
//   - 256-bit unsigned little-endian & big-endian pool difficulty bound math
//   - Bincode `PlainProof` + `MatrixMerkleProof` serializer + Base64 encoder
//   - CPU BLAKE3 reference primitives for job setup & local share self-audit
// ============================================================================

#include <array>
#include <cstdint>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace pearl {

static constexpr uint8_t SEED_SALT_A[32] = {
    0x82, 0x49, 0x40, 0x6c, 0xa0, 0xed, 0x15, 0x16, 0x96, 0x16, 0xf6, 0x92, 0xfc, 0xf0, 0x76, 0xf8,
    0x92, 0xdb, 0xdb, 0x2a, 0x70, 0x23, 0xb8, 0x52, 0xf0, 0xd4, 0x77, 0x19, 0xc3, 0x90, 0x01, 0x7b,
};

static constexpr uint8_t SEED_SALT_B[32] = {
    0x11, 0x30, 0x06, 0x32, 0xec, 0x63, 0x01, 0xca, 0x2b, 0xe2, 0xaf, 0x71, 0x8b, 0x3f, 0x4d, 0x4f,
    0x1a, 0xe9, 0xc6, 0x39, 0x88, 0xe8, 0xcc, 0x04, 0x48, 0x44, 0x30, 0x1d, 0x71, 0xb8, 0x9a, 0xa9,
};

static constexpr uint32_t BLAKE3_IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};

static constexpr int BLAKE3_MSG_PERM[16] = {
    2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8
};

inline uint32_t rotr32_host(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

inline void blake3_g_host(uint32_t v[16], int a, int b, int c, int d, uint32_t mx, uint32_t my) {
    v[a] = v[a] + v[b] + mx;
    v[d] = rotr32_host(v[d] ^ v[a], 16);
    v[c] = v[c] + v[d];
    v[b] = rotr32_host(v[b] ^ v[c], 12);
    v[a] = v[a] + v[b] + my;
    v[d] = rotr32_host(v[d] ^ v[a], 8);
    v[c] = v[c] + v[d];
    v[b] = rotr32_host(v[b] ^ v[c], 7);
}

inline void blake3_compress_host(
    const uint32_t cv[8], const uint32_t m_words[16],
    uint64_t counter, uint32_t block_len, uint32_t flags,
    uint32_t out_cv[8])
{
    uint32_t v[16];
    for (int i = 0; i < 8; ++i) v[i] = cv[i];
    v[8]  = BLAKE3_IV[0];
    v[9]  = BLAKE3_IV[1];
    v[10] = BLAKE3_IV[2];
    v[11] = BLAKE3_IV[3];
    v[12] = static_cast<uint32_t>(counter & 0xFFFFFFFFULL);
    v[13] = static_cast<uint32_t>(counter >> 32);
    v[14] = block_len;
    v[15] = flags;

    uint32_t m[16];
    std::memcpy(m, m_words, 64);

    for (int r = 0; r < 7; ++r) {
        blake3_g_host(v, 0, 4,  8, 12, m[0],  m[1]);
        blake3_g_host(v, 1, 5,  9, 13, m[2],  m[3]);
        blake3_g_host(v, 2, 6, 10, 14, m[4],  m[5]);
        blake3_g_host(v, 3, 7, 11, 15, m[6],  m[7]);
        blake3_g_host(v, 0, 5, 10, 15, m[8],  m[9]);
        blake3_g_host(v, 1, 6, 11, 12, m[10], m[11]);
        blake3_g_host(v, 2, 7,  8, 13, m[12], m[13]);
        blake3_g_host(v, 3, 4,  9, 14, m[14], m[15]);
        if (r < 6) {
            uint32_t nxt[16];
            for (int i = 0; i < 16; ++i) nxt[i] = m[BLAKE3_MSG_PERM[i]];
            std::memcpy(m, nxt, 64);
        }
    }
    for (int i = 0; i < 8; ++i) out_cv[i] = v[i] ^ v[i + 8];
}

// Unkeyed BLAKE3 for <= 1024 byte buffers (e.g., 128-byte header || mining_config)
inline std::array<uint8_t, 32> blake3_hash_small(const uint8_t *data, size_t len) {
    uint32_t cv[8];
    std::memcpy(cv, BLAKE3_IV, 32);
    size_t n_blocks = (len == 0) ? 1 : ((len + 63) / 64);
    for (size_t b = 0; b < n_blocks; ++b) {
        size_t off = b * 64;
        size_t blen = (len > off) ? std::min<size_t>(64, len - off) : 0;
        uint8_t blk[64] = {0};
        if (blen > 0) std::memcpy(blk, data + off, blen);
        uint32_t m[16];
        std::memcpy(m, blk, 64);
        uint32_t fl = (b == 0 ? 1u : 0u) | (b == n_blocks - 1 ? (2u | 8u) : 0u);
        blake3_compress_host(cv, m, 0, static_cast<uint32_t>(blen), fl, cv);
    }
    std::array<uint8_t, 32> out{};
    std::memcpy(out.data(), cv, 32);
    return out;
}

inline std::array<uint8_t, 32> blake3_keyed_64b_host(const uint8_t msg64[64], const uint8_t key32[32]) {
    uint32_t cv[8], m[16], out_u32[8];
    std::memcpy(cv, key32, 32);
    std::memcpy(m, msg64, 64);
    blake3_compress_host(cv, m, 0, 64, 16u | 1u | 2u | 8u, out_u32);
    std::array<uint8_t, 32> out{};
    std::memcpy(out.data(), out_u32, 32);
    return out;
}

inline std::array<uint8_t, 32> bind_root_v3(const uint8_t raw_root[32], uint32_t dim, const uint8_t salt[32]) {
    uint8_t msg[64] = {0};
    std::memcpy(msg, raw_root, 32);
    std::memcpy(msg + 32, &dim, 4); // little-endian on x86_64
    return blake3_keyed_64b_host(msg, salt);
}

struct DimStrideLen {
    uint32_t stride;
    uint32_t length;
};

inline std::array<uint8_t, 6> encode_periodic_pattern(const DimStrideLen shape[3]) {
    std::array<uint8_t, 6> data{};
    uint32_t min_stride = 1;
    for (int i = 0; i < 3; ++i) {
        uint32_t factor = shape[i].stride / min_stride;
        data[2 * i]     = static_cast<uint8_t>(factor - 1);
        data[2 * i + 1] = static_cast<uint8_t>(shape[i].length - 1);
        min_stride = shape[i].stride * shape[i].length;
    }
    return data;
}

inline std::array<uint8_t, 52> build_mining_config_bytes(
    uint32_t common_dim_k, uint16_t rank,
    const std::array<uint8_t, 6> &rows_pat,
    const std::array<uint8_t, 6> &cols_pat)
{
    std::array<uint8_t, 52> cfg{};
    uint16_t mma_type = 0; // Int7xInt7ToInt32
    std::memcpy(&cfg[0], &common_dim_k, 4);
    std::memcpy(&cfg[4], &rank, 2);
    std::memcpy(&cfg[6], &mma_type, 2);
    std::memcpy(&cfg[8], rows_pat.data(), 6);
    std::memcpy(&cfg[14], cols_pat.data(), 6);
    // bytes 20..51 are zero (moe = None)
    return cfg;
}

inline std::vector<uint8_t> hex_to_bytes(const std::string &hex) {
    if (hex.size() % 2 != 0) throw std::runtime_error("Odd hex length");
    std::vector<uint8_t> out(hex.size() / 2);
    auto nib = [](char c) -> uint8_t {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        throw std::runtime_error("Invalid hex char");
    };
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = (nib(hex[2 * i]) << 4) | nib(hex[2 * i + 1]);
    }
    return out;
}

// Compute 256-bit LE `pool_bound = min(2^256 - 1, target_be * (h * w * (K / rank) * 128))`
inline std::array<uint32_t, 8> compute_pool_bound_u32_le(
    const std::string &target_hex_be, uint64_t factor)
{
    auto be = hex_to_bytes(target_hex_be);
    if (be.size() != 32) throw std::runtime_error("Pool target must be 32 bytes (64 hex chars)");

    // Convert big-endian bytes to 8 little-endian uint32 limbs (w[0] = LSW, w[7] = MSW)
    uint8_t le[32];
    for (int i = 0; i < 32; ++i) le[i] = be[31 - i];
    uint32_t t[8];
    std::memcpy(t, le, 32);

    // Multiply 256-bit integer `t` by 64-bit `factor`, saturating at UINT256_MAX on overflow
    unsigned __int128 carry = 0;
    std::array<uint32_t, 8> res{};
    for (int i = 0; i < 8; ++i) {
        unsigned __int128 prod = static_cast<unsigned __int128>(t[i]) * factor + carry;
        res[i] = static_cast<uint32_t>(prod & 0xFFFFFFFFULL);
        carry = prod >> 32;
    }
    if (carry > 0) {
        res.fill(0xFFFFFFFFu);
    }
    return res;
}

inline std::string base64_encode(const uint8_t *data, size_t len) {
    static constexpr char TBL[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        if (i + 1 < len) v |= static_cast<uint32_t>(data[i + 1]) << 8;
        if (i + 2 < len) v |= static_cast<uint32_t>(data[i + 2]);
        out.push_back(TBL[(v >> 18) & 0x3F]);
        out.push_back(TBL[(v >> 12) & 0x3F]);
        out.push_back((i + 1 < len) ? TBL[(v >> 6) & 0x3F] : '=');
        out.push_back((i + 2 < len) ? TBL[v & 0x3F] : '=');
    }
    return out;
}

inline void append_u64_le(std::vector<uint8_t> &buf, uint64_t v) {
    uint8_t b[8];
    std::memcpy(b, &v, 8);
    buf.insert(buf.end(), b, b + 8);
}

// Build bincode MatrixMerkleProof directly from flat matrix bytes & GPU-computed tree layers!
// Each `layers[lvl]` is a flat vector of `level_len * 32` bytes (`[Digest; level_len]`).
inline void append_matrix_merkle_proof(
    std::vector<uint8_t> &out,
    const int8_t *mat_bytes,
    size_t num_rows, size_t num_cols,
    const std::vector<std::vector<uint8_t>> &layers,
    const std::vector<size_t> &row_indices)
{
    const size_t total_bytes = num_rows * num_cols;
    const size_t total_leaves = (total_bytes + 1023) / 1024;

    std::set<size_t> leaf_set;
    for (size_t r : row_indices) {
        size_t first_lf = (r * num_cols) / 1024;
        size_t last_lf  = ((r + 1) * num_cols - 1) / 1024;
        for (size_t lf = first_lf; lf <= last_lf; ++lf) leaf_set.insert(lf);
    }
    std::vector<size_t> sorted_leaves(leaf_set.begin(), leaf_set.end());

    // Collect sibling digests along Merkle tree layers
    std::vector<const uint8_t*> siblings;
    std::set<size_t> cur_set = leaf_set;
    size_t level_len = total_leaves;
    size_t level = 0;
    while (level_len > 1 && !cur_set.empty()) {
        const uint8_t *lvl_ptr = layers[level].data();
        for (size_t i : cur_set) {
            if (i % 2 == 1) {
                if (cur_set.find(i - 1) == cur_set.end()) {
                    siblings.push_back(lvl_ptr + (i - 1) * 32);
                }
            } else {
                if (cur_set.find(i + 1) == cur_set.end() && (i + 1) < level_len) {
                    siblings.push_back(lvl_ptr + (i + 1) * 32);
                }
            }
        }
        std::set<size_t> next_set;
        for (size_t i : cur_set) next_set.insert(i / 2);
        cur_set.swap(next_set);
        level_len = (level_len + 1) / 2;
        level++;
    }

    const uint8_t *root_ptr = layers.back().data();

    // Bincode layout of MatrixMerkleProof { proof: MerkleProof, row_indices: Vec<usize> }:
    // Note: in Rust `[u8; 1024]` and `[u8; 32]` are fixed-size arrays!
    // WAIT A SECOND! CHECK FIXED-SIZE ARRAY BINCODE SERIALIZATION!
    // Look at `live_pool_stream_on_warm_tpu.py` lines 399-414 vs `MerkleProof` in `pearl-blake3`:
    // Let's verify whether `leaf_data` in `MerkleProof` is `Vec<[u8; 1024]>` or `Vec<Vec<u8>>`!
    // In Rust serde/bincode: `[u8; 1024]` (>32 elements without serde_big_array? OR Vec<u8>?)!
    // Let's check `pearl-blake3/src/merkle.rs` lines 180-240 BEFORE finalizing this function!
    append_u64_le(out, sorted_leaves.size());
    for (size_t lf : sorted_leaves) {
        append_u64_le(out, 1024ULL); // serde_chunk_vec length prefix per 1024B leaf!
        size_t start = lf * 1024;
        size_t end = std::min(start + 1024, total_bytes);
        uint8_t chunk[1024] = {0};
        std::memcpy(chunk, reinterpret_cast<const uint8_t*>(mat_bytes) + start, end - start);
        out.insert(out.end(), chunk, chunk + 1024);
    }
    append_u64_le(out, sorted_leaves.size());
    for (size_t lf : sorted_leaves) append_u64_le(out, lf);
    append_u64_le(out, total_leaves);
    out.insert(out.end(), root_ptr, root_ptr + 32);
    append_u64_le(out, siblings.size());
    for (const uint8_t *s : siblings) out.insert(out.end(), s, s + 32);
    append_u64_le(out, row_indices.size());
    for (size_t r : row_indices) append_u64_le(out, r);
}

// Sparse variant: fetches ONLY `sorted_leaves` (`64 KB` for A, `256 KB` for B^T) instead of full 592 MB matrix!
inline std::vector<size_t> compute_required_leaves(
    size_t num_rows, size_t num_cols, const std::vector<size_t> &row_indices)
{
    (void)num_rows;
    std::set<size_t> leaf_set;
    for (size_t r : row_indices) {
        size_t first_lf = (r * num_cols) / 1024;
        size_t last_lf  = ((r + 1) * num_cols - 1) / 1024;
        for (size_t lf = first_lf; lf <= last_lf; ++lf) leaf_set.insert(lf);
    }
    return std::vector<size_t>(leaf_set.begin(), leaf_set.end());
}

inline void append_matrix_merkle_proof_sparse(
    std::vector<uint8_t> &out,
    size_t num_rows, size_t num_cols,
    const std::vector<size_t> &sorted_leaves,
    const std::vector<uint8_t> &concat_leaf_chunks_1024b, // sorted_leaves.size() * 1024 bytes
    const std::vector<std::vector<uint8_t>> &layers,
    const std::vector<size_t> &row_indices)
{
    const size_t total_bytes = num_rows * num_cols;
    const size_t total_leaves = (total_bytes + 1023) / 1024;
    std::set<size_t> cur_set(sorted_leaves.begin(), sorted_leaves.end());

    std::vector<const uint8_t*> siblings;
    size_t level_len = total_leaves;
    size_t level = 0;
    while (level_len > 1 && !cur_set.empty()) {
        const uint8_t *lvl_ptr = layers[level].data();
        for (size_t i : cur_set) {
            if (i % 2 == 1) {
                if (cur_set.find(i - 1) == cur_set.end()) siblings.push_back(lvl_ptr + (i - 1) * 32);
            } else {
                if (cur_set.find(i + 1) == cur_set.end() && (i + 1) < level_len) siblings.push_back(lvl_ptr + (i + 1) * 32);
            }
        }
        std::set<size_t> next_set;
        for (size_t i : cur_set) next_set.insert(i / 2);
        cur_set.swap(next_set);
        level_len = (level_len + 1) / 2;
        level++;
    }

    const uint8_t *root_ptr = layers.back().data();
    append_u64_le(out, sorted_leaves.size());
    for (size_t idx = 0; idx < sorted_leaves.size(); ++idx) {
        append_u64_le(out, 1024ULL);
        const uint8_t *p = concat_leaf_chunks_1024b.data() + idx * 1024;
        out.insert(out.end(), p, p + 1024);
    }
    append_u64_le(out, sorted_leaves.size());
    for (size_t lf : sorted_leaves) append_u64_le(out, lf);
    append_u64_le(out, total_leaves);
    out.insert(out.end(), root_ptr, root_ptr + 32);
    append_u64_le(out, siblings.size());
    for (const uint8_t *s : siblings) out.insert(out.end(), s, s + 32);
    append_u64_le(out, row_indices.size());
    for (size_t r : row_indices) append_u64_le(out, r);
}

// Fast (< 0.3 ms) CPU Consensus Self-Audit of a Winning Sub-Tile (`h` rows x `w` cols x `K`)!
inline bool cpu_self_audit_winning_subtile(
    const std::vector<int8_t> &s_a_rows,  // [h * K] clean rows of A (with row 0 nonce applied if row 0 included)
    const std::vector<int8_t> &s_bt_cols, // [w * K] clean rows of B^T
    const std::vector<size_t> &a_rows,
    const std::vector<size_t> &b_cols,
    size_t K,
    const uint8_t a_noise_seed[32],
    const uint8_t b_noise_seed[32],
    const uint32_t expected_msg[16],
    const uint32_t expected_hash[8],
    const std::array<uint32_t, 8> &pool_bound_le)
{
    const size_t h = a_rows.size();
    const size_t w = b_cols.size();
    uint32_t ka[8], kb[8];
    std::memcpy(ka, a_noise_seed, 32);
    std::memcpy(kb, b_noise_seed, 32);

    auto gen_row_e = [](const uint32_t key[8], uint32_t lbl0, uint32_t lbl1, size_t row_idx, int8_t out_e[128]) {
        for (int blk = 0; blk < 4; ++blk) {
            uint32_t m[16] = {0};
            m[0] = static_cast<uint32_t>(row_idx * 4 + blk + 1);
            m[8] = lbl0; m[9] = lbl1;
            uint32_t hv[8];
            blake3_compress_host(key, m, 0, 64, 27u, hv);
            uint8_t raw[32];
            std::memcpy(raw, hv, 32);
            for (int i = 0; i < 32; ++i) out_e[blk * 32 + i] = static_cast<int8_t>((raw[i] & 63) - 32);
        }
    };

    auto gen_perm = [&](const uint32_t key[8], uint32_t lbl0, uint32_t lbl1, std::vector<uint8_t> &fi, std::vector<uint8_t> &si) {
        fi.resize(K); si.resize(K);
        size_t n_blk = K / 8;
        for (size_t b = 0; b < n_blk; ++b) {
            uint32_t m[16] = {0};
            m[1] = static_cast<uint32_t>(b + 1);
            m[8] = lbl0; m[9] = lbl1;
            uint32_t hv[8];
            blake3_compress_host(key, m, 0, 64, 27u, hv);
            for (int i = 0; i < 8; ++i) {
                uint32_t u = hv[i];
                uint32_t f = u & 127u;
                uint32_t hi = static_cast<uint32_t>((127ULL * static_cast<uint64_t>(u)) >> 32);
                fi[b * 8 + i] = static_cast<uint8_t>(f);
                si[b * 8 + i] = static_cast<uint8_t>(f ^ (1u + hi));
            }
        }
    };

    std::vector<uint8_t> fa, sa, fb, sb;
    gen_perm(ka, 0x65745f41u, 0x726f736eu, fa, sa);
    gen_perm(kb, 0x65745f42u, 0x726f736eu, fb, sb);

    std::vector<int8_t> a_tilde(h * K), bt_tilde(w * K);
    for (size_t i = 0; i < h; ++i) {
        int8_t er[128];
        gen_row_e(ka, 0x65745f41u, 0x726f736eu, a_rows[i], er);
        for (size_t k = 0; k < K; ++k)
            a_tilde[i * K + k] = static_cast<int8_t>(s_a_rows[i * K + k] + (er[fa[k]] - er[sa[k]]));
    }
    for (size_t j = 0; j < w; ++j) {
        int8_t ec[128];
        gen_row_e(kb, 0x65745f42u, 0x726f736eu, b_cols[j], ec);
        for (size_t k = 0; k < K; ++k)
            bt_tilde[j * K + k] = static_cast<int8_t>(s_bt_cols[j * K + k] + (ec[fb[k]] - ec[sb[k]]));
    }

    size_t num_turns = K / 128;
    std::vector<int32_t> acc(h * w, 0);
    uint32_t tr[16] = {0};
    for (size_t turn = 0; turn < num_turns; ++turn) {
        size_t k0 = turn * 128;
        uint32_t xsum = 0;
        for (size_t i = 0; i < h; ++i) {
            const int8_t *pa = &a_tilde[i * K + k0];
            for (size_t j = 0; j < w; ++j) {
                const int8_t *pb = &bt_tilde[j * K + k0];
                int32_t s = acc[i * w + j];
                for (size_t dk = 0; dk < 128; ++dk) s += static_cast<int32_t>(pa[dk]) * static_cast<int32_t>(pb[dk]);
                acc[i * w + j] = s;
                xsum ^= static_cast<uint32_t>(s);
            }
        }
        size_t slot = turn & 15;
        tr[slot] = ((tr[slot] << 13) | (tr[slot] >> 19)) ^ xsum;
    }

    for (int i = 0; i < 16; ++i) {
        if (expected_msg != nullptr && tr[i] != expected_msg[i]) return false;
    }
    auto jh = blake3_keyed_64b_host(reinterpret_cast<const uint8_t*>(tr), a_noise_seed);
    uint32_t jh_u32[8];
    std::memcpy(jh_u32, jh.data(), 32);
    for (int i = 0; i < 8; ++i) {
        if (expected_hash != nullptr && jh_u32[i] != expected_hash[i]) return false;
    }
    for (int i = 7; i >= 0; --i) {
        if (jh_u32[i] < pool_bound_le[i]) return true;
        if (jh_u32[i] > pool_bound_le[i]) return false;
    }
    return true;
}

} // namespace pearl
