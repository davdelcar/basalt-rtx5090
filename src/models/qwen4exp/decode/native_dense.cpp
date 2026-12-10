#include "basalt/models/qwen4exp/decode/native_dense.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/core/loader.hpp"
#include <cstdlib>
#include "basalt/core/weights.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <cstdio>
#include <thread>
#include <climits>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <set>

namespace basalt::core {
namespace {
int g_layer_lb = -1, g_layer_le = -1;   // set_layer_range; -1: every layer
std::set<std::string> g_elsewhere;      // set_served_elsewhere
bool in_range(const std::string& name) {
    if (g_layer_lb < 0 || name.rfind("blk.", 0) != 0) return true;
    const int l = std::atoi(name.c_str() + 4);
    return l >= g_layer_lb && l < g_layer_le;
}
bool eligible(const basalt::TensorInfo& tensor, bool include_ple_key) {
    const auto& name = tensor.name;
    if (name.rfind("blk.", 0) != 0) return false;
    // Match the native PLE kernel: Q2_0, IQ3_XXS, IQ4_XS and Q8_0 (UD-Q4_K_XL). Other keys retain the packed BF16
    // fallback.
    if (name == "blk.1.ple_key.weight")
        return include_ple_key && (tensor.type == 42 || tensor.type == 18 || tensor.type == 23 || tensor.type == 8);
    static const char* suffixes[] = {".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight",
        ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
        ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight",
        ".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight"};   // (the last three: a dense model's feed-forward)
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}

static uint16_t half_bits_nd(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000u;
    int e = (int) ((x >> 23) & 0xffu) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) return (uint16_t) s;
        m = (m | 0x800000u) >> (1 - e);
        return (uint16_t) (s | ((m + 0x1000u) >> 13));
    }
    if (e >= 31) return (uint16_t) (s | 0x7c00u);
    return (uint16_t) (s | ((uint32_t) e << 10) | ((m + 0x1000u) >> 13));
}
static std::vector<uint8_t> q8_0_of_bf16(const uint16_t* src, uint64_t n) {
    const uint64_t nb = n / 32;
    std::vector<uint8_t> out(nb * 34);
    auto work = [&](uint64_t b0, uint64_t b1) {
        for (uint64_t b = b0; b < b1; ++b) {
            float v[32], amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const uint32_t u = (uint32_t) src[b * 32 + j] << 16;
                std::memcpy(&v[j], &u, 4);
                amax = (std::max)(amax, std::fabs(v[j]));
            }
            const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            uint8_t* o = out.data() + b * 34;
            const uint16_t hb = half_bits_nd(d);
            std::memcpy(o, &hb, 2);
            for (int j = 0; j < 32; ++j) o[2 + j] = (uint8_t) (int8_t) std::lround(v[j] * id);
        }
    };
    const unsigned nt = (std::min)(8u, (std::max)(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < nt; ++i) pool.emplace_back(work, nb * i / nt, nb * (i + 1) / nt);
    for (auto& th : pool) th.join();
    return out;
}
static bool is_bf16_proj(const basalt::TensorInfo& tensor) {
    return tensor.type == 30 && tensor.name != "blk.1.ple_key.weight" && tensor.shape.size() == 2 &&
           tensor.shape[0] > 0 && tensor.shape[0] <= INT_MAX && tensor.shape[1] > 0 && tensor.shape[1] <= INT_MAX &&
           tensor.shape[0] % 32 == 0;
}

static bool load_f32_file(const std::string& path, std::vector<float>& out, size_t expected_floats) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.resize(expected_floats);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) (expected_floats * sizeof(float)));
    return f.gcount() == (std::streamsize) (expected_floats * sizeof(float));
}
static float half_to_f32_nd(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x03ffu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            float fv = (float) m * (1.0f / 16777216.0f);
            if (s) fv = -fv;
            return fv;
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static std::vector<uint8_t> q8_0_of_f32(const float* src, uint64_t n) {
    const uint64_t nb = n / 32;
    std::vector<uint8_t> out(nb * 34);
    auto work = [&](uint64_t b0, uint64_t b1) {
        for (uint64_t b = b0; b < b1; ++b) {
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = (std::max)(amax, std::fabs(src[b * 32 + j]));
            const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            uint8_t* o = out.data() + b * 34;
            const uint16_t hb = half_bits_nd(d);
            std::memcpy(o, &hb, 2);
            for (int j = 0; j < 32; ++j) o[2 + j] = (uint8_t) (int8_t) std::lround(src[b * 32 + j] * id);
        }
    };
    const unsigned nt = (std::min)(8u, (std::max)(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < nt; ++i) pool.emplace_back(work, nb * i / nt, nb * (i + 1) / nt);
    for (auto& th : pool) th.join();
    return out;
}
static bool apply_pi_lora_f32(const std::string& name, std::vector<float>& W, int ne0, int ne1) {
    const char* dir = std::getenv("BASALT_PI_LORA_DIR");
    if (!dir || !dir[0]) return false;
    const char* pfx = (name == "blk.39.attn_q.weight") ? "q" : (name == "blk.39.attn_v.weight") ? "v" : nullptr;
    if (!pfx) return false;
    constexpr int R = 8;
    constexpr float SCALE = 2.0f; // lora_alpha=16 / r=8
    std::vector<float> A, B;
    if (!load_f32_file(std::string(dir) + "/" + pfx + "_A.f32", A, (size_t) R * (size_t) ne0) ||
        !load_f32_file(std::string(dir) + "/" + pfx + "_B.f32", B, (size_t) ne1 * (size_t) R)) {
        return false;
    }
    auto work = [&](int r0, int r1) {
        for (int row = r0; row < r1; ++row) {
            float* wr = W.data() + (size_t) row * (size_t) ne0;
            const float* br = B.data() + (size_t) row * R;
            for (int k = 0; k < R; ++k) {
                const float bk = SCALE * br[k];
                const float* ak = A.data() + (size_t) k * (size_t) ne0;
                for (int c = 0; c < ne0; ++c) wr[c] += bk * ak[c];
            }
        }
    };
    const unsigned nt = (std::min)(8u, (std::max)(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < nt; ++i) pool.emplace_back(work, ne1 * (int) i / (int) nt, ne1 * (int) (i + 1) / (int) nt);
    for (auto& th : pool) th.join();
    std::fprintf(stderr, "native dense: merged AtomicChat Pi-LoRA into %s (r=%d, scale=%.1f)\n", name.c_str(), R, SCALE);
    return true;
}

static bool is_pi_lora_q5k(const basalt::TensorInfo& tensor) {
    if (tensor.type != 13 || tensor.shape.size() != 2 ||
        tensor.shape[0] == 0 || tensor.shape[0] > INT_MAX ||
        tensor.shape[1] == 0 || tensor.shape[1] > INT_MAX || tensor.shape[0] % 256 != 0)
        return false;
    const char* prom = std::getenv("BASALT_PROMOTE_DENSE_Q8");
    if (prom && prom[0] == '1') return true;
    const char* dir = std::getenv("BASALT_PI_LORA_DIR");
    return dir && dir[0] &&
           (tensor.name == "blk.39.attn_q.weight" || tensor.name == "blk.39.attn_v.weight");
}
static void dequantize_q5_k_nd(const uint8_t* raw, float* dst, uint64_t n) {
    const uint64_t nb = n / 256;
    auto get_scale_min_k4 = [](int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
        if (j < 4) {
            d = q[j] & 63;
            m = q[j + 4] & 63;
        } else {
            d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
            m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        }
    };
    auto work = [&](uint64_t b0, uint64_t b1) {
        for (uint64_t b = b0; b < b1; ++b) {
            const uint8_t* blk = raw + b * 176;
            uint16_t hd, hmin;
            std::memcpy(&hd, blk, 2);
            std::memcpy(&hmin, blk + 2, 2);
            const float d = half_to_f32_nd(hd);
            const float min_v = half_to_f32_nd(hmin);
            const uint8_t* scales = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* ql = blk + 48;
            float* y = dst + b * 256;
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc, m;
                get_scale_min_k4(is + 0, scales, sc, m);
                const float d1 = d * (float) sc, m1 = min_v * (float) m;
                get_scale_min_k4(is + 1, scales, sc, m);
                const float d2 = d * (float) sc, m2 = min_v * (float) m;
                for (int l = 0; l < 32; ++l) {
                    *y++ = d1 * (float) ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
                }
                for (int l = 0; l < 32; ++l) {
                    *y++ = d2 * (float) ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
                }
                ql += 32;
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    };
    const unsigned nt = (std::min)(8u, (std::max)(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < nt; ++i) pool.emplace_back(work, nb * i / nt, nb * (i + 1) / nt);
    for (auto& th : pool) th.join();
}

static bool bf16_as_q8_0(const basalt::TensorInfo& tensor, const WeightRef& ref) {
    return is_bf16_proj(tensor) && !ref.quantized() && ref.kind == WeightKind::Bf16InF32 &&
           tensor.shape[0] == (uint64_t) ref.ne0 && tensor.shape[1] == (uint64_t) ref.ne1;
}
struct DeviceFree { void operator()(void* p) const { if (p) cudaFree(p); } };
using DevicePtr = std::unique_ptr<void, DeviceFree>;
struct Pending {
    WeightRef* ref;
    int type;
    uint64_t bytes;
    void* data;       // inside the slab, or the owned allocation below when the slab ran out
    DevicePtr owned;
};
}

bool NativeDense::served_names(const std::vector<std::string>& shards, bool include_ple_key,
                               std::set<std::string>& out, std::string& err) {
    try {
        for (const auto& path : shards) {
            basalt::GgufFile gguf(path);
            for (const auto& tensor : gguf.tensors())
                if (eligible(tensor, include_ple_key) && (basalt::kernels::native_mmvq_supported(tensor.type) || is_bf16_proj(tensor)) &&
                    tensor.shape.size() == 2)
                    out.insert(tensor.name);
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

bool NativeDense::plan_bytes(const std::vector<std::string>& shards, bool include_ple_key, int64_t layer_lo,
                             int64_t layer_hi, uint64_t& out, std::string& err) {
    auto outside = [&](const std::string& name) {   // a blk.<l>. tensor of another stage's layers
        if (layer_hi < 0 || name.rfind("blk.", 0) != 0) return false;
        const long l = std::strtol(name.c_str() + 4, nullptr, 10);
        return l < layer_lo || l >= layer_hi;
    };
    out = 0;
    try {
        for (const auto& path : shards) {
            basalt::GgufFile gguf(path);
            for (const auto& tensor : gguf.tensors()) {
                if (!eligible(tensor, include_ple_key) || outside(tensor.name) || g_elsewhere.count(tensor.name)) continue;
                if (!in_range(tensor.name) && tensor.name.find("ple") == std::string::npos) continue;
                const int eff_t = (is_bf16_proj(tensor) || is_pi_lora_q5k(tensor)) ? 8 : tensor.type;
                if (!basalt::kernels::native_mmvq_supported(eff_t) || tensor.shape.size() != 2 ||
                    tensor.shape[0] == 0 || tensor.shape[0] > INT_MAX || tensor.shape[1] == 0 || tensor.shape[1] > INT_MAX)
                    continue;
                out += basalt::kernels::native_mmvq_weight_bytes(eff_t, (int) tensor.shape[0],
                                                                 (int) tensor.shape[1]);
            }
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

bool NativeDense::plan_bytes_by_layer(const std::vector<std::string>& shards, bool include_ple_key, int64_t n_layers,
                                      std::vector<uint64_t>& per_layer, uint64_t& shared, std::string& err) {
    per_layer.assign((size_t) n_layers, 0);
    shared = 0;
    try {
        for (const auto& path : shards) {
            basalt::GgufFile gguf(path);
            for (const auto& tensor : gguf.tensors()) {
                const int eff_t = (is_bf16_proj(tensor) || is_pi_lora_q5k(tensor)) ? 8 : tensor.type;
                if (!eligible(tensor, include_ple_key) || g_elsewhere.count(tensor.name) ||
                    !basalt::kernels::native_mmvq_supported(eff_t) ||
                    tensor.shape.size() != 2 || tensor.shape[0] == 0 || tensor.shape[0] > INT_MAX ||
                    tensor.shape[1] == 0 || tensor.shape[1] > INT_MAX)
                    continue;
                const uint64_t bytes = basalt::kernels::native_mmvq_weight_bytes(eff_t, (int) tensor.shape[0],
                                                                                 (int) tensor.shape[1]);
                const long l = std::strtol(tensor.name.c_str() + 4, nullptr, 10);
                if (tensor.name.find("ple") == std::string::npos && l >= 0 && l < n_layers) per_layer[(size_t) l] += bytes;
                else shared += bytes;
            }
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

void NativeDense::set_layer_range(int lb, int le) { g_layer_lb = lb; g_layer_le = le; }
bool NativeDense::projection_name(const std::string& name) {
    basalt::TensorInfo t;
    t.name = name;
    return name != "blk.1.ple_key.weight" && eligible(t, false);
}
void NativeDense::set_served_elsewhere(std::set<std::string> names) { g_elsewhere = std::move(names); }
bool NativeDense::keep_unquantized_ple_key(const PackFiles& pack, std::set<std::string>& skip, std::string& err) {
    const std::string key = "blk.1.ple_key.weight";
    if (!skip.count(key)) return true;
    int code_bits = -1;
    if (!WeightTable::index_code_bits(pack, key, code_bits, err)) return false;
    if (code_bits == 0) skip.erase(key);
    return true;
}

NativeDense::~NativeDense() {
    if (scratch_) cudaFree(scratch_);
    for (void* p : allocs_) cudaFree(p);
}

namespace {
constexpr uint64_t kSlabAlign = 256;   // matrices start at 256-byte offsets, as separate allocations do
}
uint64_t NativeDense::slab_bytes(uint64_t plan_total) { return plan_total + kSlabAlign * 1024; }

bool NativeDense::load(const std::vector<std::string>& shards, WeightTable& table, std::string& err,
                       bool include_ple_key, int64_t layer_lo, int64_t layer_hi, void* slab_at, uint64_t slab_cap,
                       LoadPlan* into) {
    auto outside = [&](const std::string& name) {   // a blk.<l>. tensor of another stage's layers
        if (layer_hi < 0 || name.rfind("blk.", 0) != 0) return false;
        const long l = std::strtol(name.c_str() + 4, nullptr, 10);
        return l < layer_lo || l >= layer_hi;
    };
    if (scratch_ || !weights_.empty()) { err = "native dense: already loaded"; return false; }
    if (shards.empty()) { err = "native dense: at least one GGUF shard is required"; return false; }
    try {
        std::vector<Pending> pending;
        std::set<std::string> seen;
        // the bytes the uploads below will write (for the progress lines)
        uint64_t plan_total = 0;
        if (!plan_bytes(shards, include_ple_key, layer_lo, layer_hi, plan_total, err)) return false;
        int load_dev = 0;
        if (cudaGetDevice(&load_dev) != cudaSuccess) load_dev = 0;
        LoadPlan own;   // every matrix's bytes, read after the checks below (or by the caller's pass)
        LoadPlan& file_plan = into != nullptr ? *into : own;
        // One allocation holds every matrix: separate cudaMalloc calls each round up to the allocator's granularity,
        // which costs about a MiB per matrix.  Matrices start at 256-byte offsets, as separate allocations do.
        constexpr uint64_t kAlign = kSlabAlign;
        const uint64_t slab_bytes = NativeDense::slab_bytes(plan_total);
        if (slab_at != nullptr && slab_cap < slab_bytes) {
            err = "native dense: the block given for the matrices is too small";
            return false;
        }
        DevicePtr slab;
        void* slab_base = slab_at;
        if (slab_base == nullptr) {
            void* a = nullptr;
            if (plan_total > 0 && cudaMalloc(&a, slab_bytes) == cudaSuccess) slab.reset(a);
            else (void) cudaGetLastError();
            slab_base = slab.get();
        }
        uint64_t slab_used = 0;
        int max_in = 0;
        uint64_t total = 0;
        uint64_t split_count = 0, split_tensors = 0;
        std::set<uint64_t> split_numbers;
        bool have_architecture = false;
        for (const auto& path : shards) {
            basalt::GgufFile gguf(path);
            const auto* count = gguf.get("split.count");
            const auto* number = gguf.get("split.no");
            const auto* tensors = gguf.get("split.tensors.count");
            if (gguf.get("general.architecture")) {
                err = basalt::model::check_architecture(gguf);
                if (!err.empty()) return false;
                have_architecture = true;
                if (count && number && tensors && number->u == 0 && count->u > 1) {
                    split_count = count->u;
                    split_tensors = tensors->u;
                }
            } else if (!have_architecture || !split_count || !count || !number || !tensors ||
                       count->u != split_count || number->u == 0 || number->u >= split_count ||
                       tensors->u != split_tensors) {
                err = "native dense: additional shard must match the architecture-validated first shard's split metadata";
                return false;
            }
            if (number && !split_numbers.insert(number->u).second) {
                err = "native dense: duplicate split shard number"; return false;
            }
            std::vector<uint64_t> offsets;
            for (const auto& tensor : gguf.tensors()) offsets.push_back(tensor.offset);
            std::sort(offsets.begin(), offsets.end());
            if (std::adjacent_find(offsets.begin(), offsets.end()) != offsets.end()) {
                err = "native dense: tensor payload offsets overlap"; return false;
            }
            // Validate every directory span, including tensors we do not upload:
            // an ignored tensor must not overlap the native matrix that follows it.
            const uint64_t payload = gguf.file_size() - gguf.data_start();
            for (const auto& tensor : gguf.tensors()) {
                int block_elements = 0, block_bytes = 0;
                uint64_t elements = 1;
                if (tensor.shape.empty() || !basalt::block_geometry(tensor.type, block_elements, block_bytes) ||
                    tensor.shape[0] % (uint64_t) block_elements != 0) {
                    err = "native dense: invalid block geometry " + tensor.name; return false;
                }
                for (uint64_t dimension : tensor.shape) {
                    if (!dimension || elements > (std::numeric_limits<uint64_t>::max)() / dimension) {
                        err = "native dense: invalid tensor extent " + tensor.name; return false;
                    }
                    elements *= dimension;
                }
                const uint64_t blocks = elements / (uint64_t) block_elements;
                if (blocks > (std::numeric_limits<uint64_t>::max)() / (uint64_t) block_bytes) {
                    err = "native dense: tensor byte count overflow " + tensor.name; return false;
                }
                const uint64_t bytes = blocks * (uint64_t) block_bytes;
                if (tensor.offset > payload || bytes > payload - tensor.offset) {
                    err = "native dense: truncated payload " + tensor.name; return false;
                }
                const auto next = std::upper_bound(offsets.begin(), offsets.end(), tensor.offset);
                if (next != offsets.end() && bytes > *next - tensor.offset) {
                    err = "native dense: overlapping payload " + tensor.name; return false;
                }
            }
            for (const auto& tensor : gguf.tensors()) {
                if (!eligible(tensor, include_ple_key) || outside(tensor.name) || g_elsewhere.count(tensor.name)) continue;
                if (!in_range(tensor.name) && tensor.name.find("ple") == std::string::npos) continue;
                if (!seen.insert(tensor.name).second) {
                    err = "native dense: duplicate tensor " + tensor.name; return false;
                }
                auto found = table.table_.find(tensor.name);
                if (found == table.table_.end()) {
                    err = "native dense: tensor absent from canonical table: " + tensor.name; return false;
                }
                auto& ref = found->second;
                if (ref.native_data) { err = "native dense: override already attached"; return false; }
                if (bf16_as_q8_0(tensor, ref)) {
                    const uint64_t n = (uint64_t) ref.ne0 * (uint64_t) ref.ne1;
                    std::vector<uint8_t> q8;
                    if (tensor.name == "blk.39.attn_v.weight" && std::getenv("BASALT_PI_LORA_DIR")) {
                        const uint16_t* bf = (const uint16_t*) gguf.tensor_data(tensor);
                        std::vector<float> W(n);
                        for (uint64_t idx = 0; idx < n; ++idx) {
                            const uint32_t u = (uint32_t) bf[idx] << 16;
                            std::memcpy(&W[idx], &u, 4);
                        }
                        if (apply_pi_lora_f32(tensor.name, W, (int) ref.ne0, (int) ref.ne1)) {
                            q8 = q8_0_of_f32(W.data(), n);
                        } else {
                            q8 = q8_0_of_bf16(bf, n);
                        }
                    } else {
                        q8 = q8_0_of_bf16((const uint16_t*) gguf.tensor_data(tensor), n);
                    }
                    void* where = nullptr;
                    DevicePtr own;
                    if (slab_base != nullptr && slab_used + q8.size() <= slab_bytes) {
                        where = (char*) slab_base + slab_used;
                        slab_used += (q8.size() + kAlign - 1) / kAlign * kAlign;
                    } else {
                        void* allocation = nullptr;
                        if (cudaMalloc(&allocation, q8.size()) == cudaSuccess) own.reset(allocation);
                        where = allocation;
                    }
                    if (where == nullptr || cudaMemcpy(where, q8.data(), q8.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "native dense upload " + tensor.name + ": BF16->Q8_0 copy failed"; return false;
                    }
                    max_in = (std::max)(max_in, (int) ref.ne0);
                    total += q8.size();
                    pending.push_back(Pending{&ref, 8, (uint64_t) q8.size(), where, std::move(own)});
                    continue;
                }
                if (!basalt::kernels::native_mmvq_supported(tensor.type)) continue;
                // the file keeps an unquantized key here, which the PLE reads from the arena
                if (tensor.name == "blk.1.ple_key.weight" && !ref.quantized()) continue;
                if (is_pi_lora_q5k(tensor)) {
                    const uint64_t n = (uint64_t) ref.ne0 * (uint64_t) ref.ne1;
                    std::vector<float> W(n);
                    dequantize_q5_k_nd((const uint8_t*) gguf.tensor_data(tensor), W.data(), n);
                    apply_pi_lora_f32(tensor.name, W, (int) ref.ne0, (int) ref.ne1);
                    const std::vector<uint8_t> q8 = q8_0_of_f32(W.data(), n);
                    void* where = nullptr;
                    DevicePtr own;
                    if (slab_base != nullptr && slab_used + q8.size() <= slab_bytes) {
                        where = (char*) slab_base + slab_used;
                        slab_used += (q8.size() + kAlign - 1) / kAlign * kAlign;
                    } else {
                        void* allocation = nullptr;
                        if (cudaMalloc(&allocation, q8.size()) == cudaSuccess) own.reset(allocation);
                        where = allocation;
                    }
                    if (where == nullptr || cudaMemcpy(where, q8.data(), q8.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "native dense upload " + tensor.name + ": Pi-LoRA Q5_K->Q8_0 failed"; return false;
                    }
                    total += (uint64_t) q8.size();
                    if ((int) ref.ne0 > max_in) max_in = (int) ref.ne0;
                    pending.push_back(Pending{&ref, 8, (uint64_t) q8.size(), where, std::move(own)});
                    continue;
                }
                if (!ref.quantized() || tensor.shape.size() != 2 ||
                    ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                    tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1) {
                    err = "native dense: incompatible matrix " + tensor.name; return false;
                }
                const auto bytes = basalt::kernels::native_mmvq_weight_bytes(
                    tensor.type, (int) ref.ne0, (int) ref.ne1);
                void* where = nullptr;
                DevicePtr own;
                if (slab_base != nullptr && slab_used + bytes <= slab_bytes) {
                    where = (char*) slab_base + slab_used;
                    slab_used += (bytes + kAlign - 1) / kAlign * kAlign;
                } else if (slab_at != nullptr) {
                    err = "native dense: the matrices outgrow the block given for them";
                    return false;
                } else {
                    void* allocation = nullptr;
                    if (cudaMalloc(&allocation, bytes) == cudaSuccess) own.reset(allocation);
                    where = allocation;
                }
                if (where == nullptr) {
                    err = "native dense upload " + tensor.name + ": no device memory";
                    return false;
                }
                bool lora_uploaded = false;
                if (tensor.type == 8 && (tensor.name == "blk.39.attn_q.weight" || tensor.name == "blk.39.attn_v.weight") &&
                    std::getenv("BASALT_PI_LORA_DIR")) {
                    const uint64_t n = (uint64_t) ref.ne0 * (uint64_t) ref.ne1;
                    const uint8_t* raw_q8 = (const uint8_t*) gguf.tensor_data(tensor);
                    std::vector<float> W(n);
                    const uint64_t nb = n / 32;
                    for (uint64_t b = 0; b < nb; ++b) {
                        uint16_t hb;
                        std::memcpy(&hb, raw_q8 + b * 34, 2);
                        const float d = half_to_f32_nd(hb);
                        const int8_t* qs = (const int8_t*) (raw_q8 + b * 34 + 2);
                        for (int j = 0; j < 32; ++j) W[b * 32 + j] = d * (float) qs[j];
                    }
                    if (apply_pi_lora_f32(tensor.name, W, (int) ref.ne0, (int) ref.ne1)) {
                        const std::vector<uint8_t> q8 = q8_0_of_f32(W.data(), n);
                        if (cudaMemcpy(where, q8.data(), q8.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                            err = "native dense upload " + tensor.name + ": Pi-LoRA copy failed"; return false;
                        }
                        lora_uploaded = true;
                    }
                }
                if (!lora_uploaded) {
                    LoadItem it;
                    it.file = file_plan.file(gguf.path());
                    it.off = gguf.data_start() + tensor.offset;
                    it.bytes = bytes;
                    it.dev = where;
                    it.device = load_dev;
                    file_plan.add(it);
                }
                max_in = (std::max)(max_in, (int) ref.ne0);
                total += bytes;
                pending.push_back(Pending{&ref, (int) tensor.type, bytes, where, std::move(own)});
            }
        }
        if (pending.empty() && !g_elsewhere.empty()) return true;   // every matrix has its int8 copy
        if (pending.empty()) { err = "native dense: no supported GDN/QSA matrices in supplied shards"; return false; }
        if (into == nullptr) {
            Loader loader;
            std::string upload_err;
            if (!loader.run(file_plan, upload_err)) { err = "native dense upload: " + upload_err; return false; }
        }
        void* allocation = nullptr;
        const auto status = cudaMalloc(&allocation, basalt::kernels::native_q8_1_bytes(max_in));
        DevicePtr scratch(allocation);
        if (status != cudaSuccess) { err = std::string("native dense scratch: ") + cudaGetErrorString(status); return false; }
        // All checks and allocations finish before publishing any reference.
        weights_.reserve(pending.size());
        for (auto& item : pending) {
            item.ref->native_data = item.data;
            item.ref->native_type = item.type;
            item.ref->native_q8_1 = scratch.get();
            weights_.push_back(item.data);
            if (item.owned) allocs_.push_back(item.owned.release());
        }
        if (slab) allocs_.push_back(slab.release());
        scratch_ = scratch.release();
        bytes_ = total;
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
} // namespace basalt::core
