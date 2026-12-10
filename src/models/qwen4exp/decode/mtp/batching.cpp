#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/core/device_copy.hpp"
#include <cstring>
#include "common.hpp"

namespace basalt::core {

using namespace mtp_detail;

const float* MtpDrafter::keep_rows(const float* R_rows, int rows, std::string& err) {
    if (rkeep_ == nullptr || rows > basalt::kernels::kVerifyMaxT) { err = "mtp: no room to keep the window rows"; return nullptr; }
    const OnDevice on_device(device_);
    if (cudaMemcpyAsync(rkeep_, R_rows, (size_t) rows * (size_t) (g_->hc * g_->n_embd) * sizeof(float),
                        cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
        err = "mtp: keeping the window rows failed";
        return nullptr;
    }
    return rkeep_;
}

bool MtpDrafter::draft_seq(int id, const float* R_rows, int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts,
                           std::string& err, float* probs, int* n_drafts) {
    if (!flush(id, err) || !use_store(id, err)) return false;
    const OnDevice on_device(device_);
    const size_t bytes = (size_t) T * (size_t) (g_->hc * g_->n_embd) * sizeof(float);
    if (R_rows != window_R_) {   // through a copy: the rows may overlap the ones the graphs read
        if (rstage_ == nullptr) { err = "mtp: no row staging"; return false; }
        if (cudaMemcpyAsync(rstage_, R_rows, bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
            cudaMemcpyAsync((void*) window_R_, rstage_, bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
            err = "mtp: staging the window rows failed";
            return false;
        }
    }
    return draft_rows(T, tokens, p, a, drafts, err, probs, n_drafts);
}

bool MtpDrafter::flush(int id, std::string& err) {
    if (id < 0 || id >= (int) pend_tok_.size() || pend_tok_[(size_t) id].empty()) return true;
    std::vector<int32_t> tk;
    tk.swap(pend_tok_[(size_t) id]);
    if (!use_store(id, err)) return false;
    return prefill_cur(pend_R_[(size_t) id], tk.data(), (int64_t) tk.size(), pend_cell0_[(size_t) id], err);
}

bool MtpDrafter::defer_rows(int id, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err) {
    if (id < 0 || id >= (int) pend_tok_.size()) { err = "mtp: no such K/V store"; return false; }
    std::vector<int32_t>& tk = pend_tok_[(size_t) id];
    if (!tk.empty() && (pend_cell0_[(size_t) id] + (int64_t) tk.size() != cell0 || (int64_t) tk.size() + n > kPendRows)) {
        if (!flush(id, err)) return false;
    }
    if (n > kPendRows) return catch_up(id, R_rows, next_tokens, n, cell0, err);
    const OnDevice on_device(device_);
    const size_t HCN = (size_t) (g_->hc * g_->n_embd);
    if (tk.empty()) pend_cell0_[(size_t) id] = cell0;
    if (cudaMemcpyAsync(pend_R_[(size_t) id] + tk.size() * HCN, R_rows, (size_t) n * HCN * sizeof(float),
                        cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
        err = "mtp: keeping the window rows failed";
        return false;
    }
    tk.insert(tk.end(), next_tokens, next_tokens + n);
    return true;
}

bool MtpDrafter::catch_up(int id, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err) {
    if (!flush(id, err) || !use_store(id, err)) return false;
    return prefill_cur(R_rows, next_tokens, n, cell0, err);
}



bool MtpDrafter::draft_batch_slots(const int* ids, const float* const* R_rows, const int32_t* const* picks,
                                   const int64_t* pos0, const int* kept, int count, int n_steps,
                                   int32_t* out_dr, float* out_dp, int* out_n, int dr_stride, std::string& err) {
    using namespace basalt::kernels;
    if (count < 2 || count > max_t_ || n_steps < 1 || head_ == nullptr || !st_.kv_int8 || st_.kv_q4 || st_.kv_rot) {
        err = "mtp: draft_batch_slots unsupported args";
        return false;
    }
    const OnDevice on_device(device_);
    if (cs_busy_) {
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp batch: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        cs_busy_ = false;
    }
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    if (!qsa_dec_fused_supported(s)) { err = "mtp batch: fused qsa not supported"; return false; }
    const QsaAttnPools pools = qsa_attn_pools(st_);
    if (!qsa_dec_attn_supported(pools, s)) { err = "mtp batch: dec attn not supported"; return false; }

    // Step 0: flush and prefill any accepted tokens (kept[i] - 1) into each slot's KV store
    for (int i = 0; i < count; ++i) {
        if (!flush(ids[i], err)) return false;
        const int a = kept[i] - 1;
        if (a > 0) {
            if (!use_store(ids[i], err)) return false;
            if (!prefill_cur(R_rows[i], picks[i], a, pos0[i], err)) return false;
        }
    }

    // Step 1: gather each slot's anchor residual row into Rin_[i]
    const size_t r_bytes = (size_t) (HC * N) * sizeof(float);
    int32_t h_tok_cur[kMtpChainMax] = {};
    int64_t h_p_cur[kMtpChainMax] = {};
    for (int i = 0; i < count; ++i) {
        const int a = kept[i] - 1;
        if (cudaMemcpyAsync(Rin_ + (size_t) i * HC * N, R_rows[i] + (size_t) a * HC * N, r_bytes,
                            cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
            err = "mtp batch: gather anchor R failed";
            return false;
        }
        h_tok_cur[i] = picks[i][a];
        h_p_cur[i] = pos0[i] + a;
        out_n[i] = 0;
    }

    const WeightRef* we = wt_->find("token_embd.weight");
    if (!we) { err = "mtp: token_embd.weight is missing"; return false; }
    const size_t xq_row_bytes = native_q8_1_bytes((int) (NH * HD), 1);

    // Pre-stage all steps' step/pos metadata on device ONCE (eliminates per-step H2D & sync stalls!)
    const size_t need_steps = (size_t) n_steps * (size_t) count;
    if (need_steps > b_cap_steps_) {
        if (b_dr_dev_) cudaFree(b_dr_dev_);
        if (b_dp_dev_) cudaFree(b_dp_dev_);
        if (b_step_dev_) cudaFree(b_step_dev_);
        if (b_pos_dev_) cudaFree(b_pos_dev_);
        b_cap_steps_ = (std::max)(need_steps, (size_t) (kMtpChainMax * 16));
        cudaMalloc(&b_dr_dev_, b_cap_steps_ * sizeof(int32_t));
        cudaMalloc(&b_dp_dev_, b_cap_steps_ * sizeof(float));
        cudaMalloc(&b_step_dev_, b_cap_steps_ * 4 * sizeof(int32_t));
        cudaMalloc(&b_pos_dev_, b_cap_steps_ * (size_t) NH * sizeof(int32_t));
    }
    std::vector<int32_t> all_step(need_steps * 4);
    std::vector<int32_t> all_pos(need_steps * (size_t) NH);
    for (int st_i = 0; st_i < n_steps; ++st_i) {
        for (int i = 0; i < count; ++i) {
            const int64_t cell = h_p_cur[i] + st_i;
            const size_t idx = (size_t) st_i * (size_t) count + (size_t) i;
            all_step[idx * 4 + 0] = (int32_t) cell;
            all_step[idx * 4 + 1] = (int32_t) (cell + 1);
            all_step[idx * 4 + 2] = (int32_t) ((cell + 1) / 4);
            all_step[idx * 4 + 3] = (int32_t) (cell + 1);
            for (int64_t h = 0; h < NH; ++h) all_pos[idx * (size_t) NH + (size_t) h] = (int32_t) cell + rope_off();
        }
    }
    for (int i = 0; i < count; ++i) h_tok_[i] = h_tok_cur[i];
    cudaMemcpyAsync(tok_, h_tok_, (size_t) count * sizeof(int32_t), cudaMemcpyHostToDevice, cs_);
    cudaMemcpyAsync(b_step_dev_, all_step.data(), all_step.size() * sizeof(int32_t), cudaMemcpyHostToDevice, cs_);
    cudaMemcpyAsync(b_pos_dev_, all_pos.data(), all_pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice, cs_);

    for (int st_i = 0; st_i < n_steps; ++st_i) {
        const size_t step_off = (size_t) st_i * (size_t) count;
        int32_t* cur_step = b_step_dev_ + step_off * 4;
        int32_t* cur_pos = b_pos_dev_ + step_off * (size_t) NH;

        // Batched embedding + hidden branches (T = count in ONE launch!)
        if (const NativeEmbed* ne = native_embed()) {
            ne->gather_dev(tok_, count, emb_, cs_);
        } else {
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            embedding_gather_dev(codes, scales, offsets, tok_, count, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                 (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), emb_, cs_);
        }
        native_qsa_rms_norm_weighted(emb_, f32("pre_fc_norm_embedding.weight"), en_, (int) N, count, EPS, cs_);
        native_quantize_q8_1(en_, xq2_, (int) N, count, cs_);
        native_mmvq(GGML_Q8_0, q8("fc_embedding.weight"), xq2_, e2_, (int) N, (int) N, count, cs_);
        record_hidden(Rin_, count, xq_, cs_);
        add_streams_broadcast(h2_, e2_, R_, N, (int) HC, count, cs_);

        // Batched HC attn read + Q/K/V projections (T = count in ONE launch!)
        {
            FusedGrArgs fa[kMtpChainMax];
            for (int t = 0; t < count; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = f32("attn_hyper_connection.hc_norm.weight");
                fa[t].w_down = hc("attn_hyper_connection.input_mix_weight_down.weight");
                fa[t].w_up = hc("attn_hyper_connection.input_mix_weight_up.weight");
                fa[t].w_inject = bf16("attn_hyper_connection.block_inject_weight.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = inj_ + t * HC; fa[t].mixed = mixed_ + t * N;
            }
            fused_gr_read_multi(fa, count, xn_, cs_);
        }
        native_quantize_q8_1(mixed_, xq_, (int) N, count, cs_);
        native_mmvq(GGML_Q8_0, q8("self_attn.q_proj.weight"), xq_, qfull_, (int) N, (int) (NH * 2 * HD), count, cs_);
        native_mmvq(GGML_Q8_0, q8("self_attn.k_proj.weight"), xq_, kcur_, (int) N, (int) (NKV * HD), count, cs_);
        native_mmvq(GGML_Q8_0, q8("self_attn.v_proj.weight"), xq_, vcur_, (int) N, (int) (NKV * HD), count, cs_);
        {
            QsaDecQPost qp;
            qp.q_full = qfull_; qp.qcur = qcur_; qp.pos_q = cur_pos; qp.q_norm = f32("self_attn.q_norm.weight"); qp.eps = EPS;
            qsa_dec_q_post(qp, count, s, rope_scaling(), cs_);
        }

        // Per-slot 1-row KV append + dense attention (1 tiny layer per slot)
        for (int i = 0; i < count; ++i) {
            if (!use_store(ids[i], err)) return false;
            QsaDecKvPost kp;
            kp.kcur = kcur_ + (size_t) i * NKV * HD;
            kp.vcur = vcur_ + (size_t) i * NKV * HD;
            kp.pos_k = cur_pos + (size_t) i * NH;
            kp.pos_stride = (int) NH;
            kp.k_norm = f32("self_attn.k_norm.weight");
            kp.steps = cur_step + (size_t) i * 4;
            kp.k_q = st_.k_q; kp.v_q = st_.v_q; kp.k_scale = st_.k_scale; kp.v_scale = st_.v_scale;
            kp.page_table = st_.page_table; kp.host = st_.host; kp.eps = EPS;
            qsa_dec_kv_post(kp, 1, s, rope_scaling(), cs_);
            if (window_ > 0) window_ids(cur_step + (size_t) i * 4, 1, (int) window_, ident_, cap_, cs_);
            qsa_dec_attn(qcur_ + (size_t) i * NH * HD, pools, ident_, cur_step + (size_t) i * 4, cap_, s,
                         attn_scratch_, attn_ + (size_t) i * NH * HD, 1, cs_,
                         qfull_ + (size_t) i * NH * 2 * HD, attn32_ + (size_t) i * NH * HD,
                         (void*) (xq_ + (size_t) i * xq_row_bytes), nullptr, false);
            note_cells(h_p_cur[i] + st_i, h_p_cur[i] + st_i + 1);
        }

        // Batched O_proj + HC MLP + Router + MoE + Shared + Final Mixer + Draft Head (T = count in ONE pass!)
        native_mmvq(GGML_Q8_0, q8("self_attn.o_proj.weight"), xq_, bo_, (int) (NH * HD), (int) N, count, cs_);
        {
            FusedGrArgs fa[kMtpChainMax];
            for (int t = 0; t < count; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = true;
                fa[t].bo_prev = bo_ + t * N; fa[t].inj_prev = inj_ + t * HC;
                fa[t].w_norm = f32("mlp_hyper_connection.hc_norm.weight");
                fa[t].w_down = hc("mlp_hyper_connection.input_mix_weight_down.weight");
                fa[t].w_up = hc("mlp_hyper_connection.input_mix_weight_up.weight");
                fa[t].w_inject = bf16("mlp_hyper_connection.block_inject_weight.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = inj2_ + t * HC; fa[t].mixed = mixed_ + t * N;
            }
            fused_gr_read_multi(fa, count, xn_, cs_);
        }
        for (int t = 0; t < count; ++t) {
            bf16_gemv_fp32_mmvf(mixed_ + t * N, bf16("mlp.gate.weight"), logits_ + t * g.n_expert, (int) N, (int) g.n_expert, cs_);
            if (native_router_supported(g.n_expert, K) && g.norm_topk)
                native_router(logits_ + t * g.n_expert, ids_ + t * K, w_ + t * K, (int) g.n_expert, (int) K, cs_);
            else
                router_top10(logits_ + t * g.n_expert, 1, (int) g.n_expert, (int) K, ids_ + t * K, w_ + t * K, cs_, g.norm_topk);
        }
        if (experts_q8_0_) {
            moe_group_resident(ids_, (int) (count * K), (int) K, experts_, (int64_t) expert_blob_bytes_, grp_ptr_,
                               grp_start_, grp_counts_, hit_dst_, hit_slot_, cs_);
            const NativeExpertLayout L = native_expert_layout(experts_type_, experts_type_, g.n_embd, g.n_ff);
            native_quantize_q8_1(mixed_, hit_xq_, (int) N, count, cs_);
            native_expert_grouped(L, grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, (int64_t) count * K,
                                  (int64_t) count * K, hit_xq_, hit_scratch_, parts_, cs_);
        } else {
            moe_group_resident(ids_, (int) (count * K), (int) K, experts_, (int64_t) basalt::kernels::cpu::q2_blob_bytes(g.n_embd, g.n_ff), grp_ptr_,
                               grp_start_, grp_counts_, hit_dst_, hit_slot_, cs_);
            quantize_q8_0_scaled(mixed_, hit_xq_, hit_xs_, (int64_t) count * N, cs_);
            moe_grouped_s2(grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, (int64_t) count * K, (int64_t) count * K, hit_xq_,
                           hit_xs_, hit_scratch_, parts_, cs_);
        }
        NativeSharedWeights nsw;
        nsw.gate_type = GGML_Q8_0; nsw.gate_data = q8("mlp.shared_expert.gate_proj.weight");
        nsw.up_type = GGML_Q8_0; nsw.up_data = q8("mlp.shared_expert.up_proj.weight");
        nsw.down_type = GGML_Q8_0; nsw.down_data = q8("mlp.shared_expert.down_proj.weight");
        nsw.q8_1 = xq_;
        const SForm none{};
        for (int t = 0; t < count; ++t) {
            shared_expert(nullptr, nullptr, none, nullptr, nullptr, nullptr, none, nullptr, nullptr, nullptr, none,
                          nullptr, nullptr, nullptr, bf16("mlp.shared_expert_gate.weight"), sh_scratch_, shared_ + t * N,
                          N, g.n_ff, 32, cs_, mixed_ + t * N, &nsw);
            native_moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs_);
            gr_write(R_ + (size_t) t * HC * N, y_ + t * N, inj2_ + t * HC, gs, R_ + (size_t) t * HC * N, cs_);
        }
        {
            FusedGrArgs fa[kMtpChainMax];
            for (int t = 0; t < count; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = f32("hyper_connection_mixer.hc_norm.weight");
                fa[t].w_down = hc("hyper_connection_mixer.input_mix_weight_down.weight");
                fa[t].w_up = hc("hyper_connection_mixer.input_mix_weight_up.weight");
                fa[t].w_inject = nullptr; fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].mixed = sample_ + t * N;
            }
            fused_gr_read_multi(fa, count, xn_, cs_);
        }
        native_quantize_q8_1(sample_, xq_, (int) N, count, cs_);
        if (head_->i8() != nullptr) {
            w8a8_quantize(sample_, xq_, (int) N, count, cs_);
            w8a8_head(head_->i8(), (int) N, (int) n_vocab_, xq_, count, head_logits_, cs_);
        } else {
            native_mmvq(head_->type(), head_->weights(), xq_, head_logits_, (int) N, (int) n_vocab_, count, cs_);
        }
        if (!sample_greedy_top_prob(head_logits_, count, (int) n_vocab_, nullptr, out_ids_, probs_, cs_)) {
            SamplerParams sp;
            sp.greedy = true;
            sp.temperature = 0.0f;
            sample_tokens(head_logits_, count, (int) n_vocab_, nullptr, 0, sp, out_ids_, cs_);
            row_top_prob(head_logits_, count, (int) n_vocab_, out_ids_, probs_, cs_);
        }
        cudaMemcpyAsync(b_dr_dev_ + step_off, out_ids_, (size_t) count * sizeof(int32_t), cudaMemcpyDeviceToDevice, cs_);
        cudaMemcpyAsync(b_dp_dev_ + step_off, probs_, (size_t) count * sizeof(float), cudaMemcpyDeviceToDevice, cs_);
        if (st_i + 1 < n_steps) {
            cudaMemcpyAsync(tok_, out_ids_, (size_t) count * sizeof(int32_t), cudaMemcpyDeviceToDevice, cs_);
        }
        if (st_i + 1 < n_steps) {
            cudaMemcpyAsync(Rin_, R_, (size_t) count * r_bytes, cudaMemcpyDeviceToDevice, cs_);
        }
    }
    std::vector<int32_t> dr_h(need_steps);
    std::vector<float> dp_h(need_steps);
    cudaMemcpyAsync(dr_h.data(), b_dr_dev_, need_steps * sizeof(int32_t), cudaMemcpyDeviceToHost, cs_);
    cudaMemcpyAsync(dp_h.data(), b_dp_dev_, need_steps * sizeof(float), cudaMemcpyDeviceToHost, cs_);
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("mtp batch sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    for (int st_i = 0; st_i < n_steps; ++st_i) {
        for (int i = 0; i < count; ++i) {
            out_dr[i * dr_stride + st_i] = dr_h[(size_t) st_i * (size_t) count + (size_t) i];
            out_dp[i * dr_stride + st_i] = dp_h[(size_t) st_i * (size_t) count + (size_t) i];
            out_n[i] = st_i + 1;
        }
    }
    return true;
}

}
