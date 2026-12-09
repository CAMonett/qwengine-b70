#include "model/runtime.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "core/safetensors.h"
#include "kernels/vision/vision.h"
#include "qwengine/types.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace qwengine::model {
namespace {

constexpr int32_t kDefaultDraftVocab = 32768;

void try_set_device_flags() {
    const cudaError_t e = cudaSetDeviceFlags(cudaDeviceScheduleSpin | cudaDeviceMapHost);
    if (e == cudaErrorSetOnActiveProcess) {
        (void)cudaGetLastError();
    } else if (e != cudaSuccess) {
        throw std::runtime_error(std::string("cudaSetDeviceFlags failed: ") + cudaGetErrorString(e));
    }
}

}  // namespace

ModelRuntime::ModelRuntime(const RuntimeOptions& options) : options_(options) {
    if (options_.tp_size != 1 && options_.tp_size != 2) {
        throw std::invalid_argument("tp_size must be 1 or 2");
    }
    if (options_.max_parallel < 1 || options_.max_parallel > dims::kMaxParallel) {
        throw std::invalid_argument("max_parallel must be in [1, 8]");
    }
    if (options_.dflash_hops < 1 || options_.dflash_hops > 2) {
        throw std::invalid_argument("dflash_hops must be 1 or 2");
    }
    if (options_.prefill_chunk < dims::kMaxStepTokens ||
        options_.prefill_chunk % dims::kMaxStepTokens != 0) {
        throw std::invalid_argument("prefill_chunk must be a positive multiple of " +
                                    std::to_string(dims::kMaxStepTokens));
    }
    if (options_.logit_rows < dims::kMaxStepTokens) options_.logit_rows = dims::kMaxStepTokens;

    tp_size_ = options_.tp_size;
    if (tp_size_ == 1) {
        int cur_dev = 0;
        CUDA_CHECK(cudaGetDevice(&cur_dev));
        devices_[0] = cur_dev;
        devices_[1] = cur_dev;
    } else {
        devices_ = options_.devices;
        if (devices_[0] == devices_[1]) {
            throw std::invalid_argument("TP2 requires two distinct CUDA devices");
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    config_       = ModelConfig::from_model_dir(options_.model_dir);
    if (options_.max_context > config_.max_positions) {
        throw std::invalid_argument("max_context exceeds model max_position_embeddings (" +
                                    std::to_string(config_.max_positions) + ")");
    }

    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
        try_set_device_flags();
        int least_prio = 0, greatest_prio = 0;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
        CUDA_CHECK(cudaStreamCreateWithPriority(&stream_[std::size_t(r)], cudaStreamNonBlocking,
                                                greatest_prio));
        CUDA_CHECK(cudaStreamCreateWithPriority(&bg_stream_[std::size_t(r)], cudaStreamNonBlocking,
                                                least_prio));
        const int aux_prio = std::min(least_prio, greatest_prio + 1);
        CUDA_CHECK(cudaStreamCreateWithPriority(&aux_stream_[std::size_t(r)], cudaStreamNonBlocking,
                                                aux_prio));
    }
    CUDA_CHECK(cudaSetDevice(devices_[0]));

    const bool has_dflash = !options_.dflash_dir.empty();
    if (has_dflash) options_.mtp = false;

    try {
        if (tp_size_ == 2) {
            comm_ = std::make_unique<kernels::P2pComm>(devices_, options_.prefill_chunk);
        }

        SafetensorsModel sf(options_.model_dir);
        // Build the PLE store before streaming the weights: in anon mode this fills the
        // 19 GiB table first, so the ~46 GB weight stream through the page cache does not age it.
        {
            const int32_t eos =
                config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
            io::PleStoreOptions popt;
            popt.residency = options_.ple_residency;
            ple_store_     = std::make_unique<io::PleStore>(sf, eos, popt);
        }
        for (int r = 0; r < tp_size_; ++r) {
            CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
            WeightsOptions wopt;
            wopt.dense_bf16       = options_.dense_bf16;
            wopt.load_mtp_experts = options_.mtp;
            wopt.read_threads     = options_.read_threads;
            wopt.tp_size          = tp_size_;
            wopt.tp_rank          = r;
            weights_[std::size_t(r)] = ModelWeights::load(sf, stream_[std::size_t(r)], wopt);
        }

        CUDA_CHECK(cudaSetDevice(devices_[0]));
        if (options_.vision) {
            vision_weights_ = VisionWeights::load(sf, stream_[0]);
        }
        if (has_dflash) {
            dflash_weights_ =
                DFlashWeights::load(options_.dflash_dir, stream_[0], options_.dense_bf16);
        }

        if (options_.mtp || (has_dflash && options_.dflash_use_draft_head)) {
            const std::filesystem::path vocab_path = options_.model_dir / "draft-vocab.bin";
            std::error_code ec;
            const auto bytes = std::filesystem::file_size(vocab_path, ec);
            std::vector<int32_t> vocab;
            if (!ec && (bytes == 32768 * sizeof(int32_t) || bytes == 49152 * sizeof(int32_t))) {
                vocab.resize(bytes / sizeof(int32_t));
                std::ifstream in(vocab_path, std::ios::binary);
                if (!in.read(reinterpret_cast<char*>(vocab.data()), std::streamsize(bytes))) {
                    throw StartupError("cannot read " + vocab_path.string());
                }
            } else {
                // Qwen4 BPE IDs 0..N-33 are ordered by merge frequency rank; append the 32 core
                // control/special tokens (248044..248075: <|endoftext|>, <|im_end|>, </think>,
                // <tool_call>, etc.).
                int32_t draft_vocab_size = kDefaultDraftVocab;
                if (has_dflash) {
                    if (const char* env = std::getenv("QWENGINE_DFLASH_DRAFT_VOCAB")) {
                        const int v = std::atoi(env);
                        if (v == 32768 || v == 49152) draft_vocab_size = v;
                    }
                }
                constexpr int32_t kSpecialBase  = 248044;
                constexpr int32_t kSpecialCount = 32;
                const int32_t bpe_count         = draft_vocab_size - kSpecialCount;
                vocab.resize(std::size_t(draft_vocab_size));
                for (int32_t i = 0; i < bpe_count; ++i) vocab[std::size_t(i)] = i;
                for (int32_t i = 0; i < kSpecialCount; ++i) {
                    vocab[std::size_t(bpe_count + i)] = kSpecialBase + i;
                }
            }
            const Fp8Weight* lm_hi = tp_size_ == 2 ? &weights_[1].lm_head() : nullptr;
            weights_[0].build_draft_head(vocab, stream_[0], lm_hi);
            if (has_dflash) {
                dflash_in_draft_vocab_.assign(dims::kVocab, 0);
                for (int32_t id : vocab) {
                    if (id >= 0 && id < dims::kVocab) dflash_in_draft_vocab_[std::size_t(id)] = 1;
                }
                dflash_supp_.resize(std::size_t(options_.max_parallel));
                for (auto& slot_supp : dflash_supp_) {
                    slot_supp.stamp.assign(dims::kVocab, 0);
                    slot_supp.epoch = 1;
                }
                dflash_supp_stage_ = std::make_unique<PinnedHostBuffer>(
                    sizeof(int32_t) * (kernels::kDflashMaxSupplement + 4));
            }
            spdlog::info("Draft head: {} draft-vocabulary rows ({:.1f} MiB){}", vocab.size(),
                         double(vocab.size()) * dims::kHidden / double(1 << 20),
                         has_dflash ? " + 512-token per-sequence supplement" : "");
        }

        for (int r = 0; r < tp_size_; ++r) {
            CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
            StateOptions sopt;
            sopt.max_context  = options_.max_context;
            sopt.kv_format    = options_.kv;
            sopt.has_mtp      = options_.mtp;
            sopt.has_dflash   = (r == 0 && has_dflash);
            sopt.tp           = tp_size_;
            sopt.max_parallel = options_.max_parallel;
            state_[std::size_t(r)] = std::make_unique<ModelState>(sopt);

            WorkspaceOptions wsopt;
            wsopt.max_tokens = options_.prefill_chunk;
            wsopt.logit_rows = options_.logit_rows;
            wsopt.max_blocks = (state_[std::size_t(r)]->capacity() + 3) / 4;
            wsopt.dense_bf16 = options_.dense_bf16;
            wsopt.has_dflash = (r == 0 && has_dflash);
            wsopt.tp         = tp_size_;
            workspace_[std::size_t(r)] = std::make_unique<WorkspaceBuffer>(wsopt);

            cublas_[std::size_t(r)] = std::make_unique<kernels::CublasLtContext>();
        }
        CUDA_CHECK(cudaSetDevice(devices_[0]));

        const std::size_t ple_bytes =
            std::size_t(options_.prefill_chunk) * dims::kPleHeads * dims::kPleRowBytes;
        ple_buf_       = MappedHostBuffer(ple_bytes);
        input_staging_ = std::make_unique<PinnedHostBuffer>(
            sizeof(int32_t) * (6 * std::size_t(options_.prefill_chunk) + 64));
    } catch (const std::exception& e) {
        const std::string what = e.what();
        if (what.find("out of memory") != std::string::npos ||
            what.find("cudaMalloc") != std::string::npos) {
            throw StartupError("not enough GPU memory for qwengine (" + what +
                               "); stop other GPU processes or lower --ctx / --prefill-chunk");
        }
        throw;
    }

    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
        ForwardContext ctx;
        ctx.weights          = &weights_[std::size_t(r)];
        ctx.state            = state_[std::size_t(r)].get();
        ctx.ws               = &workspace_[std::size_t(r)]->get();
        ctx.ple_rows         = ple_staging_device();
        ctx.ple_weight_scale = ple_store_->weight_scale();
        ctx.dense_bf16       = options_.dense_bf16;
        ctx.fp8_path         = options_.fp8_path;
        ctx.cublas           = cublas_[std::size_t(r)].get();
        ctx.bg_stream        = bg_stream_[std::size_t(r)];
        ctx.aux_stream       = aux_stream_[std::size_t(r)];
        ctx.dflash           = (r == 0 && has_dflash) ? &dflash_weights_ : nullptr;
        ctx.comm             = comm_.get();
        ctx.tp_size          = tp_size_;
        ctx.tp_rank          = r;
        ctx.peer_lm_head     = (r == 0 && tp_size_ == 2) ? &weights_[1].lm_head() : nullptr;
        forward_[std::size_t(r)] = std::make_unique<Forward>(ctx);
    }
    CUDA_CHECK(cudaSetDevice(devices_[0]));

    reset_sequence();
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    spdlog::info("runtime ready in {:.1f} s: {}", secs, summary());
}

ModelRuntime::~ModelRuntime() {
    for (int r = tp_size_ - 1; r >= 0; --r) {
        const std::size_t idx = std::size_t(r);
        if (stream_[idx]) {
            cudaSetDevice(devices_[idx]);
            cudaStreamSynchronize(stream_[idx]);
            forward_[idx].reset();
            if (bg_stream_[idx]) {
                cudaStreamSynchronize(bg_stream_[idx]);
                cudaStreamDestroy(bg_stream_[idx]);
                bg_stream_[idx] = nullptr;
            }
            if (aux_stream_[idx]) {
                cudaStreamSynchronize(aux_stream_[idx]);
                cudaStreamDestroy(aux_stream_[idx]);
                aux_stream_[idx] = nullptr;
            }
            cudaStreamDestroy(stream_[idx]);
            stream_[idx] = nullptr;
            cublas_[idx].reset();
            workspace_[idx].reset();
            state_[idx].reset();
        }
    }
    comm_.reset();
    cudaSetDevice(devices_[0]);
}

void ModelRuntime::check_slot(int32_t slot) const {
    if (slot < 0 || slot >= options_.max_parallel) {
        throw std::out_of_range("slot out of range");
    }
}

void ModelRuntime::set_slot_page_table(int32_t slot, std::span<const int32_t> pages) {
    check_slot(slot);
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
        state_[std::size_t(r)]->set_page_table(slot, pages.data(), int32_t(pages.size()),
                                               stream_[std::size_t(r)]);
    }
    CUDA_CHECK(cudaSetDevice(devices_[0]));
    paged_mode_ = true;
}

void ModelRuntime::reset_sequence() {
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
        CUDA_CHECK(cudaStreamSynchronize(stream_[std::size_t(r)]));
        state_[std::size_t(r)]->reset(stream_[std::size_t(r)]);
    }
    CUDA_CHECK(cudaSetDevice(devices_[0]));
    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    for (int32_t s = 0; s < options_.max_parallel; ++s) {
        history_[std::size_t(s)]     = io::NgramHistory::start(eos);
        position_[std::size_t(s)]    = 0;
        mrope_delta_[std::size_t(s)] = 0;
        last_rows_[std::size_t(s)]   = 0;
        reset_dflash_supplement({}, s);
    }
    dflash_supp_synced_slot_ = -1;
    paged_mode_              = options_.max_parallel > 1;
}

void ModelRuntime::reset_slot(int32_t slot) {
    check_slot(slot);
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
        CUDA_CHECK(cudaStreamSynchronize(stream_[std::size_t(r)]));
        state_[std::size_t(r)]->reset_slot(slot, stream_[std::size_t(r)]);
        CUDA_CHECK(cudaStreamSynchronize(stream_[std::size_t(r)]));
    }
    CUDA_CHECK(cudaSetDevice(devices_[0]));
    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    history_[std::size_t(slot)]     = io::NgramHistory::start(eos);
    position_[std::size_t(slot)]    = 0;
    mrope_delta_[std::size_t(slot)] = 0;
    last_rows_[std::size_t(slot)]   = 0;
    reset_dflash_supplement({}, slot);
}

void ModelRuntime::reset_dflash_supplement(std::span<const int32_t> seed_tokens, int32_t slot) {
    if (dflash_in_draft_vocab_.empty()) return;
    check_slot(slot);
    DFlashSlotSupp& st = dflash_supp_[std::size_t(slot)];
    if (++st.epoch == 0) {
        std::fill(st.stamp.begin(), st.stamp.end(), 0u);
        st.epoch = 1;
    }
    st.count     = 0;
    st.write_pos = 0;
    st.dirty     = true;
    if (dflash_supp_synced_slot_ == slot) dflash_supp_synced_slot_ = -1;
    if (!seed_tokens.empty()) note_dflash_tokens(seed_tokens, slot);
}

void ModelRuntime::note_dflash_tokens(std::span<const int32_t> tokens, int32_t slot) {
    if (dflash_in_draft_vocab_.empty()) return;
    check_slot(slot);
    DFlashSlotSupp& st = dflash_supp_[std::size_t(slot)];
    const uint32_t ep  = st.epoch;
    for (const int32_t tok : tokens) {
        if (tok < 0 || tok >= dims::kVocab) continue;
        if (dflash_in_draft_vocab_[std::size_t(tok)]) continue;
        if (st.stamp[std::size_t(tok)] == ep) continue;
        if (st.count < kernels::kDflashMaxSupplement) {
            st.ids[std::size_t(st.count++)] = tok;
        } else {
            const int32_t old_tok             = st.ids[std::size_t(st.write_pos)];
            st.stamp[std::size_t(old_tok)]    = 0u;
            st.ids[std::size_t(st.write_pos)] = tok;
            st.write_pos = (st.write_pos + 1) % kernels::kDflashMaxSupplement;
        }
        st.stamp[std::size_t(tok)] = ep;
        st.dirty                   = true;
    }
}

void ModelRuntime::sync_dflash_supplement(cudaStream_t s, int32_t slot) {
    if (dflash_in_draft_vocab_.empty() || !dflash_supp_stage_) return;
    check_slot(slot);
    DFlashSlotSupp& st = dflash_supp_[std::size_t(slot)];
    if (!st.dirty && dflash_supp_synced_slot_ == slot) return;
    auto* stage = static_cast<int32_t*>(dflash_supp_stage_->data());
    stage[0]    = st.count;
    if (st.count > 0) {
        std::memcpy(stage + 4, st.ids.data(), sizeof(int32_t) * std::size_t(st.count));
        CUDA_CHECK(cudaMemcpyAsync(ws(0).dflash_supp_ids, stage + 4,
                                   sizeof(int32_t) * std::size_t(st.count),
                                   cudaMemcpyHostToDevice, s));
    }
    CUDA_CHECK(cudaMemcpyAsync(ws(0).dflash_supp_count, stage, sizeof(int32_t),
                               cudaMemcpyHostToDevice, s));
    st.dirty                 = false;
    dflash_supp_synced_slot_ = slot;
}

uint32_t ModelRuntime::next_seq() {
    ++seq_;
    if (seq_ == 0) seq_ = 1;
    return seq_;
}

void ModelRuntime::commit(std::span<const int32_t> tokens, int32_t slot) {
    check_slot(slot);
    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    history_[std::size_t(slot)] =
        history_[std::size_t(slot)].advanced(tokens.data(), int(tokens.size()), eos);
    position_[std::size_t(slot)] += int32_t(tokens.size());
    note_dflash_tokens(tokens, slot);
}

void ModelRuntime::prefill(std::span<const int32_t> tokens, const PrefillHooks* hooks,
                           std::optional<int32_t> next_token, int32_t slot,
                           std::span<const ImageSpan> images) {
    check_slot(slot);
    if (tokens.empty()) return;
    if (position_[std::size_t(slot)] + int64_t(tokens.size()) > options_.max_context) {
        throw std::length_error("prompt exceeds the context capacity");
    }

    // Encode any images in this prefill suffix and build exact Qwen4 3D M-RoPE coordinates.
    std::array<DeviceBuffer, 2> vis_embeds_dev{};
    std::vector<int32_t> mrope_pos;
    std::vector<int32_t> rope_next_after;
    std::vector<int32_t> visual_token_idx;
    if (!images.empty()) {
        if (!vision_weights_.loaded()) {
            throw std::runtime_error("ModelRuntime::prefill: vision encoder weights are not loaded");
        }
        struct VisualBlock {
            int32_t offset   = 0;
            int32_t gt_slice = 1;
            int32_t llm_h    = 0;
            int32_t llm_w    = 0;
        };
        std::int32_t total_patches = 0;
        std::int32_t total_merged  = 0;
        int32_t prev_end           = 0;
        std::vector<kernels::VisionGridThw> grids;
        std::vector<VisualBlock> blocks;
        grids.reserve(images.size());
        blocks.reserve(images.size());
        for (const auto& sp : images) {
            if (!sp.image) throw std::invalid_argument("ImageSpan: null image");
            const auto& img    = *sp.image;
            const int32_t llm_h = img.grid_h / kernels::vision_dims::kSpatialMerge;
            const int32_t llm_w = img.grid_w / kernels::vision_dims::kSpatialMerge;
            if (img.grid_t <= 0 || llm_h <= 0 || llm_w <= 0 ||
                (img.grid_h % kernels::vision_dims::kSpatialMerge) != 0 ||
                (img.grid_w % kernels::vision_dims::kSpatialMerge) != 0) {
                throw std::invalid_argument("ImageSpan: invalid image/video grid");
            }
            if (sp.frame_token_offsets.empty()) {
                if (sp.token_offset < prev_end ||
                    sp.token_offset + sp.token_count > static_cast<int32_t>(tokens.size())) {
                    throw std::invalid_argument("ImageSpan: out of range or overlapping");
                }
                if (sp.token_count != img.num_merged_tokens()) {
                    throw std::invalid_argument("ImageSpan: token_count mismatch with image grid");
                }
                blocks.push_back(VisualBlock{sp.token_offset, img.grid_t, llm_h, llm_w});
                prev_end = sp.token_offset + sp.token_count;
            } else {
                if (static_cast<int32_t>(sp.frame_token_offsets.size()) != img.grid_t) {
                    throw std::invalid_argument(
                        "ImageSpan: frame_token_offsets size mismatch with grid_t");
                }
                const int32_t per_frame = llm_h * llm_w;
                for (const int32_t foff : sp.frame_token_offsets) {
                    if (foff < prev_end || foff + per_frame > static_cast<int32_t>(tokens.size())) {
                        throw std::invalid_argument(
                            "ImageSpan: video frame offset out of range or overlapping");
                    }
                    blocks.push_back(VisualBlock{foff, 1, llm_h, llm_w});
                    prev_end = foff + per_frame;
                }
            }
            total_patches += img.num_patches();
            total_merged += img.num_merged_tokens();
            grids.push_back({img.grid_t, img.grid_h, img.grid_w});
        }

        const auto vt0 = std::chrono::steady_clock::now();
        std::vector<std::uint16_t> patches_host;
        patches_host.reserve(static_cast<std::size_t>(total_patches) *
                             kernels::vision_dims::kPatchDim);
        for (const auto& sp : images) {
            patches_host.insert(patches_host.end(), sp.image->patches_bf16.begin(),
                                sp.image->patches_bf16.end());
        }

        CUDA_CHECK(cudaSetDevice(devices_[0]));
        CUDA_CHECK(cudaStreamSynchronize(stream_[0]));
        const std::size_t patch_bytes = patches_host.size() * sizeof(std::uint16_t);
        const std::size_t embed_bytes =
            static_cast<std::size_t>(total_merged) * dims::kHidden * sizeof(__nv_bfloat16);
        DeviceBuffer patches_dev(patch_bytes);
        vis_embeds_dev[0] = DeviceBuffer(embed_bytes);
        const std::size_t vis_ws_bytes = kernels::vision_encode_workspace_bytes(total_patches);
        DeviceBuffer vis_ws(vis_ws_bytes);

        CUDA_CHECK(cudaMemcpyAsync(patches_dev.p, patches_host.data(), patch_bytes,
                                   cudaMemcpyHostToDevice, stream_[0]));
        kernels::vision_encode(vision_weights_.weights(),
                               static_cast<const __nv_bfloat16*>(patches_dev.p), grids,
                               static_cast<__nv_bfloat16*>(vis_embeds_dev[0].p), vis_ws.p,
                               vis_ws_bytes, stream_[0]);
        CUDA_CHECK(cudaStreamSynchronize(stream_[0]));
        const double vis_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - vt0)
                .count();
        spdlog::info("vision_encode: {} media item(s), {} patches -> {} visual tokens in {:.1f} ms",
                     images.size(), total_patches, total_merged, vis_ms);

        if (tp_size_ == 2) {
            std::vector<std::uint16_t> vis_host(static_cast<std::size_t>(total_merged) *
                                                dims::kHidden);
            CUDA_CHECK(cudaMemcpy(vis_host.data(), vis_embeds_dev[0].p, embed_bytes,
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaSetDevice(devices_[1]));
            CUDA_CHECK(cudaStreamSynchronize(stream_[1]));
            vis_embeds_dev[1] = DeviceBuffer(embed_bytes);
            CUDA_CHECK(cudaMemcpyAsync(vis_embeds_dev[1].p, vis_host.data(), embed_bytes,
                                       cudaMemcpyHostToDevice, stream_[1]));
            CUDA_CHECK(cudaStreamSynchronize(stream_[1]));
            CUDA_CHECK(cudaSetDevice(devices_[0]));
        }

        // Compute exact Qwen4 interleaved 3D M-RoPE coordinates and per-token post-span 1D pos.
        mrope_pos.resize(tokens.size() * 3);
        rope_next_after.resize(tokens.size());
        visual_token_idx.reserve(static_cast<std::size_t>(total_merged));
        int32_t cur_pos = position_[std::size_t(slot)] + mrope_delta_[std::size_t(slot)];
        std::size_t blk_i = 0;
        std::size_t t = 0;
        while (t < tokens.size()) {
            if (blk_i < blocks.size() && static_cast<int32_t>(t) == blocks[blk_i].offset) {
                const VisualBlock& blk   = blocks[blk_i];
                const int32_t next_after = cur_pos + std::max({blk.gt_slice, blk.llm_h, blk.llm_w});
                std::size_t k = 0;
                for (int32_t it = 0; it < blk.gt_slice; ++it) {
                    for (int32_t ih = 0; ih < blk.llm_h; ++ih) {
                        for (int32_t iw = 0; iw < blk.llm_w; ++iw) {
                            const std::size_t idx = t + k;
                            mrope_pos[idx * 3 + 0] = cur_pos + it;
                            mrope_pos[idx * 3 + 1] = cur_pos + ih;
                            mrope_pos[idx * 3 + 2] = cur_pos + iw;
                            rope_next_after[idx]   = next_after;
                            visual_token_idx.push_back(static_cast<int32_t>(idx));
                            ++k;
                        }
                    }
                }
                cur_pos = next_after;
                t += k;
                ++blk_i;
            } else {
                mrope_pos[t * 3 + 0] = cur_pos;
                mrope_pos[t * 3 + 1] = cur_pos;
                mrope_pos[t * 3 + 2] = cur_pos;
                ++cur_pos;
                rope_next_after[t] = cur_pos;
                ++t;
            }
        }
    }

    note_dflash_tokens(tokens, slot);
    std::size_t done = 0;
    std::size_t vis_cursor = 0;
    std::vector<int32_t> chunk_vis_indices;
    while (done < tokens.size()) {
        int32_t T =
            int32_t(std::min<std::size_t>(std::size_t(options_.prefill_chunk), tokens.size() - done));
        // Snapshot hooks see exact 4096-token boundaries even with nondivisor chunk sizes.
        if (hooks && hooks->after_chunk) {
            T = std::min(T, 4096 - position_[std::size_t(slot)] % 4096);
        }
        const bool last     = done + std::size_t(T) == tokens.size();
        const bool has_next = !last || next_token.has_value();
        const int32_t next  = last ? next_token.value_or(0) : tokens[done + std::size_t(T)];

        ChunkVisual cv{};
        const ChunkVisual* cv_ptr = nullptr;
        if (!images.empty()) {
            chunk_vis_indices.clear();
            const std::size_t vis_start = vis_cursor;
            const int32_t chunk_end = static_cast<int32_t>(done) + T;
            while (vis_cursor < visual_token_idx.size() &&
                   visual_token_idx[vis_cursor] < chunk_end) {
                chunk_vis_indices.push_back(visual_token_idx[vis_cursor] -
                                            static_cast<int32_t>(done));
                ++vis_cursor;
            }
            cv.mrope_positions = mrope_pos.data() + done * 3;
            cv.visual_indices  = chunk_vis_indices.data();
            cv.num_visual      = static_cast<int32_t>(chunk_vis_indices.size());
            if (cv.num_visual > 0) {
                for (int r = 0; r < tp_size_; ++r) {
                    cv.visual_embeds[std::size_t(r)] =
                        static_cast<const __nv_bfloat16*>(vis_embeds_dev[std::size_t(r)].p) +
                        vis_start * dims::kHidden;
                }
            }
            cv.end_mrope_delta =
                rope_next_after[done + std::size_t(T) - 1] - (position_[std::size_t(slot)] + T);
            cv.update_mrope_delta = true;
            cv_ptr                = &cv;
        }
        prefill_chunk(tokens.data() + done, T, has_next, next, hooks, slot, cv_ptr);
        done += std::size_t(T);
    }
}

void ModelRuntime::prefill_one_chunk(std::span<const int32_t> tokens,
                                     std::optional<int32_t> next_token, const PrefillHooks* hooks,
                                     int32_t slot) {
    check_slot(slot);
    if (tokens.empty()) return;
    if (int32_t(tokens.size()) > options_.prefill_chunk) {
        throw std::invalid_argument("prefill_one_chunk: chunk exceeds prefill_chunk");
    }
    if (position_[std::size_t(slot)] + int64_t(tokens.size()) > options_.max_context) {
        throw std::length_error("prompt exceeds the context capacity");
    }
    note_dflash_tokens(tokens, slot);
    prefill_chunk(tokens.data(), int32_t(tokens.size()), next_token.has_value(),
                  next_token.value_or(0), hooks, slot, nullptr);
}

void ModelRuntime::prefill_chunk(const int32_t* tokens, int32_t T, bool has_next, int32_t next,
                                 const PrefillHooks* hooks, int32_t slot,
                                 const ChunkVisual* visual) {
    const int32_t p0 = position_[std::size_t(slot)];
    auto sync_all    = [&] {
        for (int r = 0; r < tp_size_; ++r) {
            CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
            CUDA_CHECK(cudaStreamSynchronize(stream_[std::size_t(r)]));
        }
        CUDA_CHECK(cudaSetDevice(devices_[0]));
    };

    auto* stage = static_cast<int32_t*>(input_staging_->data());
    sync_all();
    std::memcpy(stage, tokens, sizeof(int32_t) * std::size_t(T));
    stage[T]     = has_next ? next : 0;
    int32_t* pos = stage + T + 1;
    for (int32_t t = 0; t < T; ++t) pos[t] = p0 + t;

    int32_t* mrope_stage = pos + T;
    int32_t* vis_idx_stage = mrope_stage + 3 * T;
    if (visual != nullptr && visual->mrope_positions != nullptr) {
        std::memcpy(mrope_stage, visual->mrope_positions,
                    sizeof(int32_t) * std::size_t(T) * 3);
        if (visual->num_visual > 0) {
            std::memcpy(vis_idx_stage, visual->visual_indices,
                        sizeof(int32_t) * std::size_t(visual->num_visual));
        }
    }

    // Gather FP8 PLE rows from host RAM/mmap into host-mapped pinned staging before layer 1.
    ple_store_->gather_tokens(tokens, T, history_[std::size_t(slot)], ple_staging_host());

    std::array<StepIo, 2> io{};
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
        Workspace& w = ws(r);
        CUDA_CHECK(cudaMemcpyAsync(w.tokens, stage, sizeof(int32_t) * std::size_t(T + 1),
                                   cudaMemcpyHostToDevice, stream_[std::size_t(r)]));
        CUDA_CHECK(cudaMemcpyAsync(w.positions, pos, sizeof(int32_t) * std::size_t(T),
                                   cudaMemcpyHostToDevice, stream_[std::size_t(r)]));
        io[std::size_t(r)].T             = T;
        io[std::size_t(r)].tokens        = w.tokens;
        io[std::size_t(r)].positions     = w.positions;
        io[std::size_t(r)].pass          = Pass::Prefill;
        io[std::size_t(r)].last_position = p0 + T - 1;
        io[std::size_t(r)].slot          = slot;
        if (paged_mode_) {
            io[std::size_t(r)].page_table.tables = state_[std::size_t(r)]->page_table_row(slot);
            io[std::size_t(r)].page_table.stride = state_[std::size_t(r)]->num_pages();
        }
        if (visual != nullptr && visual->mrope_positions != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(w.mrope_positions, mrope_stage,
                                       sizeof(int32_t) * std::size_t(T) * 3,
                                       cudaMemcpyHostToDevice, stream_[std::size_t(r)]));
            io[std::size_t(r)].mrope_positions = w.mrope_positions;
            if (visual->num_visual > 0) {
                CUDA_CHECK(cudaMemcpyAsync(w.visual_indices, vis_idx_stage,
                                           sizeof(int32_t) * std::size_t(visual->num_visual),
                                           cudaMemcpyHostToDevice, stream_[std::size_t(r)]));
                io[std::size_t(r)].visual_embeds  = visual->visual_embeds[std::size_t(r)];
                io[std::size_t(r)].visual_indices = w.visual_indices;
                io[std::size_t(r)].num_visual     = visual->num_visual;
            }
        }
        forward_[std::size_t(r)]->embed(io[std::size_t(r)], stream_[std::size_t(r)]);
    }
    if (hooks && hooks->after_layer) {
        sync_all();
        hooks->after_layer(-1, p0, T);
    }
    for (int32_t l = 0; l < dims::kLayers; ++l) {
        for (int r = 0; r < tp_size_; ++r) {
            CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
            forward_[std::size_t(r)]->layer_attn(l, io[std::size_t(r)], stream_[std::size_t(r)]);
        }
        for (int r = 0; r < tp_size_; ++r) {
            CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
            forward_[std::size_t(r)]->layer_moe(l, io[std::size_t(r)], stream_[std::size_t(r)]);
        }
        if (hooks && hooks->after_layer) {
            sync_all();
            hooks->after_layer(l, p0, T);
        }
    }
    if (hooks && hooks->on_logits) {
        for (int r = 0; r < tp_size_; ++r) {
            CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
            Workspace& w = ws(r);
            forward_[std::size_t(r)]->final_mixer(weights_[std::size_t(r)].mixer(), w.X, T, w.mix,
                                                  stream_[std::size_t(r)]);
        }
        for (int32_t r0 = 0; r0 < T; r0 += options_.logit_rows) {
            const int32_t rows = std::min(options_.logit_rows, T - r0);
            if (tp_size_ == 1) {
                CUDA_CHECK(cudaSetDevice(devices_[0]));
                Workspace& w0 = ws(0);
                forward_[0]->lm_head(w0.mix + std::size_t(r0) * dims::kHidden, rows, w0.logits,
                                     stream_[0]);
                CUDA_CHECK(cudaStreamSynchronize(stream_[0]));
                hooks->on_logits(p0 + r0, rows, w0.logits);
            } else {
                const int32_t half = dims::kVocab / 2;
                Workspace& w0      = ws(0);
                Workspace& w1      = ws(1);
                CUDA_CHECK(cudaSetDevice(devices_[0]));
                float* lo_out = (rows == 1) ? w0.logits : w0.logits_shard;
                forward_[0]->lm_head(w0.mix + std::size_t(r0) * dims::kHidden, rows, lo_out,
                                     stream_[0]);
                CUDA_CHECK(cudaSetDevice(devices_[1]));
                forward_[1]->lm_head(w1.mix + std::size_t(r0) * dims::kHidden, rows,
                                     w1.logits_shard, stream_[1]);
                comm_->gather_logits_hi_f32(1, rows, half, half, dims::kVocab, w1.logits_shard,
                                            w0.logits, stream_[1]);
                CUDA_CHECK(cudaSetDevice(devices_[0]));
                comm_->gather_logits_hi_f32(0, rows, half, half, dims::kVocab,
                                            rows == 1 ? nullptr : w0.logits_shard, w0.logits,
                                            stream_[0]);
                sync_all();
                hooks->on_logits(p0 + r0, rows, w0.logits);
            }
        }
    }
    if (options_.mtp) {
        const int32_t cols = has_next ? T : T - 1;
        if (cols > 0) {
            for (int r = 0; r < tp_size_; ++r) {
                CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
                Workspace& w      = ws(r);
                StepIo mio        = io[std::size_t(r)];
                mio.T             = cols;
                mio.tokens        = w.tokens + 1;
                mio.last_position = p0 + cols - 1;
                forward_[std::size_t(r)]->mtp_layer_prefill(w.X, mio, stream_[std::size_t(r)]);
            }
        }
    }
    if (dflash_weights_.loaded()) {
        CUDA_CHECK(cudaSetDevice(devices_[0]));
        forward_[0]->dflash_context_materialize(T, nullptr, nullptr, p0, stream_[0], slot, nullptr);
    }
    if (visual != nullptr && visual->update_mrope_delta) {
        mrope_delta_[std::size_t(slot)] = visual->end_mrope_delta;
        for (int r = 0; r < tp_size_; ++r) {
            CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
            CUDA_CHECK(cudaMemcpyAsync(state_[std::size_t(r)]->mrope_delta(slot),
                                       &mrope_delta_[std::size_t(slot)], sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream_[std::size_t(r)]));
        }
    }
    sync_all();

    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    history_[std::size_t(slot)] = history_[std::size_t(slot)].advanced(tokens, T, eos);
    position_[std::size_t(slot)] += T;
    last_rows_[std::size_t(slot)] = T;
    if (hooks && hooks->after_chunk) hooks->after_chunk(position_[std::size_t(slot)]);
}

std::size_t ModelRuntime::snapshot_bytes() const {
    std::size_t total = 0;
    for (int r = 0; r < tp_size_; ++r) {
        for (const auto& reg : state_[std::size_t(r)]->snapshot_regions(0)) {
            total += (reg.bytes + 255) / 256 * 256;
        }
    }
    return total;
}

void ModelRuntime::snapshot_to(void* host, int32_t slot) const {
    check_slot(slot);
    auto* dst = static_cast<unsigned char*>(host);
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
        cudaStream_t s = stream_[std::size_t(r)];
        CUDA_CHECK(cudaStreamSynchronize(s));
        for (const auto& reg : state_[std::size_t(r)]->snapshot_regions(slot)) {
            CUDA_CHECK(cudaMemcpyAsync(dst, reg.data, reg.bytes, cudaMemcpyDeviceToHost, s));
            dst += (reg.bytes + 255) / 256 * 256;
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
    }
    CUDA_CHECK(cudaSetDevice(devices_[0]));
}

void ModelRuntime::restore_from(const void* host, int32_t position,
                                const io::NgramHistory& history, int32_t slot) {
    check_slot(slot);
    if (position < 0 || position > options_.max_context) {
        throw std::out_of_range("snapshot position");
    }
    const auto* src = static_cast<const unsigned char*>(host);
    for (int r = 0; r < tp_size_; ++r) {
        CUDA_CHECK(cudaSetDevice(devices_[std::size_t(r)]));
        cudaStream_t s = stream_[std::size_t(r)];
        CUDA_CHECK(cudaStreamSynchronize(s));
        for (const auto& reg : state_[std::size_t(r)]->snapshot_regions(slot)) {
            CUDA_CHECK(cudaMemcpyAsync(reg.data, src, reg.bytes, cudaMemcpyHostToDevice, s));
            if (r == 0 && reg.data == state_[0]->mrope_delta(slot)) {
                std::memcpy(&mrope_delta_[std::size_t(slot)], src, sizeof(int32_t));
            }
            src += (reg.bytes + 255) / 256 * 256;
        }
        const kernels::GdnStepControl control{slot, slot, 0, 0};
        CUDA_CHECK(cudaMemcpyAsync(state_[std::size_t(r)]->gdn_control(), &control, sizeof(control),
                                   cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
    }
    CUDA_CHECK(cudaSetDevice(devices_[0]));
    position_[std::size_t(slot)]  = position;
    history_[std::size_t(slot)]   = history;
    last_rows_[std::size_t(slot)] = 0;
}

std::string ModelRuntime::summary() const {
    constexpr double kGiB = double(1ull << 30);
    std::ostringstream o;
    o << std::fixed << std::setprecision(2);
    if (tp_size_ == 2) {
        o << "tp 2 (gpus " << devices_[0] << "," << devices_[1] << "), per-gpu: ";
    }
    o << "dense " << double(weights_[0].dense_vram_bytes()) / kGiB << " GiB, "
      << "NVFP4 experts " << double(weights_[0].experts_vram_bytes()) / kGiB << " GiB, "
      << "state " << double(state_[0]->bytes()) / kGiB << " GiB, "
      << "workspace " << double(workspace_[0]->bytes()) / kGiB << " GiB, "
      << "PLE " << io::ple_residency_name(ple_store_->residency()) << " "
      << double(ple_store_->table_bytes()) / kGiB << " GiB, "
      << "ctx " << options_.max_context << ", chunk " << options_.prefill_chunk << ", kv "
      << (options_.kv == kernels::QsaKvFormat::K8V4   ? "k8v4"
          : options_.kv == kernels::QsaKvFormat::K8V8 ? "k8v8"
                                                      : "bf16")
      << ", dense " << (options_.dense_bf16 ? "bf16" : "fp8")
      << ", mtp " << (options_.mtp ? "on" : "off");
    if (options_.max_parallel > 1) {
        o << ", parallel " << options_.max_parallel;
    }
    if (dflash_weights_.loaded()) {
        o << ", dflash2 " << double(dflash_weights_.vram_bytes()) / kGiB << " GiB";
    }
    if (vision_weights_.loaded()) {
        o << ", vision " << double(vision_weights_.vram_bytes()) / kGiB << " GiB";
    }
    return o.str();
}

}  // namespace qwengine::model
