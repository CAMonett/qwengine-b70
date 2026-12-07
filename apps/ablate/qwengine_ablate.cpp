// Persistent JSON-line GPU worker for Heretic-style directional abliteration of Qwen4-35B-A3B.
// Loads the model once into VRAM and serves tokenize / capture_reads / set_ablation / generate /
// logprobs_topk / kld_against commands over stdin/stdout (all diagnostics go to stderr).

#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/head/head.h"
#include "model/runtime.h"
#include "model/step_graph.h"
#include "model/step_kernels.h"
#include "text/frontend.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {

using json  = nlohmann::json;
using Clock = std::chrono::steady_clock;

constexpr int32_t kThinkEndToken = 248069;

double elapsed_sec(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

std::filesystem::path resolve_tokenizer_dir(const std::filesystem::path& model_dir) {
    if (std::filesystem::exists(model_dir / "tokenizer-compat" / "tokenizer.json")) {
        return model_dir / "tokenizer-compat";
    }
    if (std::filesystem::exists(model_dir / "tokenizer" / "tokenizer.json")) {
        return model_dir / "tokenizer";
    }
    return model_dir;
}

template <typename T>
std::vector<T> read_bin(const std::string& path, std::size_t expected_elems = 0) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open binary file for read: " + path);
    const std::streamsize bytes = in.tellg();
    if (bytes < 0 || std::size_t(bytes) % sizeof(T) != 0) {
        throw std::runtime_error("invalid binary file size: " + path);
    }
    const std::size_t n = std::size_t(bytes) / sizeof(T);
    if (expected_elems > 0 && n != expected_elems) {
        throw std::runtime_error("unexpected element count in " + path + ": got " +
                                 std::to_string(n) + ", expected " +
                                 std::to_string(expected_elems));
    }
    std::vector<T> out(n);
    in.seekg(0);
    if (bytes > 0 && !in.read(reinterpret_cast<char*>(out.data()), bytes)) {
        throw std::runtime_error("failed reading binary file: " + path);
    }
    return out;
}

template <typename T>
void write_bin(const std::string& path, const std::vector<T>& data) {
    std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open binary file for write: " + path);
    if (!data.empty()) {
        out.write(reinterpret_cast<const char*>(data.data()),
                  std::streamsize(data.size() * sizeof(T)));
    }
    if (!out) throw std::runtime_error("failed writing binary file: " + path);
}

qwengine::ChatRole parse_role(std::string_view role) {
    if (role == "system") return qwengine::ChatRole::System;
    if (role == "developer") return qwengine::ChatRole::Developer;
    if (role == "user") return qwengine::ChatRole::User;
    if (role == "assistant") return qwengine::ChatRole::Assistant;
    if (role == "tool") return qwengine::ChatRole::Tool;
    throw std::invalid_argument("unknown role: " + std::string(role));
}

struct CliArgs {
    std::filesystem::path model_dir;
    int32_t max_context   = 16384;
    int32_t prefill_chunk = 2048;
    qwengine::kernels::QsaKvFormat kv = qwengine::kernels::QsaKvFormat::K8V8;
    bool dense_bf16 = false;
    bool mtp        = true;
    bool graphs     = true;
    int read_threads = 8;
};

CliArgs parse_args(int argc, char** argv) {
    CliArgs args;
    for (int i = 1; i < argc; ++i) {
        std::string_view a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + flag);
            return argv[++i];
        };
        if (a == "--model-dir") {
            args.model_dir = need("--model-dir");
        } else if (a == "--ctx") {
            args.max_context = std::stoi(need("--ctx"));
        } else if (a == "--prefill-chunk") {
            args.prefill_chunk = std::stoi(need("--prefill-chunk"));
        } else if (a == "--kv") {
            const std::string v = need("--kv");
            if (v == "k8v8") args.kv = qwengine::kernels::QsaKvFormat::K8V8;
            else if (v == "k8v4") args.kv = qwengine::kernels::QsaKvFormat::K8V4;
            else if (v == "bf16") args.kv = qwengine::kernels::QsaKvFormat::BF16;
            else throw std::invalid_argument("unknown --kv: " + v);
        } else if (a == "--dense-bf16") {
            args.dense_bf16 = true;
        } else if (a == "--no-mtp") {
            args.mtp = false;
        } else if (a == "--no-graphs") {
            args.graphs = false;
        } else if (a == "--read-threads") {
            args.read_threads = std::stoi(need("--read-threads"));
        } else {
            throw std::invalid_argument("unknown option: " + std::string(a));
        }
    }
    if (args.model_dir.empty()) throw std::invalid_argument("--model-dir is required");
    return args;
}

class AblationWorker {
public:
    explicit AblationWorker(const CliArgs& args)
        : frontend_(qwengine::text::Frontend::load(
              resolve_tokenizer_dir(args.model_dir),
              qwengine::text::FrontendOptions{{}, std::uint32_t(args.max_context)})),
          rt_([&] {
              qwengine::model::RuntimeOptions ropt;
              ropt.model_dir     = args.model_dir;
              ropt.max_context   = args.max_context;
              ropt.prefill_chunk = args.prefill_chunk;
              ropt.kv            = args.kv;
              ropt.dense_bf16    = args.dense_bf16;
              ropt.mtp           = args.mtp;
              ropt.logit_rows    = 16;
              ropt.read_threads  = args.read_threads;
              return ropt;
          }()),
          runner_(rt_, args.graphs, args.mtp) {
        using namespace qwengine::dims;
        // Allocate persistent rank-2 ablation buffers in VRAM.
        d_dir_attn_  = qwengine::DeviceBuffer(sizeof(float) * kLayers * kHidden);
        d_dir_mlp_   = qwengine::DeviceBuffer(sizeof(float) * kLayers * kHidden);
        d_w_attn_    = qwengine::DeviceBuffer(sizeof(float) * kLayers);
        d_w_mlp_     = qwengine::DeviceBuffer(sizeof(float) * kLayers);
        d_dir2_attn_ = qwengine::DeviceBuffer(sizeof(float) * kLayers * kHidden);
        d_dir2_mlp_  = qwengine::DeviceBuffer(sizeof(float) * kLayers * kHidden);
        d_w2_attn_   = qwengine::DeviceBuffer(sizeof(float) * kLayers);
        d_w2_mlp_    = qwengine::DeviceBuffer(sizeof(float) * kLayers);
        d_dir_attn_.fill(0);
        d_dir_mlp_.fill(0);
        d_w_attn_.fill(0);
        d_w_mlp_.fill(0);
        d_dir2_attn_.fill(0);
        d_dir2_mlp_.fill(0);
        d_w2_attn_.fill(0);
        d_w2_mlp_.fill(0);
        ab_.dir_attn  = static_cast<const float*>(d_dir_attn_.p);
        ab_.w_attn    = static_cast<const float*>(d_w_attn_.p);
        ab_.dir_mlp   = static_cast<const float*>(d_dir_mlp_.p);
        ab_.w_mlp     = static_cast<const float*>(d_w_mlp_.p);
        ab_.dir2_attn = static_cast<const float*>(d_dir2_attn_.p);
        ab_.w2_attn   = static_cast<const float*>(d_w2_attn_.p);
        ab_.dir2_mlp  = static_cast<const float*>(d_dir2_mlp_.p);
        ab_.w2_mlp    = static_cast<const float*>(d_w2_mlp_.p);

        // Allocate reusable top-K / KLD GPU buffers (max logit_rows = 16, max K = 256).
        const std::size_t max_rows = std::size_t(rt_.options().logit_rows);
        d_topk_vals_ = qwengine::DeviceBuffer(sizeof(float) * max_rows * kMaxK);
        d_topk_ids_  = qwengine::DeviceBuffer(sizeof(int32_t) * max_rows * kMaxK);
        d_argmax_    = qwengine::DeviceBuffer(sizeof(int32_t) * max_rows);

        default_stops_.insert(rt_.config().eos_token_ids.begin(), rt_.config().eos_token_ids.end());
        if (default_stops_.empty()) default_stops_.insert(kEosToken);
        for (auto id : frontend_.default_stop_policy().token_ids) default_stops_.insert(id);

        // Greedy sampling config.
        qwengine::kernels::SamplingConfig greedy;
        greedy.temperature = 0.0f;
        runner_.set_sampling(greedy);
    }

    json handle(const json& req) {
        const std::string cmd = req.at("cmd").get<std::string>();
        if (cmd == "ping") return {{"ok", true}, {"summary", rt_.summary()}};
        if (cmd == "tokenize") return cmd_tokenize(req);
        if (cmd == "capture_reads") return cmd_capture_reads(req);
        if (cmd == "set_ablation") return cmd_set_ablation(req);
        if (cmd == "generate") return cmd_generate(req);
        if (cmd == "logprobs_topk") return cmd_logprobs_topk(req);
        if (cmd == "kld_against") return cmd_kld_against(req);
        throw std::invalid_argument("unknown cmd: " + cmd);
    }

private:
    static constexpr int32_t kMaxK = 256;

    json cmd_tokenize(const json& req) {
        const bool raw = req.value("raw", false);
        json out_ids   = json::array();
        json out_think = json::array();

        if (raw) {
            for (const auto& s : req.at("texts")) {
                auto ids = frontend_.tokenize_text(s.get<std::string>());
                out_ids.push_back(std::move(ids));
                out_think.push_back(false);
            }
            return {{"ok", true}, {"ids", std::move(out_ids)}, {"starts_in_reasoning", std::move(out_think)}};
        }

        qwengine::PromptOptions opts;
        if (req.contains("enable_thinking") && !req["enable_thinking"].is_null()) {
            opts.enable_thinking = req["enable_thinking"].get<bool>();
        }
        if (req.contains("reasoning_effort") && !req["reasoning_effort"].is_null()) {
            const std::string e = req["reasoning_effort"].get<std::string>();
            auto parsed = qwengine::parse_reasoning_effort(e);
            if (!parsed) throw std::invalid_argument("invalid reasoning_effort: " + e);
            opts.reasoning_effort = *parsed;
        }

        if (req.contains("messages_list")) {
            for (const auto& msgs : req.at("messages_list")) {
                qwengine::PromptInput inp;
                inp.options = opts;
                for (const auto& m : msgs) {
                    qwengine::ChatMessage cm;
                    cm.role    = parse_role(m.at("role").get<std::string>());
                    cm.content = m.value("content", "");
                    inp.messages.push_back(std::move(cm));
                }
                auto prep = frontend_.prepare(std::move(inp));
                out_ids.push_back(std::move(prep.token_ids));
                out_think.push_back(prep.starts_in_reasoning);
            }
        } else {
            const std::string sys = req.value("system", "");
            for (const auto& p : req.at("prompts")) {
                qwengine::PromptInput inp;
                inp.options = opts;
                if (!sys.empty()) {
                    inp.messages.push_back({.role = qwengine::ChatRole::System, .content = sys});
                }
                inp.messages.push_back(
                    {.role = qwengine::ChatRole::User, .content = p.get<std::string>()});
                auto prep = frontend_.prepare(std::move(inp));
                out_ids.push_back(std::move(prep.token_ids));
                out_think.push_back(prep.starts_in_reasoning);
            }
        }
        return {{"ok", true}, {"ids", std::move(out_ids)}, {"starts_in_reasoning", std::move(out_think)}};
    }

    json cmd_capture_reads(const json& req) {
        using namespace qwengine::dims;
        const auto t0 = Clock::now();
        const auto& prompts = req.at("prompts_ids");
        const std::string out_mix = req.at("out_mix").get<std::string>();
        const std::string out_x   = req.at("out_x").get<std::string>();
        if (prompts.empty()) throw std::invalid_argument("capture_reads: empty prompts_ids");

        std::vector<double> sum_mix(std::size_t(kLayers) * 2 * kHidden, 0.0);
        std::vector<double> sum_x(std::size_t(kLayers) * kHidden, 0.0);
        std::vector<__nv_bfloat16> h_mix(kHidden);
        std::vector<float> h_x(kStreamHidden);
        int32_t target_len = 0;

        rt_.forward().set_gr_read_hook([&](int32_t layer, int32_t kind, int32_t T) {
            if (rt_.position() + T != target_len) return;
            const __nv_bfloat16* dev_row =
                rt_.ws().mix + std::size_t(T - 1) * std::size_t(kHidden);
            CUDA_CHECK(cudaMemcpy(h_mix.data(), dev_row, sizeof(__nv_bfloat16) * kHidden,
                                  cudaMemcpyDeviceToHost));
            double* dst = sum_mix.data() + (std::size_t(layer) * 2 + std::size_t(kind)) * kHidden;
            for (int32_t d = 0; d < kHidden; ++d) dst[d] += double(__bfloat162float(h_mix[d]));
        });

        qwengine::model::PrefillHooks hooks;
        hooks.after_layer = [&](int32_t layer, int32_t p0, int32_t T) {
            if (layer < 0 || p0 + T != target_len) return;
            const float* dev_row = rt_.ws().X + std::size_t(T - 1) * std::size_t(kStreamHidden);
            CUDA_CHECK(cudaMemcpy(h_x.data(), dev_row, sizeof(float) * kStreamHidden,
                                  cudaMemcpyDeviceToHost));
            double* dst = sum_x.data() + std::size_t(layer) * kHidden;
            for (int32_t d = 0; d < kHidden; ++d) {
                dst[d] += 0.25 * (double(h_x[d]) + double(h_x[kHidden + d]) +
                                  double(h_x[2 * kHidden + d]) + double(h_x[3 * kHidden + d]));
            }
        };

        std::size_t count = 0;
        try {
            for (const auto& pids : prompts) {
                auto ids   = pids.get<std::vector<int32_t>>();
                target_len = int32_t(ids.size());
                if (target_len == 0) continue;
                rt_.reset_sequence();
                rt_.prefill(ids, &hooks);
                ++count;
            }
        } catch (...) {
            rt_.forward().set_gr_read_hook({});
            throw;
        }
        rt_.forward().set_gr_read_hook({});

        const double inv = count > 0 ? 1.0 / double(count) : 0.0;
        std::vector<float> mean_mix(sum_mix.size());
        std::vector<float> mean_x(sum_x.size());
        for (std::size_t i = 0; i < sum_mix.size(); ++i) mean_mix[i] = float(sum_mix[i] * inv);
        for (std::size_t i = 0; i < sum_x.size(); ++i) mean_x[i] = float(sum_x[i] * inv);
        write_bin(out_mix, mean_mix);
        write_bin(out_x, mean_x);
        return {{"ok", true}, {"count", count}, {"seconds", elapsed_sec(t0)}};
    }

    json cmd_set_ablation(const json& req) {
        using namespace qwengine::dims;
        cudaStream_t s = rt_.stream();
        CUDA_CHECK(cudaStreamSynchronize(s));
        if (req.value("clear", false)) {
            if (ablation_bound_) {
                rt_.forward().set_ablation(nullptr);
                runner_.reset_graphs();
                ablation_bound_ = false;
            }
            return {{"ok", true}, {"bound", false}};
        }

        if (req.contains("dir_attn") && !req["dir_attn"].is_null()) {
            auto v = read_bin<float>(req["dir_attn"].get<std::string>(), kLayers * kHidden);
            CUDA_CHECK(cudaMemcpy(d_dir_attn_.p, v.data(), v.size() * sizeof(float),
                                  cudaMemcpyHostToDevice));
        }
        if (req.contains("dir_mlp") && !req["dir_mlp"].is_null()) {
            auto v = read_bin<float>(req["dir_mlp"].get<std::string>(), kLayers * kHidden);
            CUDA_CHECK(cudaMemcpy(d_dir_mlp_.p, v.data(), v.size() * sizeof(float),
                                  cudaMemcpyHostToDevice));
        }
        if (req.contains("dir2_attn") && !req["dir2_attn"].is_null()) {
            auto v = read_bin<float>(req["dir2_attn"].get<std::string>(), kLayers * kHidden);
            CUDA_CHECK(cudaMemcpy(d_dir2_attn_.p, v.data(), v.size() * sizeof(float),
                                  cudaMemcpyHostToDevice));
        }
        if (req.contains("dir2_mlp") && !req["dir2_mlp"].is_null()) {
            auto v = read_bin<float>(req["dir2_mlp"].get<std::string>(), kLayers * kHidden);
            CUDA_CHECK(cudaMemcpy(d_dir2_mlp_.p, v.data(), v.size() * sizeof(float),
                                  cudaMemcpyHostToDevice));
        }
        if (req.contains("w_attn") || req.contains("w2_attn")) {
            if (req.contains("w_attn")) {
                h_w_attn_ = req["w_attn"].get<std::vector<float>>();
                if (int32_t(h_w_attn_.size()) != kLayers) throw std::invalid_argument("w_attn must have 40 floats");
                CUDA_CHECK(cudaMemcpy(d_w_attn_.p, h_w_attn_.data(), h_w_attn_.size() * sizeof(float),
                                      cudaMemcpyHostToDevice));
            }
            if (req.contains("w2_attn")) {
                h_w2_attn_ = req["w2_attn"].get<std::vector<float>>();
                if (int32_t(h_w2_attn_.size()) != kLayers) throw std::invalid_argument("w2_attn must have 40 floats");
                CUDA_CHECK(cudaMemcpy(d_w2_attn_.p, h_w2_attn_.data(), h_w2_attn_.size() * sizeof(float),
                                      cudaMemcpyHostToDevice));
            } else if (!req.contains("w2_attn") && req.contains("w_attn")) {
                h_w2_attn_.assign(kLayers, 0.0f);
                d_w2_attn_.fill(0);
            }
            uint64_t mask = 0;
            for (int32_t i = 0; i < kLayers; ++i) {
                if (h_w_attn_[std::size_t(i)] != 0.0f || h_w2_attn_[std::size_t(i)] != 0.0f) {
                    mask |= (uint64_t(1) << i);
                }
            }
            ab_.attn_mask = mask;
        }
        if (req.contains("w_mlp") || req.contains("w2_mlp")) {
            if (req.contains("w_mlp")) {
                h_w_mlp_ = req["w_mlp"].get<std::vector<float>>();
                if (int32_t(h_w_mlp_.size()) != kLayers) throw std::invalid_argument("w_mlp must have 40 floats");
                CUDA_CHECK(cudaMemcpy(d_w_mlp_.p, h_w_mlp_.data(), h_w_mlp_.size() * sizeof(float),
                                      cudaMemcpyHostToDevice));
            }
            if (req.contains("w2_mlp")) {
                h_w2_mlp_ = req["w2_mlp"].get<std::vector<float>>();
                if (int32_t(h_w2_mlp_.size()) != kLayers) throw std::invalid_argument("w2_mlp must have 40 floats");
                CUDA_CHECK(cudaMemcpy(d_w2_mlp_.p, h_w2_mlp_.data(), h_w2_mlp_.size() * sizeof(float),
                                      cudaMemcpyHostToDevice));
            } else if (!req.contains("w2_mlp") && req.contains("w_mlp")) {
                h_w2_mlp_.assign(kLayers, 0.0f);
                d_w2_mlp_.fill(0);
            }
            uint64_t mask = 0;
            for (int32_t i = 0; i < kLayers; ++i) {
                if (h_w_mlp_[std::size_t(i)] != 0.0f || h_w2_mlp_[std::size_t(i)] != 0.0f) {
                    mask |= (uint64_t(1) << i);
                }
            }
            ab_.mlp_mask = mask;
        }
        if (!ablation_bound_) {
            rt_.forward().set_ablation(&ab_);
            runner_.reset_graphs();
            ablation_bound_ = true;
        }
        return {{"ok", true}, {"bound", true}};
    }

    json cmd_generate(const json& req) {
        const auto t0 = Clock::now();
        const auto& prompts     = req.at("prompts_ids");
        const int32_t max_new   = req.value("max_new", 96);
        const bool return_ids   = req.value("return_ids", false);
        const auto starts_think = req.value("starts_in_reasoning", std::vector<bool>{});

        std::unordered_set<int32_t> stops = default_stops_;
        if (req.contains("stop_ids")) {
            stops.clear();
            for (const auto& sid : req["stop_ids"]) stops.insert(sid.get<int32_t>());
        }

        qwengine::kernels::SamplingConfig greedy;
        greedy.temperature = 0.0f;

        json texts      = json::array();
        json contents   = json::array();
        json reasonings = json::array();
        json gen_lens   = json::array();
        json out_ids    = json::array();

        int64_t total_gen = 0;
        for (std::size_t idx = 0; idx < prompts.size(); ++idx) {
            auto ids = prompts[idx].get<std::vector<int32_t>>();
            rt_.reset_sequence();
            runner_.set_sampling(greedy);
            rt_.prefill(ids);

            std::vector<int32_t> gen;
            gen.reserve(std::size_t(max_new));
            bool stopped = false;

            auto r = runner_.first_token(int32_t(ids.size()));
            if (stops.count(r.licensed[0])) {
                stopped = true;
            } else if (max_new > 0) {
                gen.push_back(r.licensed[0]);
            }

            int32_t anchor = r.licensed[0];
            while (!stopped && int32_t(gen.size()) < max_new) {
                const int32_t rem_ctx = rt_.options().max_context - rt_.position();
                if (rem_ctx <= 0) break;
                int32_t k = 0;
                if (runner_.mtp() && r.mtp_count > 0 && rem_ctx > 1) {
                    k = std::min<int32_t>(r.mtp_count, rem_ctx - 1);
                }
                r = runner_.step(anchor, std::span<const int32_t>(r.mtp_drafts, std::size_t(k)),
                                 k > 0);
                for (int32_t j = 0; j < r.count; ++j) {
                    const int32_t tok = r.licensed[j];
                    if (stops.count(tok)) {
                        stopped = true;
                        break;
                    }
                    gen.push_back(tok);
                    if (int32_t(gen.size()) >= max_new) break;
                }
                anchor = r.licensed[r.count - 1];
            }

            auto safe_decode = [&](std::span<const int32_t> sp, bool skip_spec) -> std::string {
                // If generation hit max_new mid-UTF-8 multibyte sequence, trim up to 4 trailing tokens.
                for (std::size_t trim = 0; trim <= 4 && trim <= sp.size(); ++trim) {
                    try {
                        return frontend_.decode(sp.subspan(0, sp.size() - trim), skip_spec);
                    } catch (const std::exception&) {
                    }
                }
                return "";
            };

            total_gen += int64_t(gen.size());
            const std::string full = safe_decode(gen, /*skip_special_tokens=*/false);
            const bool in_think =
                idx < starts_think.size() ? starts_think[idx] : false;
            auto it = std::find(gen.begin(), gen.end(), kThinkEndToken);
            std::string reasoning, content;
            if (it != gen.end()) {
                const std::size_t pos = std::size_t(it - gen.begin());
                reasoning = safe_decode(std::span<const int32_t>(gen.data(), pos), true);
                content   = safe_decode(
                    std::span<const int32_t>(gen.data() + pos + 1, gen.size() - pos - 1), true);
            } else if (in_think) {
                reasoning = safe_decode(gen, true);
                content   = "";
            } else {
                content = safe_decode(gen, true);
            }

            texts.push_back(full);
            contents.push_back(content);
            reasonings.push_back(reasoning);
            gen_lens.push_back(gen.size());
            if (return_ids) out_ids.push_back(std::move(gen));
        }

        const double secs = elapsed_sec(t0);
        json resp = {
            {"ok", true},
            {"texts", std::move(texts)},
            {"contents", std::move(contents)},
            {"reasonings", std::move(reasonings)},
            {"gen_lens", std::move(gen_lens)},
            {"total_tokens", total_gen},
            {"seconds", secs},
            {"tokens_per_sec", secs > 0 ? double(total_gen) / secs : 0.0},
        };
        if (return_ids) resp["ids"] = std::move(out_ids);
        return resp;
    }

    json cmd_logprobs_topk(const json& req) {
        using namespace qwengine::dims;
        const auto t0           = Clock::now();
        const int32_t K         = req.value("k", 64);
        const std::string fvals = req.at("out_vals").get<std::string>();
        const std::string fids  = req.at("out_ids").get<std::string>();
        if (K <= 0 || K > kMaxK) throw std::invalid_argument("k must be in [1, 256]");

        const auto& seqs = req.at("seqs");
        std::size_t total_pos = 0;
        for (const auto& s : seqs) {
            const int32_t lo = s.at("logit_start").get<int32_t>();
            const int32_t hi = s.at("logit_end").get<int32_t>();
            if (hi < lo) throw std::invalid_argument("logit_end < logit_start");
            total_pos += std::size_t(hi - lo);
        }

        std::vector<float> all_vals(total_pos * std::size_t(K));
        std::vector<int32_t> all_ids(total_pos * std::size_t(K));
        std::size_t cursor = 0;

        for (const auto& s : seqs) {
            auto ids         = s.at("ids").get<std::vector<int32_t>>();
            const int32_t lo = s.at("logit_start").get<int32_t>();
            const int32_t hi = s.at("logit_end").get<int32_t>();
            if (lo >= hi) continue;

            qwengine::model::PrefillHooks hooks;
            hooks.on_logits = [&](int32_t pos0, int32_t rows, const float* logits) {
                const int32_t a = std::max(pos0, lo);
                const int32_t b = std::min(pos0 + rows, hi);
                if (a >= b) return;
                const int32_t cnt = b - a;
                const float* src  = logits + std::size_t(a - pos0) * std::size_t(kVocab);
                qwengine::model::step_log_softmax_topk(
                    src, cnt, kVocab, K, static_cast<float*>(d_topk_vals_.p),
                    static_cast<int32_t*>(d_topk_ids_.p), rt_.stream());
                CUDA_CHECK(cudaMemcpyAsync(all_vals.data() + cursor * std::size_t(K),
                                           d_topk_vals_.p,
                                           sizeof(float) * std::size_t(cnt) * std::size_t(K),
                                           cudaMemcpyDeviceToHost, rt_.stream()));
                CUDA_CHECK(cudaMemcpyAsync(all_ids.data() + cursor * std::size_t(K), d_topk_ids_.p,
                                           sizeof(int32_t) * std::size_t(cnt) * std::size_t(K),
                                           cudaMemcpyDeviceToHost, rt_.stream()));
                CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
                cursor += std::size_t(cnt);
            };

            rt_.reset_sequence();
            rt_.prefill(ids, &hooks);
        }

        if (cursor != total_pos) {
            throw std::runtime_error("logprobs_topk cursor mismatch: " + std::to_string(cursor) +
                                     " vs " + std::to_string(total_pos));
        }
        write_bin(fvals, all_vals);
        write_bin(fids, all_ids);
        return {{"ok", true}, {"positions", total_pos}, {"k", K}, {"seconds", elapsed_sec(t0)}};
    }

    json cmd_kld_against(const json& req) {
        using namespace qwengine::dims;
        const auto t0           = Clock::now();
        const int32_t K         = req.value("k", 64);
        const std::string fvals = req.at("ref_vals").get<std::string>();
        const std::string fids  = req.at("ref_ids").get<std::string>();
        if (K <= 0 || K > kMaxK) throw std::invalid_argument("k must be in [1, 256]");

        const auto& seqs = req.at("seqs");
        std::size_t total_pos = 0;
        for (const auto& s : seqs) {
            const int32_t lo = s.at("logit_start").get<int32_t>();
            const int32_t hi = s.at("logit_end").get<int32_t>();
            if (hi < lo) throw std::invalid_argument("logit_end < logit_start");
            total_pos += std::size_t(hi - lo);
        }

        const auto ref_vals = read_bin<float>(fvals, total_pos * std::size_t(K));
        const auto ref_ids  = read_bin<int32_t>(fids, total_pos * std::size_t(K));

        const std::size_t max_rows = std::size_t(rt_.options().logit_rows);
        std::vector<float> cur_lp(max_rows * std::size_t(K));
        std::vector<int32_t> cur_argmax(max_rows);

        double sum_kld  = 0.0;
        int64_t agree   = 0;
        std::size_t cursor = 0;

        for (const auto& s : seqs) {
            auto ids         = s.at("ids").get<std::vector<int32_t>>();
            const int32_t lo = s.at("logit_start").get<int32_t>();
            const int32_t hi = s.at("logit_end").get<int32_t>();
            if (lo >= hi) continue;

            qwengine::model::PrefillHooks hooks;
            hooks.on_logits = [&](int32_t pos0, int32_t rows, const float* logits) {
                const int32_t a = std::max(pos0, lo);
                const int32_t b = std::min(pos0 + rows, hi);
                if (a >= b) return;
                const int32_t cnt = b - a;
                const int32_t* h_ids = ref_ids.data() + cursor * std::size_t(K);
                CUDA_CHECK(cudaMemcpyAsync(d_topk_ids_.p, h_ids,
                                           sizeof(int32_t) * std::size_t(cnt) * std::size_t(K),
                                           cudaMemcpyHostToDevice, rt_.stream()));
                const float* src = logits + std::size_t(a - pos0) * std::size_t(kVocab);
                qwengine::model::step_log_softmax_gather(
                    src, cnt, kVocab, static_cast<const int32_t*>(d_topk_ids_.p), K,
                    static_cast<float*>(d_topk_vals_.p), static_cast<int32_t*>(d_argmax_.p),
                    rt_.stream());
                CUDA_CHECK(cudaMemcpyAsync(cur_lp.data(), d_topk_vals_.p,
                                           sizeof(float) * std::size_t(cnt) * std::size_t(K),
                                           cudaMemcpyDeviceToHost, rt_.stream()));
                CUDA_CHECK(cudaMemcpyAsync(cur_argmax.data(), d_argmax_.p,
                                           sizeof(int32_t) * std::size_t(cnt),
                                           cudaMemcpyDeviceToHost, rt_.stream()));
                CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));

                for (int32_t r = 0; r < cnt; ++r) {
                    const std::size_t row_off = (cursor + std::size_t(r)) * std::size_t(K);
                    if (cur_argmax[std::size_t(r)] == ref_ids[row_off]) ++agree;
                    double p_sum = 0.0;
                    double q_sum = 0.0;
                    double kl    = 0.0;
                    for (int32_t k = 0; k < K; ++k) {
                        const double lp = double(ref_vals[row_off + std::size_t(k)]);
                        const double lq = double(cur_lp[std::size_t(r) * std::size_t(K) + std::size_t(k)]);
                        const double p  = std::exp(lp);
                        p_sum += p;
                        q_sum += std::exp(lq);
                        kl += p * (lp - lq);
                    }
                    const double p_tail = std::max(0.0, 1.0 - p_sum);
                    if (p_tail > 1e-12) {
                        const double q_tail = std::max(1e-12, 1.0 - q_sum);
                        kl += p_tail * std::log(p_tail / q_tail);
                    }
                    sum_kld += std::max(0.0, kl);
                }
                cursor += std::size_t(cnt);
            };

            rt_.reset_sequence();
            rt_.prefill(ids, &hooks);
        }

        if (cursor != total_pos) {
            throw std::runtime_error("kld_against cursor mismatch");
        }
        return {
            {"ok", true},
            {"mean_kld", total_pos > 0 ? sum_kld / double(total_pos) : 0.0},
            {"top1_agree", total_pos > 0 ? double(agree) / double(total_pos) : 1.0},
            {"positions", total_pos},
            {"seconds", elapsed_sec(t0)},
        };
    }

    qwengine::text::Frontend frontend_;
    qwengine::model::ModelRuntime rt_;
    qwengine::model::StepRunner runner_;
    qwengine::DeviceBuffer d_dir_attn_;
    qwengine::DeviceBuffer d_dir_mlp_;
    qwengine::DeviceBuffer d_w_attn_;
    qwengine::DeviceBuffer d_w_mlp_;
    qwengine::DeviceBuffer d_dir2_attn_;
    qwengine::DeviceBuffer d_dir2_mlp_;
    qwengine::DeviceBuffer d_w2_attn_;
    qwengine::DeviceBuffer d_w2_mlp_;
    std::vector<float> h_w_attn_  = std::vector<float>(qwengine::dims::kLayers, 0.0f);
    std::vector<float> h_w2_attn_ = std::vector<float>(qwengine::dims::kLayers, 0.0f);
    std::vector<float> h_w_mlp_   = std::vector<float>(qwengine::dims::kLayers, 0.0f);
    std::vector<float> h_w2_mlp_  = std::vector<float>(qwengine::dims::kLayers, 0.0f);
    qwengine::model::RuntimeAblation ab_{};
    bool ablation_bound_ = false;
    qwengine::DeviceBuffer d_topk_vals_;
    qwengine::DeviceBuffer d_topk_ids_;
    qwengine::DeviceBuffer d_argmax_;
    std::unordered_set<int32_t> default_stops_;
};

}  // namespace

int main(int argc, char** argv) {
    try {
        auto sink   = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
        auto logger = std::make_shared<spdlog::logger>("ablate", std::move(sink));
        logger->set_level(spdlog::level::info);
        logger->set_pattern("%H:%M:%S.%e %^%l%$ %v");
        spdlog::set_default_logger(logger);

        const CliArgs args = parse_args(argc, argv);
        AblationWorker worker(args);

        std::cout << json({{"ready", true}}).dump() << '\n' << std::flush;

        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            try {
                const json req = json::parse(line);
                if (req.value("cmd", "") == "quit") {
                    std::cout << json({{"ok", true}}).dump() << '\n' << std::flush;
                    break;
                }
                const json resp = worker.handle(req);
                std::cout << resp.dump() << '\n' << std::flush;
            } catch (const std::exception& e) {
                std::cout << json({{"ok", false}, {"error", e.what()}}).dump() << '\n'
                          << std::flush;
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "fatal: " << e.what() << '\n';
        return 1;
    }
}
