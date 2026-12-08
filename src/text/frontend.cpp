// Text frontend facade for Qwen4-35B-A3B.
// Parts adapted from cinference:src/models/qwen3_5/frontend/frontend.cpp and
// cinference:src/runtime/contract/sampling.cpp @ 383e5db (Apache-2.0). See NOTICE.
#include "text/frontend.h"

#include "core/model_dims.h"
#include "io/video_preprocess.h"
#include "text/chat_template.h"
#include "text/tokenizer.h"
#include "text/tool_call_parser.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace qwengine::text {
namespace {

using Json  = nlohmann::json;
using Clock = std::chrono::steady_clock;

constexpr std::string_view kThinkClose = "</think>";
static_assert(kThinkingControl.ends_with(kCanonicalReasoningCloseSerialization));
constexpr std::size_t kMaxResourceBytes = 64ULL << 20;

std::string read_file(const std::filesystem::path& path, std::size_t max_bytes) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::invalid_argument("cannot read " + path.string());
    const auto size = file.tellg();
    if (size <= 0 || static_cast<std::uint64_t>(size) > max_bytes) {
        throw std::invalid_argument("file is empty or too large: " + path.string());
    }
    std::string bytes(static_cast<std::size_t>(size), '\0');
    file.seekg(0);
    if (!file.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))) {
        throw std::invalid_argument("cannot read " + path.string());
    }
    return bytes;
}

Json parse_resource_json(std::string_view bytes, std::string_view name) {
    try {
        Json result = Json::parse(bytes);
        if (!result.is_object()) {
            throw std::invalid_argument(std::string(name) + " must contain a JSON object");
        }
        return result;
    } catch (const nlohmann::json::exception& error) {
        throw std::invalid_argument("malformed " + std::string(name) + ": " + error.what());
    }
}

std::string token_content(const Json& value) {
    if (value.is_string()) return value.get<std::string>();
    if (value.is_object() && value.contains("content") && value["content"].is_string())
        return value["content"].get<std::string>();
    return {};
}

// Qwen4 tokenizer_config.json semantics this frontend implements.
void validate_tokenizer_config(const Json& config) {
    const auto require = [](bool ok, const char* what) {
        if (!ok) {
            throw std::invalid_argument(std::string("tokenizer_config.json: ") + what +
                                        " does not match the Qwen4 tokenizer");
        }
    };
    require(!config.value("add_bos_token", true), "add_bos_token");
    require(!config.value("add_prefix_space", true), "add_prefix_space");
    require(config.contains("pad_token") && token_content(config["pad_token"]) == "<|endoftext|>",
            "pad_token");
    require(config.contains("eos_token") && token_content(config["eos_token"]) == "<|im_end|>",
            "eos_token");
    require(!config.contains("bos_token") || config["bos_token"].is_null(), "bos_token");
    require(!config.value("split_special_tokens", false), "split_special_tokens");
    require(!config.value("clean_up_tokenization_spaces", false), "clean_up_tokenization_spaces");
    if (config.contains("tokenizer_class")) {
        require(config["tokenizer_class"] == "Qwen2Tokenizer" ||
                    config["tokenizer_class"] == "Qwen2TokenizerFast" ||
                    config["tokenizer_class"] == "TokenizersBackend",
                "tokenizer_class");
    }
}

nlohmann::ordered_json special_token_variables(const nlohmann::ordered_json& config) {
    nlohmann::ordered_json tokens = nlohmann::ordered_json::object();
    for (const char* key : {"bos_token", "eos_token", "pad_token", "unk_token", "sep_token",
                            "cls_token", "mask_token"}) {
        if (!config.contains(key) || config[key].is_null()) continue;
        const auto& value = config[key];
        if (value.is_string())
            tokens[key] = value;
        else if (value.is_object() && value.contains("content"))
            tokens[key] = value.at("content");
    }
    if (config.contains("additional_special_tokens"))
        tokens["additional_special_tokens"] = config["additional_special_tokens"];
    return tokens;
}

ChatRenderOptions render_options(const PromptOptions& options) {
    return ChatRenderOptions{
        .add_generation_prompt     = true,
        .enable_thinking           = options.enable_thinking,
        .reasoning_effort          = options.reasoning_effort,
        .preserve_thinking         = options.preserve_thinking,
        .chat_template_kwargs_json = options.chat_template_kwargs_json,
        .tool_jsons                = options.tool_jsons,
    };
}

[[noreturn]] void throw_context_length_exceeded(std::size_t tokens, std::uint32_t max_context) {
    throw RequestError(RequestErrorKind::ContextLengthExceeded,
                       "prompt of " + std::to_string(tokens) +
                           " tokens exceeds max_context " + std::to_string(max_context));
}

StopPolicy merge_stop_policy(const Tokenizer& tokenizer, const StopPolicy& caller) {
    StopPolicy result;
    result.publish_stop_token = caller.publish_stop_token;
    const auto append_token   = [&](TokenId token) {
        if (!tokenizer.is_valid_token(token)) {
            throw std::invalid_argument("stop token id is outside the vocabulary: " +
                                        std::to_string(token));
        }
        if (std::find(result.token_ids.begin(), result.token_ids.end(), token) ==
            result.token_ids.end()) {
            result.token_ids.push_back(token);
        }
    };
    if (caller.include_model_defaults) {
        for (const int token : tokenizer.default_stop_token_ids()) { append_token(token); }
    }
    for (const TokenId token : caller.token_ids) { append_token(token); }

    result.strings.reserve(caller.strings.size());
    for (const StopString& stop : caller.strings) {
        if (stop.text.empty()) { throw std::invalid_argument("stop string must not be empty"); }
        (void)unicode_internal::utf8_codepoints(stop.text, "stop string");
        const auto duplicate = std::find_if(
            result.strings.begin(), result.strings.end(), [&](const StopString& existing) {
                return existing.text == stop.text && existing.channel == stop.channel &&
                       existing.include_in_output == stop.include_in_output;
            });
        if (duplicate == result.strings.end()) { result.strings.push_back(stop); }
    }
    return result;
}

void validate(const ResolvedSamplingParameters& sampling) {
    if (!std::isfinite(sampling.temperature) || !std::isfinite(sampling.top_p) ||
        !std::isfinite(sampling.min_p) || !std::isfinite(sampling.presence_penalty) ||
        !std::isfinite(sampling.frequency_penalty)) {
        throw std::invalid_argument("sampling parameters must be finite");
    }
    if (sampling.temperature < 0.0F || sampling.temperature > 2.0F)
        throw std::invalid_argument("temperature must be in [0,2]");
    if (sampling.top_k < 1 || sampling.top_k > 20)
        throw std::invalid_argument("resolved top_k must be in [1,20]");
    if (sampling.top_p < 0.0F || sampling.top_p > 1.0F)
        throw std::invalid_argument("top_p must be in [0,1]");
    if (sampling.min_p < 0.0F || sampling.min_p > 1.0F)
        throw std::invalid_argument("min_p must be in [0,1]");
    if (sampling.presence_penalty < -2.0F || sampling.presence_penalty > 2.0F)
        throw std::invalid_argument("presence_penalty must be in [-2,2]");
    if (sampling.frequency_penalty < -2.0F || sampling.frequency_penalty > 2.0F)
        throw std::invalid_argument("frequency_penalty must be in [-2,2]");
}

struct Pos3D {
    std::int32_t t = 0;
    std::int32_t h = 0;
    std::int32_t w = 0;
};

struct SaltMediaRange {
    std::int32_t token_begin   = 0;
    std::int32_t token_end     = 0;
    std::uint64_t content_hash = 0;
};

constexpr std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

std::uint64_t hash_pos3d(Pos3D p) noexcept {
    std::uint64_t h = splitmix64(static_cast<std::uint64_t>(static_cast<std::uint32_t>(p.t)));
    h = splitmix64(h ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(p.h)) << 1));
    h = splitmix64(h ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(p.w)) << 2));
    return h;
}

std::uint64_t compute_page_salt_impl(std::int32_t page_idx, std::span<const Pos3D> positions,
                                     std::span<const SaltMediaRange> media_ranges,
                                     std::int32_t page_tokens) noexcept {
    const std::int32_t p0 = page_idx * page_tokens;
    const std::int32_t p1 = p0 + page_tokens;
    bool all_standard_1d  = true;
    for (std::int32_t k = 0; k < page_tokens; ++k) {
        const std::int32_t idx = p0 + k;
        const Pos3D p          = positions[std::size_t(k)];
        if (p.t != idx || p.h != idx || p.w != idx) {
            all_standard_1d = false;
            break;
        }
    }
    bool any_media = false;
    for (const SaltMediaRange& ms : media_ranges) {
        if (ms.token_begin < p1 && ms.token_end > p0) {
            any_media = true;
            break;
        }
    }
    if (all_standard_1d && !any_media) {
        return 0ULL;
    }

    std::uint64_t h = splitmix64(0x766973696f6e5047ULL ^ static_cast<std::uint64_t>(page_idx));
    for (std::int32_t k = 0; k < page_tokens; ++k) {
        h = splitmix64(h ^ hash_pos3d(positions[std::size_t(k)]));
    }
    for (const SaltMediaRange& ms : media_ranges) {
        if (ms.token_begin < p1 && ms.token_end > p0) {
            h = splitmix64(h ^ ms.content_hash);
            h = splitmix64(h ^ (static_cast<std::uint64_t>(ms.token_begin) << 32) ^
                           static_cast<std::uint64_t>(static_cast<std::uint32_t>(ms.token_end)));
        }
    }
    return h == 0 ? 1ULL : h;
}

io::ImagePreprocessOptions make_image_opts(const VisionMediaOptions& vm) noexcept {
    io::ImagePreprocessOptions opt;
    opt.min_pixels = vm.min_pixels;
    opt.max_pixels = vm.max_pixels;
    return opt;
}

io::VideoPreprocessOptions make_video_opts(const VisionMediaOptions& vm) noexcept {
    io::VideoPreprocessOptions opt;
    opt.target_fps       = vm.video_fps;
    opt.min_frames       = vm.min_frames;
    opt.max_frames       = vm.max_frames;
    opt.frame_min_pixels = vm.video_min_pixels;
    opt.frame_max_pixels = vm.video_max_pixels;
    opt.max_media_bytes  = vm.max_media_bytes;
    return opt;
}

io::PreprocessedImage preprocess_media_part(const ChatContentPart& part,
                                            const VisionMediaOptions& vm) {
    if (part.kind == ChatContentPart::Kind::Image) {
        const auto opt = make_image_opts(vm);
        if (!part.image_bytes.empty()) {
            if (part.image_bytes.size() > vm.max_media_bytes) {
                throw std::invalid_argument("image payload exceeds max_media_bytes");
            }
            return io::preprocess_image_bytes(part.image_bytes.data(), part.image_bytes.size(), opt);
        }
        return io::load_and_preprocess_image(part.image_url, opt, vm.max_media_bytes);
    }
    if (part.kind == ChatContentPart::Kind::Video) {
        const auto vopt = make_video_opts(vm);
        if (!part.video_frames.empty()) {
            return io::preprocess_video_frame_urls(part.video_frames, vopt, part.video_fps);
        }
        if (!part.video_bytes.empty()) {
            if (part.video_bytes.size() > vm.max_media_bytes) {
                throw std::invalid_argument("video payload exceeds max_media_bytes");
            }
            return io::preprocess_video_container(part.video_bytes, vopt, part.video_fps);
        }
        return io::load_and_preprocess_video(part.video_url, vopt, part.video_fps);
    }
    throw std::invalid_argument("unsupported media part kind");
}

} // namespace

std::uint64_t compute_decode_page_salt(std::int32_t page_idx, std::int32_t mrope_pos_delta,
                                       std::int32_t page_tokens) noexcept {
    if (mrope_pos_delta == 0) return 0ULL;
    const std::int32_t p0 = page_idx * page_tokens;
    std::uint64_t h       = splitmix64(0x766973696f6e5047ULL ^ static_cast<std::uint64_t>(page_idx));
    for (std::int32_t k = 0; k < page_tokens; ++k) {
        const std::int32_t v = p0 + k + mrope_pos_delta;
        h = splitmix64(h ^ hash_pos3d(Pos3D{v, v, v}));
    }
    return h == 0 ? 1ULL : h;
}

class Frontend::Impl {
public:
    Impl(const std::filesystem::path& dir, FrontendOptions options)
        : tokenizer_json(read_file(dir / "tokenizer.json", kMaxResourceBytes)),
          tokenizer_config_json(read_file(dir / "tokenizer_config.json", kMaxResourceBytes)),
          generation_config_json(read_file(
              std::filesystem::exists(dir / "generation_config.json")
                  ? dir / "generation_config.json"
                  : dir.parent_path() / "generation_config.json",
              kMaxResourceBytes)),
          max_context(options.max_context),
          vision_media(options.vision_media) {
        if (max_context == 0) throw std::invalid_argument("frontend max_context must be nonzero");
        validate_tokenizer_config(
            parse_resource_json(tokenizer_config_json, "tokenizer_config.json"));
        (void)parse_resource_json(generation_config_json, "generation_config.json");
        tokenizer = std::make_shared<const Tokenizer>(TokenizerResources{
            tokenizer_json, tokenizer_config_json, generation_config_json});

        const auto template_path = options.chat_template_path.empty()
                                       ? dir / "chat_template.jinja"
                                       : options.chat_template_path;
        chat_template = std::make_unique<CompiledChatTemplate>(CompiledChatTemplate::resolve(
            read_file(template_path, 16ULL << 20), template_path.string(),
            special_token_variables(nlohmann::ordered_json::parse(tokenizer_config_json))));

        if (tokenizer->default_stop_token_ids().empty()) {
            throw std::invalid_argument("generation_config.json has no eos_token_id");
        }
        for (const int token : tokenizer->default_stop_token_ids()) {
            if (!tokenizer->is_valid_token(token)) {
                throw std::invalid_argument(
                    "generation_config.json contains a stop token outside the vocabulary");
            }
            defaults.token_ids.push_back(token);
        }
        std::vector<TokenId> encoded = tokenizer->encode(kThinkingControl);
        const std::string exact =
            tokenizer->decode(encoded, DecodeOptions{.skip_special_tokens = false});
        if (encoded.empty() || exact != kThinkingControl ||
            exact.find(kThinkClose) == std::string::npos) {
            throw std::invalid_argument(
                "tokenizer cannot present the canonical thinking control suffix");
        }
        for (const TokenId token : encoded) {
            if (std::find(defaults.token_ids.begin(), defaults.token_ids.end(), token) !=
                defaults.token_ids.end()) {
                throw std::invalid_argument(
                    "canonical thinking control suffix contains a default terminal token");
            }
        }
        thinking_control = std::make_shared<const std::vector<TokenId>>(std::move(encoded));
    }

    RenderedChat render(const PromptInput& input, const PreparationControl& control) const {
        return chat_template->render(input.messages, render_options(input.options), control);
    }

    std::vector<TokenId> encode(const RenderedChat& rendered, std::size_t max_tokens) const {
        BoundaryEncodedText encoded = tokenizer->encode_with_boundaries(
            rendered.text, {}, EncodeOptions{.max_tokens = max_tokens}, rendered.literal_spans);
        return std::vector<TokenId>(encoded.input_ids.begin(), encoded.input_ids.end());
    }

    std::string tokenizer_json;
    std::string tokenizer_config_json;
    std::string generation_config_json;
    std::shared_ptr<const Tokenizer> tokenizer;
    std::unique_ptr<CompiledChatTemplate> chat_template;
    StopPolicy defaults;
    ModelSamplingDefaults sampling = kQwen4SamplingDefaults;
    std::shared_ptr<const std::vector<TokenId>> thinking_control;
    std::uint32_t max_context = 0;
    VisionMediaOptions vision_media;
};

Frontend Frontend::load(const std::filesystem::path& tokenizer_dir, FrontendOptions options) {
    return Frontend(std::make_shared<const Impl>(tokenizer_dir, std::move(options)));
}

Frontend::Frontend(std::shared_ptr<const Impl> impl) noexcept : impl_(std::move(impl)) {}
Frontend::Frontend(const Frontend&)                = default;
Frontend& Frontend::operator=(const Frontend&)     = default;
Frontend::Frontend(Frontend&&) noexcept            = default;
Frontend& Frontend::operator=(Frontend&&) noexcept = default;
Frontend::~Frontend()                              = default;

PreparedText Frontend::prepare(PromptInput input, const PreparationControl& control) const {
    check_preparation_control(control, "prompt preparation");
    const auto start = Clock::now();
    PreparedText result;
    result.tool_call_output = build_tool_call_output_contract(input.options.tool_jsons,
                                                              !input.options.tool_jsons.empty());

    // Decode & preprocess any image/video parts in message order before rendering/tokenization.
    for (const auto& msg : input.messages) {
        for (const auto& part : msg.parts) {
            if (part.kind != ChatContentPart::Kind::Image &&
                part.kind != ChatContentPart::Kind::Video) {
                continue;
            }
            const bool is_video = part.kind == ChatContentPart::Kind::Video;
            check_preparation_control(control, is_video ? "video preprocessing" : "image preprocessing");
            try {
                result.images.push_back(preprocess_media_part(part, impl_->vision_media));
            } catch (const RequestError&) {
                throw;
            } catch (const std::exception& error) {
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   std::string(is_video ? "invalid video input: "
                                                        : "invalid image input: ") +
                                       error.what());
            }
        }
    }

    RenderedChat rendered      = impl_->render(input, control);
    const auto rendered_at     = Clock::now();
    result.starts_in_reasoning = rendered.starts_in_reasoning;
    std::vector<TokenId> raw_ids =
        impl_->encode(rendered, static_cast<std::size_t>(impl_->max_context) + 1U);
    check_preparation_control(control, "tokenization");

    if (result.images.empty()) {
        if (raw_ids.size() > impl_->max_context) {
            throw_context_length_exceeded(raw_ids.size(), impl_->max_context);
        }
        result.token_ids = std::move(raw_ids);
    } else {
        std::size_t est_tokens = raw_ids.size();
        for (const auto& img : result.images) {
            est_tokens += static_cast<std::size_t>(img.num_merged_tokens()) +
                          static_cast<std::size_t>(img.grid_t) * 16U;
        }
        std::vector<TokenId> expanded;
        std::vector<Pos3D> mrope_positions;
        std::vector<SaltMediaRange> salt_ranges;
        expanded.reserve(est_tokens);
        mrope_positions.reserve(est_tokens);
        result.image_spans.reserve(result.images.size());
        salt_ranges.reserve(result.images.size());

        auto push_text = [&](TokenId tok, std::int32_t& cur) {
            if (expanded.size() + 1U > impl_->max_context) {
                throw_context_length_exceeded(expanded.size() + 1U, impl_->max_context);
            }
            expanded.push_back(tok);
            mrope_positions.push_back(Pos3D{cur, cur, cur});
            ++cur;
        };

        std::size_t img_idx = 0;
        std::int32_t cur    = 0;
        std::size_t i       = 0;
        while (i < raw_ids.size()) {
            const bool is_media_triplet =
                (i + 2 < raw_ids.size()) &&
                raw_ids[i] == dims::kVisionStartToken &&
                raw_ids[i + 2] == dims::kVisionEndToken &&
                (raw_ids[i + 1] == dims::kImagePadToken ||
                 raw_ids[i + 1] == dims::kVideoPadToken);

            if (!is_media_triplet) {
                push_text(raw_ids[i], cur);
                ++i;
                continue;
            }

            if (img_idx >= result.images.size()) {
                throw RequestError(
                    RequestErrorKind::InvalidRequest,
                    "media placeholder mismatch: chat template produced more placeholders than inputs");
            }
            const bool marker_is_video    = (raw_ids[i + 1] == dims::kVideoPadToken);
            const io::PreprocessedImage& m = result.images[img_idx];
            if (m.is_video != marker_is_video) {
                throw RequestError(
                    RequestErrorKind::InvalidRequest,
                    "media placeholder modality mismatch between chat template and inputs");
            }
            const std::int32_t h_m = m.grid_h / 2;
            const std::int32_t w_m = m.grid_w / 2;
            if (m.grid_t <= 0 || h_m <= 0 || w_m <= 0 || (m.grid_h % 2) != 0 ||
                (m.grid_w % 2) != 0) {
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   "invalid preprocessed media grid");
            }

            const std::int32_t span_begin = static_cast<std::int32_t>(expanded.size());
            const TokenId pad_id          = m.is_video ? dims::kVideoPadToken : dims::kImagePadToken;
            PreparedImageSpan span;
            span.image_index  = img_idx;
            span.is_video     = m.is_video;
            span.content_hash = m.content_hash;
            if (m.is_video) {
                span.frame_token_offsets.reserve(static_cast<std::size_t>(m.grid_t));
            }

            std::int32_t first_pad_offset = 0;
            for (std::int32_t f = 0; f < m.grid_t; ++f) {
                if (m.is_video) {
                    const double ts = (static_cast<std::size_t>(f) < m.frame_timestamps.size())
                                          ? m.frame_timestamps[std::size_t(f)]
                                          : static_cast<double>(f);
                    char ts_buf[64];
                    std::snprintf(ts_buf, sizeof(ts_buf), "<%.1f seconds>", ts);
                    const std::vector<TokenId> ts_tokens = impl_->tokenizer->encode(ts_buf);
                    for (TokenId tok : ts_tokens) {
                        push_text(tok, cur);
                    }
                }

                push_text(dims::kVisionStartToken, cur);

                const std::int32_t pad_off   = static_cast<std::int32_t>(expanded.size());
                const std::int32_t pad_count = h_m * w_m;
                if (f == 0) first_pad_offset = pad_off;
                if (m.is_video) span.frame_token_offsets.push_back(pad_off);
                if (expanded.size() + static_cast<std::size_t>(pad_count) > impl_->max_context) {
                    throw_context_length_exceeded(
                        expanded.size() + static_cast<std::size_t>(pad_count), impl_->max_context);
                }
                for (std::int32_t r = 0; r < h_m; ++r) {
                    for (std::int32_t c = 0; c < w_m; ++c) {
                        expanded.push_back(pad_id);
                        mrope_positions.push_back(Pos3D{cur, cur + r, cur + c});
                    }
                }
                cur += std::max(h_m, w_m);

                push_text(dims::kVisionEndToken, cur);
            }

            const std::int32_t span_end = static_cast<std::int32_t>(expanded.size());
            if (m.is_video) {
                span.token_offset = span_begin;
                span.token_count  = span_end - span_begin;
            } else {
                span.token_offset = first_pad_offset;
                span.token_count  = m.num_merged_tokens();
            }
            result.image_spans.push_back(std::move(span));
            salt_ranges.push_back(SaltMediaRange{span_begin, span_end, m.content_hash});
            ++img_idx;
            i += 3;
        }
        if (img_idx != result.images.size()) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "media placeholder mismatch between chat template and inputs (" +
                                   std::to_string(img_idx) + " vs " +
                                   std::to_string(result.images.size()) + ")");
        }

        std::int32_t max_pos = -1;
        for (const Pos3D& p : mrope_positions) {
            max_pos = std::max({max_pos, p.t, p.h, p.w});
        }
        result.mrope_pos_delta =
            (max_pos + 1) - static_cast<std::int32_t>(expanded.size());

        constexpr std::int32_t kPageTokens = 64;
        const std::int32_t num_pages =
            static_cast<std::int32_t>(expanded.size()) / kPageTokens;
        result.page_salts.resize(static_cast<std::size_t>(num_pages), 0ULL);
        for (std::int32_t pg = 0; pg < num_pages; ++pg) {
            const auto pos_slice = std::span<const Pos3D>(mrope_positions)
                                       .subspan(static_cast<std::size_t>(pg) * kPageTokens,
                                                static_cast<std::size_t>(kPageTokens));
            result.page_salts[std::size_t(pg)] =
                compute_page_salt_impl(pg, pos_slice, salt_ranges, kPageTokens);
        }

        result.token_ids = std::move(expanded);
    }

    result.rendered = std::move(rendered.text);
    const auto end  = Clock::now();
    result.stats.render_seconds   = std::chrono::duration<double>(rendered_at - start).count();
    result.stats.tokenize_seconds = std::chrono::duration<double>(end - rendered_at).count();
    result.stats.seconds          = std::chrono::duration<double>(end - start).count();
    return result;
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    check_preparation_control(control, "prompt preparation");
    std::size_t extra_media_tokens = 0;
    for (const auto& msg : input.messages) {
        for (const auto& part : msg.parts) {
            if (part.kind != ChatContentPart::Kind::Image &&
                part.kind != ChatContentPart::Kind::Video) {
                continue;
            }
            const bool is_video = part.kind == ChatContentPart::Kind::Video;
            check_preparation_control(control, is_video ? "video preprocessing" : "image preprocessing");
            try {
                const io::PreprocessedImage m = preprocess_media_part(part, impl_->vision_media);
                if (m.is_video) {
                    // Replace 3-token triplet [<|vision_start|>, <|video_pad|>, <|vision_end|>]
                    // with grid_t blocks of [ts_tokens..., <|vision_start|>, h_m*w_m pads, <|vision_end|>].
                    std::size_t expanded_len =
                        static_cast<std::size_t>(m.num_merged_tokens()) +
                        static_cast<std::size_t>(m.grid_t) * 2U;
                    for (std::int32_t f = 0; f < m.grid_t; ++f) {
                        const double ts = (static_cast<std::size_t>(f) < m.frame_timestamps.size())
                                              ? m.frame_timestamps[std::size_t(f)]
                                              : static_cast<double>(f);
                        char ts_buf[64];
                        std::snprintf(ts_buf, sizeof(ts_buf), "<%.1f seconds>", ts);
                        expanded_len += impl_->tokenizer->encode(ts_buf).size();
                    }
                    extra_media_tokens += expanded_len - 3U;
                } else {
                    extra_media_tokens += static_cast<std::size_t>(m.num_merged_tokens()) - 1U;
                }
            } catch (const RequestError&) {
                throw;
            } catch (const std::exception& error) {
                throw RequestError(RequestErrorKind::InvalidRequest,
                                   std::string(is_video ? "invalid video input: "
                                                        : "invalid image input: ") +
                                       error.what());
            }
        }
    }
    const RenderedChat rendered = impl_->render(input, control);
    const auto count            = impl_->encode(rendered, SIZE_MAX).size() + extra_media_tokens;
    check_preparation_control(control, "tokenization");
    return static_cast<std::uint32_t>(
        std::min<std::size_t>(count, std::numeric_limits<std::uint32_t>::max()));
}

std::string Frontend::render(const PromptInput& input, const PreparationControl& control) const {
    return impl_->render(input, control).text;
}

PreparedText Frontend::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_reuse) const {
    const auto start = Clock::now();
    if (token_ids.empty()) throw std::invalid_argument("prompt must contain at least one token");
    if (token_ids.size() > impl_->max_context) {
        throw_context_length_exceeded(token_ids.size(), impl_->max_context);
    }
    for (const TokenId token : token_ids) {
        if (!impl_->tokenizer->is_valid_token(token)) {
            throw std::out_of_range("prompt token is outside the vocabulary: " +
                                    std::to_string(token));
        }
    }
    PreparedText result;
    result.token_ids          = std::move(token_ids);
    result.allow_prefix_reuse = allow_prefix_reuse;
    result.stats.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return result;
}

std::vector<TokenId> Frontend::tokenize_text(std::string_view text) const {
    const auto ids = impl_->tokenizer->encode(text);
    return std::vector<TokenId>(ids.begin(), ids.end());
}

std::string Frontend::decode(std::span<const TokenId> ids, bool skip_special_tokens) const {
    return impl_->tokenizer->decode(ids, DecodeOptions{.skip_special_tokens = skip_special_tokens});
}

OutputSession Frontend::make_output_session(const PreparedText& prompt,
                                            const StopPolicy& caller_stop,
                                            const OutputOptions& output,
                                            const ThinkingControlOptions& thinking) const {
    StopPolicy policy = merge_stop_policy(*impl_->tokenizer, caller_stop);
    if (output.raw) { policy.publish_stop_token = true; }
    return OutputSession(impl_->tokenizer, std::move(policy), output, prompt.starts_in_reasoning,
                         thinking, impl_->thinking_control, prompt.tool_call_output);
}

const StopPolicy& Frontend::default_stop_policy() const noexcept { return impl_->defaults; }

const ModelSamplingDefaults& Frontend::sampling_defaults() const noexcept {
    return impl_->sampling;
}

ResolvedSamplingParameters Frontend::resolve_sampling(const SamplingOverrides& overrides,
                                                      bool thinking,
                                                      std::uint64_t default_seed) const {
    const SamplingPreset& preset =
        impl_->sampling.for_mode(thinking ? SamplingMode::Thinking : SamplingMode::NonThinking);
    ResolvedSamplingParameters resolved{
        .temperature       = overrides.temperature.value_or(preset.temperature),
        .top_k             = overrides.top_k.value_or(preset.top_k),
        .top_p             = overrides.top_p.value_or(preset.top_p),
        .min_p             = overrides.min_p.value_or(preset.min_p),
        .presence_penalty  = overrides.presence_penalty.value_or(preset.presence_penalty),
        .frequency_penalty = overrides.frequency_penalty.value_or(preset.frequency_penalty),
        .seed              = overrides.seed.value_or(default_seed),
    };
    // The sampling kernels have an exact top-20 candidate domain; zero means "the cap".
    if (resolved.top_k == 0) { resolved.top_k = 20; }
    validate(resolved);
    return resolved;
}

const Tokenizer& Frontend::tokenizer() const noexcept { return *impl_->tokenizer; }

std::shared_ptr<const Tokenizer> Frontend::shared_tokenizer() const noexcept {
    return impl_->tokenizer;
}

std::span<const TokenId> Frontend::thinking_control_tokens() const noexcept {
    return *impl_->thinking_control;
}

} // namespace qwengine::text
