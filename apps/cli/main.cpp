// Modified for qwengine from cinference:apps/cli/main.cpp @ 383e5db. See NOTICE.
// qwengine changes: qwengine Engine options/summaries; StartupError → exit code 2.
#include "options.h"

#include "core/path_redact.h"
#include "qwengine/engine.h"
#include "serve/app_support.h"

#include <spdlog/spdlog.h>

#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>

namespace {

std::string format_seconds(double seconds) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(3) << seconds << " s";
    return out.str();
}

std::string format_rate(double tokens, double seconds) {
    if (tokens <= 0.0 || seconds <= 0.0) { return "n/a"; }
    std::ostringstream out;
    out << std::fixed << std::setprecision(1) << tokens / seconds << " tok/s";
    return out.str();
}

std::string format_percent(double fraction) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(1) << 100.0 * fraction << " %";
    return out.str();
}

std::string format_gib(std::uint64_t bytes) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(2) << static_cast<double>(bytes) / (1ULL << 30)
        << " GiB";
    return out.str();
}

std::string format_sampling(const qwengine::ResolvedSamplingParameters& sampling) {
    if (sampling.temperature <= 0.0F) { return "greedy (temperature 0)"; }
    std::ostringstream output;
    output << std::fixed << std::setprecision(2) << "temp=" << sampling.temperature
           << " top_p=" << sampling.top_p << " top_k=" << sampling.top_k
           << " min_p=" << sampling.min_p << " presence=" << sampling.presence_penalty
           << " freq=" << sampling.frequency_penalty << " seed=" << sampling.seed;
    return output.str();
}

std::string format_finish(qwengine::FinishReason reason) {
    switch (reason) {
    case qwengine::FinishReason::None:
        return "none";
    case qwengine::FinishReason::OutputLimit:
        return "output-limit";
    case qwengine::FinishReason::ContextCapacity:
        return "context-capacity";
    case qwengine::FinishReason::StopToken:
        return "stop-token";
    case qwengine::FinishReason::StopString:
        return "stop-string";
    case qwengine::FinishReason::Cancelled:
        return "cancelled";
    }
    return "unknown";
}

void print_metric(std::string_view label, std::string_view value) {
    std::cerr << std::left << std::setw(28) << label << value << '\n';
}

class StreamingSink final : public qwengine::OutputSink {
public:
    void start(qwengine::GenerationStart) override {}

    void progress(qwengine::PromptProgress) override {}

    void timing(qwengine::GenerationTimingObservation) override {}

    void publish(qwengine::OutputDelta delta) override {
        std::ostream& output =
            delta.channel == qwengine::OutputChannel::Reasoning ? std::cerr : std::cout;
        output << delta.text;
        output.flush();
        if (delta.channel == qwengine::OutputChannel::Reasoning) {
            reasoning_seen_ = reasoning_seen_ || !delta.text.empty();
            if (!delta.text.empty()) { reasoning_ends_in_newline_ = delta.text.back() == '\n'; }
        } else {
            content_seen_ = content_seen_ || !delta.text.empty();
            if (!delta.text.empty()) { content_ends_in_newline_ = delta.text.back() == '\n'; }
        }
    }

    void finish_streams(bool successful = true) {
        if (finished_) { return; }
        finished_ = true;
        if ((successful && !content_seen_) || (content_seen_ && !content_ends_in_newline_)) {
            std::cout << '\n';
        }
        std::cout.flush();
        if (reasoning_seen_ && !reasoning_ends_in_newline_) { std::cerr << '\n'; }
    }

private:
    bool content_seen_              = false;
    bool content_ends_in_newline_   = false;
    bool reasoning_seen_            = false;
    bool reasoning_ends_in_newline_ = false;
    bool finished_                  = false;
};

void print_summary(const qwengine::GenerationResult& result,
                   const qwengine::ResolvedSamplingParameters& sampling,
                   const qwengine::MemorySummary& memory, const qwengine::RuntimeStats& stats) {
    const std::size_t generated = result.generated_token_ids.size();
    const std::size_t decoded   = generated == 0 ? 0 : generated - 1;
    const auto prefilled = result.prompt.prompt_tokens - result.reused_prompt_tokens;
    print_metric("sampling", format_sampling(sampling));
    print_metric("finish reason", format_finish(result.finish_reason));
    print_metric("prompt tokens", std::to_string(result.prompt.prompt_tokens));
    print_metric("reused prompt tokens", std::to_string(result.reused_prompt_tokens));
    print_metric("generated tokens", std::to_string(generated));
    print_metric("reasoning tokens", std::to_string(result.reasoning_tokens));
    if (result.thinking.configured_budget) {
        print_metric("thinking budget", std::to_string(*result.thinking.configured_budget));
        print_metric("thinking control", result.thinking.applied ? "applied" : "not applied");
    }
    print_metric("prepare", format_seconds(result.timings.prepare_seconds));
    print_metric("prefill", format_seconds(result.timings.prefill_seconds));
    print_metric("decode", format_seconds(result.timings.decode_seconds));
    print_metric("total", format_seconds(result.timings.total_seconds));
    print_metric("prefill speed",
                 format_rate(static_cast<double>(prefilled), result.timings.prefill_seconds));
    print_metric("decode speed",
                 format_rate(static_cast<double>(decoded), result.timings.decode_seconds));

    const qwengine::SpeculativeStats& spec = result.speculative;
    print_metric("speculation", std::string(qwengine::speculative_backend_name(spec.backend)));
    if (spec.rounds != 0) {
        std::ostringstream length;
        length << std::fixed << std::setprecision(2)
               << 1.0 + static_cast<double>(spec.accepted_tokens) /
                            static_cast<double>(spec.rounds)
               << " tok/round";
        print_metric("spec rounds (mtp/lookup)", std::to_string(spec.mtp_rounds) + " / " +
                                                     std::to_string(spec.lookup_rounds));
        print_metric("spec accepted/drafted", std::to_string(spec.accepted_tokens) + " / " +
                                                  std::to_string(spec.drafted_tokens));
        print_metric("spec tokens per round", length.str());
        if (!spec.accepted_per_position.empty()) {
            std::ostringstream positions;
            for (std::size_t i = 0; i < spec.accepted_per_position.size(); ++i) {
                if (i != 0) { positions << ','; }
                positions << spec.accepted_per_position[i];
            }
            print_metric("spec accepted by position", positions.str());
        }
    }

    print_metric("ple lookups", std::to_string(stats.ple_lookups));
    print_metric("dense weights (vram)", format_gib(memory.dense_weight_bytes));
    print_metric("nvfp4 experts (vram)", format_gib(memory.expert_weight_bytes));
    if (memory.vision_weight_bytes > 0) {
        print_metric("vision tower (vram)", format_gib(memory.vision_weight_bytes));
    }
    print_metric("state+kv (vram)", format_gib(memory.state_bytes));
    print_metric("workspace (vram)", format_gib(memory.workspace_bytes));
    print_metric("host embedding (ram)", format_gib(memory.host_embed_bytes));
    print_metric("ple table (mmap)", format_gib(memory.ple_table_bytes));
    print_metric("host pinned", format_gib(memory.host_pinned_bytes));
}

} // namespace

int main(int argc, char** argv) {
    qwengine::cli::Options cli;
    try {
        cli = qwengine::cli::parse_options(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        std::cerr << qwengine::cli::usage_text(argv[0]);
        return 1;
    }
    if (cli.help_requested) {
        std::cout << qwengine::cli::usage_text(argv[0]);
        return 0;
    }
    const auto logger = qwengine::serve::make_logger("qwengine", cli.log_level);

    try {
        qwengine::PromptInput input;
        if (!cli.messages_path.empty()) {
            input = qwengine::serve::prompt_from_messages_file(cli.messages_path,
                                                               cli.enable_thinking);
        } else if (!cli.images.empty() || !cli.videos.empty()) {
            qwengine::ChatMessage msg;
            msg.role = qwengine::ChatRole::User;
            for (const std::string& img : cli.images) {
                msg.parts.push_back(qwengine::ChatContentPart{
                    .kind      = qwengine::ChatContentPart::Kind::Image,
                    .image_url = img,
                });
            }
            for (const std::string& vid : cli.videos) {
                msg.parts.push_back(qwengine::ChatContentPart{
                    .kind      = qwengine::ChatContentPart::Kind::Video,
                    .video_url = vid,
                });
            }
            msg.parts.push_back(qwengine::ChatContentPart{
                .kind = qwengine::ChatContentPart::Kind::Text,
                .text = cli.prompt,
            });
            input.messages.push_back(std::move(msg));
            input.options.enable_thinking = cli.enable_thinking;
        } else {
            input = qwengine::serve::prompt_from_text(cli.prompt, cli.enable_thinking);
        }
        if (cli.reasoning_effort) input.options.reasoning_effort = cli.reasoning_effort;

        qwengine::RequestOptions request;
        request.execution.sampling                = cli.sampling;
        request.execution.requested_output_tokens = cli.max_new;
        request.execution.thinking.budget         = cli.thinking_budget;
        request.stop.token_ids                    = cli.stop_token_ids;
        request.stop.strings                      = cli.stop_strings;
        request.output.raw                        = cli.raw_output;

        qwengine::Engine engine(cli.engine);
        const qwengine::LoadSummary load = engine.load_summary();
        logger->info("loaded {} from {} in {:.1f} s", load.model_name,
                     qwengine::redact_home_path(load.model_dir), load.load_seconds);
        engine.reset_memory_peaks();

        qwengine::PreparedPrompt prompt = engine.prepare(std::move(input));
        StreamingSink sink;
        qwengine::GenerationHandle generation = engine.submit(std::move(prompt), std::move(request),
                                                            qwengine::OutputConsumerMode::Streaming);
        const qwengine::ResolvedSamplingParameters sampling = generation.resolved_sampling();
        qwengine::GenerationResult result;
        try {
            result = generation.wait(&sink);
            sink.finish_streams();
        } catch (...) {
            sink.finish_streams(false);
            throw;
        }
        if (cli.print_token_ids) {
            std::cerr << "generated ids:";
            for (const qwengine::TokenId id : result.generated_token_ids) std::cerr << ' ' << id;
            std::cerr << '\n';
        }
        if (cli.stats) {
            print_summary(result, sampling, engine.memory_summary(), engine.runtime_stats());
        }
        return 0;
    } catch (const qwengine::StartupError& error) {
        logger->critical("startup failed: {}", qwengine::redact_home_in_text(error.what()));
        return error.exit_code();
    } catch (const std::exception& error) {
        logger->error("{}", qwengine::redact_home_in_text(error.what()));
        return 1;
    }
}
