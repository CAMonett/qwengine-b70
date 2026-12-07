// Modified for qwengine from cinference:bench/inference/ninfer_bench.cpp @ 383e5db. See NOTICE.
// qwengine changes: pp+tg tests over fresh prompts, engine RuntimeStats deltas per repetition,
// text corpus generated with the pack tokenizer when no id corpus is given.
#include "qwengine_bench_support.h"

#include "core/path_redact.h"
#include "qwengine/engine.h"

#include <cuda_runtime.h>

#include <exception>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string command_line(int argc, char** argv) {
    std::ostringstream out;
    for (int i = 0; i < argc; ++i) {
        out << (i == 0 ? "" : " ") << qwengine::redact_home_in_text(argv[i]);
    }
    return out.str();
}

std::string gpu_name(int device) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return "unknown";
    return prop.name;
}

// `request_index` numbers the benchmark's requests; with --sample it is the request's seed.
qwengine::RequestOptions benchmark_request(const qwengine::bench::BenchTest& test,
                                         const qwengine::bench::BenchOptions& options,
                                         std::uint64_t request_index) {
    qwengine::RequestOptions request;
    request.execution.requested_output_tokens = test.requested_output_tokens();
    request.execution.allow_prefix_reuse      = false; // measure full prefill every repetition
    if (options.sample) {
        request.execution.sampling.temperature = options.temperature;
        request.execution.sampling.top_p       = options.top_p;
        request.execution.sampling.seed        = request_index;
    } else {
        request.execution.sampling.temperature = 0.0F; // deterministic, comparable acceptance
    }
    request.stop.include_model_defaults       = false; // decode exactly n_gen tokens
    request.output.raw                        = true;
    return request;
}

qwengine::bench::RepTiming measured_result(const qwengine::GenerationResult& result,
                                       const qwengine::RuntimeStats& before,
                                       const qwengine::RuntimeStats& after) {
    qwengine::bench::RepTiming rep;
    rep.timings                 = result.timings;
    rep.speculative             = result.speculative;
    rep.prompt_tokens           = result.prompt.prompt_tokens;
    rep.reused_prompt_tokens    = result.reused_prompt_tokens;
    rep.generated_output_tokens = static_cast<std::uint32_t>(result.generated_token_ids.size());
    rep.engine                  = qwengine::bench::stats_delta(before, after);
    return rep;
}

qwengine::bench::RepTiming run_repetition(qwengine::Engine& engine,
                                        const qwengine::bench::BenchTest& test,
                                        const qwengine::bench::BenchOptions& options,
                                        std::uint64_t request_index,
                                        const std::vector<qwengine::TokenId>& corpus) {
    const qwengine::RuntimeStats before = engine.runtime_stats();
    qwengine::PreparedPrompt prompt =
        engine.prepare_tokens(qwengine::bench::prompt_slice(corpus, test.n_prompt), false);
    const qwengine::GenerationResult result =
        engine.generate(std::move(prompt), benchmark_request(test, options, request_index));
    return measured_result(result, before, engine.runtime_stats());
}

std::vector<qwengine::bench::TestResult>
run_coding_chat(qwengine::Engine& engine, const qwengine::bench::BenchOptions& options) {
    std::vector<qwengine::bench::TestResult> results{
        {{0, options.n_gen, "coding-turn1"}, {}}, {{0, options.n_gen, "coding-turn2"}, {}}};
    std::uint64_t request_index = 0;
    for (int repetition = -options.warmup; repetition < options.repetitions; ++repetition) {
        qwengine::PromptInput input;
        input.messages.reserve(3);
        input.messages.push_back({.role = qwengine::ChatRole::User,
            .content = "Write a C function that reverses a singly linked list. Include an explanation and tests."});
        for (std::size_t turn = 0; turn < results.size(); ++turn) {
            std::cerr << "[qwengine-bench] coding chat repetition " << repetition + 1
                      << ", turn " << turn + 1 << '\n';
            const auto before = engine.runtime_stats();
            auto request = benchmark_request(results.front().test, options, request_index++);
            request.output.raw = false;
            request.execution.sampling.presence_penalty = 0.0F;
            request.execution.sampling.frequency_penalty = 0.0F;
            auto generated = engine.generate(engine.prepare(input), request);
            if (repetition >= 0)
                results[turn].reps.push_back(measured_result(generated, before, engine.runtime_stats()));
            if (turn == 0) {
                input.messages.push_back({.role = qwengine::ChatRole::Assistant,
                    .content = std::move(generated.content),
                    .reasoning_content = std::move(generated.reasoning)});
                input.messages.push_back({.role = qwengine::ChatRole::User,
                    .content = "Now adapt it for a doubly linked list and explain the pointer updates."});
            }
        }
    }
    return results;
}

} // namespace

int main(int argc, char** argv) {
    qwengine::bench::BenchOptions options;
    try {
        options = qwengine::bench::parse_args(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "qwengine-bench: " << error.what() << '\n'
                  << qwengine::bench::usage_text(argc > 0 ? argv[0] : "qwengine-bench");
        return 1;
    }
    if (options.help_requested) {
        std::cout << qwengine::bench::usage_text(argc > 0 ? argv[0] : "qwengine-bench");
        return 0;
    }
    try {
        const std::vector<qwengine::bench::BenchTest> tests = qwengine::bench::expand_tests(options);
        std::cerr << "[qwengine-bench] loading "
                  << qwengine::redact_home_path(options.engine.model_dir) << '\n';
        qwengine::Engine engine(options.engine);

        qwengine::bench::BenchEnvironment env;
        env.gpu_name    = gpu_name(options.engine.device);
        env.model_dir   = qwengine::redact_home_path(options.engine.model_dir);
        env.load        = engine.load_summary();
        env.memory      = engine.memory_summary();
        env.engine      = engine.options();
        env.repetitions = options.repetitions;
        env.warmup      = options.warmup;

        std::size_t longest = 0;
        for (const auto& test : tests) longest = std::max<std::size_t>(longest, test.n_prompt);
        std::vector<qwengine::TokenId> corpus;
        if (options.coding_chat) {
            env.corpus_source = "built-in two-turn linked-list coding chat";
        } else if (!options.corpus_path.empty()) {
            corpus            = qwengine::bench::load_corpus_ids(options.corpus_path);
            env.corpus_source = qwengine::redact_home_path(options.corpus_path);
        } else {
            corpus = qwengine::bench::build_text_corpus(
                options.corpus_root,
                [&](std::string_view text) { return engine.tokenize_text(text); }, longest);
            env.corpus_source =
                qwengine::redact_home_path(options.corpus_root) + " (README.md + docs/**/*.md)";
        }
        env.corpus_tokens = corpus.size();

        std::vector<qwengine::bench::TestResult> results =
            options.coding_chat ? run_coding_chat(engine, options)
                                : std::vector<qwengine::bench::TestResult>{};
        for (std::size_t i = 0; i < tests.size(); ++i) {
            const auto& test = tests[i];
            std::cerr << "[qwengine-bench] test " << (i + 1) << '/' << tests.size() << ' '
                      << test.label << '\n';
            std::uint64_t request_index = 0;
            for (int w = 0; w < options.warmup; ++w)
                (void)run_repetition(engine, test, options, request_index++, corpus);
            qwengine::bench::TestResult result{test, {}};
            for (int r = 0; r < options.repetitions; ++r) {
                result.reps.push_back(run_repetition(engine, test, options, request_index++, corpus));
            }
            results.push_back(std::move(result));
        }

        const std::string text = options.output == qwengine::bench::OutputFormat::Json
                                     ? qwengine::bench::format_json(env, command_line(argc, argv),
                                                                  results)
                                     : qwengine::bench::format_table(env, results);
        std::cout << text;
        if (!options.output_file.empty()) {
            std::ofstream file(options.output_file);
            if (!file || !(file << text)) {
                throw std::runtime_error("cannot write " + options.output_file.string());
            }
        }
        return 0;
    } catch (const qwengine::StartupError& error) {
        std::cerr << "qwengine-bench: startup failed: "
                  << qwengine::redact_home_in_text(error.what()) << '\n';
        return error.exit_code();
    } catch (const std::exception& error) {
        std::cerr << "qwengine-bench: " << qwengine::redact_home_in_text(error.what()) << '\n';
        return 1;
    }
}
