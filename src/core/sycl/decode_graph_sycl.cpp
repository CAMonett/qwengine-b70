#include "core/decode_graph.h"

#include "core/nvtx.h"

#include <sycl/sycl.hpp>

#include <memory>
#include <stdexcept>
#include <utility>

namespace sycl_exp = sycl::ext::oneapi::experimental;

struct QwSyclGraph {
    std::function<void()> body;
    bool captured_graph = false;
    int device_index    = 0;
    std::unique_ptr<sycl_exp::command_graph<sycl_exp::graph_state::modifiable>> graph;
};

struct QwSyclGraphExec {
    std::function<void()> body;
    bool has_exec = false;
    std::unique_ptr<sycl_exp::command_graph<sycl_exp::graph_state::executable>> exec;
};

namespace qwengine {

DecodeGraphDefinition::~DecodeGraphDefinition() { reset(); }

DecodeGraphDefinition::DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept
    : graph_(std::exchange(other.graph_, nullptr)) {}

DecodeGraphDefinition& DecodeGraphDefinition::operator=(DecodeGraphDefinition&& other) noexcept {
    if (this != &other) {
        reset();
        graph_ = std::exchange(other.graph_, nullptr);
    }
    return *this;
}

std::pair<std::size_t, std::uint64_t> DecodeGraphDefinition::topology_signature() const {
    if (!graph_) { return {0, 0}; }
    // Eager body replay supports arbitrary updates; captured SYCL graphs get a stable signature.
    return {1, graph_->captured_graph ? 0x51C10001ULL : 0xEA6E0001ULL};
}

void DecodeGraphDefinition::capture(cudaStream_t stream, const std::function<void()>& body) {
    nvtx::ScopedRange capture_range(nvtx::Name::CudaGraphCapture, nvtx::Category::Graph);
    reset();

    auto* g         = new QwSyclGraph();
    g->body         = body;
    g->device_index = sycl_rt::stream_device(stream);

    if (sycl_rt::sycl_graph_enabled()) {
        try {
            auto& q = sycl_rt::queue(stream);
            g->graph = std::make_unique<sycl_exp::command_graph<sycl_exp::graph_state::modifiable>>(
                q.get_context(), q.get_device());
            g->graph->begin_recording(q);
            try {
                body();
            } catch (...) {
                g->graph->end_recording();
                delete g;
                throw;
            }
            g->graph->end_recording();
            g->captured_graph = true;
        } catch (...) {
            g->graph.reset();
            g->captured_graph = false;
        }
    }
    graph_ = g;
}

bool DecodeGraphDefinition::ready() const noexcept { return graph_ != nullptr; }

void DecodeGraphDefinition::reset() noexcept {
    delete graph_;
    graph_ = nullptr;
}

DecodeGraphExecutable::~DecodeGraphExecutable() { reset(); }

DecodeGraphExecutable::DecodeGraphExecutable(DecodeGraphExecutable&& other) noexcept
    : exec_(std::exchange(other.exec_, nullptr)) {}

DecodeGraphExecutable& DecodeGraphExecutable::operator=(DecodeGraphExecutable&& other) noexcept {
    if (this != &other) {
        reset();
        exec_ = std::exchange(other.exec_, nullptr);
    }
    return *this;
}

void DecodeGraphExecutable::instantiate(const DecodeGraphDefinition& definition) {
    nvtx::ScopedRange instantiate_range(nvtx::Name::CudaGraphInstantiate, nvtx::Category::Graph);
    if (!definition.ready()) {
        throw std::logic_error("cannot instantiate an empty SYCL Graph definition");
    }
    reset();
    auto* e = new QwSyclGraphExec();
    e->body = definition.graph_->body;
    if (definition.graph_->captured_graph && definition.graph_->graph) {
        e->exec = std::make_unique<sycl_exp::command_graph<sycl_exp::graph_state::executable>>(
            definition.graph_->graph->finalize());
        e->has_exec = true;
    }
    exec_ = e;
}

void DecodeGraphExecutable::update(const DecodeGraphDefinition& definition) {
    nvtx::ScopedRange update_range(nvtx::Name::CudaGraphUpdate, nvtx::Category::Graph);
    if (!ready() || !definition.ready()) {
        throw std::logic_error("SYCL Graph update requires a definition and executable");
    }
    exec_->body = definition.graph_->body;
    if (definition.graph_->captured_graph && definition.graph_->graph) {
        exec_->exec = std::make_unique<sycl_exp::command_graph<sycl_exp::graph_state::executable>>(
            definition.graph_->graph->finalize());
        exec_->has_exec = true;
    } else {
        exec_->exec.reset();
        exec_->has_exec = false;
    }
}

void DecodeGraphExecutable::upload(cudaStream_t) {
    nvtx::ScopedRange upload_range(nvtx::Name::CudaGraphUpload, nvtx::Category::Graph);
    if (!ready()) { throw std::logic_error("cannot upload an empty SYCL Graph executable"); }
}

void DecodeGraphExecutable::launch(cudaStream_t stream) {
    nvtx::ScopedRange launch_range(nvtx::Name::CudaGraphLaunch, nvtx::Category::Graph);
    if (!ready()) { throw std::logic_error("cannot launch an empty SYCL Graph executable"); }
    if (exec_->has_exec && exec_->exec) {
        sycl_rt::queue(stream).ext_oneapi_graph(*exec_->exec);
    } else {
        exec_->body();
    }
}

bool DecodeGraphExecutable::ready() const noexcept { return exec_ != nullptr; }

void DecodeGraphExecutable::reset() noexcept {
    delete exec_;
    exec_ = nullptr;
}

} // namespace qwengine

#include <mutex>
#include <unordered_map>

namespace {
std::mutex g_capture_mu;
std::unordered_map<cudaStream_t, QwSyclGraph*> g_active_captures;
}  // namespace

cudaError_t cudaStreamBeginCapture(cudaStream_t stream, cudaStreamCaptureMode) {
    try {
        auto& q = qwengine::sycl_rt::queue(stream);
        auto* g = new QwSyclGraph();
        g->device_index = qwengine::sycl_rt::stream_device(stream);
        g->graph = std::make_unique<sycl_exp::command_graph<sycl_exp::graph_state::modifiable>>(
            q.get_context(), q.get_device());
        g->graph->begin_recording(q);
        g->captured_graph = true;
        std::lock_guard<std::mutex> lock(g_capture_mu);
        g_active_captures[stream] = g;
        return cudaSuccess;
    } catch (...) {
        return cudaErrorUnknown;
    }
}

cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* pGraph) {
    if (!pGraph) return cudaErrorInvalidValue;
    QwSyclGraph* g = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_capture_mu);
        auto it = g_active_captures.find(stream);
        if (it == g_active_captures.end()) return cudaErrorInvalidValue;
        g = it->second;
        g_active_captures.erase(it);
    }
    try {
        g->graph->end_recording();
        *pGraph = g;
        return cudaSuccess;
    } catch (...) {
        delete g;
        *pGraph = nullptr;
        return cudaErrorUnknown;
    }
}

cudaError_t cudaGraphInstantiate(cudaGraphExec_t* pGraphExec, cudaGraph_t graph,
                                 cudaGraphNode_t*, char*, std::size_t) {
    if (!pGraphExec || !graph || !graph->graph) return cudaErrorInvalidValue;
    try {
        auto* e = new QwSyclGraphExec();
        e->exec = std::make_unique<sycl_exp::command_graph<sycl_exp::graph_state::executable>>(
            graph->graph->finalize());
        e->has_exec = true;
        *pGraphExec = e;
        return cudaSuccess;
    } catch (...) {
        *pGraphExec = nullptr;
        return cudaErrorUnknown;
    }
}

cudaError_t cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream) {
    if (!graphExec || !graphExec->exec) return cudaErrorInvalidValue;
    try {
        qwengine::sycl_rt::queue(stream).ext_oneapi_graph(*graphExec->exec);
        return cudaSuccess;
    } catch (...) {
        return cudaErrorUnknown;
    }
}

cudaError_t cudaGraphDestroy(cudaGraph_t graph) {
    delete graph;
    return cudaSuccess;
}

cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graphExec) {
    delete graphExec;
    return cudaSuccess;
}
