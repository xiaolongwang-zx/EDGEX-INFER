/**
 * @file pipeline.cpp
 * @brief 多路并发 DAG 推理流水线实现。
 *
 * 内部使用优先级工作队列 + 任务实例池，支持 DAG 拓扑验证、
 * 丢帧策略（kDropOldest / kDropNewest）和优雅关闭。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 */
#include "core/pipeline.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <future>
#include <iostream>
#include <mutex>
#include <queue>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace edgex {

namespace {

std::string MakePoolKey(int stream_id, const std::string& node_name) {
    return std::to_string(stream_id) + ":" + node_name;
}

bool ValidateStreamConfig(const StreamConfig& config, std::string& error) {
    if (config.nodes.empty()) {
        error = "stream has no task nodes";
        return false;
    }
    if (config.max_queue_depth <= 0) {
        error = "max_queue_depth must be > 0";
        return false;
    }

    std::unordered_set<std::string> names;
    names.reserve(config.nodes.size());
    for (const auto& node : config.nodes) {
        if (node.name.empty()) {
            error = "task node name cannot be empty";
            return false;
        }
        if (!names.insert(node.name).second) {
            error = "duplicate task node name: " + node.name;
            return false;
        }
    }

    std::unordered_map<std::string, int> in_degree;
    std::unordered_map<std::string, std::vector<std::string>> downstream;
    in_degree.reserve(config.nodes.size());

    for (const auto& node : config.nodes) {
        in_degree[node.name] = 0;
    }

    for (const auto& node : config.nodes) {
        for (const auto& dep : node.depends_on) {
            if (dep == node.name) {
                error = "task node has self dependency: " + node.name;
                return false;
            }
            if (names.find(dep) == names.end()) {
                error = "task node '" + node.name + "' depends on unknown node '" + dep + "'";
                return false;
            }
            in_degree[node.name]++;
            downstream[dep].push_back(node.name);
        }
    }

    std::queue<std::string> ready;
    for (const auto& [name, deg] : in_degree) {
        if (deg == 0) ready.push(name);
    }
    if (ready.empty()) {
        error = "dag has no root node (possible cycle)";
        return false;
    }

    int visited = 0;
    while (!ready.empty()) {
        const std::string name = ready.front();
        ready.pop();
        ++visited;

        auto it = downstream.find(name);
        if (it == downstream.end()) continue;
        for (const auto& child : it->second) {
            auto dit = in_degree.find(child);
            if (dit == in_degree.end()) continue;
            dit->second--;
            if (dit->second == 0) {
                ready.push(child);
            }
        }
    }

    if (visited != static_cast<int>(config.nodes.size())) {
        error = "dag contains a cycle";
        return false;
    }

    return true;
}

}  // namespace

struct FrameContext {
    int stream_id = 0;
    int priority = 0;
    cv::Mat frame;
    StreamCallback callback;

    // DAG topology (immutable after construction).
    std::unordered_map<std::string, TaskNode> nodes;
    std::unordered_map<std::string, std::string> pool_keys;
    std::unordered_map<std::string, std::vector<std::string>> downstream;

    // DAG execution state (guarded by mutex).
    std::mutex mutex;
    std::unordered_map<std::string, int> in_degree;
    std::unordered_map<std::string, std::shared_ptr<BaseResult>> results;
    int remaining = 0;
    bool success = true;
    std::string error_message;
    std::chrono::time_point<std::chrono::high_resolution_clock> t0;

    std::atomic<bool> cancelled{false};
    std::atomic<bool> dropped_by_policy{false};
    std::atomic<bool> finalized{false};
};

struct WorkItem {
    std::shared_ptr<FrameContext> ctx;
    std::string node_name;
    std::string pool_key;
};

struct WorkItemCompare {
    bool operator()(const WorkItem& a, const WorkItem& b) const {
        return a.ctx->priority < b.ctx->priority;  // higher priority first
    }
};

struct Pipeline::Impl {
    struct TaskPool {
        std::mutex mutex;
        std::condition_variable cv;
        std::vector<std::unique_ptr<ITask>> instances;
        std::queue<ITask*> available;
    };

    // Key: "stream_id:node_name".
    std::unordered_map<std::string, TaskPool> pools_;

    // Immutable stream configs after Init().
    std::unordered_map<int, StreamConfig> stream_configs_;

    // Pending frame contexts by stream (in submit order).
    std::unordered_map<int, std::deque<std::shared_ptr<FrameContext>>> stream_pending_;
    std::mutex pending_mutex_;

    std::vector<std::thread> workers_;
    std::priority_queue<WorkItem, std::vector<WorkItem>, WorkItemCompare> work_queue_;
    std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::atomic<bool> running_{false};
    int num_workers_ = 0;

    // Per-stream queue depth (accepted but not finalized frames).
    std::unordered_map<int, std::atomic<int>> stream_depth_;

    ITask* Acquire(const std::string& pool_key) {
        auto it = pools_.find(pool_key);
        if (it == pools_.end()) return nullptr;

        std::unique_lock<std::mutex> lock(it->second.mutex);
        it->second.cv.wait(lock, [&]() {
            return !it->second.available.empty() || !running_.load(std::memory_order_acquire);
        });
        if (!running_.load(std::memory_order_acquire) && it->second.available.empty()) {
            return nullptr;
        }

        ITask* task = it->second.available.front();
        it->second.available.pop();
        return task;
    }

    void Release(const std::string& pool_key, ITask* task) {
        auto it = pools_.find(pool_key);
        if (it == pools_.end() || task == nullptr) return;

        {
            std::lock_guard<std::mutex> lock(it->second.mutex);
            it->second.available.push(task);
        }
        it->second.cv.notify_one();
    }

    void Enqueue(WorkItem item) {
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            work_queue_.push(std::move(item));
        }
        queue_cv_.notify_one();
    }

    std::shared_ptr<FrameContext> MakeFrameContext(const StreamConfig& sc,
                                                   const cv::Mat& frame,
                                                   StreamCallback callback) {
        auto ctx = std::make_shared<FrameContext>();
        ctx->stream_id = sc.stream_id;
        ctx->priority = sc.priority;
        ctx->frame = frame.clone();
        ctx->callback = std::move(callback);
        ctx->t0 = std::chrono::high_resolution_clock::now();

        for (const auto& node : sc.nodes) {
            ctx->nodes[node.name] = node;
            ctx->pool_keys[node.name] = MakePoolKey(sc.stream_id, node.name);
            ctx->in_degree[node.name] = static_cast<int>(node.depends_on.size());
            ctx->remaining++;
            for (const auto& dep : node.depends_on) {
                ctx->downstream[dep].push_back(node.name);
            }
        }

        return ctx;
    }

    void FinalizeFrame(const std::shared_ptr<FrameContext>& ctx, bool notify_callback) {
        if (!ctx) return;
        if (ctx->finalized.exchange(true, std::memory_order_acq_rel)) return;

        StreamResult sr;
        sr.stream_id = ctx->stream_id;
        sr.dropped = ctx->dropped_by_policy.load(std::memory_order_acquire);

        const auto t1 = std::chrono::high_resolution_clock::now();
        sr.total_latency_ms =
            std::chrono::duration<float, std::milli>(t1 - ctx->t0).count();

        {
            std::lock_guard<std::mutex> lock(ctx->mutex);
            sr.results = ctx->results;
            sr.success = ctx->success;
            sr.error_message = ctx->error_message;
        }

        if (ctx->cancelled.load(std::memory_order_acquire)) {
            sr.success = false;
            if (sr.error_message.empty()) {
                sr.error_message = sr.dropped ? "dropped by policy" : "cancelled";
            }
        }

        {
            std::lock_guard<std::mutex> lock(pending_mutex_);
            auto it = stream_pending_.find(ctx->stream_id);
            if (it != stream_pending_.end()) {
                auto& pending = it->second;
                pending.erase(
                    std::remove_if(
                        pending.begin(),
                        pending.end(),
                        [&](const std::shared_ptr<FrameContext>& candidate) {
                            return candidate.get() == ctx.get();
                        }),
                    pending.end());
            }
        }

        auto depth_it = stream_depth_.find(ctx->stream_id);
        if (depth_it != stream_depth_.end()) {
            depth_it->second.fetch_sub(1, std::memory_order_relaxed);
        }

        if (notify_callback && ctx->callback) {
            ctx->callback(sr);
        }
    }

    void CancelFrame(const std::shared_ptr<FrameContext>& ctx,
                     bool dropped_by_policy,
                     const std::string& reason,
                     bool notify_callback) {
        if (!ctx) return;
        ctx->cancelled.store(true, std::memory_order_release);
        ctx->dropped_by_policy.store(dropped_by_policy, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lock(ctx->mutex);
            ctx->success = false;
            if (!reason.empty()) {
                ctx->error_message = reason;
            }
        }
        FinalizeFrame(ctx, notify_callback);
    }

    void OnNodeComplete(const std::shared_ptr<FrameContext>& ctx,
                        const std::string& node_name,
                        bool node_success,
                        std::shared_ptr<BaseResult> result) {
        if (!ctx || ctx->finalized.load(std::memory_order_acquire)) return;

        std::vector<WorkItem> ready;
        bool all_done = false;
        bool fail_fast = false;

        {
            std::lock_guard<std::mutex> lock(ctx->mutex);
            if (ctx->finalized.load(std::memory_order_acquire)) return;

            if (result) {
                ctx->results[node_name] = std::move(result);
            }
            ctx->remaining--;

            if (!node_success) {
                ctx->success = false;
                if (ctx->error_message.empty()) {
                    ctx->error_message = "node '" + node_name + "' failed";
                }
                fail_fast = true;
            } else {
                auto dit = ctx->downstream.find(node_name);
                if (dit != ctx->downstream.end()) {
                    for (const auto& child : dit->second) {
                        auto indeg_it = ctx->in_degree.find(child);
                        if (indeg_it == ctx->in_degree.end()) continue;
                        indeg_it->second--;
                        if (indeg_it->second == 0) {
                            auto key_it = ctx->pool_keys.find(child);
                            if (key_it != ctx->pool_keys.end()) {
                                ready.push_back(WorkItem{ctx, child, key_it->second});
                            }
                        }
                    }
                }
            }

            all_done = (ctx->remaining == 0);
        }

        if (fail_fast) {
            CancelFrame(ctx, false, "node '" + node_name + "' failed", true);
            return;
        }

        for (auto& item : ready) {
            Enqueue(std::move(item));
        }

        if (all_done) {
            FinalizeFrame(ctx, true);
        }
    }

    void WorkerLoop() {
        while (true) {
            WorkItem item;
            {
                std::unique_lock<std::mutex> lock(queue_mutex_);
                queue_cv_.wait(lock, [this]() {
                    return !work_queue_.empty() || !running_.load(std::memory_order_acquire);
                });

                if (!running_.load(std::memory_order_acquire) && work_queue_.empty()) {
                    return;
                }

                item = std::move(work_queue_.top());
                work_queue_.pop();
            }

            if (!item.ctx || item.ctx->finalized.load(std::memory_order_acquire)) {
                continue;
            }

            ITask* task = Acquire(item.pool_key);
            if (!task) {
                if (!item.ctx->finalized.load(std::memory_order_acquire)) {
                    OnNodeComplete(item.ctx, item.node_name, false, nullptr);
                }
                continue;
            }

            bool ok = false;
            std::shared_ptr<BaseResult> result;
            try {
                ok = task->Process(item.ctx->frame, result);
            } catch (...) {
                ok = false;
            }

            Release(item.pool_key, task);

            if (!ok) {
                std::cerr << "[Pipeline] node '" << item.node_name
                          << "' failed on stream " << item.ctx->stream_id << std::endl;
            }

            OnNodeComplete(item.ctx, item.node_name, ok, std::move(result));
        }
    }

    void WakeAllPools() {
        for (auto& [name, pool] : pools_) {
            (void)name;
            pool.cv.notify_all();
        }
    }
};

Pipeline::Pipeline() : impl_(std::make_unique<Impl>()) {}
Pipeline::~Pipeline() { Shutdown(); }
Pipeline::Pipeline(Pipeline&&) noexcept = default;
Pipeline& Pipeline::operator=(Pipeline&&) noexcept = default;

bool Pipeline::Init(const std::vector<StreamConfig>& streams, int num_workers) {
    if (impl_->running_.load(std::memory_order_acquire)) return false;
    if (streams.empty()) return false;

    impl_->pools_.clear();
    impl_->stream_configs_.clear();
    impl_->stream_depth_.clear();
    {
        std::lock_guard<std::mutex> lock(impl_->pending_mutex_);
        impl_->stream_pending_.clear();
    }
    {
        std::lock_guard<std::mutex> lock(impl_->queue_mutex_);
        impl_->work_queue_ = {};
    }

    int hw = static_cast<int>(std::thread::hardware_concurrency());
    impl_->num_workers_ = (num_workers > 0) ? num_workers : std::clamp(hw, 1, 4);

    std::unordered_set<int> stream_ids;
    stream_ids.reserve(streams.size());

    for (const auto& sc : streams) {
        if (!stream_ids.insert(sc.stream_id).second) {
            std::cerr << "[Pipeline] duplicate stream_id: " << sc.stream_id << std::endl;
            return false;
        }

        std::string error;
        if (!ValidateStreamConfig(sc, error)) {
            std::cerr << "[Pipeline] invalid stream " << sc.stream_id << ": " << error
                      << std::endl;
            return false;
        }

        impl_->stream_configs_[sc.stream_id] = sc;
        impl_->stream_depth_[sc.stream_id].store(0, std::memory_order_relaxed);
        impl_->stream_pending_[sc.stream_id] = {};
    }

    for (const auto& sc : streams) {
        for (const auto& node : sc.nodes) {
            const std::string key = MakePoolKey(sc.stream_id, node.name);
            auto& pool = impl_->pools_[key];
            pool.instances.reserve(impl_->num_workers_);
            for (int i = 0; i < impl_->num_workers_; ++i) {
                auto task = CreateTask(node.config.type);
                if (!task || !task->Init(node.config)) {
                    std::cerr << "[Pipeline] failed to init node '" << node.name
                              << "' in stream " << sc.stream_id << std::endl;
                    return false;
                }
                pool.available.push(task.get());
                pool.instances.push_back(std::move(task));
            }
        }
    }

    impl_->running_.store(true, std::memory_order_release);
    impl_->workers_.reserve(impl_->num_workers_);
    for (int i = 0; i < impl_->num_workers_; ++i) {
        impl_->workers_.emplace_back(&Impl::WorkerLoop, impl_.get());
    }

    return true;
}

bool Pipeline::Submit(int stream_id, const cv::Mat& frame, StreamCallback callback) {
    if (!impl_->running_.load(std::memory_order_acquire)) return false;

    auto cfg_it = impl_->stream_configs_.find(stream_id);
    if (cfg_it == impl_->stream_configs_.end()) return false;
    const auto& sc = cfg_it->second;

    auto depth_it = impl_->stream_depth_.find(stream_id);
    if (depth_it == impl_->stream_depth_.end()) return false;
    auto& depth = depth_it->second;

    while (true) {
        const int current = depth.load(std::memory_order_relaxed);

        if (sc.drop_policy == DropPolicy::kDropNewest &&
            current >= sc.max_queue_depth) {
            return false;
        }

        if (sc.drop_policy == DropPolicy::kDropOldest &&
            current >= sc.max_queue_depth) {
            std::shared_ptr<FrameContext> victim;
            {
                std::lock_guard<std::mutex> lock(impl_->pending_mutex_);
                auto pit = impl_->stream_pending_.find(stream_id);
                if (pit != impl_->stream_pending_.end()) {
                    auto& pending = pit->second;
                    while (!pending.empty() &&
                           pending.front()->finalized.load(std::memory_order_acquire)) {
                        pending.pop_front();
                    }
                    if (!pending.empty()) {
                        victim = pending.front();
                        pending.pop_front();
                    }
                }
            }

            if (!victim) {
                return false;
            }
            impl_->CancelFrame(victim, true, "dropped by kDropOldest policy", true);
            continue;
        }

        break;
    }

    depth.fetch_add(1, std::memory_order_relaxed);

    auto ctx = impl_->MakeFrameContext(sc, frame, std::move(callback));
    {
        std::lock_guard<std::mutex> lock(impl_->pending_mutex_);
        impl_->stream_pending_[stream_id].push_back(ctx);
    }

    bool has_root = false;
    for (const auto& [name, deg] : ctx->in_degree) {
        if (deg == 0) {
            has_root = true;
            impl_->Enqueue(WorkItem{ctx, name, ctx->pool_keys[name]});
        }
    }

    if (!has_root) {
        impl_->CancelFrame(ctx, false, "invalid dag: no root node", true);
        return false;
    }

    return true;
}

bool Pipeline::Process(int stream_id, const cv::Mat& frame, StreamResult& result) {
    auto promise = std::make_shared<std::promise<StreamResult>>();
    auto future = promise->get_future();

    const bool ok = Submit(stream_id, frame, [promise](const StreamResult& sr) {
        try {
            promise->set_value(sr);
        } catch (...) {
            // Ignore repeated completion.
        }
    });
    if (!ok) return false;

    result = future.get();
    return result.success && !result.dropped;
}

void Pipeline::Shutdown() {
    if (!impl_->running_.load(std::memory_order_acquire)) return;

    impl_->running_.store(false, std::memory_order_release);
    impl_->queue_cv_.notify_all();
    impl_->WakeAllPools();

    std::vector<std::shared_ptr<FrameContext>> pending;
    {
        std::lock_guard<std::mutex> lock(impl_->pending_mutex_);
        for (auto& [stream_id, queue] : impl_->stream_pending_) {
            (void)stream_id;
            for (auto& ctx : queue) {
                if (ctx && !ctx->finalized.load(std::memory_order_acquire)) {
                    pending.push_back(ctx);
                }
            }
            queue.clear();
        }
    }
    for (auto& ctx : pending) {
        impl_->CancelFrame(ctx, false, "pipeline shutdown", true);
    }

    for (auto& worker : impl_->workers_) {
        if (worker.joinable()) {
            worker.join();
        }
    }
    impl_->workers_.clear();

    {
        std::lock_guard<std::mutex> lock(impl_->queue_mutex_);
        impl_->work_queue_ = {};
    }
    impl_->pools_.clear();
    impl_->stream_configs_.clear();
    impl_->stream_depth_.clear();
    {
        std::lock_guard<std::mutex> lock(impl_->pending_mutex_);
        impl_->stream_pending_.clear();
    }
}

bool Pipeline::IsRunning() const {
    return impl_->running_.load(std::memory_order_acquire);
}

}  // namespace edgex

