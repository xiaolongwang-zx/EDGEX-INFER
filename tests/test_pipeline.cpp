// Developer: xiaolong.wang
#include <gtest/gtest.h>

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/pipeline.h"
#include "core/task_registry.h"

namespace edgex {
namespace {

struct TaggedResult : public BaseResult {
    std::string tag;
};

std::string GetOption(const TaskConfig& config,
                      const std::string& key,
                      const std::string& default_value) {
    for (const auto& option : config.options) {
        if (option.first == key) return option.second;
    }
    return default_value;
}

int GetIntOption(const TaskConfig& config, const std::string& key, int default_value) {
    const std::string value = GetOption(config, key, std::to_string(default_value));
    try {
        return std::stoi(value);
    } catch (...) {
        return default_value;
    }
}

bool GetBoolOption(const TaskConfig& config,
                   const std::string& key,
                   bool default_value) {
    const std::string value = GetOption(config, key, default_value ? "true" : "false");
    return value == "1" || value == "true" || value == "yes" || value == "on";
}

class TaggedTask : public TaskBase {
public:
    bool Init(const TaskConfig& config) override {
        tag_ = GetOption(config, "tag", "default");
        sleep_ms_ = GetIntOption(config, "sleep_ms", 0);
        fail_ = GetBoolOption(config, "fail", false);
        return true;
    }

    TaskType Type() const override { return TaskType::kTracking; }

    bool Process(const cv::Mat&, std::shared_ptr<BaseResult>& result) override {
        if (sleep_ms_ > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms_));
        }
        if (fail_) return false;

        auto tagged = std::make_shared<TaggedResult>();
        tagged->tag = tag_;
        result = tagged;
        return true;
    }

private:
    std::string tag_;
    int sleep_ms_ = 0;
    bool fail_ = false;
};

EDGEX_REGISTER_TASK(TaskType::kTracking, TaggedTask);

TaskConfig MakeTaskConfig(const std::string& tag,
                          int sleep_ms = 0,
                          bool fail = false) {
    TaskConfig config;
    config.type = TaskType::kTracking;
    config.options.emplace_back("tag", tag);
    config.options.emplace_back("sleep_ms", std::to_string(sleep_ms));
    config.options.emplace_back("fail", fail ? "true" : "false");
    return config;
}

cv::Mat MakeFrame() {
    return cv::Mat(16, 16, CV_8UC3, cv::Scalar(0, 0, 0));
}

}  // namespace
}  // namespace edgex

TEST(Pipeline, InitFailsOnUnknownDependency) {
    edgex::Pipeline pipeline;
    edgex::StreamConfig sc;
    sc.stream_id = 0;
    sc.nodes = {
        {"a", edgex::MakeTaskConfig("A"), {"missing"}},
    };
    EXPECT_FALSE(pipeline.Init({sc}, 1));
}

TEST(Pipeline, InitFailsOnCycle) {
    edgex::Pipeline pipeline;
    edgex::StreamConfig sc;
    sc.stream_id = 0;
    sc.nodes = {
        {"a", edgex::MakeTaskConfig("A"), {"b"}},
        {"b", edgex::MakeTaskConfig("B"), {"a"}},
    };
    EXPECT_FALSE(pipeline.Init({sc}, 1));
}

TEST(Pipeline, SameNodeNameAcrossStreamsDoNotShareTaskPool) {
    edgex::Pipeline pipeline;

    edgex::StreamConfig s0;
    s0.stream_id = 0;
    s0.nodes = {
        {"shared", edgex::MakeTaskConfig("stream0"), {}},
    };

    edgex::StreamConfig s1;
    s1.stream_id = 1;
    s1.nodes = {
        {"shared", edgex::MakeTaskConfig("stream1"), {}},
    };

    ASSERT_TRUE(pipeline.Init({s0, s1}, 2));

    edgex::StreamResult r0;
    edgex::StreamResult r1;
    ASSERT_TRUE(pipeline.Process(0, edgex::MakeFrame(), r0));
    ASSERT_TRUE(pipeline.Process(1, edgex::MakeFrame(), r1));

    auto t0 = std::dynamic_pointer_cast<edgex::TaggedResult>(r0.results.at("shared"));
    auto t1 = std::dynamic_pointer_cast<edgex::TaggedResult>(r1.results.at("shared"));
    ASSERT_NE(t0, nullptr);
    ASSERT_NE(t1, nullptr);
    EXPECT_EQ(t0->tag, "stream0");
    EXPECT_EQ(t1->tag, "stream1");

    pipeline.Shutdown();
}

TEST(Pipeline, DropOldestDropsEarliestFrame) {
    edgex::Pipeline pipeline;

    edgex::StreamConfig sc;
    sc.stream_id = 0;
    sc.drop_policy = edgex::DropPolicy::kDropOldest;
    sc.max_queue_depth = 1;
    sc.nodes = {
        {"node", edgex::MakeTaskConfig("ok", /*sleep_ms=*/80), {}},
    };

    ASSERT_TRUE(pipeline.Init({sc}, 1));

    std::mutex mutex;
    std::condition_variable cv;
    std::vector<edgex::StreamResult> callbacks;

    auto callback = [&](const edgex::StreamResult& sr) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            callbacks.push_back(sr);
        }
        cv.notify_one();
    };

    ASSERT_TRUE(pipeline.Submit(0, edgex::MakeFrame(), callback));
    ASSERT_TRUE(pipeline.Submit(0, edgex::MakeFrame(), callback));

    {
        std::unique_lock<std::mutex> lock(mutex);
        ASSERT_TRUE(cv.wait_for(lock, std::chrono::seconds(3), [&]() {
            return callbacks.size() >= 2;
        }));
    }

    int dropped = 0;
    int success = 0;
    {
        std::lock_guard<std::mutex> lock(mutex);
        for (const auto& sr : callbacks) {
            if (sr.dropped) dropped++;
            if (sr.success) success++;
        }
    }

    EXPECT_EQ(dropped, 1);
    EXPECT_EQ(success, 1);

    pipeline.Shutdown();
}

TEST(Pipeline, NodeFailurePropagatesToStreamResult) {
    edgex::Pipeline pipeline;

    edgex::StreamConfig sc;
    sc.stream_id = 0;
    sc.nodes = {
        {"node", edgex::MakeTaskConfig("bad", /*sleep_ms=*/0, /*fail=*/true), {}},
    };

    ASSERT_TRUE(pipeline.Init({sc}, 1));

    edgex::StreamResult result;
    EXPECT_FALSE(pipeline.Process(0, edgex::MakeFrame(), result));
    EXPECT_FALSE(result.success);
    EXPECT_FALSE(result.dropped);
    EXPECT_NE(result.error_message.find("failed"), std::string::npos);

    pipeline.Shutdown();
}

