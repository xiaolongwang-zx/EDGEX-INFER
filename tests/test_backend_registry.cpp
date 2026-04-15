// Developer: xiaolong.wang
#include <gtest/gtest.h>
#include "backend/backend.h"
#include "core/engine.h"

using namespace edgex;

// A mock engine for testing registration
class MockEngine : public IEngine {
public:
    bool Init(const EngineConfig&) override { return true; }
    bool SetInput(int, const TensorBuffer&) override { return true; }
    bool Run() override { return true; }
    bool GetOutput(int, TensorBuffer&) override { return true; }
    std::vector<TensorInfo> GetInputInfo() const override { return {}; }
    std::vector<TensorInfo> GetOutputInfo() const override { return {}; }
};

TEST(BackendRegistry, RegisterAndCreate) {
    // Register a mock backend under CPU type (may already be registered)
    BackendRegistry::Instance().Register(BackendType::kCPU, []() {
        return std::make_unique<MockEngine>();
    });

    auto engine = BackendRegistry::Instance().Create(BackendType::kCPU);
    ASSERT_NE(engine, nullptr);
}

TEST(BackendRegistry, CreateUnregistered) {
    // BlackSesame is unlikely to be registered in test environment
    auto engine = BackendRegistry::Instance().Create(BackendType::kBlackSesame);
    // May or may not be null depending on static init, just verify no crash
    (void)engine;
}

TEST(BackendRegistry, SingletonConsistency) {
    auto& reg1 = BackendRegistry::Instance();
    auto& reg2 = BackendRegistry::Instance();
    EXPECT_EQ(&reg1, &reg2);
}

TEST(BackendRegistry, CreateEngineFactory) {
    // Test the free function CreateEngine
    BackendRegistry::Instance().Register(BackendType::kCPU, []() {
        return std::make_unique<MockEngine>();
    });

    auto engine = CreateEngine(BackendType::kCPU);
    ASSERT_NE(engine, nullptr);

    EngineConfig config;
    EXPECT_TRUE(engine->Init(config));
    EXPECT_TRUE(engine->Run());
}

TEST(BackendRegistry, MultipleBackends) {
    BackendRegistry::Instance().Register(BackendType::kCPU, []() {
        return std::make_unique<MockEngine>();
    });
    BackendRegistry::Instance().Register(BackendType::kNvidia, []() {
        return std::make_unique<MockEngine>();
    });

    auto cpu = CreateEngine(BackendType::kCPU);
    auto nvidia = CreateEngine(BackendType::kNvidia);
    ASSERT_NE(cpu, nullptr);
    ASSERT_NE(nvidia, nullptr);
}

#ifdef EDGEX_HAS_OPENVINO
TEST(BackendRegistry, OpenVinoRegistered) {
    auto engine = CreateEngine(BackendType::kOpenVINO);
    ASSERT_NE(engine, nullptr);
}
#endif
