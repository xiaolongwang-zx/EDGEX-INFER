// Developer: xiaolong.wang
#include <cstdlib>
#include <filesystem>

#include <gtest/gtest.h>
#include <opencv2/dnn.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "common/tensor_utils.h"
#include "core/engine.h"

namespace fs = std::filesystem;

namespace {

std::string GetProjectRoot() {
#ifdef EDGEX_TEST_PROJECT_ROOT
    return EDGEX_TEST_PROJECT_ROOT;
#else
    return ".";
#endif
}

std::string GetOpenVinoRoot() {
#ifdef EDGEX_TEST_OPENVINO_ROOT
    if (std::string(EDGEX_TEST_OPENVINO_ROOT).size() > 0) {
        return EDGEX_TEST_OPENVINO_ROOT;
    }
#endif

    if (const char* env = std::getenv("INTEL_OPENVINO_DIR")) {
        if (*env) return env;
    }
    if (const char* env = std::getenv("OpenVINO_DIR")) {
        if (*env) return env;
    }
    return {};
}

edgex::EngineConfig MakeBaseConfig(const std::string& openvino_root) {
    const fs::path root = GetProjectRoot();

    edgex::EngineConfig config;
    config.backend = edgex::BackendType::kOpenVINO;
    config.model_path = (root / "models" / "mobilenetv2.onnx").string();
    config.options.emplace_back("openvino_root", openvino_root);
    config.options.emplace_back("allow_fallback", "false");
    return config;
}

}  // namespace

TEST(OpenVinoRuntime, StrictCpuInferenceSucceeds) {
    const std::string openvino_root = GetOpenVinoRoot();
    if (openvino_root.empty()) {
        GTEST_SKIP() << "OpenVINO runtime root is not configured";
    }

    auto engine = edgex::CreateEngine(edgex::BackendType::kOpenVINO);
    ASSERT_NE(engine, nullptr);

    auto config = MakeBaseConfig(openvino_root);
    config.options.emplace_back("device", "CPU");

    ASSERT_TRUE(engine->Init(config));

    const fs::path root = GetProjectRoot();
    cv::Mat image = cv::imread((root / "models" / "bus.jpg").string());
    ASSERT_FALSE(image.empty());

    cv::Mat rgb;
    cv::cvtColor(image, rgb, cv::COLOR_BGR2RGB);
    cv::Mat blob = cv::dnn::blobFromImage(rgb, 1.0 / 255.0,
                                          cv::Size(224, 224),
                                          cv::Scalar(), false, false);

    edgex::TensorBuffer input = edgex::MatToTensorBuffer(blob, "input");
    ASSERT_TRUE(engine->SetInput(0, input));
    ASSERT_TRUE(engine->Run());

    edgex::TensorBuffer output;
    ASSERT_TRUE(engine->GetOutput(0, output));
    ASSERT_FALSE(output.Empty());
    EXPECT_EQ(output.dtype, edgex::DataType::kFloat32);
    ASSERT_EQ(output.shape.size(), 2u);
    EXPECT_EQ(output.shape[0], 1);
    EXPECT_EQ(output.shape[1], 1000);
}

TEST(OpenVinoRuntime, InvalidDeviceFailsWhenFallbackDisabled) {
    const std::string openvino_root = GetOpenVinoRoot();
    if (openvino_root.empty()) {
        GTEST_SKIP() << "OpenVINO runtime root is not configured";
    }

    auto engine = edgex::CreateEngine(edgex::BackendType::kOpenVINO);
    ASSERT_NE(engine, nullptr);

    auto config = MakeBaseConfig(openvino_root);
    config.options.emplace_back("device", "FAKE_DEVICE");

    EXPECT_FALSE(engine->Init(config));
}
