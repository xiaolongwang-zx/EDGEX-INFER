// Developer: xiaolong.wang
#include <gtest/gtest.h>
#include "task/ocr/ocr.h"

#include <algorithm>
#include <string>
#include <vector>

using namespace edgex;

static std::string DecodeCtcForTest(const std::vector<std::vector<float>>& probs,
                                    const std::vector<std::string>& dict,
                                    int blank_index = 0) {
    std::string text;
    int prev = -1;
    for (const auto& row : probs) {
        int cls = static_cast<int>(std::max_element(row.begin(), row.end()) - row.begin());
        if (cls == prev) {
            prev = cls;
            continue;
        }
        prev = cls;
        if (cls == blank_index) continue;
        int dict_index = cls - 1;
        if (dict_index >= 0 && dict_index < static_cast<int>(dict.size())) {
            text += dict[dict_index];
        }
    }
    return text;
}

TEST(OCRTaskRegistry, Registered) {
    auto task = CreateTask(TaskType::kOCR);
    ASSERT_NE(task, nullptr);
    EXPECT_EQ(task->Type(), TaskType::kOCR);
}

TEST(OCRResult, StructLayout) {
    OCRResult result;
    EXPECT_TRUE(result.blocks.empty());
    EXPECT_FLOAT_EQ(result.latency_ms, 0.0f);

    TextBlock block;
    block.polygon = {{0, 0}, {10, 0}, {10, 5}, {0, 5}};
    block.text = "edge";
    block.confidence = 0.95f;
    result.blocks.push_back(block);

    ASSERT_EQ(result.blocks.size(), 1u);
    EXPECT_EQ(result.blocks[0].text, "edge");
    EXPECT_EQ(result.blocks[0].polygon.size(), 4u);
    EXPECT_FLOAT_EQ(result.blocks[0].confidence, 0.95f);
}

TEST(OCRPostProcess, CtcDecodeRemovesBlankAndRepeats) {
    std::vector<std::string> dict = {"a", "b", "c"};
    std::vector<std::vector<float>> probs = {
        {0.9f, 0.1f, 0.0f, 0.0f},
        {0.0f, 0.9f, 0.1f, 0.0f},
        {0.0f, 0.8f, 0.2f, 0.0f},
        {0.9f, 0.1f, 0.0f, 0.0f},
        {0.0f, 0.2f, 0.8f, 0.0f},
        {0.0f, 0.1f, 0.0f, 0.9f},
    };

    EXPECT_EQ(DecodeCtcForTest(probs, dict), "abc");
}

TEST(OCRPostProcess, CtcAllowsRepeatedTokenAcrossBlank) {
    std::vector<std::string> dict = {"x"};
    std::vector<std::vector<float>> probs = {
        {0.0f, 1.0f},
        {1.0f, 0.0f},
        {0.0f, 1.0f},
    };

    EXPECT_EQ(DecodeCtcForTest(probs, dict), "xx");
}
