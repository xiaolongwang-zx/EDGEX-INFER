// Developer: xiaolong.wang
#include <gtest/gtest.h>
#include "task/classification/classification.h"
#include <opencv2/core.hpp>
#include <algorithm>
#include <cmath>

using namespace edgex;

// Simulate softmax + top-k post-processing (same logic as ClassificationTask)
static std::vector<ClassInfo> SimulateSoftmaxTopK(
    const std::vector<float>& logits,
    const std::vector<std::string>& labels,
    int top_k) {

    // Softmax
    std::vector<float> probs(logits.size());
    float max_val = *std::max_element(logits.begin(), logits.end());
    float sum = 0;
    for (size_t i = 0; i < logits.size(); ++i) {
        probs[i] = std::exp(logits[i] - max_val);
        sum += probs[i];
    }
    for (auto& p : probs) p /= sum;

    std::vector<ClassInfo> classes(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        classes[i].class_id = static_cast<int>(i);
        classes[i].score = probs[i];
        classes[i].label = (i < labels.size()) ? labels[i] : std::to_string(i);
    }

    std::sort(classes.begin(), classes.end(),
              [](const ClassInfo& a, const ClassInfo& b) { return a.score > b.score; });

    int k = std::min(top_k, static_cast<int>(classes.size()));
    classes.resize(k);
    return classes;
}

TEST(ClassificationPostProcess, SoftmaxBasic) {
    // logits: class 2 has highest value
    std::vector<float> logits = {1.0f, 2.0f, 5.0f, 0.5f};
    std::vector<std::string> labels = {"cat", "dog", "bird", "fish"};

    auto results = SimulateSoftmaxTopK(logits, labels, 4);

    ASSERT_GE(results.size(), 1u);
    EXPECT_EQ(results[0].label, "bird");
    EXPECT_EQ(results[0].class_id, 2);
    EXPECT_GT(results[0].score, 0.5f);  // should dominate
}

TEST(ClassificationPostProcess, TopKTruncation) {
    std::vector<float> logits = {1.0f, 5.0f, 3.0f, 2.0f, 0.1f};
    std::vector<std::string> labels = {"a", "b", "c", "d", "e"};

    auto results = SimulateSoftmaxTopK(logits, labels, 3);

    EXPECT_EQ(results.size(), 3u);
    EXPECT_EQ(results[0].label, "b");  // highest logit
    EXPECT_EQ(results[1].label, "c");  // second
    EXPECT_EQ(results[2].label, "d");  // third
}

TEST(ClassificationPostProcess, ProbsSumToOne) {
    std::vector<float> logits = {2.0f, 1.0f, 0.5f, 3.0f};
    std::vector<std::string> labels = {"a", "b", "c", "d"};

    auto results = SimulateSoftmaxTopK(logits, labels, 4);

    float total = 0;
    for (const auto& c : results) total += c.score;
    EXPECT_NEAR(total, 1.0f, 0.01f);
}

TEST(ClassificationPostProcess, SingleClass) {
    std::vector<float> logits = {3.0f};
    std::vector<std::string> labels = {"only"};

    auto results = SimulateSoftmaxTopK(logits, labels, 5);

    EXPECT_EQ(results.size(), 1u);
    EXPECT_NEAR(results[0].score, 1.0f, 0.01f);
    EXPECT_EQ(results[0].label, "only");
}

TEST(ClassificationPostProcess, EqualLogits) {
    std::vector<float> logits = {1.0f, 1.0f, 1.0f};
    std::vector<std::string> labels = {"a", "b", "c"};

    auto results = SimulateSoftmaxTopK(logits, labels, 3);

    // All should have equal probability ~0.333
    for (const auto& c : results) {
        EXPECT_NEAR(c.score, 1.0f / 3.0f, 0.01f);
    }
}

TEST(ClassificationPostProcess, MissingLabels) {
    std::vector<float> logits = {5.0f, 1.0f, 2.0f};
    std::vector<std::string> labels = {"cat"};  // only 1 label for 3 classes

    auto results = SimulateSoftmaxTopK(logits, labels, 3);

    EXPECT_EQ(results[0].label, "cat");   // class 0 has label
    EXPECT_EQ(results[1].label, "2");     // class 2 falls back to id string
}

TEST(ClassificationResult, StructLayout) {
    ClassificationResult result;
    EXPECT_TRUE(result.classes.empty());

    ClassInfo info{5, 0.95f, "airplane"};
    result.classes.push_back(info);
    EXPECT_EQ(result.classes.size(), 1u);
    EXPECT_EQ(result.classes[0].label, "airplane");
}
