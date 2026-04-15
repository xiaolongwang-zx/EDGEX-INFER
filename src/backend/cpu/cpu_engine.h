/**
 * @file cpu_engine.h
 * @brief 基于 OpenCV DNN 的 CPU 推理后端声明。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 */
#ifndef EDGEX_BACKEND_CPU_ENGINE_H
#define EDGEX_BACKEND_CPU_ENGINE_H

#include "backend/backend.h"
#include <opencv2/dnn.hpp>
#include <opencv2/core.hpp>

namespace edgex {

/**
 * @brief 基于 OpenCV DNN 的 CPU 后端实现。
 *
 * 支持 ONNX、Caffe、TensorFlow、Darknet 等 OpenCV DNN 可加载的模型格式。
 *
 * @note 当前实现仅支持单输入（SetInput index 必须为 0）。
 *       多输入模型需扩展 input_blobs_ 容器。
 */
class CpuEngine : public IEngine {
public:
    /**
     * @brief 初始化 CPU 后端并加载模型。
     * @param config 引擎配置，model_path 指向模型文件，num_threads 设置线程数。
     * @return 成功返回 true；模型加载失败返回 false。
     */
    bool Init(const EngineConfig& config) override;

    /**
     * @brief 设置输入张量。
     * @param index 输入槽位索引，当前仅支持 0。
     * @param tensor 输入张量（float32，NCHW 布局）。
     * @return 成功返回 true；index != 0 或数据转换失败返回 false。
     */
    bool SetInput(int index, const TensorBuffer& tensor) override;

    /**
     * @brief 执行一次同步推理。
     * @return 推理成功返回 true；引擎未初始化或输入为空返回 false。
     */
    bool Run() override;

    /**
     * @brief 读取输出张量。
     * @param index  输出槽位索引，从 0 开始。
     * @param tensor 输出结果写入此缓冲区。
     * @return 成功返回 true；index 越界返回 false。
     */
    bool GetOutput(int index, TensorBuffer& tensor) override;

    /**
     * @brief 返回输入张量元信息。
     * @return 包含单个输入信息的列表（shape 在 SetInput 后才有效）。
     */
    std::vector<TensorInfo> GetInputInfo() const override;

    /**
     * @brief 返回输出张量元信息。
     * @return 各输出层的名称、类型和形状列表（Run 后才有 shape）。
     */
    std::vector<TensorInfo> GetOutputInfo() const override;

private:
    cv::dnn::Net net_;                       ///< OpenCV DNN 网络对象
    cv::Mat input_blob_;                     ///< 当前输入 blob
    std::vector<cv::Mat> outputs_;           ///< 推理输出列表
    std::vector<std::string> output_names_;  ///< 输出层名称列表
    bool initialized_ = false;               ///< 引擎是否已初始化
};

}  // namespace edgex

#endif  // EDGEX_BACKEND_CPU_ENGINE_H
