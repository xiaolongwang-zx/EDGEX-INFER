/**
 * @file tensor_utils.h
 * @brief TensorBuffer 与 cv::Mat 之间的相互转换工具函数。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 */
#ifndef EDGEX_COMMON_TENSOR_UTILS_H
#define EDGEX_COMMON_TENSOR_UTILS_H

#include <cstring>
#include <vector>
#include <opencv2/core.hpp>
#include "core/engine.h"

namespace edgex {

/**
 * @brief 将 OpenCV depth 枚举映射为框架 DataType。
 * @param depth OpenCV 深度枚举（CV_32F、CV_8U 等）。
 * @return 对应的 DataType；未知类型默认返回 kFloat32。
 */
inline DataType CvDepthToDataType(int depth) {
    switch (depth) {
    case CV_32F: return DataType::kFloat32;
    case CV_8U:  return DataType::kUint8;
    case CV_8S:  return DataType::kInt8;
    case CV_32S: return DataType::kInt32;
    default:     return DataType::kFloat32;
    }
}

/**
 * @brief 将框架 DataType 映射为 OpenCV depth。
 * @param dtype 框架数据类型枚举。
 * @return 对应的 OpenCV depth；kFloat16 映射为 CV_16F，未知类型返回 -1。
 */
inline int DataTypeToCvDepth(DataType dtype) {
    switch (dtype) {
    case DataType::kFloat32: return CV_32F;
    case DataType::kFloat16: return CV_16F;
    case DataType::kInt8:    return CV_8S;
    case DataType::kUint8:   return CV_8U;
    case DataType::kInt32:   return CV_32S;
    }
    return -1;
}

/**
 * @brief 将 cv::Mat 深拷贝为 TensorBuffer。
 *
 * 自动处理非连续内存（先 clone 再拷贝）。
 *
 * @param mat  输入矩阵（任意维度、任意深度）。
 * @param name 张量名称（可为空）。
 * @return 包含完整数据的 TensorBuffer。
 */
inline TensorBuffer MatToTensorBuffer(const cv::Mat& mat,
                                      const std::string& name = std::string()) {
    cv::Mat contiguous = mat.isContinuous() ? mat : mat.clone();
    TensorBuffer tensor;
    tensor.name = name;
    tensor.dtype = CvDepthToDataType(contiguous.depth());
    tensor.shape.assign(contiguous.size.p, contiguous.size.p + contiguous.dims);
    tensor.bytes.resize(contiguous.total() * contiguous.elemSize());
    if (!tensor.bytes.empty()) {
        std::memcpy(tensor.bytes.data(), contiguous.data, tensor.bytes.size());
    }
    return tensor;
}

/**
 * @brief 将 TensorBuffer 转换为 cv::Mat（深拷贝）。
 *
 * @param tensor 输入张量缓冲区。
 * @param mat    输出矩阵。
 * @return 成功返回 true；shape 为空、bytes 为空、类型不支持或字节数不匹配返回 false。
 */
inline bool TensorBufferToMat(const TensorBuffer& tensor, cv::Mat& mat) {
    if (tensor.shape.empty() || tensor.bytes.empty()) return false;

    int depth = DataTypeToCvDepth(tensor.dtype);
    if (depth < 0) return false;

    size_t expected_bytes = NumElements(tensor.shape) * DataTypeSize(tensor.dtype);
    if (expected_bytes != tensor.bytes.size()) return false;

    cv::Mat view(static_cast<int>(tensor.shape.size()),
                 tensor.shape.data(),
                 depth,
                 const_cast<uint8_t*>(tensor.bytes.data()));
    mat = view.clone();
    return true;
}

}  // namespace edgex

#endif  // EDGEX_COMMON_TENSOR_UTILS_H
