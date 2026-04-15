/**
 * @file edgex.h
 * @brief EdgeX-Infer 统一公共头文件。
 *
 * 包含此单一头文件即可访问所有公共 API。
 *
 * @author xiaolong.wang
 * @contact wechat: wxl-tx | email: xiaolong.wang.tech@gmail.com
 */
#ifndef EDGEX_H
#define EDGEX_H

// Core
#include "core/engine.h"
#include "core/pipeline.h"
#include "core/task.h"
#include "core/task_registry.h"

// Backend
#include "backend/backend.h"

// Common
#include "common/image_utils.h"
#include "common/io_utils.h"
#include "common/string_utils.h"
#include "common/tensor_utils.h"
#include "common/visualize.h"

// Tasks — implemented
#include "task/detection/detection.h"
#include "task/classification/classification.h"
#include "task/segmentation/segmentation.h"

// Tasks — reserved (header-only, no runtime implementation yet)
// #include "task/tracking/tracking.h"
// #include "task/ocr/ocr.h"
// #include "task/foundation/foundation.h"
// #include "task/llm/llm.h"

#endif  // EDGEX_H
