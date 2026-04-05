#ifndef EDGEX_H
#define EDGEX_H

// EdgeX-Infer unified header
// Include this single file to access all public APIs

// Core
#include "core/engine.h"
#include "core/task.h"
#include "core/task_registry.h"

// Backend
#include "backend/backend.h"

// Common
#include "common/image_utils.h"
#include "common/visualize.h"

// Tasks
#include "task/detection/detection.h"
#include "task/classification/classification.h"
#include "task/segmentation/segmentation.h"
#include "task/tracking/tracking.h"
#include "task/ocr/ocr.h"
#include "task/foundation/foundation.h"
#include "task/llm/llm.h"

#endif  // EDGEX_H
