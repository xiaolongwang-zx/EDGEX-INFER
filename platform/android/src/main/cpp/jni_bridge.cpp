// Developer: xiaolong.wang
#include <jni.h>
#include <android/bitmap.h>
#include <android/asset_manager.h>
#include <android/asset_manager_jni.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <string>
#include <memory>
#include <vector>

#include "core/engine.h"
#include "core/task.h"
#include "task/detection/detection.h"
#include "task/classification/classification.h"
#include "task/segmentation/segmentation.h"
#include "backend/backend.h"

static AAssetManager* g_asset_manager = nullptr;

// --- Utility: Bitmap -> cv::Mat ---
static cv::Mat BitmapToMat(JNIEnv* env, jobject bitmap) {
    AndroidBitmapInfo info;
    AndroidBitmap_getInfo(env, bitmap, &info);

    void* pixels = nullptr;
    AndroidBitmap_lockPixels(env, bitmap, &pixels);

    cv::Mat rgba(info.height, info.width, CV_8UC4, pixels);
    cv::Mat bgr;
    cv::cvtColor(rgba, bgr, cv::COLOR_RGBA2BGR);

    AndroidBitmap_unlockPixels(env, bitmap);
    return bgr;
}

// --- Utility: read asset file to temp path ---
static std::string AssetToTempPath(JNIEnv* env, const std::string& asset_path) {
    if (!g_asset_manager) return asset_path;

    AAsset* asset = AAssetManager_open(g_asset_manager, asset_path.c_str(), AASSET_MODE_BUFFER);
    if (!asset) return asset_path;  // fallback: treat as absolute path

    off_t size = AAsset_getLength(asset);
    std::string tmp_path = "/data/local/tmp/edgex_" + asset_path;

    // Replace '/' in asset path
    for (auto& c : tmp_path) {
        if (c == '/') c = '_';
    }
    tmp_path = std::string("/data/local/tmp/") + tmp_path;

    FILE* f = fopen(tmp_path.c_str(), "wb");
    if (f) {
        const void* buf = AAsset_getBuffer(asset);
        fwrite(buf, 1, size, f);
        fclose(f);
    }
    AAsset_close(asset);
    return tmp_path;
}

// ============================================================
// EdgeXInfer global init
// ============================================================
extern "C" JNIEXPORT void JNICALL
Java_dev_edgex_infer_EdgeXInfer_nativeInit(JNIEnv* env, jobject, jobject asset_manager) {
    g_asset_manager = AAssetManager_fromJava(env, asset_manager);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_dev_edgex_infer_EdgeXInfer_nativeIsBackendAvailable(JNIEnv*, jobject, jint backend_id) {
    auto engine = edgex::CreateEngine(static_cast<edgex::BackendType>(backend_id));
    return engine != nullptr ? JNI_TRUE : JNI_FALSE;
}

// ============================================================
// Detection JNI
// ============================================================

// Helper: build DetectionResult jobject from C++ result
static jobject MakeDetectionResult(JNIEnv* env, const edgex::DetectionResult& det,
                                    long inference_ms, int img_w, int img_h) {
    // Find classes
    jclass detCls = env->FindClass("dev/edgex/infer/task/detection/Detection");
    jclass rectCls = env->FindClass("android/graphics/RectF");
    jclass resultCls = env->FindClass("dev/edgex/infer/task/detection/DetectionResult");
    jclass listCls = env->FindClass("java/util/ArrayList");

    jmethodID rectInit = env->GetMethodID(rectCls, "<init>", "(FFFF)V");
    jmethodID detInit = env->GetMethodID(detCls, "<init>",
        "(Landroid/graphics/RectF;ILjava/lang/String;F)V");
    jmethodID listInit = env->GetMethodID(listCls, "<init>", "()V");
    jmethodID listAdd = env->GetMethodID(listCls, "add", "(Ljava/lang/Object;)Z");
    jmethodID resultInit = env->GetMethodID(resultCls, "<init>",
        "(Ljava/util/List;JJJII)V");

    // Build detection list
    jobject list = env->NewObject(listCls, listInit);
    for (const auto& box : det.boxes) {
        jobject rect = env->NewObject(rectCls, rectInit,
            box.x1, box.y1, box.x2, box.y2);
        jstring label = env->NewStringUTF(box.label.c_str());
        jobject detection = env->NewObject(detCls, detInit,
            rect, box.class_id, label, box.score);
        env->CallBooleanMethod(list, listAdd, detection);
        env->DeleteLocalRef(rect);
        env->DeleteLocalRef(label);
        env->DeleteLocalRef(detection);
    }

    return env->NewObject(resultCls, resultInit,
        list, (jlong)inference_ms, (jlong)0, (jlong)0, img_w, img_h);
}

struct DetectorHandle {
    std::unique_ptr<edgex::ITask> task;
    edgex::TaskConfig config;
};

extern "C" JNIEXPORT jlong JNICALL
Java_dev_edgex_infer_task_detection_EdgeXDetector_nativeCreate(
    JNIEnv* env, jclass,
    jstring model_path, jstring labels_path,
    jint backend_id, jint num_threads,
    jfloat conf_threshold, jfloat nms_threshold,
    jint max_results, jint input_w, jint input_h) {

    const char* model = env->GetStringUTFChars(model_path, nullptr);
    const char* labels = env->GetStringUTFChars(labels_path, nullptr);

    auto handle = new DetectorHandle();
    handle->config.type = edgex::TaskType::kDetection;
    handle->config.engine.backend = static_cast<edgex::BackendType>(backend_id);
    handle->config.engine.model_path = AssetToTempPath(env, model);
    handle->config.engine.num_threads = num_threads;
    handle->config.labels_path = std::string(labels);
    handle->config.input_width = input_w;
    handle->config.input_height = input_h;
    handle->config.max_results = max_results;
    handle->config.score_threshold = conf_threshold;
    handle->config.nms_threshold = nms_threshold;

    handle->task = edgex::CreateTask(edgex::TaskType::kDetection);

    env->ReleaseStringUTFChars(model_path, model);
    env->ReleaseStringUTFChars(labels_path, labels);

    if (!handle->task || !handle->task->Init(handle->config)) {
        delete handle;
        return 0;
    }
    return reinterpret_cast<jlong>(handle);
}

extern "C" JNIEXPORT jobject JNICALL
Java_dev_edgex_infer_task_detection_EdgeXDetector_nativeDetect(
    JNIEnv* env, jobject, jlong handle_ptr, jobject bitmap, jint w, jint h) {

    auto* handle = reinterpret_cast<DetectorHandle*>(handle_ptr);
    cv::Mat mat = BitmapToMat(env, bitmap);

    std::shared_ptr<edgex::BaseResult> result;
    handle->task->Process(mat, result);

    auto* det = dynamic_cast<edgex::DetectionResult*>(result.get());
    if (!det) {
        edgex::DetectionResult empty;
        return MakeDetectionResult(env, empty, 0, w, h);
    }
    return MakeDetectionResult(env, *det, (long)det->latency_ms, w, h);
}

extern "C" JNIEXPORT jobject JNICALL
Java_dev_edgex_infer_task_detection_EdgeXDetector_nativeDetectVideo(
    JNIEnv* env, jobject thiz, jlong handle, jobject bitmap, jint w, jint h, jlong ts) {
    // VIDEO mode uses same logic, timestamp for future frame-skip optimization
    return Java_dev_edgex_infer_task_detection_EdgeXDetector_nativeDetect(
        env, thiz, handle, bitmap, w, h);
}

extern "C" JNIEXPORT void JNICALL
Java_dev_edgex_infer_task_detection_EdgeXDetector_nativeRelease(
    JNIEnv*, jobject, jlong handle_ptr) {
    delete reinterpret_cast<DetectorHandle*>(handle_ptr);
}

extern "C" JNIEXPORT jint JNICALL
Java_dev_edgex_infer_task_detection_EdgeXDetector_nativeFindBestBackend(JNIEnv*, jclass) {
    // Priority: QUALCOMM > NVIDIA > OPENVINO > ROCKCHIP > HORIZON > CPU
    edgex::BackendType priorities[] = {
        edgex::BackendType::kQualcomm,
        edgex::BackendType::kNvidia,
        edgex::BackendType::kOpenVINO,
        edgex::BackendType::kRockchip,
        edgex::BackendType::kHorizon,
    };
    for (auto bt : priorities) {
        auto engine = edgex::CreateEngine(bt);
        if (engine) return static_cast<jint>(bt);
    }
    return static_cast<jint>(edgex::BackendType::kCPU);
}

// ============================================================
// Classification JNI
// ============================================================

struct ClassifierHandle {
    std::unique_ptr<edgex::ITask> task;
    edgex::TaskConfig config;
};

extern "C" JNIEXPORT jlong JNICALL
Java_dev_edgex_infer_task_classification_EdgeXClassifier_nativeCreate(
    JNIEnv* env, jclass,
    jstring model_path, jstring labels_path,
    jint backend_id, jint num_threads,
    jint max_results, jfloat score_threshold,
    jint input_w, jint input_h) {

    const char* model = env->GetStringUTFChars(model_path, nullptr);
    const char* labels = env->GetStringUTFChars(labels_path, nullptr);

    auto handle = new ClassifierHandle();
    handle->config.type = edgex::TaskType::kClassification;
    handle->config.engine.backend = static_cast<edgex::BackendType>(backend_id);
    handle->config.engine.model_path = AssetToTempPath(env, model);
    handle->config.engine.num_threads = num_threads;
    handle->config.labels_path = std::string(labels);
    handle->config.input_width = input_w;
    handle->config.input_height = input_h;
    handle->config.max_results = max_results;
    handle->config.score_threshold = score_threshold;

    handle->task = edgex::CreateTask(edgex::TaskType::kClassification);

    env->ReleaseStringUTFChars(model_path, model);
    env->ReleaseStringUTFChars(labels_path, labels);

    if (!handle->task || !handle->task->Init(handle->config)) {
        delete handle;
        return 0;
    }
    return reinterpret_cast<jlong>(handle);
}

extern "C" JNIEXPORT jobject JNICALL
Java_dev_edgex_infer_task_classification_EdgeXClassifier_nativeClassify(
    JNIEnv* env, jobject, jlong handle_ptr, jobject bitmap, jint w, jint h) {

    auto* handle = reinterpret_cast<ClassifierHandle*>(handle_ptr);
    cv::Mat mat = BitmapToMat(env, bitmap);

    std::shared_ptr<edgex::BaseResult> result;
    handle->task->Process(mat, result);

    auto* cls = dynamic_cast<edgex::ClassificationResult*>(result.get());

    jclass infoCls = env->FindClass("dev/edgex/infer/task/classification/ClassInfo");
    jclass resultCls = env->FindClass("dev/edgex/infer/task/classification/ClassificationResult");
    jclass listCls = env->FindClass("java/util/ArrayList");

    jmethodID infoInit = env->GetMethodID(infoCls, "<init>", "(ILjava/lang/String;F)V");
    jmethodID listInit = env->GetMethodID(listCls, "<init>", "()V");
    jmethodID listAdd = env->GetMethodID(listCls, "add", "(Ljava/lang/Object;)Z");
    jmethodID resultInit = env->GetMethodID(resultCls, "<init>", "(Ljava/util/List;JII)V");

    jobject list = env->NewObject(listCls, listInit);
    if (cls) {
        for (const auto& c : cls->classes) {
            jstring label = env->NewStringUTF(c.label.c_str());
            jobject info = env->NewObject(infoCls, infoInit, c.class_id, label, c.score);
            env->CallBooleanMethod(list, listAdd, info);
            env->DeleteLocalRef(label);
            env->DeleteLocalRef(info);
        }
    }

    long ms = cls ? (long)cls->latency_ms : 0;
    return env->NewObject(resultCls, resultInit, list, (jlong)ms, w, h);
}

extern "C" JNIEXPORT jobject JNICALL
Java_dev_edgex_infer_task_classification_EdgeXClassifier_nativeClassifyVideo(
    JNIEnv* env, jobject thiz, jlong handle, jobject bitmap, jint w, jint h, jlong ts) {
    return Java_dev_edgex_infer_task_classification_EdgeXClassifier_nativeClassify(
        env, thiz, handle, bitmap, w, h);
}

extern "C" JNIEXPORT void JNICALL
Java_dev_edgex_infer_task_classification_EdgeXClassifier_nativeRelease(
    JNIEnv*, jobject, jlong handle_ptr) {
    delete reinterpret_cast<ClassifierHandle*>(handle_ptr);
}

// ============================================================
// Segmentation JNI
// ============================================================

struct SegmenterHandle {
    std::unique_ptr<edgex::ITask> task;
    edgex::TaskConfig config;
};

extern "C" JNIEXPORT jlong JNICALL
Java_dev_edgex_infer_task_segmentation_EdgeXSegmenter_nativeCreate(
    JNIEnv* env, jclass,
    jstring model_path, jstring labels_path,
    jint backend_id, jint num_threads,
    jint input_w, jint input_h) {

    const char* model = env->GetStringUTFChars(model_path, nullptr);
    const char* labels = env->GetStringUTFChars(labels_path, nullptr);

    auto handle = new SegmenterHandle();
    handle->config.type = edgex::TaskType::kSegmentation;
    handle->config.engine.backend = static_cast<edgex::BackendType>(backend_id);
    handle->config.engine.model_path = AssetToTempPath(env, model);
    handle->config.engine.num_threads = num_threads;
    handle->config.labels_path = std::string(labels);
    handle->config.input_width = input_w;
    handle->config.input_height = input_h;

    handle->task = edgex::CreateTask(edgex::TaskType::kSegmentation);

    env->ReleaseStringUTFChars(model_path, model);
    env->ReleaseStringUTFChars(labels_path, labels);

    if (!handle->task || !handle->task->Init(handle->config)) {
        delete handle;
        return 0;
    }
    return reinterpret_cast<jlong>(handle);
}

extern "C" JNIEXPORT jobject JNICALL
Java_dev_edgex_infer_task_segmentation_EdgeXSegmenter_nativeSegment(
    JNIEnv* env, jobject, jlong handle_ptr, jobject bitmap, jint w, jint h) {

    auto* handle = reinterpret_cast<SegmenterHandle*>(handle_ptr);
    cv::Mat mat = BitmapToMat(env, bitmap);

    std::shared_ptr<edgex::BaseResult> result;
    handle->task->Process(mat, result);

    auto* seg = dynamic_cast<edgex::SegmentationResult*>(result.get());

    jclass resultCls = env->FindClass("dev/edgex/infer/task/segmentation/SegmentationResult");
    jclass bitmapCls = env->FindClass("android/graphics/Bitmap");
    jclass configCls = env->FindClass("android/graphics/Bitmap$Config");

    // Create mask bitmap (ALPHA_8 — each pixel = class_id as byte)
    jfieldID alpha8Field = env->GetStaticFieldID(configCls, "ALPHA_8",
        "Landroid/graphics/Bitmap$Config;");
    jobject alpha8Config = env->GetStaticObjectField(configCls, alpha8Field);
    jmethodID createBitmap = env->GetStaticMethodID(bitmapCls, "createBitmap",
        "(IILandroid/graphics/Bitmap$Config;)Landroid/graphics/Bitmap;");

    int mask_w = seg ? seg->mask.cols : w;
    int mask_h = seg ? seg->mask.rows : h;
    int num_classes = seg ? seg->num_classes : 0;

    jobject maskBitmap = env->CallStaticObjectMethod(bitmapCls, createBitmap,
        mask_w, mask_h, alpha8Config);

    if (seg && !seg->mask.empty()) {
        AndroidBitmapInfo info;
        AndroidBitmap_getInfo(env, maskBitmap, &info);
        void* pixels = nullptr;
        AndroidBitmap_lockPixels(env, maskBitmap, &pixels);
        // Copy mask data row by row (handle stride)
        for (int y = 0; y < mask_h; ++y) {
            memcpy((uint8_t*)pixels + y * info.stride,
                   seg->mask.ptr<uint8_t>(y), mask_w);
        }
        AndroidBitmap_unlockPixels(env, maskBitmap);
    }

    long ms = seg ? (long)seg->latency_ms : 0;
    jmethodID resultInit = env->GetMethodID(resultCls, "<init>",
        "(Landroid/graphics/Bitmap;IJII)V");
    return env->NewObject(resultCls, resultInit,
        maskBitmap, num_classes, (jlong)ms, w, h);
}

extern "C" JNIEXPORT jobject JNICALL
Java_dev_edgex_infer_task_segmentation_EdgeXSegmenter_nativeSegmentVideo(
    JNIEnv* env, jobject thiz, jlong handle, jobject bitmap, jint w, jint h, jlong ts) {
    return Java_dev_edgex_infer_task_segmentation_EdgeXSegmenter_nativeSegment(
        env, thiz, handle, bitmap, w, h);
}

extern "C" JNIEXPORT void JNICALL
Java_dev_edgex_infer_task_segmentation_EdgeXSegmenter_nativeRelease(
    JNIEnv*, jobject, jlong handle_ptr) {
    delete reinterpret_cast<SegmenterHandle*>(handle_ptr);
}
