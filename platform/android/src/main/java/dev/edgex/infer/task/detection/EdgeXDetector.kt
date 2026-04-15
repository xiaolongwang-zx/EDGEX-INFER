// Developer: xiaolong.wang
package dev.edgex.infer.task.detection

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import dev.edgex.infer.EdgeXInfer
import dev.edgex.infer.core.Backend
import dev.edgex.infer.core.EdgeXImage
import dev.edgex.infer.core.RunningMode
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * Object detector task 鈥?detects objects in images, video frames, or live camera streams.
 *
 * Usage:
 * ```
 * val detector = EdgeXDetector.create(context) {
 *     modelPath = "models/yolov8n.onnx"
 *     backend = Backend.CPU
 *     confidenceThreshold = 0.5f
 * }
 * val result = detector.detect(bitmap)
 * ```
 */
class EdgeXDetector private constructor(
    private val options: DetectorOptions,
    private val nativeHandle: Long
) : AutoCloseable {

    private var closed = false
    private val executor: ExecutorService? =
        if (options.runningMode == RunningMode.LIVE_STREAM)
            Executors.newSingleThreadExecutor()
        else null

    /**
     * IMAGE mode: detect objects in a single bitmap
     */
    fun detect(bitmap: Bitmap): DetectionResult {
        checkMode(RunningMode.IMAGE)
        checkNotClosed()
        return nativeDetect(nativeHandle, bitmap, bitmap.width, bitmap.height)
    }

    /**
     * IMAGE mode: detect objects from EdgeXImage
     */
    fun detect(image: EdgeXImage): DetectionResult {
        return detect(image.bitmap)
    }

    /**
     * VIDEO mode: detect objects with frame timestamp
     */
    fun detectForVideo(bitmap: Bitmap, timestampMs: Long): DetectionResult {
        checkMode(RunningMode.VIDEO)
        checkNotClosed()
        return nativeDetectVideo(nativeHandle, bitmap, bitmap.width, bitmap.height, timestampMs)
    }

    /**
     * LIVE_STREAM mode: async detection with callback
     */
    fun detectAsync(bitmap: Bitmap, timestampMs: Long) {
        checkMode(RunningMode.LIVE_STREAM)
        checkNotClosed()
        executor?.submit {
            try {
                val result = nativeDetect(nativeHandle, bitmap, bitmap.width, bitmap.height)
                options.resultListener?.invoke(result)
            } catch (e: Exception) {
                options.errorListener?.invoke(e)
            }
        }
    }

    /**
     * Get information about the current backend
     */
    fun getBackendInfo(): String {
        checkNotClosed()
        return "Backend: ${options.backend.name}, Threads: ${options.numThreads}"
    }

    override fun close() {
        if (!closed) {
            executor?.shutdown()
            nativeRelease(nativeHandle)
            closed = true
        }
    }

    private fun checkNotClosed() {
        check(!closed) { "Detector has been closed" }
    }

    private fun checkMode(expected: RunningMode) {
        check(options.runningMode == expected) {
            "Wrong running mode: expected $expected, but configured as ${options.runningMode}"
        }
    }

    // --- JNI ---
    private external fun nativeDetect(handle: Long, bitmap: Bitmap, w: Int, h: Int): DetectionResult
    private external fun nativeDetectVideo(handle: Long, bitmap: Bitmap, w: Int, h: Int, ts: Long): DetectionResult
    private external fun nativeRelease(handle: Long)

    companion object {
        /**
         * Create detector with DSL builder
         */
        fun create(context: Context, block: DetectorOptions.Builder.() -> Unit): EdgeXDetector {
            EdgeXInfer.init(context)
            val options = DetectorOptions.Builder().apply(block).build()
            return create(context, options)
        }

        /**
         * Create detector with options object
         */
        fun create(context: Context, options: DetectorOptions): EdgeXDetector {
            EdgeXInfer.init(context)
            val handle = nativeCreate(
                options.modelPath,
                options.labelsPath ?: "",
                options.backend.id,
                options.numThreads,
                options.confidenceThreshold,
                options.nmsThreshold,
                options.maxResults,
                options.inputWidth,
                options.inputHeight
            )
            if (handle == 0L) {
                throw RuntimeException("Failed to create detector with model: ${options.modelPath}")
            }
            return EdgeXDetector(options, handle)
        }

        /**
         * Auto-detect the best available backend on this device
         */
        fun findBestBackend(context: Context): Backend {
            EdgeXInfer.init(context)
            val id = nativeFindBestBackend()
            return Backend.fromId(id)
        }

        @JvmStatic
        private external fun nativeCreate(
            modelPath: String, labelsPath: String,
            backendId: Int, numThreads: Int,
            confThreshold: Float, nmsThreshold: Float,
            maxResults: Int, inputW: Int, inputH: Int
        ): Long

        @JvmStatic
        private external fun nativeFindBestBackend(): Int
    }
}
