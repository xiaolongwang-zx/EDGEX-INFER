// Developer: xiaolong.wang
package dev.edgex.infer.task.segmentation

import android.content.Context
import android.graphics.Bitmap
import dev.edgex.infer.EdgeXInfer
import dev.edgex.infer.core.Backend
import dev.edgex.infer.core.EdgeXImage
import dev.edgex.infer.core.RunningMode
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * Semantic segmentation task 鈥?assigns a class label to each pixel.
 *
 * Usage:
 * ```
 * val segmenter = EdgeXSegmenter.create(context) {
 *     modelPath = "models/deeplabv3.onnx"
 *     backend = Backend.CPU
 * }
 * val result = segmenter.segment(bitmap)
 * val colorMask = result.toColorMask()
 * ```
 */
class EdgeXSegmenter private constructor(
    private val options: SegmenterOptions,
    private val nativeHandle: Long
) : AutoCloseable {

    private var closed = false
    private val executor: ExecutorService? =
        if (options.runningMode == RunningMode.LIVE_STREAM)
            Executors.newSingleThreadExecutor()
        else null

    fun segment(bitmap: Bitmap): SegmentationResult {
        checkMode(RunningMode.IMAGE)
        checkNotClosed()
        return nativeSegment(nativeHandle, bitmap, bitmap.width, bitmap.height)
    }

    fun segment(image: EdgeXImage): SegmentationResult {
        return segment(image.bitmap)
    }

    fun segmentForVideo(bitmap: Bitmap, timestampMs: Long): SegmentationResult {
        checkMode(RunningMode.VIDEO)
        checkNotClosed()
        return nativeSegmentVideo(nativeHandle, bitmap, bitmap.width, bitmap.height, timestampMs)
    }

    fun segmentAsync(bitmap: Bitmap, timestampMs: Long) {
        checkMode(RunningMode.LIVE_STREAM)
        checkNotClosed()
        executor?.submit {
            try {
                val result = nativeSegment(nativeHandle, bitmap, bitmap.width, bitmap.height)
                options.resultListener?.invoke(result)
            } catch (e: Exception) {
                options.errorListener?.invoke(e)
            }
        }
    }

    override fun close() {
        if (!closed) {
            executor?.shutdown()
            nativeRelease(nativeHandle)
            closed = true
        }
    }

    private fun checkNotClosed() = check(!closed) { "Segmenter has been closed" }
    private fun checkMode(expected: RunningMode) {
        check(options.runningMode == expected) {
            "Wrong running mode: expected $expected, configured as ${options.runningMode}"
        }
    }

    private external fun nativeSegment(handle: Long, bitmap: Bitmap, w: Int, h: Int): SegmentationResult
    private external fun nativeSegmentVideo(handle: Long, bitmap: Bitmap, w: Int, h: Int, ts: Long): SegmentationResult
    private external fun nativeRelease(handle: Long)

    companion object {
        fun create(context: Context, block: SegmenterOptions.Builder.() -> Unit): EdgeXSegmenter {
            EdgeXInfer.init(context)
            val options = SegmenterOptions.Builder().apply(block).build()
            return create(context, options)
        }

        fun create(context: Context, options: SegmenterOptions): EdgeXSegmenter {
            EdgeXInfer.init(context)
            val handle = nativeCreate(
                options.modelPath, options.labelsPath ?: "",
                options.backend.id, options.numThreads,
                options.inputWidth, options.inputHeight
            )
            if (handle == 0L) throw RuntimeException("Failed to create segmenter")
            return EdgeXSegmenter(options, handle)
        }

        @JvmStatic
        private external fun nativeCreate(
            modelPath: String, labelsPath: String,
            backendId: Int, numThreads: Int,
            inputW: Int, inputH: Int
        ): Long
    }
}
