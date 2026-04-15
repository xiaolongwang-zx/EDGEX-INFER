// Developer: xiaolong.wang
package dev.edgex.infer.task.classification

import android.content.Context
import android.graphics.Bitmap
import dev.edgex.infer.EdgeXInfer
import dev.edgex.infer.core.Backend
import dev.edgex.infer.core.EdgeXImage
import dev.edgex.infer.core.RunningMode
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * Image classifier task 鈥?classifies images into predefined categories.
 *
 * Usage:
 * ```
 * val classifier = EdgeXClassifier.create(context) {
 *     modelPath = "models/mobilenetv2.onnx"
 *     backend = Backend.CPU
 * }
 * val result = classifier.classify(bitmap)
 * println(result.topClass)
 * ```
 */
class EdgeXClassifier private constructor(
    private val options: ClassifierOptions,
    private val nativeHandle: Long
) : AutoCloseable {

    private var closed = false
    private val executor: ExecutorService? =
        if (options.runningMode == RunningMode.LIVE_STREAM)
            Executors.newSingleThreadExecutor()
        else null

    fun classify(bitmap: Bitmap): ClassificationResult {
        checkMode(RunningMode.IMAGE)
        checkNotClosed()
        return nativeClassify(nativeHandle, bitmap, bitmap.width, bitmap.height)
    }

    fun classify(image: EdgeXImage): ClassificationResult {
        return classify(image.bitmap)
    }

    fun classifyForVideo(bitmap: Bitmap, timestampMs: Long): ClassificationResult {
        checkMode(RunningMode.VIDEO)
        checkNotClosed()
        return nativeClassifyVideo(nativeHandle, bitmap, bitmap.width, bitmap.height, timestampMs)
    }

    fun classifyAsync(bitmap: Bitmap, timestampMs: Long) {
        checkMode(RunningMode.LIVE_STREAM)
        checkNotClosed()
        executor?.submit {
            try {
                val result = nativeClassify(nativeHandle, bitmap, bitmap.width, bitmap.height)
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

    private fun checkNotClosed() = check(!closed) { "Classifier has been closed" }
    private fun checkMode(expected: RunningMode) {
        check(options.runningMode == expected) {
            "Wrong running mode: expected $expected, configured as ${options.runningMode}"
        }
    }

    private external fun nativeClassify(handle: Long, bitmap: Bitmap, w: Int, h: Int): ClassificationResult
    private external fun nativeClassifyVideo(handle: Long, bitmap: Bitmap, w: Int, h: Int, ts: Long): ClassificationResult
    private external fun nativeRelease(handle: Long)

    companion object {
        fun create(context: Context, block: ClassifierOptions.Builder.() -> Unit): EdgeXClassifier {
            EdgeXInfer.init(context)
            val options = ClassifierOptions.Builder().apply(block).build()
            return create(context, options)
        }

        fun create(context: Context, options: ClassifierOptions): EdgeXClassifier {
            EdgeXInfer.init(context)
            val handle = nativeCreate(
                options.modelPath, options.labelsPath ?: "",
                options.backend.id, options.numThreads,
                options.maxResults, options.scoreThreshold,
                options.inputWidth, options.inputHeight
            )
            if (handle == 0L) throw RuntimeException("Failed to create classifier")
            return EdgeXClassifier(options, handle)
        }

        @JvmStatic
        private external fun nativeCreate(
            modelPath: String, labelsPath: String,
            backendId: Int, numThreads: Int,
            maxResults: Int, scoreThreshold: Float,
            inputW: Int, inputH: Int
        ): Long
    }
}
