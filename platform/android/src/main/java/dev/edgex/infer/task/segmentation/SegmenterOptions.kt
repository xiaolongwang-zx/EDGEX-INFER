// Developer: xiaolong.wang
package dev.edgex.infer.task.segmentation

import dev.edgex.infer.core.Backend
import dev.edgex.infer.core.RunningMode

/**
 * Configuration options for the semantic segmenter
 */
data class SegmenterOptions(
    val modelPath: String,
    val labelsPath: String? = null,
    val backend: Backend = Backend.CPU,
    val numThreads: Int = 4,
    val inputWidth: Int = 512,
    val inputHeight: Int = 512,
    val runningMode: RunningMode = RunningMode.IMAGE,
    val resultListener: ((SegmentationResult) -> Unit)? = null,
    val errorListener: ((Exception) -> Unit)? = null,
    val backendOptions: Map<String, String> = emptyMap()
) {
    class Builder {
        var modelPath: String = ""
        var labelsPath: String? = null
        var backend: Backend = Backend.CPU
        var numThreads: Int = 4
        var inputWidth: Int = 512
        var inputHeight: Int = 512
        var runningMode: RunningMode = RunningMode.IMAGE
        var resultListener: ((SegmentationResult) -> Unit)? = null
        var errorListener: ((Exception) -> Unit)? = null
        var backendOptions: Map<String, String> = emptyMap()

        fun build(): SegmenterOptions {
            require(modelPath.isNotEmpty()) { "modelPath must be set" }
            return SegmenterOptions(
                modelPath, labelsPath, backend, numThreads,
                inputWidth, inputHeight, runningMode,
                resultListener, errorListener, backendOptions
            )
        }
    }

    companion object {
        fun builder() = Builder()
    }
}
