// Developer: xiaolong.wang
package dev.edgex.infer.task.detection

import dev.edgex.infer.core.Backend
import dev.edgex.infer.core.RunningMode

/**
 * Configuration options for the object detector
 */
data class DetectorOptions(
    val modelPath: String,
    val labelsPath: String? = null,
    val backend: Backend = Backend.CPU,
    val numThreads: Int = 4,
    val confidenceThreshold: Float = 0.5f,
    val nmsThreshold: Float = 0.45f,
    val maxResults: Int = -1,
    val inputWidth: Int = 640,
    val inputHeight: Int = 640,
    val runningMode: RunningMode = RunningMode.IMAGE,
    val resultListener: ((DetectionResult) -> Unit)? = null,
    val errorListener: ((Exception) -> Unit)? = null,
    val backendOptions: Map<String, String> = emptyMap()
) {
    class Builder {
        var modelPath: String = ""
        var labelsPath: String? = null
        var backend: Backend = Backend.CPU
        var numThreads: Int = 4
        var confidenceThreshold: Float = 0.5f
        var nmsThreshold: Float = 0.45f
        var maxResults: Int = -1
        var inputWidth: Int = 640
        var inputHeight: Int = 640
        var runningMode: RunningMode = RunningMode.IMAGE
        var resultListener: ((DetectionResult) -> Unit)? = null
        var errorListener: ((Exception) -> Unit)? = null
        var backendOptions: Map<String, String> = emptyMap()

        fun build(): DetectorOptions {
            require(modelPath.isNotEmpty()) { "modelPath must be set" }
            if (runningMode == RunningMode.LIVE_STREAM) {
                requireNotNull(resultListener) { "resultListener is required for LIVE_STREAM mode" }
            }
            return DetectorOptions(
                modelPath, labelsPath, backend, numThreads,
                confidenceThreshold, nmsThreshold, maxResults,
                inputWidth, inputHeight, runningMode,
                resultListener, errorListener, backendOptions
            )
        }
    }

    companion object {
        fun builder() = Builder()
    }
}
