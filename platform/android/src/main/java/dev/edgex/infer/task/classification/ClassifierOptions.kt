// Developer: xiaolong.wang
package dev.edgex.infer.task.classification

import dev.edgex.infer.core.Backend
import dev.edgex.infer.core.RunningMode

/**
 * Configuration options for the image classifier
 */
data class ClassifierOptions(
    val modelPath: String,
    val labelsPath: String? = null,
    val backend: Backend = Backend.CPU,
    val numThreads: Int = 4,
    val maxResults: Int = 5,
    val scoreThreshold: Float = 0.0f,
    val inputWidth: Int = 224,
    val inputHeight: Int = 224,
    val runningMode: RunningMode = RunningMode.IMAGE,
    val resultListener: ((ClassificationResult) -> Unit)? = null,
    val errorListener: ((Exception) -> Unit)? = null,
    val backendOptions: Map<String, String> = emptyMap()
) {
    class Builder {
        var modelPath: String = ""
        var labelsPath: String? = null
        var backend: Backend = Backend.CPU
        var numThreads: Int = 4
        var maxResults: Int = 5
        var scoreThreshold: Float = 0.0f
        var inputWidth: Int = 224
        var inputHeight: Int = 224
        var runningMode: RunningMode = RunningMode.IMAGE
        var resultListener: ((ClassificationResult) -> Unit)? = null
        var errorListener: ((Exception) -> Unit)? = null
        var backendOptions: Map<String, String> = emptyMap()

        fun build(): ClassifierOptions {
            require(modelPath.isNotEmpty()) { "modelPath must be set" }
            return ClassifierOptions(
                modelPath, labelsPath, backend, numThreads,
                maxResults, scoreThreshold, inputWidth, inputHeight,
                runningMode, resultListener, errorListener, backendOptions
            )
        }
    }

    companion object {
        fun builder() = Builder()
    }
}
