// Developer: xiaolong.wang
package dev.edgex.infer.task.detection

import android.graphics.RectF

/**
 * Single detection result
 */
data class Detection(
    val boundingBox: RectF,
    val classId: Int,
    val label: String,
    val score: Float
)

/**
 * Detection task result containing all detections and timing info
 */
data class DetectionResult(
    val detections: List<Detection>,
    val inferenceTimeMs: Long,
    val preProcessTimeMs: Long = 0,
    val postProcessTimeMs: Long = 0,
    val imageWidth: Int = 0,
    val imageHeight: Int = 0
) {
    val fps: Float get() = if (inferenceTimeMs > 0) 1000f / inferenceTimeMs else 0f
}
