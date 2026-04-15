// Developer: xiaolong.wang
package dev.edgex.infer.task.classification

/**
 * Single classification result entry
 */
data class ClassInfo(
    val classId: Int,
    val label: String,
    val score: Float
)

/**
 * Classification task result
 */
data class ClassificationResult(
    val classes: List<ClassInfo>,
    val inferenceTimeMs: Long,
    val imageWidth: Int = 0,
    val imageHeight: Int = 0
) {
    /** Top-1 prediction */
    val topClass: ClassInfo? get() = classes.firstOrNull()
}
