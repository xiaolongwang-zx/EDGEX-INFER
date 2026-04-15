// Developer: xiaolong.wang
package dev.edgex.infer.core

/**
 * Running modes for task execution
 */
enum class RunningMode {
    /** Single image inference (synchronous) */
    IMAGE,
    /** Video frame-by-frame inference (synchronous, requires timestamps) */
    VIDEO,
    /** Camera live stream inference (asynchronous callback) */
    LIVE_STREAM
}
