// Developer: xiaolong.wang
package dev.edgex.infer.core

/**
 * Supported inference backends
 */
enum class Backend(val id: Int) {
    CPU(0),
    QUALCOMM(1),
    HORIZON(2),
    ROCKCHIP(3),
    NVIDIA(4),
    BLACK_SESAME(5),
    OPENVINO(6);

    companion object {
        fun fromId(id: Int): Backend = entries.first { it.id == id }
    }
}
