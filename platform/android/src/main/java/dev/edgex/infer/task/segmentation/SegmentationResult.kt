// Developer: xiaolong.wang
package dev.edgex.infer.task.segmentation

import android.graphics.Bitmap

/**
 * Segmentation task result
 */
data class SegmentationResult(
    /** Mask bitmap where each pixel value represents a class ID */
    val mask: Bitmap,
    val numClasses: Int,
    val inferenceTimeMs: Long,
    val imageWidth: Int = 0,
    val imageHeight: Int = 0
) {
    /**
     * Get the class ID at a specific pixel location
     */
    fun getClassAt(x: Int, y: Int): Int {
        if (x < 0 || x >= mask.width || y < 0 || y >= mask.height) return -1
        return mask.getPixel(x, y) and 0xFF
    }

    /**
     * Generate a colorized visualization of the segmentation mask
     */
    fun toColorMask(colorPalette: IntArray? = null): Bitmap {
        val palette = colorPalette ?: DEFAULT_PALETTE
        val colorMask = Bitmap.createBitmap(mask.width, mask.height, Bitmap.Config.ARGB_8888)
        val pixels = IntArray(mask.width * mask.height)
        mask.getPixels(pixels, 0, mask.width, 0, 0, mask.width, mask.height)
        for (i in pixels.indices) {
            val classId = pixels[i] and 0xFF
            pixels[i] = if (classId < palette.size) palette[classId] else 0x80808080.toInt()
        }
        colorMask.setPixels(pixels, 0, mask.width, 0, 0, mask.width, mask.height)
        return colorMask
    }

    companion object {
        /** Default 21-class color palette (VOC-style) */
        val DEFAULT_PALETTE = intArrayOf(
            0x00000000.toInt(), // background (transparent)
            0x80AA0000.toInt(), 0x8000AA00.toInt(), 0x80AAAA00.toInt(),
            0x800000AA.toInt(), 0x80AA00AA.toInt(), 0x8000AAAA.toInt(),
            0x80AAAAAA.toInt(), 0x80550000.toInt(), 0x80FF5500.toInt(),
            0x8055AA00.toInt(), 0x80FFAA00.toInt(), 0x805500AA.toInt(),
            0x80FF00AA.toInt(), 0x8055AAAA.toInt(), 0x80FFAAAA.toInt(),
            0x80005500.toInt(), 0x80AA5500.toInt(), 0x8000FF00.toInt(),
            0x80AAFF00.toInt(), 0x800055AA.toInt()
        )
    }
}
