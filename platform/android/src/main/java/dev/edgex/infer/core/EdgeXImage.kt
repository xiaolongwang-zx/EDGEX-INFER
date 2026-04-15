// Developer: xiaolong.wang
package dev.edgex.infer.core

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.net.Uri
import java.io.File
import java.nio.ByteBuffer

/**
 * Unified image input wrapper for EdgeX tasks.
 * Handles conversion from various Android image sources to the internal format.
 */
class EdgeXImage private constructor(
    val bitmap: Bitmap,
    val rotationDegrees: Int = 0
) {
    val width: Int get() = bitmap.width
    val height: Int get() = bitmap.height

    /**
     * Convert to ARGB byte array for JNI
     */
    fun toArgbBytes(): ByteArray {
        val pixels = IntArray(width * height)
        bitmap.getPixels(pixels, 0, width, 0, 0, width, height)
        val bytes = ByteArray(width * height * 4)
        for (i in pixels.indices) {
            bytes[i * 4] = (pixels[i] shr 16 and 0xFF).toByte()     // R
            bytes[i * 4 + 1] = (pixels[i] shr 8 and 0xFF).toByte()  // G
            bytes[i * 4 + 2] = (pixels[i] and 0xFF).toByte()         // B
            bytes[i * 4 + 3] = (pixels[i] shr 24 and 0xFF).toByte() // A
        }
        return bytes
    }

    companion object {
        fun fromBitmap(bitmap: Bitmap, rotationDegrees: Int = 0): EdgeXImage {
            return EdgeXImage(bitmap, rotationDegrees)
        }

        fun fromFile(path: String): EdgeXImage {
            val bitmap = BitmapFactory.decodeFile(path)
                ?: throw IllegalArgumentException("Cannot decode image: $path")
            return EdgeXImage(bitmap)
        }

        fun fromUri(context: Context, uri: Uri): EdgeXImage {
            val inputStream = context.contentResolver.openInputStream(uri)
                ?: throw IllegalArgumentException("Cannot open URI: $uri")
            val bitmap = BitmapFactory.decodeStream(inputStream)
            inputStream.close()
            return EdgeXImage(bitmap ?: throw IllegalArgumentException("Cannot decode URI"))
        }

        fun fromAsset(context: Context, assetPath: String): EdgeXImage {
            val inputStream = context.assets.open(assetPath)
            val bitmap = BitmapFactory.decodeStream(inputStream)
            inputStream.close()
            return EdgeXImage(bitmap ?: throw IllegalArgumentException("Cannot decode asset"))
        }
    }
}
