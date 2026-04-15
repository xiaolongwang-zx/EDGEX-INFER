// Developer: xiaolong.wang
package dev.edgex.infer

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import dev.edgex.infer.core.EdgeXImage
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class EdgeXImageTest {

    private val context = InstrumentationRegistry.getInstrumentation().targetContext

    @Test
    fun testFromBitmap() {
        val bitmap = Bitmap.createBitmap(100, 200, Bitmap.Config.ARGB_8888)
        val image = EdgeXImage.fromBitmap(bitmap)

        assertEquals(100, image.width)
        assertEquals(200, image.height)
        assertEquals(0, image.rotationDegrees)
        assertSame(bitmap, image.bitmap)
    }

    @Test
    fun testFromBitmapWithRotation() {
        val bitmap = Bitmap.createBitmap(640, 480, Bitmap.Config.ARGB_8888)
        val image = EdgeXImage.fromBitmap(bitmap, rotationDegrees = 90)

        assertEquals(640, image.width)
        assertEquals(480, image.height)
        assertEquals(90, image.rotationDegrees)
    }

    @Test
    fun testToArgbBytes() {
        // Create a 2x2 bitmap with known colors
        val bitmap = Bitmap.createBitmap(2, 2, Bitmap.Config.ARGB_8888)
        bitmap.setPixel(0, 0, 0xFFFF0000.toInt())  // Red
        bitmap.setPixel(1, 0, 0xFF00FF00.toInt())  // Green
        bitmap.setPixel(0, 1, 0xFF0000FF.toInt())  // Blue
        bitmap.setPixel(1, 1, 0xFFFFFFFF.toInt())  // White

        val image = EdgeXImage.fromBitmap(bitmap)
        val bytes = image.toArgbBytes()

        assertEquals(2 * 2 * 4, bytes.size)

        // Pixel (0,0) = Red: R=255, G=0, B=0, A=255
        assertEquals(255.toByte(), bytes[0])  // R
        assertEquals(0.toByte(), bytes[1])    // G
        assertEquals(0.toByte(), bytes[2])    // B
        assertEquals(255.toByte(), bytes[3])  // A

        // Pixel (1,0) = Green: R=0, G=255, B=0, A=255
        assertEquals(0.toByte(), bytes[4])    // R
        assertEquals(255.toByte(), bytes[5])  // G
        assertEquals(0.toByte(), bytes[6])    // B
    }

    @Test(expected = IllegalArgumentException::class)
    fun testFromFileInvalidPath() {
        EdgeXImage.fromFile("/nonexistent/path/image.jpg")
    }

    @Test(expected = IllegalArgumentException::class)
    fun testFromAssetInvalidPath() {
        EdgeXImage.fromAsset(context, "nonexistent_asset.jpg")
    }

    @Test
    fun testDifferentBitmapConfigs() {
        val configs = listOf(
            Bitmap.Config.ARGB_8888,
            Bitmap.Config.RGB_565
        )

        for (config in configs) {
            val bitmap = Bitmap.createBitmap(10, 10, config)
            val image = EdgeXImage.fromBitmap(bitmap)
            assertEquals(10, image.width)
            assertEquals(10, image.height)
        }
    }
}
