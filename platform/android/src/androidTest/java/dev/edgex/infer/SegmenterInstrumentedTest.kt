// Developer: xiaolong.wang
package dev.edgex.infer

import android.graphics.Bitmap
import androidx.test.ext.junit.runners.AndroidJUnit4
import dev.edgex.infer.core.Backend
import dev.edgex.infer.core.RunningMode
import dev.edgex.infer.task.segmentation.SegmenterOptions
import dev.edgex.infer.task.segmentation.SegmentationResult
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class SegmenterInstrumentedTest {

    @Test
    fun testSegmenterOptionsBuilder() {
        val options = SegmenterOptions.Builder().apply {
            modelPath = "models/deeplabv3.onnx"
            backend = Backend.CPU
            numThreads = 4
            inputWidth = 512
            inputHeight = 512
        }.build()

        assertEquals("models/deeplabv3.onnx", options.modelPath)
        assertEquals(Backend.CPU, options.backend)
        assertEquals(512, options.inputWidth)
        assertEquals(512, options.inputHeight)
    }

    @Test(expected = IllegalArgumentException::class)
    fun testSegmenterOptionsEmptyModel() {
        SegmenterOptions.Builder().build()
    }

    @Test
    fun testSegmentationResultStructure() {
        val mask = Bitmap.createBitmap(64, 64, Bitmap.Config.ALPHA_8)
        val result = SegmentationResult(
            mask = mask,
            numClasses = 21,
            inferenceTimeMs = 45L,
            imageWidth = 640,
            imageHeight = 480
        )

        assertEquals(21, result.numClasses)
        assertEquals(45L, result.inferenceTimeMs)
        assertEquals(64, result.mask.width)
        assertEquals(64, result.mask.height)
        assertEquals(640, result.imageWidth)
        assertEquals(480, result.imageHeight)
    }

    @Test
    fun testSegmentationGetClassAt() {
        val mask = Bitmap.createBitmap(4, 4, Bitmap.Config.ALPHA_8)
        val result = SegmentationResult(
            mask = mask,
            numClasses = 5,
            inferenceTimeMs = 10L
        )

        // Out of bounds should return -1
        assertEquals(-1, result.getClassAt(-1, 0))
        assertEquals(-1, result.getClassAt(0, -1))
        assertEquals(-1, result.getClassAt(4, 0))
        assertEquals(-1, result.getClassAt(0, 4))
    }

    @Test
    fun testSegmentationColorMask() {
        val mask = Bitmap.createBitmap(2, 2, Bitmap.Config.ALPHA_8)
        val result = SegmentationResult(
            mask = mask,
            numClasses = 3,
            inferenceTimeMs = 5L
        )

        val colorMask = result.toColorMask()
        assertNotNull(colorMask)
        assertEquals(2, colorMask.width)
        assertEquals(2, colorMask.height)
        assertEquals(Bitmap.Config.ARGB_8888, colorMask.config)
    }

    @Test
    fun testSegmenterOptionsWithLiveStream() {
        var callbackInvoked = false
        val options = SegmenterOptions.Builder().apply {
            modelPath = "model.onnx"
            runningMode = RunningMode.LIVE_STREAM
            resultListener = { _ -> callbackInvoked = true }
        }.build()

        assertEquals(RunningMode.LIVE_STREAM, options.runningMode)
        assertNotNull(options.resultListener)
    }
}
