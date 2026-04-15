// Developer: xiaolong.wang
package dev.edgex.infer

import android.graphics.Bitmap
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import dev.edgex.infer.core.Backend
import dev.edgex.infer.core.RunningMode
import dev.edgex.infer.task.detection.DetectorOptions
import dev.edgex.infer.task.detection.EdgeXDetector
import dev.edgex.infer.task.detection.Detection
import dev.edgex.infer.task.detection.DetectionResult
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class DetectorInstrumentedTest {

    private val context = InstrumentationRegistry.getInstrumentation().targetContext

    @Test
    fun testDetectorOptionsBuilder() {
        val options = DetectorOptions.Builder().apply {
            modelPath = "models/yolov8n.onnx"
            backend = Backend.CPU
            confidenceThreshold = 0.6f
            nmsThreshold = 0.5f
            maxResults = 20
            inputWidth = 640
            inputHeight = 640
            runningMode = RunningMode.IMAGE
        }.build()

        assertEquals("models/yolov8n.onnx", options.modelPath)
        assertEquals(Backend.CPU, options.backend)
        assertEquals(0.6f, options.confidenceThreshold, 0.001f)
        assertEquals(0.5f, options.nmsThreshold, 0.001f)
        assertEquals(20, options.maxResults)
        assertEquals(RunningMode.IMAGE, options.runningMode)
    }

    @Test(expected = IllegalArgumentException::class)
    fun testDetectorOptionsEmptyModelPath() {
        DetectorOptions.Builder().build()
    }

    @Test(expected = IllegalArgumentException::class)
    fun testLiveStreamRequiresListener() {
        DetectorOptions.Builder().apply {
            modelPath = "model.onnx"
            runningMode = RunningMode.LIVE_STREAM
            // no resultListener set
        }.build()
    }

    @Test
    fun testLiveStreamWithListener() {
        val options = DetectorOptions.Builder().apply {
            modelPath = "model.onnx"
            runningMode = RunningMode.LIVE_STREAM
            resultListener = { _ -> }
        }.build()

        assertEquals(RunningMode.LIVE_STREAM, options.runningMode)
        assertNotNull(options.resultListener)
    }

    @Test
    fun testDetectionResultStructure() {
        val result = DetectionResult(
            detections = listOf(
                Detection(
                    boundingBox = android.graphics.RectF(10f, 20f, 100f, 200f),
                    classId = 0,
                    label = "person",
                    score = 0.95f
                ),
                Detection(
                    boundingBox = android.graphics.RectF(200f, 100f, 350f, 400f),
                    classId = 2,
                    label = "car",
                    score = 0.87f
                )
            ),
            inferenceTimeMs = 15L,
            imageWidth = 1920,
            imageHeight = 1080
        )

        assertEquals(2, result.detections.size)
        assertEquals("person", result.detections[0].label)
        assertEquals(0.95f, result.detections[0].score, 0.001f)
        assertEquals("car", result.detections[1].label)
        assertEquals(15L, result.inferenceTimeMs)
        assertTrue(result.fps > 0)
    }

    @Test
    fun testBackendEnum() {
        assertEquals(0, Backend.CPU.id)
        assertEquals(1, Backend.QUALCOMM.id)
        assertEquals(3, Backend.ROCKCHIP.id)
        assertEquals(4, Backend.NVIDIA.id)
        assertEquals(Backend.CPU, Backend.fromId(0))
        assertEquals(Backend.NVIDIA, Backend.fromId(4))
    }

    @Test
    fun testRunningModeValues() {
        val modes = RunningMode.entries
        assertEquals(3, modes.size)
        assertTrue(modes.contains(RunningMode.IMAGE))
        assertTrue(modes.contains(RunningMode.VIDEO))
        assertTrue(modes.contains(RunningMode.LIVE_STREAM))
    }
}
