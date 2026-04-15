// Developer: xiaolong.wang
package dev.edgex.infer

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import dev.edgex.infer.core.Backend
import dev.edgex.infer.core.RunningMode
import dev.edgex.infer.task.classification.ClassifierOptions
import dev.edgex.infer.task.classification.ClassInfo
import dev.edgex.infer.task.classification.ClassificationResult
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class ClassifierInstrumentedTest {

    @Test
    fun testClassifierOptionsBuilder() {
        val options = ClassifierOptions.Builder().apply {
            modelPath = "models/mobilenetv2.onnx"
            labelsPath = "labels/imagenet.txt"
            backend = Backend.CPU
            numThreads = 4
            maxResults = 5
            scoreThreshold = 0.01f
            inputWidth = 224
            inputHeight = 224
        }.build()

        assertEquals("models/mobilenetv2.onnx", options.modelPath)
        assertEquals("labels/imagenet.txt", options.labelsPath)
        assertEquals(5, options.maxResults)
        assertEquals(224, options.inputWidth)
    }

    @Test(expected = IllegalArgumentException::class)
    fun testClassifierOptionsEmptyModel() {
        ClassifierOptions.Builder().build()
    }

    @Test
    fun testClassificationResultStructure() {
        val result = ClassificationResult(
            classes = listOf(
                ClassInfo(classId = 281, label = "tabby cat", score = 0.72f),
                ClassInfo(classId = 282, label = "tiger cat", score = 0.15f),
                ClassInfo(classId = 285, label = "Egyptian cat", score = 0.08f)
            ),
            inferenceTimeMs = 25L,
            imageWidth = 224,
            imageHeight = 224
        )

        assertEquals(3, result.classes.size)
        assertEquals("tabby cat", result.topClass?.label)
        assertEquals(0.72f, result.topClass?.score ?: 0f, 0.001f)
        assertEquals(25L, result.inferenceTimeMs)
    }

    @Test
    fun testClassificationResultEmpty() {
        val result = ClassificationResult(
            classes = emptyList(),
            inferenceTimeMs = 0L
        )

        assertTrue(result.classes.isEmpty())
        assertNull(result.topClass)
    }

    @Test
    fun testClassInfoDataClass() {
        val info1 = ClassInfo(classId = 1, label = "dog", score = 0.9f)
        val info2 = ClassInfo(classId = 1, label = "dog", score = 0.9f)
        assertEquals(info1, info2)
        assertEquals(info1.hashCode(), info2.hashCode())

        val info3 = info1.copy(score = 0.5f)
        assertEquals("dog", info3.label)
        assertEquals(0.5f, info3.score, 0.001f)
    }
}
