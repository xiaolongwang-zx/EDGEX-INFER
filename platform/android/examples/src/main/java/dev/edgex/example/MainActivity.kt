// Developer: xiaolong.wang
package dev.edgex.example

import android.app.Activity
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.net.Uri
import android.os.Bundle
import android.widget.Button
import android.widget.ImageView
import android.widget.TextView
import dev.edgex.infer.EdgeXInfer
import dev.edgex.infer.core.Backend
import dev.edgex.infer.core.RunningMode
import dev.edgex.infer.task.classification.EdgeXClassifier
import dev.edgex.infer.task.detection.EdgeXDetector
import dev.edgex.infer.task.segmentation.EdgeXSegmenter
import java.util.concurrent.Executors

/**
 * EdgeX-Infer Android Example
 *
 * Demonstrates detection, classification, and segmentation
 * on user-selected images using the CPU backend.
 */
class MainActivity : Activity() {

    private lateinit var imageView: ImageView
    private lateinit var overlayView: ImageView
    private lateinit var tvResults: TextView

    private var currentBitmap: Bitmap? = null
    private var currentTask = TaskMode.DETECTION

    private val executor = Executors.newSingleThreadExecutor()

    // Lazy-init tasks (created on first use)
    private var detector: EdgeXDetector? = null
    private var classifier: EdgeXClassifier? = null
    private var segmenter: EdgeXSegmenter? = null

    enum class TaskMode { DETECTION, CLASSIFICATION, SEGMENTATION }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        imageView = findViewById(R.id.imageView)
        overlayView = findViewById(R.id.overlayView)
        tvResults = findViewById(R.id.tvResults)

        // Initialize EdgeX
        EdgeXInfer.init(this)

        // Task selector buttons
        findViewById<Button>(R.id.btnDetection).setOnClickListener {
            currentTask = TaskMode.DETECTION
            runInference()
        }
        findViewById<Button>(R.id.btnClassification).setOnClickListener {
            currentTask = TaskMode.CLASSIFICATION
            runInference()
        }
        findViewById<Button>(R.id.btnSegmentation).setOnClickListener {
            currentTask = TaskMode.SEGMENTATION
            runInference()
        }

        // Image picker
        findViewById<Button>(R.id.btnSelectImage).setOnClickListener {
            val intent = Intent(Intent.ACTION_PICK).apply { type = "image/*" }
            startActivityForResult(intent, REQUEST_IMAGE)
        }
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == REQUEST_IMAGE && resultCode == RESULT_OK) {
            data?.data?.let { uri -> loadImage(uri) }
        }
    }

    private fun loadImage(uri: Uri) {
        val stream = contentResolver.openInputStream(uri) ?: return
        currentBitmap = BitmapFactory.decodeStream(stream)
        stream.close()
        imageView.setImageBitmap(currentBitmap)
        overlayView.setImageBitmap(null)
        tvResults.text = "Image loaded. Tap a task button to run."
    }

    private fun runInference() {
        val bitmap = currentBitmap ?: run {
            tvResults.text = "Please select an image first."
            return
        }
        tvResults.text = "Running ${currentTask.name}..."
        overlayView.setImageBitmap(null)

        executor.submit {
            try {
                when (currentTask) {
                    TaskMode.DETECTION -> runDetection(bitmap)
                    TaskMode.CLASSIFICATION -> runClassification(bitmap)
                    TaskMode.SEGMENTATION -> runSegmentation(bitmap)
                }
            } catch (e: Exception) {
                runOnUiThread { tvResults.text = "Error: ${e.message}" }
            }
        }
    }

    private fun runDetection(bitmap: Bitmap) {
        if (detector == null) {
            detector = EdgeXDetector.create(this) {
                modelPath = "models/yolov8n.onnx"
                labelsPath = "labels/coco_labels.txt"
                backend = Backend.CPU
                numThreads = 4
                confidenceThreshold = 0.5f
                runningMode = RunningMode.IMAGE
            }
        }

        val result = detector!!.detect(bitmap)

        // Draw boxes on overlay
        val overlay = Bitmap.createBitmap(bitmap.width, bitmap.height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(overlay)
        val boxPaint = Paint().apply {
            color = Color.GREEN; style = Paint.Style.STROKE; strokeWidth = 4f
        }
        val textPaint = Paint().apply {
            color = Color.WHITE; textSize = 32f
        }
        val bgPaint = Paint().apply {
            color = Color.argb(160, 0, 0, 0)
        }

        result.detections.forEach { det ->
            canvas.drawRect(det.boundingBox, boxPaint)
            val label = "${det.label} ${(det.score * 100).toInt()}%"
            val tw = textPaint.measureText(label)
            canvas.drawRect(
                det.boundingBox.left, det.boundingBox.top - 40f,
                det.boundingBox.left + tw + 12f, det.boundingBox.top, bgPaint
            )
            canvas.drawText(label, det.boundingBox.left + 6f, det.boundingBox.top - 10f, textPaint)
        }

        val sb = StringBuilder()
        sb.appendLine("Detection: ${result.detections.size} objects (${result.inferenceTimeMs}ms)")
        result.detections.forEach { det ->
            sb.appendLine("  ${det.label}: ${(det.score * 100).toInt()}%")
        }

        runOnUiThread {
            overlayView.setImageBitmap(overlay)
            tvResults.text = sb.toString()
        }
    }

    private fun runClassification(bitmap: Bitmap) {
        if (classifier == null) {
            classifier = EdgeXClassifier.create(this) {
                modelPath = "models/mobilenetv2.onnx"
                labelsPath = "labels/imagenet_labels.txt"
                backend = Backend.CPU
                numThreads = 4
                maxResults = 5
                runningMode = RunningMode.IMAGE
            }
        }

        val result = classifier!!.classify(bitmap)

        val sb = StringBuilder()
        sb.appendLine("Classification (${result.inferenceTimeMs}ms):")
        result.classes.forEach { cls ->
            sb.appendLine("  ${cls.label}: ${(cls.score * 100).toInt()}%")
        }

        runOnUiThread {
            overlayView.setImageBitmap(null)
            tvResults.text = sb.toString()
        }
    }

    private fun runSegmentation(bitmap: Bitmap) {
        if (segmenter == null) {
            segmenter = EdgeXSegmenter.create(this) {
                modelPath = "models/deeplabv3.onnx"
                backend = Backend.CPU
                numThreads = 4
                runningMode = RunningMode.IMAGE
            }
        }

        val result = segmenter!!.segment(bitmap)
        val colorMask = result.toColorMask()

        // Scale color mask to match original image
        val scaled = Bitmap.createScaledBitmap(colorMask, bitmap.width, bitmap.height, false)

        runOnUiThread {
            overlayView.setImageBitmap(scaled)
            overlayView.alpha = 0.5f
            tvResults.text = "Segmentation: ${result.numClasses} classes (${result.inferenceTimeMs}ms)"
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        detector?.close()
        classifier?.close()
        segmenter?.close()
        executor.shutdown()
    }

    companion object {
        private const val REQUEST_IMAGE = 1001
    }
}
