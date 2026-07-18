package com.example.bwapplication.ui.home

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.*
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.MediaController
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.fragment.app.Fragment
import com.example.bwapplication.databinding.FragmentHomeBinding
import org.tensorflow.lite.Interpreter
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import android.media.MediaMetadataRetriever
import kotlinx.coroutines.*
import kotlin.math.sqrt
import android.content.ContentValues
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.media.MediaScannerConnection
import android.provider.MediaStore
import android.os.Environment

data class Detection(
    val classId: Int,
    val confidence: Float,
    val rect: RectF
)

data class PinTrack(
    val id: Int,
    var center: Pair<Float, Float>,
    var state: Int,
    var everStanding: Boolean,
    var consecFallen: Int = 0,
    var fallOrder: Int? = null
)

class HomeFragment : Fragment() {

    companion object {
        const val MODEL_FILE       = "new_data_best_float16.tflite"
        const val MODEL_INPUT_SIZE = 416
        const val NUM_CLASSES      = 4
        const val NUM_ANCHORS      = 3549

        const val CLASS_BALL     = 0
        const val CLASS_CAR      = 1
        const val CLASS_FALLEN   = 2
        const val CLASS_STANDING = 3

        val CLASS_NAMES = arrayOf("ball", "car", "fallen-pins", "standing-pins")

        val CLASS_COLORS = intArrayOf(
            Color.parseColor("#FFD700"),
            Color.parseColor("#00FFFF"),
            Color.parseColor("#FF4444"),
            Color.parseColor("#44FF44")
        )

        val CLASS_EMOJI = arrayOf("🎳", "🚗", "🔴", "🟢")

        const val CONF_THRESHOLD    = 0.25f
        const val NMS_IOU_THRESHOLD = 0.45f


        const val PIN_MATCH_DIST = 0.12f
        const val FALLEN_CONFIRM = 1
    }

    private var _binding: FragmentHomeBinding? = null
    private val binding get() = _binding!!

    private var selectedVideoUri: Uri? = null
    private var cameraVideoUri: Uri?   = null
    private var tfliteInterpreter: Interpreter? = null

    private val frameResults      = mutableListOf<Pair<Bitmap, List<Detection>>>()
    private var currentFrameIndex = 0

    private val pinTracker       = mutableMapOf<Int, PinTrack>()
    private var nextPinId        = 0
    private var fallOrderCounter = 0
    private var impactDetected   = false
    private val carPath          = mutableListOf<Pair<Float, Float>>()

    private val mainHandler = Handler(Looper.getMainLooper())
    private var analysisJob: Job? = null

    // Playback
    private var isPlaying = false
    private var playbackRunnable: Runnable? = null
    private var FRAME_DELAY_MS = 400L

    // ── Activity Result Launchers ──────────────────────────────────────────────

    private val permissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { grants ->
            if (grants[Manifest.permission.CAMERA] == true) launchCameraInternal()
            else Toast.makeText(requireContext(), "Camera permission needed", Toast.LENGTH_SHORT).show()
        }

    private val pickVideoLauncher =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
            uri?.let { setSelectedVideo(it) }
        }

    private val recordVideoLauncher =
        registerForActivityResult(ActivityResultContracts.CaptureVideo()) { success ->
            if (success) cameraVideoUri?.let { setSelectedVideo(it) }
            else Toast.makeText(requireContext(), "Recording cancelled", Toast.LENGTH_SHORT).show()
        }

    // ── Lifecycle ──────────────────────────────────────────────────────────────

    override fun onCreateView(
        inflater: LayoutInflater, container: ViewGroup?, savedInstanceState: Bundle?
    ): View {
        _binding = FragmentHomeBinding.inflate(inflater, container, false)

        val mc = MediaController(requireContext())
        mc.setAnchorView(binding.videoView)
        binding.videoView.setMediaController(mc)
        binding.videoView.requestFocus()

        binding.btnPickVideo.setOnClickListener   { checkStoragePermissionAndPick() }
        binding.btnRecordVideo.setOnClickListener { checkCameraPermissionAndRecord() }
        binding.btnProcess.setOnClickListener {
            if (selectedVideoUri != null) startAnalysis()
            else Toast.makeText(requireContext(), "Please select a video first", Toast.LENGTH_SHORT).show()
        }
        binding.btnPrevFrame.setOnClickListener  { stopPlayback(); showFrame(currentFrameIndex - 1) }
        binding.btnNextFrame.setOnClickListener  { stopPlayback(); showFrame(currentFrameIndex + 1) }
        binding.btnPlayPause.setOnClickListener  { if (isPlaying) stopPlayback() else startPlayback() }
        binding.btnSaveVideo.setOnClickListener { saveAnnotatedVideoToGallery() }

        loadModel()
        return binding.root
    }

    override fun onDestroyView() {
        super.onDestroyView()
        analysisJob?.cancel()
        stopPlayback()
        tfliteInterpreter?.close()
        tfliteInterpreter = null
        _binding = null
    }

    // ── Permissions & Camera ──────────────────────────────────────────────────

    private fun checkStoragePermissionAndPick() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) {
            val perm = Manifest.permission.READ_EXTERNAL_STORAGE
            if (ContextCompat.checkSelfPermission(requireContext(), perm) != PackageManager.PERMISSION_GRANTED) {
                permissionLauncher.launch(arrayOf(perm)); return
            }
        }
        pickVideoLauncher.launch("video/*")
    }

    private fun checkCameraPermissionAndRecord() {
        val needed = mutableListOf<String>()
        if (ContextCompat.checkSelfPermission(requireContext(), Manifest.permission.CAMERA)
            != PackageManager.PERMISSION_GRANTED)
            needed.add(Manifest.permission.CAMERA)
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q &&
            ContextCompat.checkSelfPermission(requireContext(), Manifest.permission.WRITE_EXTERNAL_STORAGE)
            != PackageManager.PERMISSION_GRANTED)
            needed.add(Manifest.permission.WRITE_EXTERNAL_STORAGE)
        if (needed.isNotEmpty()) permissionLauncher.launch(needed.toTypedArray())
        else launchCameraInternal()
    }

    private fun launchCameraInternal() {
        val dir  = File(requireContext().cacheDir, "videos").apply { mkdirs() }
        val file = File(dir, "recorded_${System.currentTimeMillis()}.mp4")
        cameraVideoUri = FileProvider.getUriForFile(
            requireContext(), "${requireContext().packageName}.provider", file
        )
        recordVideoLauncher.launch(cameraVideoUri)
    }

    // ── Model Loading ─────────────────────────────────────────────────────────

    private fun loadModel() {
        binding.statusText.text = "⏳ Loading AI model…"
        CoroutineScope(Dispatchers.IO).launch {
            try {
                val assetFd     = requireContext().assets.openFd(MODEL_FILE)
                val modelBuffer = FileInputStream(assetFd.fileDescriptor).channel.map(
                    FileChannel.MapMode.READ_ONLY, assetFd.startOffset, assetFd.declaredLength
                )
                tfliteInterpreter = Interpreter(modelBuffer, Interpreter.Options().apply { numThreads = 4 })
                mainHandler.post { binding.statusText.text = "✅ Model loaded – pick or record a video" }
            } catch (e: Exception) {
                try {
                    val assetFd     = requireContext().assets.openFd("new_data_best_float32.tflite")
                    val modelBuffer = FileInputStream(assetFd.fileDescriptor).channel.map(
                        FileChannel.MapMode.READ_ONLY, assetFd.startOffset, assetFd.declaredLength
                    )
                    tfliteInterpreter = Interpreter(modelBuffer, Interpreter.Options().apply { numThreads = 4 })
                    mainHandler.post { binding.statusText.text = "✅ Model loaded (float32) – pick a video" }
                } catch (e2: Exception) {
                    mainHandler.post { binding.statusText.text = "⚠️ Model failed: put $MODEL_FILE in assets/" }
                }
            }
        }
    }

    // ── Video Selection ───────────────────────────────────────────────────────

    private fun setSelectedVideo(uri: Uri) {
        selectedVideoUri = uri
        binding.videoView.setVideoURI(uri)
        binding.videoView.setOnPreparedListener { mp -> mp.isLooping = false; binding.videoView.start() }
        binding.btnProcess.isEnabled      = true
        binding.statusText.text           = "✅ Video loaded – tap ⚡ Analyze Video"
        stopPlayback()
        resetAnalysisState()
        binding.frameNavLayout.visibility = View.GONE
        binding.statsCard.visibility      = View.GONE
        binding.scoreCard.visibility      = View.GONE
        binding.annotatedImageView.setImageBitmap(null)
        binding.videoPlaceholder.visibility = View.GONE
    }

    private fun resetAnalysisState() {
        frameResults.clear(); pinTracker.clear(); carPath.clear()
        nextPinId = 0; fallOrderCounter = 0; impactDetected = false; currentFrameIndex = 0
    }

    // ── Analysis ──────────────────────────────────────────────────────────────

    private fun startAnalysis() {
        val interpreter = tfliteInterpreter ?: run {
            Toast.makeText(requireContext(), "Model not loaded yet", Toast.LENGTH_SHORT).show(); return
        }
        val uri = selectedVideoUri ?: return

        analysisJob?.cancel()
        resetAnalysisState()
        stopPlayback()
        binding.progressBar.visibility    = View.VISIBLE
        binding.btnProcess.isEnabled      = false
        binding.frameNavLayout.visibility = View.GONE
        binding.statsCard.visibility      = View.GONE
        binding.scoreCard.visibility      = View.GONE
        binding.statusText.text           = "Analysing… detecting frames…"

        analysisJob = CoroutineScope(Dispatchers.Default).launch {
            try {
                val retriever = MediaMetadataRetriever()
                retriever.setDataSource(requireContext(), uri)

                val durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                    ?.toLongOrNull() ?: 0L
                val videoFps = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_CAPTURE_FRAMERATE)
                    ?.toFloatOrNull() ?: 30f
                val frameIntervalUs = (1_000_000f / videoFps).toLong()
                val skipFactor = 2L
                val computedDelay = (1000f / videoFps * skipFactor).toLong()
                mainHandler.post { FRAME_DELAY_MS = computedDelay }
                val totalFrames = (durationMs * 1000L / (frameIntervalUs * skipFactor)).toInt().coerceAtLeast(1)

                var frameIndex = 0
                var timeUs = 0L
                while (timeUs <= durationMs * 1000L){
                    val rawBitmap = retriever.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                    if (rawBitmap != null) {
                        val detections = runInference(interpreter, rawBitmap)
                        updateTracking(detections)
                        val annotated = drawDetections(rawBitmap, detections)
                        frameResults.add(Pair(annotated, detections))
                        frameIndex++
                        val p = frameIndex
                        val t = totalFrames
                        mainHandler.post { binding.statusText.text = "Analysing… $p/$t frames" }
                    }
                    timeUs += frameIntervalUs * skipFactor
                }
                retriever.release()

                mainHandler.post {
                    binding.progressBar.visibility = View.GONE
                    binding.btnProcess.isEnabled   = true
                    if (frameResults.isEmpty()) {
                        binding.statusText.text = "❌ No frames extracted."
                        return@post
                    }
                    binding.frameNavLayout.visibility = View.VISIBLE
                    binding.scoreCard.visibility      = View.VISIBLE
                    binding.btnSaveVideo.visibility = View.VISIBLE
                    updateScoreCard()
                    showFrame(0)
                    startPlayback()   // ← auto-play as video
                }
            } catch (e: Exception) {
                mainHandler.post {
                    binding.progressBar.visibility = View.GONE
                    binding.btnProcess.isEnabled   = true
                    binding.statusText.text        = "❌ Error: ${e.message}"
                }
            }
        }
    }

    // ── Tracking ──────────────────────────────────────────────────────────────

    private fun updateTracking(detections: List<Detection>) {
        val pinDets  = detections.filter { it.classId == CLASS_FALLEN || it.classId == CLASS_STANDING }
        val triggers = detections.filter { it.classId == CLASS_BALL   || it.classId == CLASS_CAR }

        for (det in detections.filter { it.classId == CLASS_CAR })
            carPath.add(Pair((det.rect.left + det.rect.right) / 2f, (det.rect.top + det.rect.bottom) / 2f))

        if (!impactDetected) {
            outer@ for (t in triggers) for (p in pinDets)
                if (rectsOverlapOrClose(t.rect, p.rect, 0.02f)) { impactDetected = true; break@outer }
        }

        val matched = mutableSetOf<Int>()
        for (det in pinDets) {
            val cx = (det.rect.left + det.rect.right) / 2f
            val cy = (det.rect.top  + det.rect.bottom) / 2f
            var bestId = -1; var bestDist = PIN_MATCH_DIST
            for ((pid, track) in pinTracker) {
                if (pid in matched) continue
                val d = normDist(cx, cy, track.center.first, track.center.second)
                if (d < bestDist) { bestDist = d; bestId = pid }
            }
            if (bestId >= 0) {
                matched.add(bestId)
                val t = pinTracker[bestId]!!
                t.center = Pair(cx, cy); t.state = det.classId
                if (det.classId == CLASS_STANDING) { t.everStanding = true; t.consecFallen = 0 }
                else {
                    t.consecFallen++
                    if (impactDetected && t.everStanding && t.fallOrder == null && t.consecFallen >= FALLEN_CONFIRM)
                        t.fallOrder = ++fallOrderCounter
                }
            } else {
                val newTrack = PinTrack(
                    nextPinId++, Pair(cx, cy), det.classId,
                    det.classId == CLASS_STANDING,
                    if (det.classId == CLASS_FALLEN) 1 else 0
                )
                pinTracker[newTrack.id] = newTrack
            }
        }
    }

    private fun rectsOverlapOrClose(a: RectF, b: RectF, m: Float) =
        !(a.right + m < b.left || a.left - m > b.right || a.bottom + m < b.top || a.top - m > b.bottom)

    private fun normDist(x1: Float, y1: Float, x2: Float, y2: Float): Float {
        val dx = x1 - x2; val dy = y1 - y2; return sqrt(dx * dx + dy * dy)
    }

    // ── Frame Display & Playback ──────────────────────────────────────────────

    private fun showFrame(index: Int) {
        if (frameResults.isEmpty()) return
        currentFrameIndex = index.coerceIn(0, frameResults.size - 1)
        val (bitmap, detections) = frameResults[currentFrameIndex]
        binding.annotatedImageView.setImageBitmap(bitmap)
        binding.frameCounter.text = "${currentFrameIndex + 1}/${frameResults.size}"
        updateStatsPanel(detections)
        binding.statsCard.visibility = View.VISIBLE
    }

    private fun startPlayback() {
        if (frameResults.isEmpty()) return
        isPlaying = true
        binding.btnPlayPause.text = "⏸ Pause"
        val runnable = object : Runnable {
            override fun run() {
                if (!isPlaying || _binding == null) return
                showFrame((currentFrameIndex + 1) % frameResults.size)
                mainHandler.postDelayed(this, FRAME_DELAY_MS)
            }
        }
        playbackRunnable = runnable
        mainHandler.postDelayed(runnable, FRAME_DELAY_MS)
    }

    private fun stopPlayback() {
        isPlaying = false
        playbackRunnable?.let { mainHandler.removeCallbacks(it) }
        playbackRunnable = null
        _binding?.btnPlayPause?.text = "▶ Play"
    }

    // ── Stats & Score ─────────────────────────────────────────────────────────

    private fun updateStatsPanel(detections: List<Detection>) {
        val count = IntArray(CLASS_NAMES.size); val best = FloatArray(CLASS_NAMES.size)
        for (d in detections) if (d.classId < count.size) {
            count[d.classId]++
            if (d.confidence > best[d.classId]) best[d.classId] = d.confidence
        }
        fun fmt(i: Int) = if (count[i] > 0) "${count[i]} detected (${(best[i]*100).toInt()}%)" else "not detected"
        binding.statBall.text         = "${CLASS_EMOJI[CLASS_BALL]} Ball: ${fmt(CLASS_BALL)}"
        binding.statCar.text          = "${CLASS_EMOJI[CLASS_CAR]} Car/Return: ${fmt(CLASS_CAR)}"
        binding.statFallenPins.text   = "${CLASS_EMOJI[CLASS_FALLEN]} Fallen Pins: ${fmt(CLASS_FALLEN)}"
        binding.statStandingPins.text = "${CLASS_EMOJI[CLASS_STANDING]} Standing Pins: ${fmt(CLASS_STANDING)}"
        binding.statCar.visibility     = View.VISIBLE
        binding.statusText.text        = "AI Ready"
        val st = detections.count { it.classId == CLASS_STANDING }
        val fl = detections.count { it.classId == CLASS_FALLEN }
        binding.hudStandingFallen.text = "Standing: $st · Fallen: $fl · Score: ${fallOrderCounter.coerceAtMost(10)}/10"
        binding.textStanding.text = "$st"
        binding.textFallen.text   = "$fl"
        binding.hudImpact.visibility   = if (impactDetected) View.VISIBLE else View.GONE
    }

    private fun updateScoreCard() {
        val fallen   = pinTracker.values.count { it.fallOrder != null }.coerceAtMost(10)
        val standing = pinTracker.values.count { it.state == CLASS_STANDING }
        val seq      = pinTracker.values.filter  { it.fallOrder != null }
            .sortedBy { it.fallOrder }.joinToString(" → ") { "#${it.fallOrder}" }
        binding.textScore.text    = "$fallen/10"
        binding.textStanding.text = "${pinTracker.values.count { it.state == CLASS_STANDING }}"
        binding.textFallen.text   = "${pinTracker.values.count { it.fallOrder != null }}"
        binding.textPinSummary.text = "Standing: $standing | Fallen: ${pinTracker.values.count { it.fallOrder != null }}"
        binding.textFallOrder.text  = if (seq.isNotEmpty()) "Fall order: $seq" else "No fall sequence detected yet"
    }

    // ── Inference ─────────────────────────────────────────────────────────────

    private fun runInference(interpreter: Interpreter, srcBitmap: Bitmap): List<Detection> {
        val scaled = Bitmap.createScaledBitmap(srcBitmap, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, true)
        val inputBuffer = ByteBuffer.allocateDirect(1 * MODEL_INPUT_SIZE * MODEL_INPUT_SIZE * 3 * 4)
            .apply { order(ByteOrder.nativeOrder()) }
        val pixels = IntArray(MODEL_INPUT_SIZE * MODEL_INPUT_SIZE)
        scaled.getPixels(pixels, 0, MODEL_INPUT_SIZE, 0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE)
        for (px in pixels) {
            inputBuffer.putFloat(((px shr 16) and 0xFF) / 255f)
            inputBuffer.putFloat(((px shr  8) and 0xFF) / 255f)
            inputBuffer.putFloat(( px         and 0xFF) / 255f)
        }
        inputBuffer.rewind()

        // Model output: [1, 8, 3549] → 4 coords + 4 class scores (no separate objectness)
        val rawOutput = Array(1) { Array(8) { FloatArray(3549) } }
        interpreter.run(inputBuffer, rawOutput)
        val raw = rawOutput[0]

        val candidates = mutableListOf<Detection>()
        for (a in 0 until NUM_ANCHORS) {
            var bestCls = 0; var bestProb = 0f
            for (c in 0 until NUM_CLASSES) {
                val p = raw[4 + c][a]
                if (p > bestProb) { bestProb = p; bestCls = c }
            }
            if (bestProb < CONF_THRESHOLD) continue
            val cx = raw[0][a]; val cy = raw[1][a]; val w = raw[2][a]; val h = raw[3][a]
            candidates.add(Detection(bestCls, bestProb, RectF(
                (cx - w/2f).coerceIn(0f, 1f), (cy - h/2f).coerceIn(0f, 1f),
                (cx + w/2f).coerceIn(0f, 1f), (cy + h/2f).coerceIn(0f, 1f)
            )))
        }
        return nms(candidates)
    }

    private fun nms(detections: List<Detection>): List<Detection> {
        val result = mutableListOf<Detection>()
        for ((_, group) in detections.groupBy { it.classId }) {
            val sorted = group.sortedByDescending { it.confidence }.toMutableList()
            while (sorted.isNotEmpty()) {
                val best = sorted.removeAt(0); result.add(best)
                sorted.removeAll { iou(best.rect, it.rect) > NMS_IOU_THRESHOLD }
            }
        }
        return result
    }

    private fun iou(a: RectF, b: RectF): Float {
        val inter = maxOf(0f, minOf(a.right, b.right) - maxOf(a.left, b.left)) *
                maxOf(0f, minOf(a.bottom, b.bottom) - maxOf(a.top, b.top))
        if (inter == 0f) return 0f
        return inter / ((a.right-a.left)*(a.bottom-a.top) + (b.right-b.left)*(b.bottom-b.top) - inter)
    }

    // ── Drawing ───────────────────────────────────────────────────────────────

    private fun drawDetections(src: Bitmap, detections: List<Detection>): Bitmap {
        val result = src.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(result)
        val W = result.width.toFloat(); val H = result.height.toFloat()
        val strokeW = (W * 0.004f).coerceAtLeast(2f)
        val textSz  = (W * 0.032f).coerceAtLeast(24f)

        val boxPaint = Paint().apply { style = Paint.Style.STROKE; strokeWidth = strokeW; isAntiAlias = true }
        val bgPaint  = Paint().apply { style = Paint.Style.FILL; isAntiAlias = true }
        val txtPaint = Paint().apply { color = Color.WHITE; textSize = textSz; typeface = Typeface.DEFAULT_BOLD; isAntiAlias = true }

        if (carPath.size > 1) {
            val pp = Paint().apply { color = Color.YELLOW; style = Paint.Style.STROKE; strokeWidth = 4f; isAntiAlias = true }
            for (i in 1 until carPath.size)
                canvas.drawLine(carPath[i-1].first*W, carPath[i-1].second*H, carPath[i].first*W, carPath[i].second*H, pp)
        }

        for (det in detections) {
            val color = CLASS_COLORS[det.classId.coerceIn(0, CLASS_COLORS.size-1)]
            boxPaint.color = color
            val x1=det.rect.left*W; val y1=det.rect.top*H; val x2=det.rect.right*W; val y2=det.rect.bottom*H
            canvas.drawRect(x1, y1, x2, y2, boxPaint)
            val label = "${CLASS_NAMES.getOrElse(det.classId){"cls${det.classId}"}} ${(det.confidence*100).toInt()}%"
            val tw = txtPaint.measureText(label)+8f; val th = txtPaint.textSize+6f
            val lt = if (y1 > th) y1-th else y2
            bgPaint.color = color
            canvas.drawRoundRect(x1, lt, x1+tw, lt+th, 4f, 4f, bgPaint)
            canvas.drawText(label, x1+4f, lt+th-4f, txtPaint)
        }

        val numPaint    = Paint().apply { color = Color.CYAN; textSize=(W*0.04f).coerceAtLeast(28f); typeface=Typeface.DEFAULT_BOLD; isAntiAlias=true }
        val circlePaint = Paint().apply { color=Color.argb(180,0,0,0); style=Paint.Style.FILL }
        for ((_, track) in pinTracker) {
            val fo = track.fallOrder ?: continue
            val px = track.center.first*W; val py=(track.center.second*H-30f).coerceAtLeast(30f)
            canvas.drawCircle(px, py-numPaint.textSize/2, numPaint.textSize*0.75f, circlePaint)
            canvas.drawText("#$fo", px-numPaint.measureText("#$fo")/2f, py, numPaint)
        }

        val hudBg = Paint().apply { color=Color.argb(160,0,0,0); style=Paint.Style.FILL }
        canvas.drawRect(0f, 0f, W, textSz*3.5f, hudBg)
        val hudTxt = Paint().apply { color=Color.WHITE; textSize=textSz*0.85f; typeface=Typeface.DEFAULT_BOLD; isAntiAlias=true }
        val st = detections.count { it.classId==CLASS_STANDING }
        val fl = detections.count { it.classId==CLASS_FALLEN }
        canvas.drawText("Standing: $st  Fallen: $fl", 16f, textSz, hudTxt)
        canvas.drawText("Score: ${fallOrderCounter.coerceAtMost(10)}/10  Pins fell: $fallOrderCounter", 16f, textSz*2.1f, hudTxt)
        if (impactDetected) {
            hudTxt.color = Color.parseColor("#FFD700")
            canvas.drawText("⚡ IMPACT", W-hudTxt.measureText("⚡ IMPACT")-16f, textSz, hudTxt)
        }
        return result
    }
    private fun saveAnnotatedVideoToGallery() {
        if (frameResults.isEmpty()) {
            Toast.makeText(requireContext(), "No frames to save", Toast.LENGTH_SHORT).show()
            return
        }
        binding.statusText.text = "💾 Saving video to gallery…"
        binding.btnSaveVideo.isEnabled = false

        CoroutineScope(Dispatchers.IO).launch {
            try {
                val width  = frameResults[0].first.width
                val height = frameResults[0].first.height
                val fps    = (1000L / FRAME_DELAY_MS).toInt().coerceAtLeast(1)

                val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, width, height).apply {
                    setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
                    setInteger(MediaFormat.KEY_BIT_RATE, 4_000_000)
                    setInteger(MediaFormat.KEY_FRAME_RATE, fps)
                    setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
                }

                val fileName = "bowling_analysis_${System.currentTimeMillis()}.mp4"

                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    // Android 10+ — write directly via MediaStore
                    val contentValues = ContentValues().apply {
                        put(MediaStore.Video.Media.DISPLAY_NAME, fileName)
                        put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                        put(MediaStore.Video.Media.RELATIVE_PATH, Environment.DIRECTORY_MOVIES + "/BowlingAI")
                        put(MediaStore.Video.Media.IS_PENDING, 1)
                    }
                    val resolver = requireContext().contentResolver
                    val uri      = resolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, contentValues)!!
                    val pfd      = resolver.openFileDescriptor(uri, "w")!!

                    val muxer = MediaMuxer(pfd.fileDescriptor, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
                    encodeFrames(muxer, format, fps)

                    contentValues.clear()
                    contentValues.put(MediaStore.Video.Media.IS_PENDING, 0)
                    resolver.update(uri, contentValues, null, null)
                    pfd.close()

                } else {
                    // Android 9 and below — write to external storage then scan
                    val dir = File(
                        Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_MOVIES),
                        "BowlingAI"
                    ).also { it.mkdirs() }
                    val outputFile = File(dir, fileName)

                    val muxer = MediaMuxer(outputFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
                    encodeFrames(muxer, format, fps)

                    MediaScannerConnection.scanFile(
                        requireContext(), arrayOf(outputFile.absolutePath), arrayOf("video/mp4"), null
                    )
                }

                mainHandler.post {
                    binding.statusText.text = "✅ Video saved to gallery!"
                    binding.btnSaveVideo.isEnabled = true
                    Toast.makeText(requireContext(), "Saved to Movies/BowlingAI", Toast.LENGTH_LONG).show()
                }

            } catch (e: Exception) {
                mainHandler.post {
                    binding.statusText.text = "❌ Save failed: ${e.message}"
                    binding.btnSaveVideo.isEnabled = true
                }
            }
        }
    }

    private fun encodeFrames(muxer: MediaMuxer, format: MediaFormat, fps: Int) {
        val codec   = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
        codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
        val surface = codec.createInputSurface()
        codec.start()

        val bufferInfo      = MediaCodec.BufferInfo()
        var trackIndex      = -1
        var muxerStarted    = false
        val frameDurationUs = 1_000_000L / fps
        var frameCount      = 0L

        fun drainEncoder(endOfStream: Boolean) {
            if (endOfStream) codec.signalEndOfInputStream()
            loop@ while (true) {
                val outIdx = codec.dequeueOutputBuffer(bufferInfo, 10_000L)
                when (outIdx) {
                    MediaCodec.INFO_TRY_AGAIN_LATER -> {
                        if (!endOfStream) break@loop else continue@loop
                    }
                    MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        trackIndex = muxer.addTrack(codec.outputFormat)
                        muxer.start()
                        muxerStarted = true
                    }
                    else -> {
                        if (outIdx < 0) break@loop

                        val isCodecConfig = bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0
                        val isEos         = bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0

                        if (!isCodecConfig && muxerStarted && bufferInfo.size > 0) {
                            // Always set PTS manually — never trust the encoder's PTS here
                            bufferInfo.presentationTimeUs = frameCount * frameDurationUs
                            muxer.writeSampleData(
                                trackIndex,
                                codec.getOutputBuffer(outIdx)!!,
                                bufferInfo
                            )
                            frameCount++
                        }

                        codec.releaseOutputBuffer(outIdx, false)
                        if (isEos) break@loop
                    }
                }
            }
        }

        for ((bitmap, _) in frameResults) {
            val canvas = surface.lockCanvas(null)
            canvas.drawBitmap(bitmap, 0f, 0f, null)
            surface.unlockCanvasAndPost(canvas)
            drainEncoder(false)
        }

        drainEncoder(true)
        muxer.stop()
        muxer.release()
        codec.stop()
        codec.release()
        surface.release()
    }
}