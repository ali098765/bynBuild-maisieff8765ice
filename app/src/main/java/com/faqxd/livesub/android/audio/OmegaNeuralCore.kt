package com.faqxd.livesub.android.audio

import android.app.ActivityManager
import android.content.Context
import android.content.res.AssetManager
import android.util.Log
import com.k2fsa.sherpa.onnx.OfflineSpeechDenoiserDpdfNetModelConfig
import com.k2fsa.sherpa.onnx.OfflineSpeechDenoiserGtcrnModelConfig
import com.k2fsa.sherpa.onnx.OfflineSpeechDenoiserModelConfig
import com.k2fsa.sherpa.onnx.OnlineSpeechDenoiser
import com.k2fsa.sherpa.onnx.OnlineSpeechDenoiserConfig
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * LiveBuddy OMEGA NEURAL CORE AI.
 *
 * Streaming audio front-end:
 * - DPDFNet2 is preferred on high-memory multi-core phones; GTCRN is the
 *   ultra-light fallback for other devices and for devices that miss the
 *   measured real-time processing budget.
 * - A conservative adaptive level conditioner protects quiet input.
 * - Every input sample is retained in a short FIFO while the streaming
 *   enhancement model buffers its frames. If the model is unavailable or fails, raw conditioned
 *   audio is forwarded rather than silently discarded.
 *
 * GTCRN and DPDFNet2 are speech denoisers, not source-separation or transcription models.
 * It cannot guarantee recovery of speech fully masked by noise. A small raw
 * signal blend is retained to reduce damage to music and singing.
 */
internal class OmegaNeuralCore(
    context: Context?,
    sensitivity: Int,
) {
    private val adaptiveGain = Pcm16AdaptiveGain.forSensitivity(sensitivity)
    private val assets: AssetManager? = context?.assets
    private var denoiser: OnlineSpeechDenoiser? = null
    private var modelFailed = false
    private var activeModel = MODEL_NONE
    private var slowDpdfNetRuns = 0
    private val originalPending = FloatFifo()

    data class AudioState(
        val rms: Double,
        val peak: Double,
        val likelyActiveAudio: Boolean,
        val clippingRisk: Boolean,
        val neuralEnhancementActive: Boolean,
    )

    @Volatile
    var lastAudioState: AudioState = AudioState(0.0, 0.0, false, false, false)
        private set

    init {
        if (assets != null) {
            val preferDpdfNet = isHighPerformanceDevice(context)
            denoiser = if (preferDpdfNet) createDpdfNet() else null
            if (denoiser != null) {
                activeModel = MODEL_DPDFNET
                Log.i(TAG, "OMEGA selected DPDFNet2 streaming enhancement for this device")
            } else {
                denoiser = createGtcrn()
                if (denoiser != null) {
                    activeModel = MODEL_GTCRN
                    Log.i(TAG, "OMEGA selected lightweight GTCRN streaming enhancement")
                }
            }
            if (denoiser == null) {
                modelFailed = true
                Log.w(TAG, "No neural model could be initialized; safe PCM pass-through enabled")
            }
        } else {
            modelFailed = true
            Log.w(TAG, "No Android assets; neural enhancement pass-through mode")
        }
    }

    private fun createDpdfNet(): OnlineSpeechDenoiser? = try {
        val config = OfflineSpeechDenoiserModelConfig(
            dpdfnet = OfflineSpeechDenoiserDpdfNetModelConfig(model = DPDFNET2_ASSET),
            numThreads = 2,
            debug = false,
            provider = "cpu",
        )
        OnlineSpeechDenoiser(assets, OnlineSpeechDenoiserConfig(model = config))
    } catch (e: Throwable) {
        Log.w(TAG, "DPDFNet2 unavailable; trying GTCRN", e)
        null
    }

    private fun createGtcrn(): OnlineSpeechDenoiser? = try {
        val config = OfflineSpeechDenoiserModelConfig(
            gtcrn = OfflineSpeechDenoiserGtcrnModelConfig(model = GTCRN_ASSET),
            numThreads = 1,
            debug = false,
            provider = "cpu",
        )
        OnlineSpeechDenoiser(assets, OnlineSpeechDenoiserConfig(model = config))
    } catch (e: Throwable) {
        Log.w(TAG, "GTCRN unavailable", e)
        null
    }

    private fun isHighPerformanceDevice(context: Context?): Boolean {
        if (context == null) return false
        val manager = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
            ?: return false
        val memory = ActivityManager.MemoryInfo().also(manager::getMemoryInfo)
        return Runtime.getRuntime().availableProcessors() >= 8 &&
            memory.totalMem >= HIGH_MEMORY_DEVICE_BYTES
    }

    /** Returns zero or more time-ordered PCM16 chunks. */
    @Synchronized
    fun process(pcm16: ByteArray): List<ByteArray> {
        if (pcm16.size < 2) return emptyList()
        val conditioned = adaptiveGain.process(pcm16)
        val input = pcm16ToFloat(conditioned)
        val rmsAndPeak = measure(input)

        val output = ArrayList<ByteArray>(2)
        // DPDFNet2 is the quality path. If its real-time processing cost is
        // consistently too high for the incoming audio cadence, drain it and
        // move to the much lighter GTCRN path before processing this frame.
        if (activeModel == MODEL_DPDFNET && slowDpdfNetRuns >= MAX_SLOW_RUNS) {
            output += switchToGtcrn()
        }

        val model = denoiser
        val activeModelNow = model != null && !modelFailed
        lastAudioState = AudioState(
            rms = rmsAndPeak.first,
            peak = rmsAndPeak.second,
            likelyActiveAudio = rmsAndPeak.first >= 0.0015,
            clippingRisk = rmsAndPeak.second >= 0.97,
            neuralEnhancementActive = activeModelNow,
        )
        if (model == null || modelFailed) {
            output += conditioned
            return output
        }

        return try {
            originalPending.add(input)
            val startedAt = System.nanoTime()
            val enhanced = model.run(input, INPUT_RATE).samples
            val elapsedNs = System.nanoTime() - startedAt
            if (activeModel == MODEL_DPDFNET) {
                val audioBudgetNs = (input.size.toLong() * 1_000_000_000L / INPUT_RATE)
                    .coerceAtLeast(MIN_FRAME_BUDGET_NS)
                if (elapsedNs.toDouble() > audioBudgetNs.toDouble() * MAX_REALTIME_FACTOR) slowDpdfNetRuns++
                else slowDpdfNetRuns = 0
            }

            if (enhanced.isNotEmpty()) {
                if (enhanced.size > originalPending.size) {
                    throw IllegalStateException("Neural output exceeded buffered input")
                }
                val originals = originalPending.take(enhanced.size)
                output += floatToPcm16(blendForMusicPreservation(enhanced, originals))
            }
            output
        } catch (e: Throwable) {
            Log.w(TAG, "OMEGA inference failed; switching to safe PCM", e)
            modelFailed = true
            try { denoiser?.release() } catch (_: Throwable) {}
            denoiser = null
            activeModel = MODEL_NONE
            val pending = originalPending.takeAll()
            if (pending.isNotEmpty()) output += floatToPcm16(pending)
            else output += conditioned
            output
        }
    }

    /** Drain a slow DPDFNet2 stream and switch to lightweight GTCRN. */
    private fun switchToGtcrn(): List<ByteArray> {
        val output = ArrayList<ByteArray>(2)
        try {
            val tail = denoiser?.flush()?.samples ?: floatArrayOf()
            if (tail.isNotEmpty() && tail.size <= originalPending.size) {
                val originals = originalPending.take(tail.size)
                output += floatToPcm16(blendForMusicPreservation(tail, originals))
            }
        } catch (e: Throwable) {
            Log.w(TAG, "DPDFNet2 flush failed during adaptive switch", e)
        }
        val remaining = originalPending.takeAll()
        if (remaining.isNotEmpty()) output += floatToPcm16(remaining)
        try { denoiser?.release() } catch (_: Throwable) {}
        denoiser = createGtcrn()
        activeModel = if (denoiser != null) MODEL_GTCRN else MODEL_NONE
        modelFailed = denoiser == null
        slowDpdfNetRuns = 0
        Log.i(TAG, "OMEGA adaptive model switch complete: $activeModel")
        return output
    }

    @Synchronized
    fun flush(): List<ByteArray> {
        val model = denoiser ?: return emptyList()
        if (modelFailed) return emptyList()
        return try {
            val tail = model.flush().samples
            val out = ArrayList<ByteArray>(2)
            if (tail.isNotEmpty() && tail.size <= originalPending.size) {
                val originals = originalPending.take(tail.size)
                out += floatToPcm16(blendForMusicPreservation(tail, originals))
            }
            val remainder = originalPending.takeAll()
            if (remainder.isNotEmpty()) out += floatToPcm16(remainder)
            out
        } catch (e: Throwable) {
            Log.w(TAG, "OMEGA flush failed; forwarding buffered original audio", e)
            val remainder = originalPending.takeAll()
            if (remainder.isEmpty()) emptyList() else listOf(floatToPcm16(remainder))
        }
    }

    @Synchronized
    fun reset() {
        try { denoiser?.reset() } catch (_: Exception) {}
        originalPending.clear()
        slowDpdfNetRuns = 0
        adaptiveGain.reset()
        lastAudioState = AudioState(0.0, 0.0, false, false, denoiser != null && !modelFailed)
    }

    @Synchronized
    fun release() {
        try { denoiser?.release() } catch (_: Exception) {}
        denoiser = null
        activeModel = MODEL_NONE
        originalPending.clear()
    }

    private fun blendForMusicPreservation(enhanced: FloatArray, original: FloatArray): FloatArray {
        return FloatArray(enhanced.size) { i ->
            // Keep some original programme audio so singing/music harmonics
            // are less likely to be removed by a speech-focused denoiser.
            (enhanced[i] * ENHANCED_MIX + original[i] * ORIGINAL_MIX).coerceIn(-1f, 1f)
        }
    }

    private fun pcm16ToFloat(bytes: ByteArray): FloatArray {
        val shorts = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        return FloatArray(shorts.remaining()) { i -> shorts.get(i) / 32768f }
    }

    private fun floatToPcm16(samples: FloatArray): ByteArray {
        val bytes = ByteArray(samples.size * 2)
        val out = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        for (sample in samples) {
            out.put((sample.coerceIn(-1f, 1f) * 32767f).toInt().toShort())
        }
        return bytes
    }

    private fun measure(samples: FloatArray): Pair<Double, Double> {
        if (samples.isEmpty()) return 0.0 to 0.0
        var squares = 0.0
        var peak = 0.0
        for (sample in samples) {
            val value = sample.toDouble()
            squares += value * value
            peak = maxOf(peak, abs(value))
        }
        return sqrt(squares / samples.size) to peak
    }

    /** Small primitive FIFO avoids allocating boxed Float objects per sample. */
    private class FloatFifo {
        private var data = FloatArray(4096)
        private var count = 0
        val size: Int get() = count

        fun add(values: FloatArray) {
            if (values.isEmpty()) return
            ensure(count + values.size)
            System.arraycopy(values, 0, data, count, values.size)
            count += values.size
        }

        fun take(count: Int): FloatArray {
            val n = count.coerceIn(0, this.count)
            val out = data.copyOfRange(0, n)
            if (n > 0) {
                System.arraycopy(data, n, data, 0, this.count - n)
                this.count -= n
            }
            return out
        }

        fun takeAll(): FloatArray = take(this.count)
        fun clear() { count = 0 }

        private fun ensure(required: Int) {
            if (required > data.size) data = data.copyOf(maxOf(required, data.size * 2))
        }
    }

    companion object {
        private const val TAG = "OmegaNeuralCore"
        private const val INPUT_RATE = 16000
        private const val GTCRN_ASSET = "gtcrn_simple.onnx"
        private const val DPDFNET2_ASSET = "dpdfnet2.onnx"
        private const val MODEL_NONE = "none"
        private const val MODEL_GTCRN = "GTCRN"
        private const val MODEL_DPDFNET = "DPDFNet2"
        private const val HIGH_MEMORY_DEVICE_BYTES = 6L * 1024L * 1024L * 1024L
        private const val MIN_FRAME_BUDGET_NS = 20_000_000L
        private const val MAX_REALTIME_FACTOR = 1.5
        private const val MAX_SLOW_RUNS = 3
        private const val ENHANCED_MIX = 0.80f
        private const val ORIGINAL_MIX = 0.20f
    }
}
