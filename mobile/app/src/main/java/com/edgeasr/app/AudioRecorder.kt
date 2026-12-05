package com.edgeasr.app

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import java.util.concurrent.atomic.AtomicBoolean

class AudioRecorder {
    companion object {
        const val SAMPLE_RATE = 16000
        const val MAX_SECONDS = 30
        const val MAX_SAMPLES = SAMPLE_RATE * MAX_SECONDS
    }

    private val isRecording = AtomicBoolean(false)
    private var workerThread: Thread? = null
    private val pcmLock = Object()
    private var recordedSamples = FloatArray(0)

    fun isActive(): Boolean = isRecording.get()

    @SuppressLint("MissingPermission")
    fun startRecording(
        onProgressSec: (Double) -> Unit,
        onAutoStopped: (AudioData) -> Unit,
        onError: (Exception) -> Unit
    ) {
        if (!isRecording.compareAndSet(false, true)) return

        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        ).coerceAtLeast(SAMPLE_RATE / 2)

        val recorder = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            minBuf * 2
        )

        if (recorder.state != AudioRecord.STATE_INITIALIZED) {
            isRecording.set(false)
            recorder.release()
            onError(IllegalStateException("AudioRecord failed to initialize"))
            return
        }

        workerThread = Thread {
            val shortBuf = ShortArray(1600) // 100 ms chunks
            val acc = ArrayList<Float>(SAMPLE_RATE * 10)
            try {
                recorder.startRecording()
                while (isRecording.get() && acc.size < MAX_SAMPLES) {
                    val read = recorder.read(shortBuf, 0, shortBuf.size)
                    if (read > 0) {
                        val remaining = MAX_SAMPLES - acc.size
                        val take = minOf(read, remaining)
                        for (i in 0 until take) {
                            acc.add(shortBuf[i] / 32768.0f)
                        }
                        onProgressSec(acc.size.toDouble() / SAMPLE_RATE.toDouble())
                    }
                }
                recorder.stop()
                val arr = FloatArray(acc.size) { acc[it] }
                synchronized(pcmLock) {
                    recordedSamples = arr
                }
                val wasAutoStopped = isRecording.compareAndSet(true, false)
                if (wasAutoStopped) {
                    onAutoStopped(AudioData(arr, SAMPLE_RATE, arr.size.toDouble() / SAMPLE_RATE.toDouble()))
                }
            } catch (e: Exception) {
                isRecording.set(false)
                onError(e)
            } finally {
                recorder.release()
            }
        }.apply { start() }
    }

    fun stopRecording(): AudioData? {
        if (!isRecording.compareAndSet(true, false)) {
            val arr = synchronized(pcmLock) { recordedSamples }
            return if (arr.isNotEmpty()) AudioData(arr, SAMPLE_RATE, arr.size.toDouble() / SAMPLE_RATE.toDouble()) else null
        }
        workerThread?.join(2000)
        val arr = synchronized(pcmLock) { recordedSamples }
        return if (arr.isNotEmpty()) AudioData(arr, SAMPLE_RATE, arr.size.toDouble() / SAMPLE_RATE.toDouble()) else null
    }
}
