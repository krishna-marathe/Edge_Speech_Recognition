package com.edgeasr.app

import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.min

data class AudioData(
    val samples: FloatArray,
    val sampleRate: Int,
    val durationSec: Double
)

object WavReader {
    fun readWav(inputStream: InputStream, targetSampleRate: Int = 16000): AudioData {
        val bytes = inputStream.readBytes()
        if (bytes.size < 44) {
            throw IllegalArgumentException("Invalid WAV file: too small (${bytes.size} bytes)")
        }
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val riff = String(bytes, 0, 4, Charsets.US_ASCII)
        val wave = String(bytes, 8, 4, Charsets.US_ASCII)
        if (riff != "RIFF" || wave != "WAVE") {
            throw IllegalArgumentException("Unsupported audio format: expected RIFF/WAVE")
        }

        var pos = 12
        var audioFormat = 1
        var numChannels = 1
        var sampleRate = targetSampleRate
        var bitsPerSample = 16
        var dataOffset = -1
        var dataSize = 0

        while (pos + 8 <= bytes.size) {
            val chunkId = String(bytes, pos, 4, Charsets.US_ASCII)
            val chunkSize = buf.getInt(pos + 4)
            val chunkDataStart = pos + 8
            if (chunkId == "fmt ") {
                audioFormat = buf.getShort(chunkDataStart).toInt() and 0xFFFF
                numChannels = buf.getShort(chunkDataStart + 2).toInt() and 0xFFFF
                sampleRate = buf.getInt(chunkDataStart + 4)
                bitsPerSample = buf.getShort(chunkDataStart + 14).toInt() and 0xFFFF
            } else if (chunkId == "data") {
                dataOffset = chunkDataStart
                dataSize = min(chunkSize, bytes.size - chunkDataStart)
                break
            }
            pos = chunkDataStart + chunkSize + (chunkSize and 1)
        }

        if (dataOffset < 0 || dataSize <= 0) {
            throw IllegalArgumentException("WAV file missing data chunk")
        }

        val bytesPerSample = bitsPerSample / 8
        val frameCount = dataSize / (numChannels * bytesPerSample)
        val mono = FloatArray(frameCount)

        for (i in 0 until frameCount) {
            var sum = 0f
            for (ch in 0 until numChannels) {
                val offset = dataOffset + (i * numChannels + ch) * bytesPerSample
                val sampleVal = when {
                    audioFormat == 1 && bitsPerSample == 16 -> buf.getShort(offset) / 32768.0f
                    audioFormat == 3 && bitsPerSample == 32 -> buf.getFloat(offset)
                    else -> throw IllegalArgumentException(
                        "Unsupported WAV encoding: format=$audioFormat, bits=$bitsPerSample"
                    )
                }
                sum += sampleVal
            }
            mono[i] = sum / numChannels.toFloat()
        }

        val resampled = if (sampleRate != targetSampleRate) {
            resampleLinear(mono, sampleRate, targetSampleRate)
        } else {
            mono
        }
        val durationSec = resampled.size.toDouble() / targetSampleRate.toDouble()
        return AudioData(resampled, targetSampleRate, durationSec)
    }

    private fun resampleLinear(input: FloatArray, srcRate: Int, dstRate: Int): FloatArray {
        val outLen = ((input.size.toLong() * dstRate) / srcRate).toInt().coerceAtLeast(1)
        val out = FloatArray(outLen)
        val ratio = srcRate.toDouble() / dstRate.toDouble()
        for (i in 0 until outLen) {
            val srcPos = i * ratio
            val idx0 = srcPos.toInt().coerceIn(0, input.size - 1)
            val idx1 = (idx0 + 1).coerceIn(0, input.size - 1)
            val frac = (srcPos - idx0).toFloat()
            out[i] = input[idx0] * (1f - frac) + input[idx1] * frac
        }
        return out
    }
}
