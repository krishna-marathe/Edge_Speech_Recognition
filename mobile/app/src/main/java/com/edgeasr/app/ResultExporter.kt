package com.edgeasr.app

import android.content.Context
import android.os.Build
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone

object ResultExporter {
    fun getDeviceMetadata(): JSONObject {
        return JSONObject().apply {
            put("manufacturer", Build.MANUFACTURER)
            put("model", Build.MODEL)
            put("hardware", Build.HARDWARE)
            put("soc_model", if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MODEL else "unknown")
            put("android_release", Build.VERSION.RELEASE)
            put("sdk_int", Build.VERSION.SDK_INT)
            put("supported_abis", JSONArray(Build.SUPPORTED_ABIS.toList()))
        }
    }

    fun exportBenchmarkRun(
        context: Context,
        summaryJson: JSONObject,
        predictionsCsv: String,
        repsCsv: String,
        memoryCsv: String
    ): File {
        val ts = SimpleDateFormat("yyyyMMdd'T'HHmmss'Z'", Locale.US).apply {
            timeZone = TimeZone.getTimeZone("UTC")
        }.format(Date())
        val base = context.getExternalFilesDir(null) ?: context.filesDir
        val outDir = File(base, "results/$ts").apply { mkdirs() }

        File(outDir, "summary.json").writeText(summaryJson.toString(2), Charsets.UTF_8)
        if (predictionsCsv.isNotEmpty()) {
            File(outDir, "predictions.csv").writeText(predictionsCsv, Charsets.UTF_8)
        }
        if (repsCsv.isNotEmpty()) {
            File(outDir, "performance_reps.csv").writeText(repsCsv, Charsets.UTF_8)
        }
        if (memoryCsv.isNotEmpty()) {
            File(outDir, "memory_samples.csv").writeText(memoryCsv, Charsets.UTF_8)
        }
        return outDir
    }
}
