package com.edgeasr.app

data class WerResult(
    val werPercent: Double,
    val substitutions: Int,
    val deletions: Int,
    val insertions: Int,
    val refWords: Int
)

object WerEvaluator {
    private val contractions = mapOf(
        "i'm" to "i am",
        "you're" to "you are",
        "he's" to "he is",
        "she's" to "she is",
        "it's" to "it is",
        "we're" to "we are",
        "they're" to "they are",
        "don't" to "do not",
        "doesn't" to "does not",
        "didn't" to "did not",
        "can't" to "cannot",
        "won't" to "will not",
        "isn't" to "is not",
        "aren't" to "are not",
        "wasn't" to "was not",
        "weren't" to "were not",
        "i've" to "i have",
        "i'll" to "i will",
        "that's" to "that is"
    )

    fun normalizeBasicEnglish(text: String): String {
        var s = text.lowercase()
        for ((k, v) in contractions) {
            s = s.replace(Regex("\\b${Regex.escape(k)}\\b"), v)
        }
        s = s.replace(Regex("[^a-z0-9\\s']"), " ")
        s = s.replace("'", "")
        return s.trim().replace(Regex("\\s+"), " ")
    }

    fun computeCorpusWer(refs: List<String>, hyps: List<String>): WerResult {
        var totalS = 0
        var totalD = 0
        var totalI = 0
        var totalRef = 0

        for (i in refs.indices) {
            val rWords = normalizeBasicEnglish(refs[i]).split(" ").filter { it.isNotEmpty() }
            val hWords = normalizeBasicEnglish(hyps[i]).split(" ").filter { it.isNotEmpty() }
            val (s, d, ins) = wordEditCounts(rWords, hWords)
            totalS += s
            totalD += d
            totalI += ins
            totalRef += rWords.size
        }

        val werPct = if (totalRef > 0) ((totalS + totalD + totalI).toDouble() / totalRef.toDouble()) * 100.0 else 0.0
        return WerResult(werPct, totalS, totalD, totalI, totalRef)
    }

    private fun wordEditCounts(ref: List<String>, hyp: List<String>): Triple<Int, Int, Int> {
        val n = ref.size
        val m = hyp.size
        val dp = Array(n + 1) { IntArray(m + 1) }
        val op = Array(n + 1) { IntArray(m + 1) } // 0=ok, 1=sub, 2=del, 3=ins

        for (i in 1..n) {
            dp[i][0] = i
            op[i][0] = 2
        }
        for (j in 1..m) {
            dp[0][j] = j
            op[0][j] = 3
        }

        for (i in 1..n) {
            for (j in 1..m) {
                if (ref[i - 1] == hyp[j - 1]) {
                    dp[i][j] = dp[i - 1][j - 1]
                    op[i][j] = 0
                } else {
                    val sub = dp[i - 1][j - 1] + 1
                    val del = dp[i - 1][j] + 1
                    val ins = dp[i][j - 1] + 1
                    when {
                        sub <= del && sub <= ins -> {
                            dp[i][j] = sub
                            op[i][j] = 1
                        }
                        del <= ins -> {
                            dp[i][j] = del
                            op[i][j] = 2
                        }
                        else -> {
                            dp[i][j] = ins
                            op[i][j] = 3
                        }
                    }
                }
            }
        }

        var i = n
        var j = m
        var s = 0
        var d = 0
        var ins = 0
        while (i > 0 || j > 0) {
            when (op[i][j]) {
                0 -> { i--; j-- }
                1 -> { s++; i--; j-- }
                2 -> { d++; i-- }
                3 -> { ins++; j-- }
            }
        }
        return Triple(s, d, ins)
    }
}
