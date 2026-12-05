package com.edgeasr.app

import org.json.JSONObject
import java.io.File

class WhisperTokenizer(modelDir: File) {
    private val idToToken: MutableMap<Int, String> = HashMap(52000)
    private val unicodeToByte: Map<Char, Byte> = buildUnicodeToByteMap()
    private val specialTokenIds: MutableSet<Int> = HashSet()

    init {
        val vocabJson = JSONObject(File(modelDir, "vocab.json").readText(Charsets.UTF_8))
        val keys = vocabJson.keys()
        while (keys.hasNext()) {
            val tok = keys.next()
            val id = vocabJson.getInt(tok)
            idToToken[id] = tok
        }

        val addedFile = File(modelDir, "added_tokens.json")
        if (addedFile.isFile) {
            val addedJson = JSONObject(addedFile.readText(Charsets.UTF_8))
            val aKeys = addedJson.keys()
            while (aKeys.hasNext()) {
                val tok = aKeys.next()
                val id = addedJson.getInt(tok)
                idToToken[id] = tok
                specialTokenIds.add(id)
            }
        }
    }

    fun decode(tokenIds: List<Int>, skipSpecialTokens: Boolean = true): String {
        val sb = StringBuilder()
        for (id in tokenIds) {
            if (skipSpecialTokens && (id >= 50256 || specialTokenIds.contains(id))) {
                continue
            }
            val tok = idToToken[id] ?: continue
            sb.append(tok)
        }
        val bpeText = sb.toString()
        val byteList = ArrayList<Byte>(bpeText.length)
        for (ch in bpeText) {
            val b = unicodeToByte[ch]
            if (b != null) {
                byteList.add(b)
            } else {
                for (utf8Byte in ch.toString().toByteArray(Charsets.UTF_8)) {
                    byteList.add(utf8Byte)
                }
            }
        }
        return String(byteList.toByteArray(), Charsets.UTF_8).trim()
    }

    private fun buildUnicodeToByteMap(): Map<Char, Byte> {
        val bs = ArrayList<Int>(256)
        for (b in 33..126) bs.add(b)
        for (b in 161..172) bs.add(b)
        for (b in 174..255) bs.add(b)

        val cs = ArrayList<Int>(bs)
        var n = 0
        for (b in 0..255) {
            if (!bs.contains(b)) {
                bs.add(b)
                cs.add(256 + n)
                n++
            }
        }
        val map = HashMap<Char, Byte>(256)
        for (i in bs.indices) {
            map[cs[i].toChar()] = bs[i].toByte()
        }
        return map
    }
}
