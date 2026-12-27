package com.llmstack.tokenizer;

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Byte-level BPE tokenizer implemented from scratch in Java (no third-party dependencies).
 *
 * <p>与 python/llm_stack/tokenizer.py、rust/src/lib.rs 同构：
 * <ul>
 *   <li>词表布局：0..255 单字节，256..256+S-1 特殊 token（&lt;BOS&gt;/&lt;EOS&gt;/&lt;PAD&gt;），其后为 BPE 合并产生的新 token</li>
 *   <li>预分词：GPT-2 风格正则（字母/数字/符号/空白分块，单前导空格可附着到后续词）</li>
 *   <li>训练：统计相邻 pair 频率，迭代合并最高频 pair（并列时取 pair 字典序较小者）</li>
 *   <li>字节级回退：任何 UTF-8 文本（CJK、emoji、控制字符、非法字节）都能编码/解码，不产生 unknown token</li>
 * </ul>
 */
public final class ByteBpeTokenizer {

    public static final int BASE_VOCAB_SIZE = 256;

    private static final Pattern PRETOKENIZE = Pattern.compile(
            "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+");

    private record Segment(String text, boolean special) {}

    private final List<String> specialTokens = new ArrayList<>();
    /** id -> 原始字节（与 Python 的 vocab: dict[int, bytes] 对应） */
    private final List<byte[]> vocab = new ArrayList<>();
    /** pair -> {rank, newId} */
    private final Map<Long, int[]> merges = new HashMap<>();

    public ByteBpeTokenizer(String... specials) {
        for (int b = 0; b < BASE_VOCAB_SIZE; b++) {
            vocab.add(new byte[] {(byte) b});
        }
        for (String s : specials) {
            specialTokens.add(s);
            vocab.add(s.getBytes(StandardCharsets.UTF_8));
        }
    }

    private static long pairKey(int a, int b) {
        return (((long) a) << 32) | (b & 0xFFFFFFFFL);
    }

    public int nBaseTokens() {
        return BASE_VOCAB_SIZE + specialTokens.size();
    }

    public int vocabSize() {
        return vocab.size();
    }

    public int numMerges() {
        return merges.size();
    }

    /** 特殊 token 的固定 id；不存在时返回 -1。 */
    public int specialId(String token) {
        int idx = specialTokens.indexOf(token);
        return idx < 0 ? -1 : BASE_VOCAB_SIZE + idx;
    }

    public int bosId() {
        return specialId("<BOS>");
    }

    public int eosId() {
        return specialId("<EOS>");
    }

    public int padId() {
        return specialId("<PAD>");
    }

    /** 在给定语料上训练 BPE 合并，直到词表达到 targetVocabSize（或无可合并 pair）。 */
    public ByteBpeTokenizer train(List<String> texts, int targetVocabSize) {
        Map<String, Integer> freqs = new LinkedHashMap<>();
        for (String text : texts) {
            for (String piece : pretokenize(text)) {
                freqs.merge(piece, 1, Integer::sum);
            }
        }
        Map<String, int[]> words = new LinkedHashMap<>();
        for (String piece : freqs.keySet()) {
            words.put(piece, toByteIds(piece));
        }

        while (vocab.size() < targetVocabSize) {
            Map<Long, Long> pairCounts = new HashMap<>();
            for (Map.Entry<String, int[]> entry : words.entrySet()) {
                int[] w = entry.getValue();
                long freq = freqs.get(entry.getKey());
                for (int i = 0; i + 1 < w.length; i++) {
                    pairCounts.merge(pairKey(w[i], w[i + 1]), freq, Long::sum);
                }
            }
            if (pairCounts.isEmpty()) {
                break;
            }
            long bestKey = 0L;
            long bestCount = -1L;
            for (Map.Entry<Long, Long> entry : pairCounts.entrySet()) {
                long count = entry.getValue();
                if (count > bestCount || (count == bestCount && entry.getKey() < bestKey)) {
                    bestCount = count;
                    bestKey = entry.getKey();
                }
            }
            if (bestCount < 2L) {
                break;
            }
            int a = (int) (bestKey >>> 32);
            int b = (int) (bestKey & 0xFFFFFFFFL);
            int newId = vocab.size();
            byte[] ba = vocab.get(a);
            byte[] bb = vocab.get(b);
            byte[] mergedBytes = new byte[ba.length + bb.length];
            System.arraycopy(ba, 0, mergedBytes, 0, ba.length);
            System.arraycopy(bb, 0, mergedBytes, ba.length, bb.length);
            vocab.add(mergedBytes);
            merges.put(bestKey, new int[] {merges.size(), newId});

            Map<String, int[]> nextWords = new LinkedHashMap<>();
            for (Map.Entry<String, int[]> entry : words.entrySet()) {
                nextWords.put(entry.getKey(), mergeWord(entry.getValue(), a, b, newId));
            }
            words = nextWords;
        }
        return this;
    }

    /** 编码为 token id 序列；addBos/addEos 在首尾追加特殊 token。 */
    public List<Integer> encode(String text, boolean addBos, boolean addEos) {
        List<Integer> ids = new ArrayList<>();
        for (Segment seg : splitSpecials(text)) {
            if (seg.special()) {
                int id = specialId(seg.text());
                if (id >= 0) {
                    ids.add(id);
                }
                continue;
            }
            for (String piece : pretokenize(seg.text())) {
                ids.addAll(encodePiece(piece));
            }
        }
        if (addBos && bosId() >= 0) {
            ids.add(0, bosId());
        }
        if (addEos && eosId() >= 0) {
            ids.add(eosId());
        }
        return ids;
    }

    /** 解码 token id 序列；未知 id 跳过，非法 UTF-8 用 U+FFFD 替换（与 Python errors="replace" 一致）。 */
    public String decode(List<Integer> ids) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        for (int id : ids) {
            if (id >= 0 && id < vocab.size()) {
                byte[] tok = vocab.get(id);
                out.write(tok, 0, tok.length);
            }
        }
        return out.toString(StandardCharsets.UTF_8);
    }

    /** 近似 GPT-2 的预分词（Java 正则支持 \p{L}/\p{N} 与负向前瞻）。 */
    public static List<String> pretokenize(String text) {
        List<String> out = new ArrayList<>();
        Matcher matcher = PRETOKENIZE.matcher(text);
        while (matcher.find()) {
            out.add(matcher.group());
        }
        return out;
    }

    private List<Segment> splitSpecials(String text) {
        List<Segment> out = new ArrayList<>();
        int pos = 0;
        int len = text.length();
        while (pos < len) {
            int bestIdx = -1;
            String bestTok = null;
            for (String s : specialTokens) {
                int idx = text.indexOf(s, pos);
                if (idx >= 0 && (bestIdx < 0 || idx < bestIdx)) {
                    bestIdx = idx;
                    bestTok = s;
                }
            }
            if (bestIdx < 0) {
                out.add(new Segment(text.substring(pos), false));
                break;
            }
            if (bestIdx > pos) {
                out.add(new Segment(text.substring(pos, bestIdx), false));
            }
            out.add(new Segment(bestTok, true));
            pos = bestIdx + bestTok.length();
        }
        return out;
    }

    private List<Integer> encodePiece(String piece) {
        int[] cur = toByteIds(piece);
        if (cur.length == 0) {
            return List.of();
        }
        while (cur.length >= 2) {
            int bestPos = -1;
            int bestRank = Integer.MAX_VALUE;
            int bestNewId = -1;
            for (int i = 0; i + 1 < cur.length; i++) {
                int[] hit = merges.get(pairKey(cur[i], cur[i + 1]));
                if (hit != null && hit[0] < bestRank) {
                    bestRank = hit[0];
                    bestPos = i;
                    bestNewId = hit[1];
                }
            }
            if (bestPos < 0) {
                break;
            }
            int[] next = new int[cur.length - 1];
            System.arraycopy(cur, 0, next, 0, bestPos);
            next[bestPos] = bestNewId;
            System.arraycopy(cur, bestPos + 2, next, bestPos + 1, cur.length - bestPos - 2);
            cur = next;
        }
        List<Integer> out = new ArrayList<>(cur.length);
        for (int id : cur) {
            out.add(id);
        }
        return out;
    }

    private static int[] toByteIds(String piece) {
        byte[] bytes = piece.getBytes(StandardCharsets.UTF_8);
        int[] ids = new int[bytes.length];
        for (int i = 0; i < bytes.length; i++) {
            ids[i] = bytes[i] & 0xFF;
        }
        return ids;
    }

    private static int[] mergeWord(int[] word, int a, int b, int newId) {
        int[] tmp = new int[word.length];
        int n = 0;
        int i = 0;
        while (i < word.length) {
            if (i + 1 < word.length && word[i] == a && word[i + 1] == b) {
                tmp[n++] = newId;
                i += 2;
            } else {
                tmp[n++] = word[i];
                i += 1;
            }
        }
        return Arrays.copyOf(tmp, n);
    }
}