package com.llmstack.tokenizer;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.charset.StandardCharsets;
import java.util.List;
import org.junit.jupiter.api.Test;

class ByteBpeTokenizerTest {

    private static final List<String> CORPUS = List.of(
            "hello world, hello llm stack!",
            "the quick brown fox jumps over the lazy dog",
            "大语言模型从零构建：分词器、Transformer、FlashAttention、DDP、Scaling Law、数据清洗、GRPO、评测",
            "emoji test 😀🚀✨ and mixed 中文 English 123",
            "low lower lowest new newer newest");

    private static ByteBpeTokenizer trained(int vocabSize) {
        return new ByteBpeTokenizer("<BOS>", "<EOS>", "<PAD>").train(CORPUS, vocabSize);
    }

    @Test
    void trainProducesMergesAndVocabulary() {
        ByteBpeTokenizer tok = trained(340);
        assertTrue(tok.vocabSize() > tok.nBaseTokens(), "expected at least a few merges");
        assertTrue(tok.numMerges() > 0);
        assertTrue(tok.vocabSize() <= 340);
    }

    @Test
    void roundtripAllCorpusTexts() {
        ByteBpeTokenizer tok = trained(340);
        for (String text : CORPUS) {
            List<Integer> ids = tok.encode(text, false, false);
            assertFalse(ids.isEmpty(), "encode should not be empty");
            for (int id : ids) {
                assertTrue(id >= 0 && id < tok.vocabSize(), "id out of range: " + id);
            }
            assertEquals(text, tok.decode(ids), "roundtrip failed for: " + text);
        }
    }

    @Test
    void mergesReduceTokenCount() {
        ByteBpeTokenizer tok = trained(340);
        String text = "hello world, hello llm stack!";
        int rawBytes = text.getBytes(StandardCharsets.UTF_8).length;
        assertTrue(tok.encode(text, false, false).size() < rawBytes);
    }

    @Test
    void specialTokensHaveFixedIdsAndAreNotMerged() {
        ByteBpeTokenizer tok = trained(340);
        assertEquals(256, tok.bosId());
        assertEquals(257, tok.eosId());
        assertEquals(258, tok.padId());

        List<Integer> ids = tok.encode("<BOS> hi <EOS>", false, false);
        assertEquals(256, ids.get(0));
        assertTrue(ids.contains(257));
        assertEquals("<BOS><PAD><EOS>", tok.decode(List.of(256, 258, 257)));

        for (String text : CORPUS) {
            for (int id : tok.encode(text, false, false)) {
                if (id >= tok.nBaseTokens()) {
                    assertTrue(id >= 259, "merged id must be >= nBaseTokens: " + id);
                }
            }
        }
    }

    @Test
    void addBosAndEosFlags() {
        ByteBpeTokenizer tok = trained(300);
        List<Integer> ids = tok.encode("hi", true, true);
        assertEquals(Integer.valueOf(256), ids.get(0));
        assertEquals(Integer.valueOf(257), ids.get(ids.size() - 1));
    }

    @Test
    void byteFallbackForEmojiAndControlChars() {
        ByteBpeTokenizer tok = trained(300);
        String weird = "😀\u0000\u200B binary text";
        List<Integer> ids = tok.encode(weird, false, false);
        for (int id : ids) {
            assertTrue(id >= 0 && id < tok.vocabSize());
        }
        assertEquals(weird, tok.decode(ids));
        // 非法 UTF-8 字节序列解码不抛异常，替换为 U+FFFD
        assertTrue(tok.decode(List.of(0xFF, 0xFE, 0x80)).contains("\uFFFD"));
    }

    @Test
    void emptyInputEncodesToEmpty() {
        ByteBpeTokenizer tok = trained(300);
        assertTrue(tok.encode("", false, false).isEmpty());
        assertEquals("", tok.decode(List.of()));
    }

    @Test
    void trainingStopsGracefullyWhenNoPairsLeft() {
        ByteBpeTokenizer tok = new ByteBpeTokenizer().train(List.of("aaaa"), 2000);
        assertTrue(tok.vocabSize() < 2000);
        String text = "aaaa";
        assertEquals(text, tok.decode(tok.encode(text, false, false)));
    }

    @Test
    void pretokenizeSplitsLeadingSpaceWithWord() {
        assertEquals(List.of("hello", " world"), ByteBpeTokenizer.pretokenize("hello world"));
    }
}