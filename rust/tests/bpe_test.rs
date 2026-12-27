use bpe_tokenizer::ByteBpeTokenizer;

const CORPUS: &[&str] = &[
    "hello world, hello llm stack!",
    "the quick brown fox jumps over the lazy dog",
    "低秩适配与大语言模型从零构建：分词器、Transformer、FlashAttention、DDP、Scaling Law、数据清洗、GRPO、评测",
    "emoji test 😀🚀✨ and mixed 中文 English 123",
    "low lower lowest new newer newest",
];

fn trained(vocab_size: usize) -> ByteBpeTokenizer {
    let mut tok = ByteBpeTokenizer::new(&["<BOS>", "<EOS>", "<PAD>"]);
    tok.train(CORPUS, vocab_size);
    tok
}

#[test]
fn train_roundtrip_all_corpus_texts() {
    let tok = trained(340);
    assert!(tok.vocab_size() > 259, "expected some merges to happen");
    assert!(tok.num_merges() > 0);
    for text in CORPUS {
        let ids = tok.encode(text, false, false);
        assert!(!ids.is_empty());
        assert!(ids.iter().all(|&i| (i as usize) < tok.vocab_size()));
        assert_eq!(tok.decode(&ids), *text, "roundtrip failed for {text}");
    }
}

#[test]
fn merges_reduce_token_count() {
    let tok = trained(340);
    let text = "hello world, hello llm stack!";
    let ids = tok.encode(text, false, false);
    assert!(ids.len() < text.len(), "BPE should compress repeated bytes");
}

#[test]
fn special_tokens_have_fixed_ids_and_are_not_merged() {
    let tok = trained(340);
    assert_eq!(tok.bos_id(), Some(256));
    assert_eq!(tok.eos_id(), Some(257));
    assert_eq!(tok.pad_id(), Some(258));

    let ids = tok.encode("<BOS> hi <EOS>", false, false);
    assert_eq!(ids[0], 256);
    assert!(ids.contains(&257));
    assert_eq!(tok.decode(&[256, 258, 257]), "<BOS><PAD><EOS>");

    // 合并产生的新 id 一定 >= n_base_tokens，说明特殊 token 没有参与合并
    let mut seen_new_ids: Vec<u32> = Vec::new();
    for text in CORPUS {
        for id in tok.encode(text, false, false) {
            if id >= tok.n_base_tokens() {
                seen_new_ids.push(id);
            }
        }
    }
    assert!(!seen_new_ids.is_empty());
    assert!(seen_new_ids.iter().all(|&i| i >= 259));
}

#[test]
fn add_bos_eos_flags() {
    let tok = trained(300);
    let ids = tok.encode("hi", true, true);
    assert_eq!(ids.first(), Some(&256));
    assert_eq!(ids.last(), Some(&257));
}

#[test]
fn binary_like_and_emoji_inputs_have_byte_fallback() {
    let tok = trained(300);
    let weird = "\u{1F600}\u{0000}\u{200B} binary \u{FFFD} text";
    let ids = tok.encode(weird, false, false);
    assert!(ids.iter().all(|&i| (i as usize) < tok.vocab_size()));
    assert_eq!(tok.decode(&ids), weird);

    // 非法 UTF-8 字节序列 decode 不 panic
    let decoded = tok.decode(&[0xFF, 0xFE, 0x80]);
    assert!(decoded.contains('\u{FFFD}'));
}

#[test]
fn empty_input_encodes_to_empty() {
    let tok = trained(300);
    assert!(tok.encode("", false, false).is_empty());
    assert_eq!(tok.decode(&[]), "");
}

#[test]
fn training_beyond_available_pairs_stops_gracefully() {
    let mut tok = ByteBpeTokenizer::new(&[]);
    tok.train(&["aaaa"], 2000);
    assert!(tok.vocab_size() < 2000);
    assert_eq!(tok.decode(&tok.encode("aaaa", false, false)), "aaaa");
}