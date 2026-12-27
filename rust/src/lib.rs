//! Byte-level BPE tokenizer implemented from scratch with the Rust standard library only.
//!
//! 与 python/llm_stack/tokenizer.py 同构：
//!   1. 预分词（近似 GPT-2 规则）：字母串 / 数字串 / 空白串 / 标点串，单空格可附着到后续词
//!   2. 从 256 个字节基础 token 出发，统计相邻 pair 频率，迭代合并最高频 pair
//!   3. 特殊 token（<BOS>/<EOS>/<PAD>）固定 ID（256..），不参与合并
//!   4. 字节级回退：任何 UTF-8 文本（CJK、emoji、控制字符）都能无损编码/解码

use std::collections::HashMap;

pub const BASE_VOCAB_SIZE: u32 = 256;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ByteBpeTokenizer {
    special_tokens: Vec<String>,
    /// id -> token 的原始字节
    vocab: Vec<Vec<u8>>,
    /// (a, b) -> 合并后的新 id；插入顺序即 merge rank
    merges: HashMap<(u32, u32), (usize, u32)>,
    next_rank: usize,
}

impl ByteBpeTokenizer {
    /// 新建空分词器：256 个字节 token + 特殊 token 固定 ID。
    pub fn new(special_tokens: &[&str]) -> Self {
        let mut vocab: Vec<Vec<u8>> = (0u32..256).map(|b| vec![b as u8]).collect();
        for s in special_tokens {
            vocab.push(s.as_bytes().to_vec());
        }
        Self {
            special_tokens: special_tokens.iter().map(|s| s.to_string()).collect(),
            vocab,
            merges: HashMap::new(),
            next_rank: 0,
        }
    }

    pub fn n_base_tokens(&self) -> u32 {
        BASE_VOCAB_SIZE + self.special_tokens.len() as u32
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn num_merges(&self) -> usize {
        self.merges.len()
    }

    /// 特殊 token -> 固定 id。不存在时返回 None。
    pub fn special_id(&self, token: &str) -> Option<u32> {
        self.special_tokens
            .iter()
            .position(|t| t == token)
            .map(|i| BASE_VOCAB_SIZE + i as u32)
    }

    pub fn bos_id(&self) -> Option<u32> {
        self.special_id("<BOS>")
    }
    pub fn eos_id(&self) -> Option<u32> {
        self.special_id("<EOS>")
    }
    pub fn pad_id(&self) -> Option<u32> {
        self.special_id("<PAD>")
    }

    /// 在给定语料上训练 BPE 合并，直到词表达到 `vocab_size`（或无可合并 pair）。
    pub fn train(&mut self, texts: &[&str], vocab_size: usize) -> &mut Self {
        let mut word_freqs: HashMap<Vec<u32>, u32> = HashMap::new();
        for text in texts {
            for piece in pretokenize(text) {
                let ids: Vec<u32> = piece.bytes().map(|b| b as u32).collect();
                *word_freqs.entry(ids).or_insert(0) += 1;
            }
        }

        while self.vocab.len() < vocab_size {
            let mut pair_counts: HashMap<(u32, u32), u64> = HashMap::new();
            for (word, &freq) in &word_freqs {
                for win in word.windows(2) {
                    *pair_counts.entry((win[0], win[1])).or_insert(0) += freq as u64;
                }
            }
            if pair_counts.is_empty() {
                break;
            }
            // 频率最高优先；并列时取 (a, b) 字典序较小者，保证确定性
            let (&best_pair, &best_count) = pair_counts
                .iter()
                .max_by(|x, y| x.1.cmp(y.1).then_with(|| y.0.cmp(x.0)))
                .expect("non-empty");
            if best_count < 2 {
                break;
            }
            let new_id = self.vocab.len() as u32;
            let (a, b) = best_pair;
            let merged_bytes = [self.vocab[a as usize].as_slice(), self.vocab[b as usize].as_slice()].concat();
            self.vocab.push(merged_bytes);
            self.merges.insert(best_pair, (self.next_rank, new_id));
            self.next_rank += 1;

            let mut next_words: HashMap<Vec<u32>, u32> = HashMap::new();
            for (word, freq) in word_freqs {
                let merged = merge_word(&word, best_pair, new_id);
                *next_words.entry(merged).or_insert(0) += freq;
            }
            word_freqs = next_words;
        }
        self
    }

    fn encode_piece(&self, piece: &str) -> Vec<u32> {
        let mut ids: Vec<u32> = piece.bytes().map(|b| b as u32).collect();
        while ids.len() >= 2 {
            let mut best: Option<(usize, usize, u32)> = None; // (pos, rank, new_id)
            for i in 0..ids.len() - 1 {
                if let Some(&(rank, new_id)) = self.merges.get(&(ids[i], ids[i + 1])) {
                    if best.map_or(true, |(_, r, _)| rank < r) {
                        best = Some((i, rank, new_id));
                    }
                }
            }
            match best {
                Some((pos, _, new_id)) => {
                    ids.splice(pos..pos + 2, [new_id]);
                }
                None => break,
            }
        }
        ids
    }

    fn split_specials<'a>(&self, text: &'a str) -> Vec<(String, bool)> {
        let mut out: Vec<(String, bool)> = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // 找到最早出现的特殊 token
            let mut earliest: Option<(usize, &String)> = None;
            for s in &self.special_tokens {
                if let Some(pos) = rest.find(s.as_str()) {
                    if earliest.map_or(true, |(p, _)| pos < p) {
                        earliest = Some((pos, s));
                    }
                }
            }
            match earliest {
                Some((pos, s)) => {
                    if pos > 0 {
                        out.push((rest[..pos].to_string(), false));
                    }
                    out.push((s.clone(), true));
                    rest = &rest[pos + s.len()..];
                }
                None => {
                    out.push((rest.to_string(), false));
                    break;
                }
            }
        }
        out
    }

    /// 编码文本为 token id 序列。`add_bos`/`add_eos` 在首尾追加特殊 token。
    pub fn encode(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<u32> {
        let mut ids: Vec<u32> = Vec::new();
        for (seg, is_special) in self.split_specials(text) {
            if is_special {
                if let Some(id) = self.special_id(&seg) {
                    ids.push(id);
                }
                continue;
            }
            for piece in pretokenize(&seg) {
                ids.extend(self.encode_piece(&piece));
            }
        }
        if add_bos {
            if let Some(id) = self.bos_id() {
                ids.insert(0, id);
            }
        }
        if add_eos {
            if let Some(id) = self.eos_id() {
                ids.push(id);
            }
        }
        ids
    }

    /// 解码 token id 序列；未知 id 被跳过，非法 UTF-8 用 U+FFFD 替换（与 Python errors="replace" 一致）。
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            if let Some(tok) = self.vocab.get(id as usize) {
                bytes.extend_from_slice(tok);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn merge_word(word: &[u32], pair: (u32, u32), new_id: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(word.len());
    let mut i = 0;
    while i < word.len() {
        if i + 1 < word.len() && word[i] == pair.0 && word[i + 1] == pair.1 {
            out.push(new_id);
            i += 2;
        } else {
            out.push(word[i]);
            i += 1;
        }
    }
    out
}

/// 近似 GPT-2 的预分词：字母串 / 数字串 / 空白串 / 其它符号串；单个前导空格会附着到后续词。
pub fn pretokenize(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut pieces: Vec<String> = Vec::new();
    let mut i = 0;
    while i < n {
        let c = chars[i];
        if c == ' ' && i + 1 < n && (chars[i + 1].is_alphabetic() || chars[i + 1].is_numeric()) {
            let start = i;
            i += 1;
            if chars[i].is_alphabetic() {
                while i < n && chars[i].is_alphabetic() {
                    i += 1;
                }
            } else {
                while i < n && chars[i].is_numeric() {
                    i += 1;
                }
            }
            pieces.push(chars[start..i].iter().collect());
        } else if c.is_alphabetic() {
            let start = i;
            while i < n && chars[i].is_alphabetic() {
                i += 1;
            }
            pieces.push(chars[start..i].iter().collect());
        } else if c.is_numeric() {
            let start = i;
            while i < n && chars[i].is_numeric() {
                i += 1;
            }
            pieces.push(chars[start..i].iter().collect());
        } else if c.is_whitespace() {
            let start = i;
            while i < n && chars[i].is_whitespace() {
                i += 1;
            }
            pieces.push(chars[start..i].iter().collect());
        } else {
            let start = i;
            while i < n && !chars[i].is_alphanumeric() && !chars[i].is_whitespace() {
                i += 1;
            }
            pieces.push(chars[start..i].iter().collect());
        }
    }
    pieces
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn pretokenize_basic() {
        // 单个前导空格会附着到后续的字母词/数字词（GPT-2 风格）
        assert_eq!(
            pretokenize("hello world, 123! hello"),
            vec!["hello", " world", ",", " 123", "!", " hello"]
        );
        assert!(pretokenize("").is_empty());
    }

    #[test]
    fn empty_tokenizer_has_byte_and_special_vocab() {
        let tok = ByteBpeTokenizer::new(&["<BOS>", "<EOS>", "<PAD>"]);
        assert_eq!(tok.n_base_tokens(), 259);
        assert_eq!(tok.vocab_size(), 259);
        assert_eq!(tok.bos_id(), Some(256));
        assert_eq!(tok.eos_id(), Some(257));
        assert_eq!(tok.pad_id(), Some(258));
    }
}