// Package cleaner implements a pretraining data cleaning pipeline in pure Go stdlib.
//
// 对应 docs/06-data-cleaning.md 与 python/llm_stack/cleaning.py：
//   - 格式标准化：去 HTML 标签、空白折叠、TrimSpace
//   - PII 脱敏：手机号（支持 +86、空格/横线分隔）、邮箱
//   - 精确去重：SHA-256
//   - 模糊去重：rune 级 k-gram shingle + Jaccard 相似度贪心聚类（阈值经验值 0.8-0.85）
package cleaner

import (
	"crypto/sha256"
	"encoding/hex"
	"regexp"
	"strings"
)

const RedactedToken = "[REDACTED]"

var (
	tagRe   = regexp.MustCompile(`<[^>]+>`)
	wsRe    = regexp.MustCompile(`\s+`)
	phoneRe = regexp.MustCompile(`(?:\+?86[-\s]?)?1[3-9]\d(?:[-\s]?\d{4}){2}`)
	emailRe = regexp.MustCompile(`[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}`)
)

// NormalizeText 去除 HTML 标签并折叠空白。
func NormalizeText(text string) string {
	out := tagRe.ReplaceAllString(text, " ")
	out = wsRe.ReplaceAllString(out, " ")
	return strings.TrimSpace(out)
}

// PIIHits 统计各类 PII 命中次数。
type PIIHits struct {
	Phone int `json:"phone"`
	Email int `json:"email"`
}

// RedactPII 脱敏手机号与邮箱。手机号要求前后不是数字，避免误伤更长的数字串。
func RedactPII(text string) (string, PIIHits) {
	var hits PIIHits

	// 先处理手机号：找出所有合法 span（带数字边界检查），从后往前替换保证下标有效
	phoneSpans := make([][]int, 0)
	for _, loc := range phoneRe.FindAllStringIndex(text, -1) {
		start, end := loc[0], loc[1]
		if start > 0 && isDigit(text[start-1]) {
			continue
		}
		if end < len(text) && isDigit(text[end]) {
			continue
		}
		phoneSpans = append(phoneSpans, loc)
	}
	text = replaceSpans(text, phoneSpans, RedactedToken)
	hits.Phone = len(phoneSpans)

	emailSpans := emailRe.FindAllStringIndex(text, -1)
	text = replaceSpans(text, emailSpans, RedactedToken)
	hits.Email = len(emailSpans)
	return text, hits
}

func isDigit(b byte) bool { return b >= '0' && b <= '9' }

func replaceSpans(text string, spans [][]int, replacement string) string {
	var b strings.Builder
	prev := 0
	for _, sp := range spans {
		b.WriteString(text[prev:sp[0]])
		b.WriteString(replacement)
		prev = sp[1]
	}
	b.WriteString(text[prev:])
	return b.String()
}

// ExactDedup 按 SHA-256 精确去重，保持首次出现顺序。
func ExactDedup(docs []string) (kept []string, removed int) {
	seen := make(map[string]struct{}, len(docs))
	for _, d := range docs {
		sum := sha256.Sum256([]byte(d))
		h := hex.EncodeToString(sum[:])
		if _, ok := seen[h]; ok {
			removed++
			continue
		}
		seen[h] = struct{}{}
		kept = append(kept, d)
	}
	return kept, removed
}

// Shingles 返回文本的 rune 级 k-gram 集合。
func Shingles(text string, k int) map[string]struct{} {
	out := make(map[string]struct{})
	if k <= 0 {
		panic("k must be positive")
	}
	r := []rune(text)
	if len(r) == 0 {
		return out
	}
	if len(r) <= k {
		out[string(r)] = struct{}{}
		return out
	}
	for i := 0; i+k <= len(r); i++ {
		out[string(r[i:i+k])] = struct{}{}
	}
	return out
}

// Jaccard 返回两个集合的 Jaccard 相似度。
func Jaccard(a, b map[string]struct{}) float64 {
	if len(a) == 0 && len(b) == 0 {
		return 1.0
	}
	inter := 0
	for k := range a {
		if _, ok := b[k]; ok {
			inter++
		}
	}
	union := len(a) + len(b) - inter
	if union == 0 {
		return 0.0
	}
	return float64(inter) / float64(union)
}

// Dropped 记录一条被模糊去重丢弃的文档。
type Dropped struct {
	Index       int     `json:"index"`
	DuplicateOf int     `json:"duplicate_of"`
	Similarity  float64 `json:"similarity"`
}

// NearDedup 贪心模糊去重：与任一已保留文档 Jaccard >= threshold 则丢弃。
func NearDedup(docs []string, k int, threshold float64) (kept []string, dropped []Dropped) {
	if threshold <= 0 || threshold > 1 {
		panic("threshold must be in (0, 1]")
	}
	sets := make([]map[string]struct{}, len(docs))
	for i, d := range docs {
		sets[i] = Shingles(d, k)
	}
	keptIdx := make([]int, 0)
	keptSets := make([]map[string]struct{}, 0)
	for i, s := range sets {
		dup := false
		for pos, ks := range keptSets {
			sim := Jaccard(s, ks)
			if sim >= threshold {
				dropped = append(dropped, Dropped{Index: i, DuplicateOf: keptIdx[pos], Similarity: sim})
				dup = true
				break
			}
		}
		if !dup {
			keptIdx = append(keptIdx, i)
			keptSets = append(keptSets, s)
			kept = append(kept, docs[i])
		}
	}
	return kept, dropped
}

// Stats 汇总清洗流水线的各阶段计数。
type Stats struct {
	InputDocs           int `json:"input_docs"`
	EmptyAfterNormalize int `json:"empty_after_normalize"`
	ExactDuplicates     int `json:"exact_duplicates"`
	NearDuplicates      int `json:"near_duplicates"`
	PIIPhone            int `json:"pii_phone"`
	PIIEmail            int `json:"pii_email"`
	OutputDocs          int `json:"output_docs"`
}

// Options 控制清洗行为。
type Options struct {
	ShingleSize int     // k-gram 大小，默认 5
	Threshold   float64 // 模糊去重阈值，默认 0.8
	Redact      bool    // 是否做 PII 脱敏
}

// DefaultOptions 返回经验默认参数（阈值 0.8-0.85）。
func DefaultOptions() Options {
	return Options{ShingleSize: 5, Threshold: 0.8, Redact: true}
}

// Clean 执行完整清洗流水线：标准化 -> PII 脱敏 -> 精确去重 -> 模糊去重。
func Clean(docs []string, opts Options) ([]string, Stats, []Dropped) {
	if opts.ShingleSize <= 0 {
		opts.ShingleSize = 5
	}
	if opts.Threshold <= 0 {
		opts.Threshold = 0.8
	}
	stats := Stats{InputDocs: len(docs)}

	normalized := make([]string, 0, len(docs))
	for _, d := range docs {
		nd := NormalizeText(d)
		if nd == "" {
			stats.EmptyAfterNormalize++
			continue
		}
		if opts.Redact {
			var hits PIIHits
			nd, hits = RedactPII(nd)
			stats.PIIPhone += hits.Phone
			stats.PIIEmail += hits.Email
		}
		normalized = append(normalized, nd)
	}

	unique, removed := ExactDedup(normalized)
	stats.ExactDuplicates = removed

	kept, dropped := NearDedup(unique, opts.ShingleSize, opts.Threshold)
	stats.NearDuplicates = len(dropped)
	stats.OutputDocs = len(kept)
	return kept, stats, dropped
}