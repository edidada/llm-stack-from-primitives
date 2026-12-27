package cleaner

import (
	"reflect"
	"strings"
	"testing"
)

func TestNormalizeText(t *testing.T) {
	raw := "  <div class='nav'>首页</div>\n\n  hello   world\t "
	out := NormalizeText(raw)
	if !strings.Contains(out, "首页") || strings.Contains(out, "<div") {
		t.Fatalf("html tags not stripped: %q", out)
	}
	if strings.Contains(out, "  ") || out != strings.TrimSpace(out) {
		t.Fatalf("whitespace not normalized: %q", out)
	}
	if !strings.Contains(out, "hello world") {
		t.Fatalf("expected collapsed text, got %q", out)
	}
}

func TestRedactPIIVariants(t *testing.T) {
	text := "联系我 138-1234-5678 或 +86 139 8888 7777，邮箱 foo.bar@example.com。"
	out, hits := RedactPII(text)
	if hits.Phone != 2 || hits.Email != 1 {
		t.Fatalf("unexpected hits: %+v (out=%q)", hits, out)
	}
	for _, leaked := range []string{"138-1234-5678", "139 8888 7777", "foo.bar@example.com"} {
		if strings.Contains(out, leaked) {
			t.Fatalf("pii leaked: %s in %q", leaked, out)
		}
	}
	if strings.Count(out, RedactedToken) != 3 {
		t.Fatalf("expected 3 redactions, got %q", out)
	}
}

func TestPhoneInsideLongerNumberIsNotRedacted(t *testing.T) {
	text := "订单号 91381234567890123 已发货"
	out, hits := RedactPII(text)
	if hits.Phone != 0 {
		t.Fatalf("expected no phone hits, got %+v (%q)", hits, out)
	}
	if out != text {
		t.Fatalf("unexpected modification: %q", out)
	}
}

func TestExactDedup(t *testing.T) {
	kept, removed := ExactDedup([]string{"a", "b", "a", "c", "b"})
	if !reflect.DeepEqual(kept, []string{"a", "b", "c"}) {
		t.Fatalf("unexpected kept: %v", kept)
	}
	if removed != 2 {
		t.Fatalf("expected 2 removed, got %d", removed)
	}
}

func TestShinglesAndJaccard(t *testing.T) {
	got := Shingles("abcde", 2)
	want := map[string]struct{}{"ab": {}, "bc": {}, "cd": {}, "de": {}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("shingles=%v want=%v", got, want)
	}
	if j := Jaccard(map[string]struct{}{"a": {}}, map[string]struct{}{"a": {}}); j != 1.0 {
		t.Fatalf("expected 1.0, got %v", j)
	}
	if j := Jaccard(map[string]struct{}{}, map[string]struct{}{}); j != 1.0 {
		t.Fatalf("empty sets should be 1.0, got %v", j)
	}
	if j := Jaccard(map[string]struct{}{"a": {}}, map[string]struct{}{"b": {}}); j != 0.0 {
		t.Fatalf("disjoint sets should be 0, got %v", j)
	}
}

func TestNearDedupKeepsDistinctRemovesSimilar(t *testing.T) {
	base := "the quick brown fox jumps over the lazy dog near the river bank in spring"
	near := strings.Replace(base, "spring", "summer", 1)
	distinct := "completely different sentence about databases, indexes and query planners"
	kept, dropped := NearDedup([]string{base, near, distinct}, 5, 0.8)
	if len(kept) != 2 || len(dropped) != 1 {
		t.Fatalf("kept=%d dropped=%v", len(kept), dropped)
	}
	if kept[0] != base || kept[1] != distinct {
		t.Fatalf("unexpected kept docs: %v", kept)
	}
	if dropped[0].Index != 1 || dropped[0].DuplicateOf != 0 || dropped[0].Similarity < 0.8 {
		t.Fatalf("unexpected drop record: %+v", dropped[0])
	}
}

func TestCleanPipelineStats(t *testing.T) {
	docs := []string{
		"<p>same</p> text of the corpus",
		"same text of the corpus",
		"same text of the corpus!!!",
		"另一段完全不同的中文文本，用来测试去重与统计。",
		"   ",
		"call 13812345678 or me@example.org for the same text of the corpus",
	}
	kept, stats, dropped := Clean(docs, Options{ShingleSize: 5, Threshold: 0.9, Redact: true})
	if stats.InputDocs != 6 || stats.EmptyAfterNormalize != 1 || stats.ExactDuplicates != 1 {
		t.Fatalf("unexpected stats: %+v", stats)
	}
	if stats.PIIPhone != 1 || stats.PIIEmail != 1 {
		t.Fatalf("unexpected pii stats: %+v", stats)
	}
	if stats.OutputDocs != len(kept) || stats.OutputDocs != 4 {
		t.Fatalf("unexpected output docs: stats=%+v kept=%v", stats, kept)
	}
	if len(dropped) != stats.NearDuplicates {
		t.Fatalf("dropped list length mismatch: %v vs %d", dropped, stats.NearDuplicates)
	}
	for _, d := range kept {
		if strings.Contains(d, "13812345678") || strings.Contains(d, "me@example.org") {
			t.Fatalf("pii leaked: %q", d)
		}
	}
}

func TestDefaultOptions(t *testing.T) {
	opts := DefaultOptions()
	if opts.ShingleSize != 5 || opts.Threshold != 0.8 || !opts.Redact {
		t.Fatalf("unexpected defaults: %+v", opts)
	}
}