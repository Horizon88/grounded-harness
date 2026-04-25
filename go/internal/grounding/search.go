package grounding

import (
	"context"
	"database/sql"
	"fmt"
	"strings"
)

// SearchHit is one entry returned by Search.
type SearchHit struct {
	Passage *Passage
	Source  *SourceDocument
	Score   float64 // 0..1; higher is better
}

// Search runs a naive token-overlap search across stored passages and returns
// up to `limit` hits ranked by score. This is intentionally simple — a real
// grounded harness would back this with FTS5 / embeddings, but for the
// CitationAgent's MVP we just need "give me the top N passages relevant to
// this query so the model has something to cite from."
//
// Scoring: count of distinct query tokens (>=3 chars) that appear in the
// passage text (case-insensitive), normalized by the number of query tokens.
// Ties broken by passage length (shorter first — denser).
func (s *SQLiteStore) Search(ctx context.Context, query string, limit int) ([]SearchHit, error) {
	tokens := tokenize(query)
	if len(tokens) == 0 {
		return nil, fmt.Errorf("query has no usable tokens")
	}

	// Build a SQL filter that returns any passage containing AT LEAST ONE token.
	// (Cheap pre-filter; we score in Go.)
	whereClauses := make([]string, len(tokens))
	args := make([]any, len(tokens))
	for i, t := range tokens {
		whereClauses[i] = "LOWER(text) LIKE ?"
		args[i] = "%" + strings.ToLower(t) + "%"
	}
	q := fmt.Sprintf(`
SELECT id, document_id, start_byte, end_byte, text, passage_hash
FROM passages
WHERE %s
LIMIT 500
`, strings.Join(whereClauses, " OR "))

	rows, err := s.db.QueryContext(ctx, q, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	hits := make([]SearchHit, 0, 16)
	for rows.Next() {
		var p Passage
		var hashBytes []byte
		if err := rows.Scan(&p.ID, &p.DocumentID, &p.StartByte, &p.EndByte, &p.Text, &hashBytes); err != nil {
			return nil, err
		}
		if len(hashBytes) == 32 {
			copy(p.PassageHash[:], hashBytes)
		}
		score := scorePassage(p.Text, tokens)
		if score == 0 {
			continue
		}
		hits = append(hits, SearchHit{Passage: &p, Score: score})
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}

	// Resolve source documents (only Active sources count for citation use).
	for i := range hits {
		doc, err := s.GetSourceDocument(ctx, hits[i].Passage.DocumentID)
		if err != nil {
			continue
		}
		hits[i].Source = doc
	}
	// Filter retracted/superseded out — the validator would reject them anyway.
	filtered := hits[:0]
	for _, h := range hits {
		if h.Source != nil && h.Source.Status == DocActive {
			filtered = append(filtered, h)
		}
	}
	hits = filtered

	// Sort by score desc, length asc.
	for i := 1; i < len(hits); i++ {
		for j := i; j > 0; j-- {
			a, b := hits[j-1], hits[j]
			if a.Score < b.Score || (a.Score == b.Score && len(a.Passage.Text) > len(b.Passage.Text)) {
				hits[j-1], hits[j] = b, a
			} else {
				break
			}
		}
	}

	if limit > 0 && len(hits) > limit {
		hits = hits[:limit]
	}
	return hits, nil
}

// tokenize lowercases and keeps tokens of length >=3, stripping non-alnum.
func tokenize(q string) []string {
	var out []string
	var cur strings.Builder
	flush := func() {
		t := strings.ToLower(cur.String())
		cur.Reset()
		if len(t) < 3 {
			return
		}
		// dedupe
		for _, x := range out {
			if x == t {
				return
			}
		}
		out = append(out, t)
	}
	for _, r := range q {
		switch {
		case (r >= 'a' && r <= 'z'), (r >= 'A' && r <= 'Z'), (r >= '0' && r <= '9'):
			cur.WriteRune(r)
		default:
			flush()
		}
	}
	flush()
	return out
}

func scorePassage(text string, tokens []string) float64 {
	if len(tokens) == 0 {
		return 0
	}
	low := strings.ToLower(text)
	hits := 0
	for _, t := range tokens {
		if strings.Contains(low, t) {
			hits++
		}
	}
	return float64(hits) / float64(len(tokens))
}

// _ asserts SQLiteStore satisfies the read-side interface used by callers.
var _ PassageStore = (*SQLiteStore)(nil)

// (kept for forward-compat; some callers will scan rows themselves)
var _ = sql.ErrNoRows
