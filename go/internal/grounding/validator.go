package grounding

import (
	"context"
	"fmt"
	"regexp"
	"strings"
	"time"
)

// ValidatorVersion is bumped when invariant logic changes. In a release build
// this should be replaced with the git SHA via -ldflags.
const ValidatorVersion = "grounding-v0.1.0"

// PassageStore is the read-side interface the Validator depends on. Any
// implementation that can resolve PassageIDs and report DocStatus is fine.
type PassageStore interface {
	GetPassage(ctx context.Context, passageID string) (*Passage, error)
	GetSourceDocument(ctx context.Context, documentID string) (*SourceDocument, error)
}

// Validator is the type-level boundary between unsourced LLM output and
// downstream consumers. Validate() is a pure function of (CandidateOutput,
// PassageStore); it never calls an LLM.
type Validator struct {
	Store PassageStore
}

// InvariantViolation describes one rule failure.
type InvariantViolation struct {
	Invariant string // "I1", "I2", ..., "I7"
	ClaimID   string // empty for narrative-level (I4)
	Detail    string
}

func (v InvariantViolation) Error() string {
	if v.ClaimID != "" {
		return fmt.Sprintf("%s [claim=%s]: %s", v.Invariant, v.ClaimID, v.Detail)
	}
	return fmt.Sprintf("%s: %s", v.Invariant, v.Detail)
}

// ValidationError aggregates every violation. Validate returns this on
// failure; callers can inspect Violations to render a structured report.
type ValidationError struct {
	Violations []InvariantViolation
}

func (e *ValidationError) Error() string {
	parts := make([]string, len(e.Violations))
	for i, v := range e.Violations {
		parts[i] = v.Error()
	}
	return "grounding validation failed: " + strings.Join(parts, "; ")
}

// claimMarkerRE matches narrative grounding markers like [[claim:ID]].
// IDs are typically UUIDv7 in production but the validator accepts any
// non-empty safe identifier.
var claimMarkerRE = regexp.MustCompile(`\[\[claim:([A-Za-z0-9_\-]+)\]\]`)
var nonfactualMarkerRE = regexp.MustCompile(`\[\[nonfactual\]\]`)

// sentenceBoundaryRE is a light heuristic for splitting narrative into
// sentences. Good enough for invariant I4; not English-grammar-perfect.
var sentenceBoundaryRE = regexp.MustCompile(`(?m)(?:[\.!\?])(?:\s+|$)`)

// Validate runs every invariant against a CandidateOutput.
func (v *Validator) Validate(ctx context.Context, cand CandidateOutput) (*GroundedOutput, error) {
	var violations []InvariantViolation

	claimByID := make(map[string]Claim, len(cand.Claims))
	for _, c := range cand.Claims {
		claimByID[c.ID] = c
	}

	// I1 — every claim has at least one citation.
	for _, c := range cand.Claims {
		if len(c.Citations) == 0 {
			violations = append(violations, InvariantViolation{
				Invariant: "I1", ClaimID: c.ID,
				Detail: "claim has zero citations",
			})
		}
	}

	// I2 — every citation resolves to a Passage.
	// I3 — stored passage hash matches citation's hash.
	// I5 — passage text unchanged: ComputePassageHash(stored doc, start, end, text)
	//      must equal stored Passage.PassageHash.
	// I6 — referenced source document is still Active.
	// I7 — VerbatimQuote (if set) must be a substring of Passage.Text.
	for _, c := range cand.Claims {
		for _, cit := range c.Citations {
			p, err := v.Store.GetPassage(ctx, cit.PassageID)
			if err != nil || p == nil {
				violations = append(violations, InvariantViolation{
					Invariant: "I2", ClaimID: c.ID,
					Detail: fmt.Sprintf("PassageID %q does not resolve: %v", cit.PassageID, err),
				})
				continue
			}
			if p.PassageHash != cit.PassageHash {
				violations = append(violations, InvariantViolation{
					Invariant: "I3", ClaimID: c.ID,
					Detail: fmt.Sprintf("hash mismatch for passage %s", cit.PassageID),
				})
			}
			doc, err := v.Store.GetSourceDocument(ctx, p.DocumentID)
			if err != nil || doc == nil {
				violations = append(violations, InvariantViolation{
					Invariant: "I2", ClaimID: c.ID,
					Detail: fmt.Sprintf("DocumentID %q for passage %s does not resolve: %v",
						p.DocumentID, cit.PassageID, err),
				})
				continue
			}
			// I5 — recompute passage hash from stored content
			recomputed := ComputePassageHash(doc.ContentHash, p.StartByte, p.EndByte, p.Text)
			if recomputed != p.PassageHash {
				violations = append(violations, InvariantViolation{
					Invariant: "I5", ClaimID: c.ID,
					Detail: fmt.Sprintf("stored passage hash inconsistent with content for %s", cit.PassageID),
				})
			}
			// I6 — source must still be Active
			if doc.Status != DocActive {
				violations = append(violations, InvariantViolation{
					Invariant: "I6", ClaimID: c.ID,
					Detail: fmt.Sprintf("source %s/%s status=%s", doc.SourceSystem, doc.ExternalID, doc.Status),
				})
			}
			// I7 — verbatim quote substring check
			if cit.VerbatimQuote != "" && !strings.Contains(p.Text, cit.VerbatimQuote) {
				violations = append(violations, InvariantViolation{
					Invariant: "I7", ClaimID: c.ID,
					Detail: fmt.Sprintf("verbatim quote not found in passage %s", cit.PassageID),
				})
			}
		}
	}

	// I4 — every factual sentence in narrative contains a [[claim:UUID]] marker
	// referencing a Claim.ID that exists; non-factual sentences must carry
	// [[nonfactual]].
	if cand.Narrative != "" {
		// Split narrative into sentences using a light heuristic.
		sentences := splitSentences(cand.Narrative)
		for _, s := range sentences {
			s = strings.TrimSpace(s)
			if s == "" {
				continue
			}
			if nonfactualMarkerRE.MatchString(s) {
				continue
			}
			matches := claimMarkerRE.FindAllStringSubmatch(s, -1)
			if len(matches) == 0 {
				violations = append(violations, InvariantViolation{
					Invariant: "I4",
					Detail:    fmt.Sprintf("sentence has no [[claim:UUID]] or [[nonfactual]] marker: %q", truncate(s, 80)),
				})
				continue
			}
			for _, m := range matches {
				if _, ok := claimByID[m[1]]; !ok {
					violations = append(violations, InvariantViolation{
						Invariant: "I4",
						Detail:    fmt.Sprintf("sentence references unknown claim id %q", m[1]),
					})
				}
			}
		}
	}

	if len(violations) > 0 {
		return nil, &ValidationError{Violations: violations}
	}

	// All invariants hold; produce a GroundedOutput.
	return &GroundedOutput{
		claims:           append([]Claim(nil), cand.Claims...),
		narrative:        cand.Narrative,
		validatedAt:      time.Now().UTC(),
		validatorVersion: ValidatorVersion,
	}, nil
}

// splitSentences is a deliberately-simple sentence splitter. Good enough for
// invariant I4 because false splits only inflate the number of "sentences" the
// validator examines (more strict, not less). Real paragraph-aware splitting
// can be swapped in later.
func splitSentences(s string) []string {
	idxs := sentenceBoundaryRE.FindAllStringIndex(s, -1)
	if len(idxs) == 0 {
		return []string{s}
	}
	out := make([]string, 0, len(idxs)+1)
	prev := 0
	for _, idx := range idxs {
		out = append(out, s[prev:idx[1]])
		prev = idx[1]
	}
	if prev < len(s) {
		out = append(out, s[prev:])
	}
	return out
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "…"
}
