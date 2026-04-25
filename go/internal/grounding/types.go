// Package grounding implements the citation/grounding subsystem for the harness.
//
// The package follows the Grounding Contract (see docs/grounding-contract.md
// in upstream bioidea): every factual claim emitted by an agent must be
// traceable to a specific Passage in a specific SourceDocument, and the
// Validator gates emission so unsourced output is structurally impossible.
//
// Type vocabulary:
//   - SourceDocument: an immutable record of content from a trusted source
//     (PubMed, OpenAlex, USPTO, ...).
//   - Passage: a contiguous span of text within a SourceDocument; the atomic
//     unit of citation.
//   - Citation: a claim's link to a Passage, including a hash for tamper
//     detection and an optional narrower span.
//   - Claim: a single atomic factual assertion produced by the agent, with
//     >=1 Citation.
//   - CandidateOutput: what the agent emits, before validation.
//   - GroundedOutput: the result of a successful Validator.Validate() call.
//     The only type downstream consumers accept; the constructor is unexported.
package grounding

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"time"
)

// DocStatus tracks whether a source is still considered authoritative.
type DocStatus int

const (
	DocActive DocStatus = iota
	DocRetracted
	DocSuperseded
	DocWithdrawn
)

func (d DocStatus) String() string {
	switch d {
	case DocActive:
		return "Active"
	case DocRetracted:
		return "Retracted"
	case DocSuperseded:
		return "Superseded"
	case DocWithdrawn:
		return "Withdrawn"
	default:
		return fmt.Sprintf("DocStatus(%d)", int(d))
	}
}

// SourceDocument is an immutable record of content retrieved from a trusted
// source. Once ingested, ContentHash is the canonical identifier; any
// mutation creates a new SourceDocument.
type SourceDocument struct {
	ID            string    // UUIDv7, generated at ingestion
	SourceSystem  string    // "pubmed" | "openalex" | "uspto" | "epo" | "biorxiv" ...
	ExternalID    string    // PMID, DOI, patent number, etc.
	URL           string    // canonical URL for human verification
	Title         string
	Authors       []string
	PublishedAt   time.Time
	RetrievedAt   time.Time
	ContentHash   [32]byte // sha256 of normalized full text
	ContentLength int      // bytes of normalized text
	Status        DocStatus
}

// Passage is a contiguous span of text within a SourceDocument.
type Passage struct {
	ID          string   // UUIDv7
	DocumentID  string   // FK -> SourceDocument.ID
	StartByte   int      // inclusive, into normalized text
	EndByte     int      // exclusive
	Text        string   // redundant with doc[start:end]
	PassageHash [32]byte // sha256(doc.ContentHash || start || end || Text)
}

// ComputePassageHash derives the canonical PassageHash for a passage. Including
// the document ContentHash transitively detects whole-document mutation.
func ComputePassageHash(docHash [32]byte, startByte, endByte int, text string) [32]byte {
	h := sha256.New()
	h.Write(docHash[:])
	var buf [8]byte
	binary.BigEndian.PutUint64(buf[:], uint64(startByte))
	h.Write(buf[:])
	binary.BigEndian.PutUint64(buf[:], uint64(endByte))
	h.Write(buf[:])
	h.Write([]byte(text))
	var out [32]byte
	copy(out[:], h.Sum(nil))
	return out
}

// Span is a narrower offset range within a Passage's text, used when a
// citation supports only a sub-region of the retrieved passage.
type Span struct {
	StartOffset int // relative to Passage.Text, inclusive
	EndOffset   int // exclusive
}

// Citation is a claim's link to evidence. It is NEVER constructed directly by
// the LLM — citations are emitted by the retrieval layer with opaque
// PassageIDs, and the LLM references them back by ID only.
type Citation struct {
	PassageID     string   // FK -> Passage.ID; must resolve at validation
	PassageHash   [32]byte // copy of Passage.PassageHash at synthesis time
	RelevanceSpan *Span    // optional narrower span within Passage.Text
	// VerbatimQuote is the literal text the claim is quoting from the
	// passage. If non-empty, the validator's I7 (verbatim span) check will
	// require this to be a substring of the referenced passage text.
	VerbatimQuote string
}

// Claim is a single atomic assertion produced by the agent.
type Claim struct {
	ID          string     // UUIDv7
	Text        string     // the claim, in the agent's words
	Citations   []Citation // MUST be non-empty
	Confidence  float32    // agent's self-reported confidence; advisory only
	GeneratedAt time.Time
}

// CandidateOutput is the raw output the agent submits to the Validator.
type CandidateOutput struct {
	Claims    []Claim
	Narrative string // prose; every factual sentence contains [[claim:UUID]]
}

// GroundedOutput is the only type downstream consumers accept. The
// constructor is unexported by design — only Validator.Validate() can build
// one.
type GroundedOutput struct {
	claims           []Claim
	narrative        string
	validatedAt      time.Time
	validatorVersion string
}

// Claims returns a defensive copy of the validated claims.
func (g *GroundedOutput) Claims() []Claim {
	out := make([]Claim, len(g.claims))
	copy(out, g.claims)
	return out
}

// Narrative returns the validated narrative.
func (g *GroundedOutput) Narrative() string { return g.narrative }

// ValidatedAt returns the validation timestamp.
func (g *GroundedOutput) ValidatedAt() time.Time { return g.validatedAt }

// ValidatorVersion returns the validator package version (git SHA in prod).
func (g *GroundedOutput) ValidatorVersion() string { return g.validatorVersion }
