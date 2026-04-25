package grounding

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"
)

// memStore is an in-memory PassageStore for tests.
type memStore struct {
	passages map[string]*Passage
	docs     map[string]*SourceDocument
}

func newMemStore() *memStore {
	return &memStore{
		passages: make(map[string]*Passage),
		docs:     make(map[string]*SourceDocument),
	}
}

func (m *memStore) GetPassage(_ context.Context, id string) (*Passage, error) {
	p, ok := m.passages[id]
	if !ok {
		return nil, errors.New("not found")
	}
	return p, nil
}

func (m *memStore) GetSourceDocument(_ context.Context, id string) (*SourceDocument, error) {
	d, ok := m.docs[id]
	if !ok {
		return nil, errors.New("not found")
	}
	return d, nil
}

func makeFixture(t *testing.T) (*memStore, *SourceDocument, *Passage) {
	t.Helper()
	store := newMemStore()
	docID := "doc-001"
	body := "WT BaEV-TR transduces unstimulated CD34+CD38- LT-HSCs at 10-20% at MOI 10."
	docHash := [32]byte{}
	for i := range body {
		docHash[i%32] ^= body[i]
	}
	doc := &SourceDocument{
		ID:            docID,
		SourceSystem:  "pubmed",
		ExternalID:    "31634902",
		URL:           "https://pubmed.ncbi.nlm.nih.gov/31634902/",
		Title:         "Test paper",
		PublishedAt:   time.Now().Add(-time.Hour),
		RetrievedAt:   time.Now(),
		ContentHash:   docHash,
		ContentLength: len(body),
		Status:        DocActive,
	}
	store.docs[docID] = doc
	startByte, endByte := 0, len(body)
	pHash := ComputePassageHash(docHash, startByte, endByte, body)
	p := &Passage{
		ID:          "psg-001",
		DocumentID:  docID,
		StartByte:   startByte,
		EndByte:     endByte,
		Text:        body,
		PassageHash: pHash,
	}
	store.passages[p.ID] = p
	return store, doc, p
}

func TestValidate_PassesAllInvariants(t *testing.T) {
	store, _, p := makeFixture(t)
	v := &Validator{Store: store}
	cand := CandidateOutput{
		Claims: []Claim{
			{
				ID:   "c-001",
				Text: "WT BaEV-TR transduces unstimulated CD34+CD38- LT-HSCs at 10-20% at MOI 10.",
				Citations: []Citation{{
					PassageID:   p.ID,
					PassageHash: p.PassageHash,
				}},
				GeneratedAt: time.Now(),
			},
		},
		Narrative: "BaEV-TR is broken on quiescent HSCs [[claim:c-001]]. We will evolve it [[nonfactual]].",
	}
	out, err := v.Validate(context.Background(), cand)
	if err != nil {
		t.Fatalf("expected pass, got: %v", err)
	}
	if out == nil {
		t.Fatal("expected GroundedOutput, got nil")
	}
	if len(out.Claims()) != 1 {
		t.Errorf("expected 1 claim, got %d", len(out.Claims()))
	}
	if out.ValidatorVersion() == "" {
		t.Error("expected validator version")
	}
}

func TestValidate_I1_UnsourcedClaim(t *testing.T) {
	store, _, _ := makeFixture(t)
	v := &Validator{Store: store}
	cand := CandidateOutput{
		Claims: []Claim{{ID: "c-001", Text: "unsourced", Citations: nil}},
	}
	_, err := v.Validate(context.Background(), cand)
	requireViolation(t, err, "I1")
}

func TestValidate_I2_UnresolvedPassageID(t *testing.T) {
	store, _, _ := makeFixture(t)
	v := &Validator{Store: store}
	cand := CandidateOutput{
		Claims: []Claim{{
			ID:   "c-001",
			Text: "x",
			Citations: []Citation{{
				PassageID:   "psg-does-not-exist",
				PassageHash: [32]byte{1, 2, 3},
			}},
		}},
	}
	_, err := v.Validate(context.Background(), cand)
	requireViolation(t, err, "I2")
}

func TestValidate_I3_HashMismatch(t *testing.T) {
	store, _, p := makeFixture(t)
	v := &Validator{Store: store}
	cand := CandidateOutput{
		Claims: []Claim{{
			ID:   "c-001",
			Text: "x",
			Citations: []Citation{{
				PassageID:   p.ID,
				PassageHash: [32]byte{99}, // wrong hash
			}},
		}},
	}
	_, err := v.Validate(context.Background(), cand)
	requireViolation(t, err, "I3")
}

func TestValidate_I4_NarrativeUnsourced(t *testing.T) {
	store, _, p := makeFixture(t)
	v := &Validator{Store: store}
	cand := CandidateOutput{
		Claims: []Claim{{
			ID:        "c-001",
			Text:      "x",
			Citations: []Citation{{PassageID: p.ID, PassageHash: p.PassageHash}},
		}},
		Narrative: "This sentence has a fact but no marker. [[claim:c-001]] is not here.",
	}
	_, err := v.Validate(context.Background(), cand)
	requireViolation(t, err, "I4")
}

func TestValidate_I4_RefersUnknownClaim(t *testing.T) {
	store, _, p := makeFixture(t)
	v := &Validator{Store: store}
	cand := CandidateOutput{
		Claims: []Claim{{
			ID:        "c-001",
			Text:      "x",
			Citations: []Citation{{PassageID: p.ID, PassageHash: p.PassageHash}},
		}},
		Narrative: "Bogus reference. [[claim:c-999]]",
	}
	_, err := v.Validate(context.Background(), cand)
	requireViolation(t, err, "I4")
}

func TestValidate_I5_PassageMutation(t *testing.T) {
	store, _, p := makeFixture(t)
	// mutate the stored passage text without recomputing hash
	p.Text = "tampered text"
	store.passages[p.ID] = p
	v := &Validator{Store: store}
	cand := CandidateOutput{
		Claims: []Claim{{
			ID:        "c-001",
			Text:      "x",
			Citations: []Citation{{PassageID: p.ID, PassageHash: p.PassageHash}},
		}},
	}
	_, err := v.Validate(context.Background(), cand)
	requireViolation(t, err, "I5")
}

func TestValidate_I6_RetractedSource(t *testing.T) {
	store, doc, p := makeFixture(t)
	doc.Status = DocRetracted
	store.docs[doc.ID] = doc
	v := &Validator{Store: store}
	cand := CandidateOutput{
		Claims: []Claim{{
			ID:        "c-001",
			Text:      "x",
			Citations: []Citation{{PassageID: p.ID, PassageHash: p.PassageHash}},
		}},
	}
	_, err := v.Validate(context.Background(), cand)
	requireViolation(t, err, "I6")
}

func TestValidate_I7_VerbatimMissing(t *testing.T) {
	store, _, p := makeFixture(t)
	v := &Validator{Store: store}
	cand := CandidateOutput{
		Claims: []Claim{{
			ID:   "c-001",
			Text: "x",
			Citations: []Citation{{
				PassageID:     p.ID,
				PassageHash:   p.PassageHash,
				VerbatimQuote: "this string is definitely not in the passage",
			}},
		}},
	}
	_, err := v.Validate(context.Background(), cand)
	requireViolation(t, err, "I7")
}

func TestValidate_I7_VerbatimPresent(t *testing.T) {
	store, _, p := makeFixture(t)
	v := &Validator{Store: store}
	cand := CandidateOutput{
		Claims: []Claim{{
			ID:   "c-001",
			Text: "x",
			Citations: []Citation{{
				PassageID:     p.ID,
				PassageHash:   p.PassageHash,
				VerbatimQuote: "10-20%",
			}},
		}},
	}
	_, err := v.Validate(context.Background(), cand)
	if err != nil {
		t.Fatalf("expected pass, got %v", err)
	}
}

func requireViolation(t *testing.T, err error, want string) {
	t.Helper()
	if err == nil {
		t.Fatalf("expected violation %s, got nil", want)
	}
	verr, ok := err.(*ValidationError)
	if !ok {
		t.Fatalf("expected *ValidationError, got %T: %v", err, err)
	}
	for _, v := range verr.Violations {
		if v.Invariant == want {
			return
		}
	}
	parts := make([]string, len(verr.Violations))
	for i, v := range verr.Violations {
		parts[i] = v.Invariant
	}
	t.Fatalf("expected violation %s, got: %s", want, strings.Join(parts, ","))
}
