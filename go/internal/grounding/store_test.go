package grounding

import (
	"context"
	"path/filepath"
	"testing"
	"time"

	"github.com/google/uuid"
)

func openTempStore(t *testing.T) *SQLiteStore {
	t.Helper()
	path := filepath.Join(t.TempDir(), "grounding.db")
	store, err := OpenSQLiteStore(path)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	t.Cleanup(func() { store.Close() })
	return store
}

func TestSQLiteStore_PutGet_RoundTrip(t *testing.T) {
	store := openTempStore(t)
	ctx := context.Background()

	body := "WT BaEV-TR transduces unstimulated CD34+ HSCs at 10-20%."
	docHash := [32]byte{}
	for i := range body {
		docHash[i%32] ^= body[i]
	}
	doc := &SourceDocument{
		ID:            uuid.NewString(),
		SourceSystem:  "pubmed",
		ExternalID:    "31634902",
		URL:           "https://pubmed.ncbi.nlm.nih.gov/31634902/",
		Title:         "Test paper",
		Authors:       []string{"Smith J", "Doe A"},
		PublishedAt:   time.Date(2020, 1, 1, 0, 0, 0, 0, time.UTC),
		RetrievedAt:   time.Now().UTC().Truncate(time.Second),
		ContentHash:   docHash,
		ContentLength: len(body),
		Status:        DocActive,
	}
	if err := store.PutSourceDocument(ctx, doc); err != nil {
		t.Fatalf("put doc: %v", err)
	}

	pHash := ComputePassageHash(docHash, 0, len(body), body)
	p := &Passage{
		ID:          uuid.NewString(),
		DocumentID:  doc.ID,
		StartByte:   0,
		EndByte:     len(body),
		Text:        body,
		PassageHash: pHash,
	}
	if err := store.PutPassage(ctx, p); err != nil {
		t.Fatalf("put passage: %v", err)
	}

	gotDoc, err := store.GetSourceDocument(ctx, doc.ID)
	if err != nil {
		t.Fatalf("get doc: %v", err)
	}
	if gotDoc.SourceSystem != "pubmed" || gotDoc.ExternalID != "31634902" {
		t.Errorf("doc fields wrong: %+v", gotDoc)
	}
	if gotDoc.ContentHash != docHash {
		t.Errorf("content hash mismatch")
	}
	if len(gotDoc.Authors) != 2 || gotDoc.Authors[0] != "Smith J" {
		t.Errorf("authors not roundtripped: %+v", gotDoc.Authors)
	}

	gotP, err := store.GetPassage(ctx, p.ID)
	if err != nil {
		t.Fatalf("get passage: %v", err)
	}
	if gotP.Text != body || gotP.PassageHash != pHash {
		t.Errorf("passage roundtrip wrong")
	}
}

func TestSQLiteStore_ValidatorIntegration(t *testing.T) {
	store := openTempStore(t)
	ctx := context.Background()

	body := "ASCT2 is expressed on human HSCs."
	docHash := [32]byte{42}
	doc := &SourceDocument{
		ID: uuid.NewString(), SourceSystem: "pubmed", ExternalID: "9653161",
		Title: "ASCT2 paper", PublishedAt: time.Now(), RetrievedAt: time.Now(),
		ContentHash: docHash, ContentLength: len(body), Status: DocActive,
	}
	if err := store.PutSourceDocument(ctx, doc); err != nil {
		t.Fatal(err)
	}

	pHash := ComputePassageHash(docHash, 0, len(body), body)
	p := &Passage{
		ID: uuid.NewString(), DocumentID: doc.ID,
		StartByte: 0, EndByte: len(body), Text: body, PassageHash: pHash,
	}
	if err := store.PutPassage(ctx, p); err != nil {
		t.Fatal(err)
	}

	v := &Validator{Store: store}
	cand := CandidateOutput{
		Claims: []Claim{{
			ID: "c-1", Text: "ASCT2 is expressed on HSCs.",
			Citations: []Citation{{
				PassageID:     p.ID,
				PassageHash:   pHash,
				VerbatimQuote: "ASCT2 is expressed on human HSCs",
			}},
		}},
	}
	out, err := v.Validate(ctx, cand)
	if err != nil {
		t.Fatalf("validation: %v", err)
	}
	if len(out.Claims()) != 1 {
		t.Errorf("expected 1 claim")
	}
}

func TestSQLiteStore_RetractionFlow(t *testing.T) {
	store := openTempStore(t)
	ctx := context.Background()

	docHash := [32]byte{7}
	body := "test body"
	doc := &SourceDocument{
		ID: uuid.NewString(), SourceSystem: "pubmed", ExternalID: "111",
		PublishedAt: time.Now(), RetrievedAt: time.Now(),
		ContentHash: docHash, ContentLength: len(body), Status: DocActive,
	}
	if err := store.PutSourceDocument(ctx, doc); err != nil {
		t.Fatal(err)
	}
	pHash := ComputePassageHash(docHash, 0, len(body), body)
	p := &Passage{
		ID: uuid.NewString(), DocumentID: doc.ID,
		StartByte: 0, EndByte: len(body), Text: body, PassageHash: pHash,
	}
	if err := store.PutPassage(ctx, p); err != nil {
		t.Fatal(err)
	}

	v := &Validator{Store: store}
	cand := CandidateOutput{
		Claims: []Claim{{
			ID: "c-1", Text: "x",
			Citations: []Citation{{PassageID: p.ID, PassageHash: pHash}},
		}},
	}
	if _, err := v.Validate(ctx, cand); err != nil {
		t.Fatalf("expected pass before retraction, got %v", err)
	}
	if err := store.SetSourceDocumentStatus(ctx, doc.ID, DocRetracted); err != nil {
		t.Fatalf("set retracted: %v", err)
	}
	_, err := v.Validate(ctx, cand)
	if err == nil {
		t.Fatal("expected I6 violation after retraction")
	}
}

func TestSQLiteStore_Stats(t *testing.T) {
	store := openTempStore(t)
	ctx := context.Background()

	for i := 0; i < 3; i++ {
		doc := &SourceDocument{
			ID: uuid.NewString(), SourceSystem: "pubmed",
			ExternalID:  string(rune('a' + i)),
			PublishedAt: time.Now(), RetrievedAt: time.Now(),
			ContentHash: [32]byte{byte(i)}, ContentLength: 10, Status: DocActive,
		}
		if err := store.PutSourceDocument(ctx, doc); err != nil {
			t.Fatal(err)
		}
	}
	st, err := store.Stats(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if st.Documents != 3 || st.ActiveDocs != 3 {
		t.Errorf("unexpected stats: %+v", st)
	}
	if st.BySourceSystem["pubmed"] != 3 {
		t.Errorf("expected 3 pubmed docs, got %d", st.BySourceSystem["pubmed"])
	}
}
