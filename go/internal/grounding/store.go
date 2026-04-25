package grounding

import (
	"context"
	"database/sql"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"
	"time"

	_ "modernc.org/sqlite"
)

// SQLiteStore is a Passage/SourceDocument store backed by SQLite. It
// implements PassageStore (read-side, used by the Validator) and additionally
// exposes write methods used by ingest adapters.
type SQLiteStore struct {
	db *sql.DB
}

const sqliteSchema = `
CREATE TABLE IF NOT EXISTS source_documents (
    id              TEXT PRIMARY KEY,
    source_system   TEXT NOT NULL,
    external_id     TEXT NOT NULL,
    url             TEXT,
    title           TEXT,
    authors         TEXT,         -- JSON-encoded list (space-tolerated)
    published_at    TEXT,         -- RFC3339
    retrieved_at    TEXT NOT NULL,
    content_hash    BLOB NOT NULL,-- 32 bytes
    content_length  INTEGER NOT NULL,
    status          INTEGER NOT NULL DEFAULT 0,
    UNIQUE (source_system, external_id)
);
CREATE INDEX IF NOT EXISTS idx_source_documents_status ON source_documents(status);
CREATE INDEX IF NOT EXISTS idx_source_documents_external ON source_documents(source_system, external_id);

CREATE TABLE IF NOT EXISTS passages (
    id            TEXT PRIMARY KEY,
    document_id   TEXT NOT NULL,
    start_byte    INTEGER NOT NULL,
    end_byte      INTEGER NOT NULL,
    text          TEXT NOT NULL,
    passage_hash  BLOB NOT NULL,
    FOREIGN KEY (document_id) REFERENCES source_documents(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_passages_document ON passages(document_id);
`

// OpenSQLiteStore opens (or creates) the SQLite database at path and applies
// the schema.
func OpenSQLiteStore(path string) (*SQLiteStore, error) {
	db, err := sql.Open("sqlite", path)
	if err != nil {
		return nil, fmt.Errorf("open sqlite: %w", err)
	}
	if _, err := db.Exec("PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;"); err != nil {
		return nil, fmt.Errorf("pragma: %w", err)
	}
	if _, err := db.Exec(sqliteSchema); err != nil {
		_ = db.Close()
		return nil, fmt.Errorf("schema: %w", err)
	}
	return &SQLiteStore{db: db}, nil
}

// Close releases the database handle.
func (s *SQLiteStore) Close() error { return s.db.Close() }

// PutSourceDocument inserts or upserts a SourceDocument by (source_system, external_id).
func (s *SQLiteStore) PutSourceDocument(ctx context.Context, doc *SourceDocument) error {
	authors := strings.Join(doc.Authors, "\u001f") // unit separator, JSON-free
	_, err := s.db.ExecContext(ctx, `
INSERT INTO source_documents
  (id, source_system, external_id, url, title, authors, published_at, retrieved_at, content_hash, content_length, status)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(source_system, external_id) DO UPDATE SET
  id = excluded.id,
  url = excluded.url,
  title = excluded.title,
  authors = excluded.authors,
  published_at = excluded.published_at,
  retrieved_at = excluded.retrieved_at,
  content_hash = excluded.content_hash,
  content_length = excluded.content_length,
  status = excluded.status
`,
		doc.ID,
		doc.SourceSystem,
		doc.ExternalID,
		doc.URL,
		doc.Title,
		authors,
		doc.PublishedAt.UTC().Format(time.RFC3339),
		doc.RetrievedAt.UTC().Format(time.RFC3339),
		doc.ContentHash[:],
		doc.ContentLength,
		int(doc.Status),
	)
	return err
}

// PutPassage inserts a Passage. Hash should already be computed via
// ComputePassageHash(doc.ContentHash, start, end, text).
func (s *SQLiteStore) PutPassage(ctx context.Context, p *Passage) error {
	_, err := s.db.ExecContext(ctx, `
INSERT INTO passages (id, document_id, start_byte, end_byte, text, passage_hash)
VALUES (?, ?, ?, ?, ?, ?)
ON CONFLICT(id) DO UPDATE SET
  document_id = excluded.document_id,
  start_byte = excluded.start_byte,
  end_byte = excluded.end_byte,
  text = excluded.text,
  passage_hash = excluded.passage_hash
`, p.ID, p.DocumentID, p.StartByte, p.EndByte, p.Text, p.PassageHash[:])
	return err
}

// GetPassage implements PassageStore.
func (s *SQLiteStore) GetPassage(ctx context.Context, passageID string) (*Passage, error) {
	row := s.db.QueryRowContext(ctx, `
SELECT id, document_id, start_byte, end_byte, text, passage_hash
FROM passages WHERE id = ?
`, passageID)
	var p Passage
	var hashBytes []byte
	err := row.Scan(&p.ID, &p.DocumentID, &p.StartByte, &p.EndByte, &p.Text, &hashBytes)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, fmt.Errorf("passage %q not found", passageID)
	}
	if err != nil {
		return nil, err
	}
	if len(hashBytes) != 32 {
		return nil, fmt.Errorf("passage %q has malformed hash (len=%d)", passageID, len(hashBytes))
	}
	copy(p.PassageHash[:], hashBytes)
	return &p, nil
}

// GetSourceDocument implements PassageStore.
func (s *SQLiteStore) GetSourceDocument(ctx context.Context, documentID string) (*SourceDocument, error) {
	row := s.db.QueryRowContext(ctx, `
SELECT id, source_system, external_id, url, title, authors, published_at, retrieved_at,
       content_hash, content_length, status
FROM source_documents WHERE id = ?
`, documentID)
	var doc SourceDocument
	var authors, publishedAt, retrievedAt string
	var hashBytes []byte
	var statusInt int
	err := row.Scan(&doc.ID, &doc.SourceSystem, &doc.ExternalID, &doc.URL, &doc.Title,
		&authors, &publishedAt, &retrievedAt, &hashBytes, &doc.ContentLength, &statusInt)
	if errors.Is(err, sql.ErrNoRows) {
		return nil, fmt.Errorf("source document %q not found", documentID)
	}
	if err != nil {
		return nil, err
	}
	if authors != "" {
		doc.Authors = strings.Split(authors, "\u001f")
	}
	if t, err := time.Parse(time.RFC3339, publishedAt); err == nil {
		doc.PublishedAt = t
	}
	if t, err := time.Parse(time.RFC3339, retrievedAt); err == nil {
		doc.RetrievedAt = t
	}
	if len(hashBytes) == 32 {
		copy(doc.ContentHash[:], hashBytes)
	}
	doc.Status = DocStatus(statusInt)
	return &doc, nil
}

// SetSourceDocumentStatus updates the status of a SourceDocument (e.g. on
// retraction events from the source-curation team).
func (s *SQLiteStore) SetSourceDocumentStatus(ctx context.Context, docID string, status DocStatus) error {
	res, err := s.db.ExecContext(ctx, `UPDATE source_documents SET status = ? WHERE id = ?`, int(status), docID)
	if err != nil {
		return err
	}
	n, err := res.RowsAffected()
	if err != nil {
		return err
	}
	if n == 0 {
		return fmt.Errorf("source document %q not found", docID)
	}
	return nil
}

// Stats summarizes store contents — useful for `harness grounding stats`.
type Stats struct {
	Documents      int
	ActiveDocs     int
	RetractedDocs  int
	Passages       int
	BySourceSystem map[string]int
}

// Stats returns a content snapshot.
func (s *SQLiteStore) Stats(ctx context.Context) (*Stats, error) {
	out := &Stats{BySourceSystem: make(map[string]int)}
	if err := s.db.QueryRowContext(ctx, `SELECT COUNT(*) FROM source_documents`).Scan(&out.Documents); err != nil {
		return nil, err
	}
	if err := s.db.QueryRowContext(ctx, `SELECT COUNT(*) FROM source_documents WHERE status = 0`).Scan(&out.ActiveDocs); err != nil {
		return nil, err
	}
	if err := s.db.QueryRowContext(ctx, `SELECT COUNT(*) FROM source_documents WHERE status = 1`).Scan(&out.RetractedDocs); err != nil {
		return nil, err
	}
	if err := s.db.QueryRowContext(ctx, `SELECT COUNT(*) FROM passages`).Scan(&out.Passages); err != nil {
		return nil, err
	}
	rows, err := s.db.QueryContext(ctx, `SELECT source_system, COUNT(*) FROM source_documents GROUP BY source_system`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	for rows.Next() {
		var sys string
		var n int
		if err := rows.Scan(&sys, &n); err != nil {
			return nil, err
		}
		out.BySourceSystem[sys] = n
	}
	return out, rows.Err()
}

// HashHex is a small convenience for printing/logging.
func HashHex(b [32]byte) string { return hex.EncodeToString(b[:]) }
