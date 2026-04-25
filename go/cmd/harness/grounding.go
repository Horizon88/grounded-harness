package main

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/Chachamaru127/claude-code-harness/go/internal/grounding"
)

// runGrounding dispatches `harness grounding <subcommand>`.
//
// Subcommands:
//
//	ingest pubmed --query "..." [--max N] [--db PATH]
//	stats [--db PATH]
//	query --passage-id ID [--db PATH]
//	validate [--db PATH]   (reads CandidateOutput JSON from stdin, writes report to stdout)
func runGrounding(args []string) {
	if len(args) == 0 {
		fmt.Fprintln(os.Stderr, "Usage: harness grounding <ingest|stats|query|validate>")
		os.Exit(1)
	}
	switch args[0] {
	case "ingest":
		runGroundingIngest(args[1:])
	case "stats":
		runGroundingStats(args[1:])
	case "query":
		runGroundingQuery(args[1:])
	case "validate":
		runGroundingValidate(args[1:])
	default:
		fmt.Fprintf(os.Stderr, "Unknown grounding subcommand: %s\n", args[0])
		os.Exit(1)
	}
}

func defaultGroundingDB() string {
	if v := os.Getenv("BIOIDEA_GROUNDING_DB"); v != "" {
		return v
	}
	if v := os.Getenv("HOME"); v != "" {
		return filepath.Join(v, ".grounded-harness", "grounding.db")
	}
	return "grounding.db"
}

func openStore(path string) (*grounding.SQLiteStore, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, fmt.Errorf("mkdir: %w", err)
	}
	return grounding.OpenSQLiteStore(path)
}

func runGroundingIngest(args []string) {
	if len(args) == 0 {
		fmt.Fprintln(os.Stderr, "Usage: harness grounding ingest <pubmed> [flags]")
		os.Exit(1)
	}
	source := args[0]
	switch source {
	case "pubmed":
		runGroundingIngestPubMed(args[1:])
	default:
		fmt.Fprintf(os.Stderr, "Unknown ingest source: %s (supported: pubmed)\n", source)
		os.Exit(1)
	}
}

func runGroundingIngestPubMed(args []string) {
	fs := flag.NewFlagSet("grounding ingest pubmed", flag.ExitOnError)
	query := fs.String("query", "", "PubMed search query (required)")
	max := fs.Int("max", 50, "Maximum number of papers to ingest")
	dbPath := fs.String("db", defaultGroundingDB(), "Path to grounding SQLite DB")
	apiKey := fs.String("api-key", os.Getenv("PUBMED_API_KEY"), "Optional PubMed API key (raises rate limit)")
	contact := fs.String("contact", "research@example.com", "Contact email for E-utilities User-Agent")
	_ = fs.Parse(args)
	if *query == "" {
		fmt.Fprintln(os.Stderr, "--query is required")
		os.Exit(1)
	}
	store, err := openStore(*dbPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "open store: %v\n", err)
		os.Exit(1)
	}
	defer store.Close()

	ing := grounding.DefaultPubMedIngest()
	ing.MaxResults = *max
	ing.APIKey = *apiKey
	ing.UserAgent = fmt.Sprintf("grounded-harness (mailto:%s)", *contact)

	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()
	t0 := time.Now()
	count, err := ing.Ingest(ctx, store, *query)
	dur := time.Since(t0)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ingest error after %d docs: %v\n", count, err)
		os.Exit(2)
	}
	fmt.Fprintf(os.Stderr, "[ok] ingested %d papers from PubMed in %s\n", count, dur.Round(time.Millisecond))
}

func runGroundingStats(args []string) {
	fs := flag.NewFlagSet("grounding stats", flag.ExitOnError)
	dbPath := fs.String("db", defaultGroundingDB(), "Path to grounding SQLite DB")
	asJSON := fs.Bool("json", false, "Emit JSON instead of human-readable")
	_ = fs.Parse(args)

	store, err := openStore(*dbPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "open store: %v\n", err)
		os.Exit(1)
	}
	defer store.Close()
	stats, err := store.Stats(context.Background())
	if err != nil {
		fmt.Fprintf(os.Stderr, "stats: %v\n", err)
		os.Exit(2)
	}
	if *asJSON {
		_ = json.NewEncoder(os.Stdout).Encode(stats)
		return
	}
	fmt.Printf("Grounding store: %s\n", *dbPath)
	fmt.Printf("  documents:  %d  (active: %d, retracted: %d)\n", stats.Documents, stats.ActiveDocs, stats.RetractedDocs)
	fmt.Printf("  passages:   %d\n", stats.Passages)
	for sys, n := range stats.BySourceSystem {
		fmt.Printf("    %-10s %d\n", sys, n)
	}
}

func runGroundingQuery(args []string) {
	fs := flag.NewFlagSet("grounding query", flag.ExitOnError)
	dbPath := fs.String("db", defaultGroundingDB(), "Path to grounding SQLite DB")
	passageID := fs.String("passage-id", "", "PassageID to fetch")
	_ = fs.Parse(args)
	if *passageID == "" {
		fmt.Fprintln(os.Stderr, "--passage-id is required")
		os.Exit(1)
	}
	store, err := openStore(*dbPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "open: %v\n", err)
		os.Exit(1)
	}
	defer store.Close()
	ctx := context.Background()
	p, err := store.GetPassage(ctx, *passageID)
	if err != nil {
		fmt.Fprintf(os.Stderr, "%v\n", err)
		os.Exit(2)
	}
	doc, err := store.GetSourceDocument(ctx, p.DocumentID)
	if err != nil {
		fmt.Fprintf(os.Stderr, "%v\n", err)
		os.Exit(2)
	}
	out := map[string]interface{}{
		"passage": map[string]interface{}{
			"id":           p.ID,
			"document_id":  p.DocumentID,
			"start_byte":   p.StartByte,
			"end_byte":     p.EndByte,
			"text":         p.Text,
			"passage_hash": hex.EncodeToString(p.PassageHash[:]),
		},
		"source": map[string]interface{}{
			"id":            doc.ID,
			"source_system": doc.SourceSystem,
			"external_id":   doc.ExternalID,
			"url":           doc.URL,
			"title":         doc.Title,
			"authors":       doc.Authors,
			"published_at":  doc.PublishedAt.Format(time.RFC3339),
			"status":        doc.Status.String(),
			"content_hash":  hex.EncodeToString(doc.ContentHash[:]),
		},
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	_ = enc.Encode(out)
}

// runGroundingValidate reads a CandidateOutput JSON from stdin and writes the
// validation result (GroundedOutput on success, errors on failure) to stdout.
//
// CandidateOutput JSON schema:
//
//	{
//	  "claims": [
//	    {
//	      "id": "c-1",
//	      "text": "...",
//	      "citations": [
//	        {"passage_id": "...", "passage_hash": "<hex>", "verbatim_quote": "..."}
//	      ]
//	    }
//	  ],
//	  "narrative": "..."
//	}
func runGroundingValidate(args []string) {
	fs := flag.NewFlagSet("grounding validate", flag.ExitOnError)
	dbPath := fs.String("db", defaultGroundingDB(), "Path to grounding SQLite DB")
	_ = fs.Parse(args)

	store, err := openStore(*dbPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "open: %v\n", err)
		os.Exit(1)
	}
	defer store.Close()

	body, err := io.ReadAll(os.Stdin)
	if err != nil {
		fmt.Fprintf(os.Stderr, "read stdin: %v\n", err)
		os.Exit(1)
	}

	type wireCitation struct {
		PassageID     string `json:"passage_id"`
		PassageHash   string `json:"passage_hash"`
		VerbatimQuote string `json:"verbatim_quote,omitempty"`
		Span          *struct {
			Start int `json:"start"`
			End   int `json:"end"`
		} `json:"relevance_span,omitempty"`
	}
	type wireClaim struct {
		ID        string         `json:"id"`
		Text      string         `json:"text"`
		Citations []wireCitation `json:"citations"`
	}
	type wireOutput struct {
		Claims    []wireClaim `json:"claims"`
		Narrative string      `json:"narrative,omitempty"`
	}
	var w wireOutput
	if err := json.Unmarshal(body, &w); err != nil {
		fmt.Fprintf(os.Stderr, "json decode: %v\n", err)
		os.Exit(1)
	}

	cand := grounding.CandidateOutput{Narrative: w.Narrative}
	for _, wc := range w.Claims {
		c := grounding.Claim{ID: wc.ID, Text: wc.Text, GeneratedAt: time.Now()}
		for _, wcit := range wc.Citations {
			var hash [32]byte
			if h, err := hex.DecodeString(wcit.PassageHash); err == nil && len(h) == 32 {
				copy(hash[:], h)
			}
			cit := grounding.Citation{
				PassageID:     wcit.PassageID,
				PassageHash:   hash,
				VerbatimQuote: wcit.VerbatimQuote,
			}
			if wcit.Span != nil {
				cit.RelevanceSpan = &grounding.Span{StartOffset: wcit.Span.Start, EndOffset: wcit.Span.End}
			}
			c.Citations = append(c.Citations, cit)
		}
		cand.Claims = append(cand.Claims, c)
	}

	v := &grounding.Validator{Store: store}
	out, err := v.Validate(context.Background(), cand)

	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if err != nil {
		// structured failure
		verr, ok := err.(*grounding.ValidationError)
		if !ok {
			_ = enc.Encode(map[string]interface{}{"status": "ERROR", "detail": err.Error()})
			os.Exit(2)
		}
		violations := make([]map[string]string, 0, len(verr.Violations))
		for _, vio := range verr.Violations {
			violations = append(violations, map[string]string{
				"invariant": vio.Invariant,
				"claim_id":  vio.ClaimID,
				"detail":    vio.Detail,
			})
		}
		_ = enc.Encode(map[string]interface{}{
			"status":     "FAIL",
			"violations": violations,
			"validator":  grounding.ValidatorVersion,
		})
		os.Exit(2)
	}
	_ = enc.Encode(map[string]interface{}{
		"status":            "PASS",
		"validated_at":      out.ValidatedAt().Format(time.RFC3339),
		"validator_version": out.ValidatorVersion(),
		"claims":            len(out.Claims()),
		"narrative_chars":   len(strings.TrimSpace(out.Narrative())),
	})
}
