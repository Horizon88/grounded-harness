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
	case "search":
		runGroundingSearch(args[1:])
	case "cite":
		runGroundingCite(args[1:])
	case "validate":
		runGroundingValidate(args[1:])
	default:
		fmt.Fprintf(os.Stderr, "Unknown grounding subcommand: %s\n", args[0])
		os.Exit(1)
	}
}

func defaultGroundingDB() string {
	// Resolution order:
	// 1. $BIOIDEA_GROUNDING_DB (explicit override)
	// 2. <repo>/state/grounding.db where <repo> is inferred from the binary's
	//    parent's parent (bin/harness-* → repo root). This makes clone-and-go
	//    work across machines: the corpus travels with the repo.
	// 3. $HOME/.grounded-harness/grounding.db (legacy default; backwards-compat)
	if v := os.Getenv("BIOIDEA_GROUNDING_DB"); v != "" {
		return v
	}
	if exe, err := os.Executable(); err == nil {
		// resolve symlinks (the wrapper script is a shell shim that execs the
		// platform-specific binary, but we may be the platform-specific binary
		// directly)
		if real, err2 := filepath.EvalSymlinks(exe); err2 == nil {
			exe = real
		}
		// .../bin/harness-darwin-arm64 → ../state/grounding.db
		repoState := filepath.Join(filepath.Dir(filepath.Dir(exe)), "state", "grounding.db")
		if _, err := os.Stat(repoState); err == nil {
			return repoState
		}
	}
	if v := os.Getenv("HOME"); v != "" {
		legacy := filepath.Join(v, ".grounded-harness", "grounding.db")
		if _, err := os.Stat(legacy); err == nil {
			return legacy
		}
		// fall through: still return the legacy path so first-run ingest
		// creates it where users have always expected it.
		return legacy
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

func runGroundingSearch(args []string) {
	fs := flag.NewFlagSet("grounding search", flag.ExitOnError)
	dbPath := fs.String("db", defaultGroundingDB(), "Path to grounding SQLite DB")
	query := fs.String("query", "", "Search query (required)")
	limit := fs.Int("limit", 5, "Max hits to return")
	asJSON := fs.Bool("json", false, "Emit JSON instead of human-readable")
	_ = fs.Parse(args)
	if *query == "" {
		fmt.Fprintln(os.Stderr, "--query is required")
		os.Exit(1)
	}
	store, err := openStore(*dbPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "open: %v\n", err)
		os.Exit(1)
	}
	defer store.Close()

	hits, err := store.Search(context.Background(), *query, *limit)
	if err != nil {
		fmt.Fprintf(os.Stderr, "search: %v\n", err)
		os.Exit(2)
	}
	if *asJSON {
		out := make([]map[string]interface{}, 0, len(hits))
		for _, h := range hits {
			row := map[string]interface{}{
				"passage_id":    h.Passage.ID,
				"passage_hash":  hex.EncodeToString(h.Passage.PassageHash[:]),
				"score":         h.Score,
				"text":          h.Passage.Text,
			}
			if h.Source != nil {
				row["source_system"] = h.Source.SourceSystem
				row["external_id"] = h.Source.ExternalID
				row["url"] = h.Source.URL
				row["title"] = h.Source.Title
			}
			out = append(out, row)
		}
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(out)
		return
	}
	fmt.Printf("Top %d hits for: %s\n\n", len(hits), *query)
	for i, h := range hits {
		title := ""
		extID := ""
		if h.Source != nil {
			title = h.Source.Title
			extID = h.Source.SourceSystem + ":" + h.Source.ExternalID
		}
		fmt.Printf("%d. score=%.2f  %s\n   [%s]  %s\n   text: %s\n\n",
			i+1, h.Score, extID, h.Passage.ID,
			truncateLine(title, 100),
			truncateLine(h.Passage.Text, 220))
	}
}

func truncateLine(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "…"
}

func runGroundingCite(args []string) {
	fs := flag.NewFlagSet("grounding cite", flag.ExitOnError)
	dbPath := fs.String("db", defaultGroundingDB(), "Path to grounding SQLite DB")
	question := fs.String("question", "", "Research question (required)")
	searchQuery := fs.String("search", "", "Optional pre-search query (else --passage-ids must be set)")
	limit := fs.Int("limit", 5, "Max passages to retrieve via --search")
	passageIDsFlag := fs.String("passage-ids", "", "Comma-separated PassageIDs (alternative to --search)")
	model := fs.String("model", "opus", "Claude model alias")
	claudeBin := fs.String("claude", "claude", "Path to claude CLI")
	timeout := fs.Duration("timeout", 5*time.Minute, "Timeout for the LLM call")
	_ = fs.Parse(args)
	if *question == "" {
		fmt.Fprintln(os.Stderr, "--question is required")
		os.Exit(1)
	}
	if *searchQuery == "" && *passageIDsFlag == "" {
		fmt.Fprintln(os.Stderr, "either --search or --passage-ids must be provided")
		os.Exit(1)
	}
	store, err := openStore(*dbPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "open: %v\n", err)
		os.Exit(1)
	}
	defer store.Close()

	ctx := context.Background()
	var hits []grounding.SearchHit
	if *searchQuery != "" {
		hits, err = store.Search(ctx, *searchQuery, *limit)
		if err != nil {
			fmt.Fprintf(os.Stderr, "search: %v\n", err)
			os.Exit(2)
		}
	} else {
		ids := strings.Split(*passageIDsFlag, ",")
		for _, id := range ids {
			id = strings.TrimSpace(id)
			if id == "" {
				continue
			}
			p, err := store.GetPassage(ctx, id)
			if err != nil {
				fmt.Fprintf(os.Stderr, "passage %s: %v\n", id, err)
				continue
			}
			doc, _ := store.GetSourceDocument(ctx, p.DocumentID)
			hits = append(hits, grounding.SearchHit{Passage: p, Source: doc, Score: 1.0})
		}
	}
	if len(hits) == 0 {
		fmt.Fprintln(os.Stderr, "no passages available — ingest more or broaden --search")
		os.Exit(2)
	}

	fmt.Fprintf(os.Stderr, "[cite] %d passage(s) supplied to model=%s …\n", len(hits), *model)
	res, err := grounding.RunCitationAgent(ctx, store, grounding.CiteRequest{
		Question:  *question,
		Hits:      hits,
		Model:     *model,
		ClaudeBin: *claudeBin,
		Timeout:   *timeout,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "cite: %v\n", err)
		os.Exit(2)
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")

	out := map[string]interface{}{
		"cost_usd":     res.CostUSD,
		"duration_s":   res.Duration.Seconds(),
		"tokens_in":    res.TokensIn,
		"tokens_out":   res.TokensOut,
		"model":        *model,
	}
	if res.Grounded != nil {
		out["status"] = "PASS"
		out["validator_version"] = res.Grounded.ValidatorVersion()
		// Build source registry for cited passages so callers can render
		// without extra round-trips. Keyed by passage_id.
		sources := map[string]map[string]interface{}{}
		seenPassage := map[string]bool{}
		for _, c := range res.Grounded.Claims() {
			for _, cit := range c.Citations {
				if seenPassage[cit.PassageID] {
					continue
				}
				seenPassage[cit.PassageID] = true
				p, err := store.GetPassage(ctx, cit.PassageID)
				if err != nil {
					continue
				}
				doc, err := store.GetSourceDocument(ctx, p.DocumentID)
				if err != nil {
					continue
				}
				sources[cit.PassageID] = map[string]interface{}{
					"source_system": doc.SourceSystem,
					"external_id":   doc.ExternalID,
					"url":           doc.URL,
					"title":         doc.Title,
					"authors":       doc.Authors,
					"published_at":  doc.PublishedAt.Format("2006-01-02"),
					"status":        doc.Status.String(),
				}
			}
		}
		// Convert Grounded.Claims() to wire format.
		claims := []map[string]interface{}{}
		for _, c := range res.Grounded.Claims() {
			cits := []map[string]interface{}{}
			for _, cit := range c.Citations {
				cits = append(cits, map[string]interface{}{
					"passage_id":     cit.PassageID,
					"passage_hash":   hex.EncodeToString(cit.PassageHash[:]),
					"verbatim_quote": cit.VerbatimQuote,
				})
			}
			claims = append(claims, map[string]interface{}{
				"id":        c.ID,
				"text":      c.Text,
				"citations": cits,
			})
		}
		out["claims"] = claims
		out["narrative"] = res.Grounded.Narrative()
		out["sources"] = sources
		_ = enc.Encode(out)
		return
	}
	if res.ValidationErr != nil {
		out["status"] = "FAIL"
		violations := []map[string]string{}
		for _, v := range res.ValidationErr.Violations {
			violations = append(violations, map[string]string{
				"invariant": v.Invariant,
				"claim_id":  v.ClaimID,
				"detail":    v.Detail,
			})
		}
		out["violations"] = violations
		out["candidate"] = candidateToWire(res.Candidate)
		_ = enc.Encode(out)
		os.Exit(2)
	}
	out["status"] = "ERROR"
	out["raw_result"] = res.RawResult
	_ = enc.Encode(out)
	os.Exit(2)
}

func candidateToWire(c *grounding.CandidateOutput) interface{} {
	if c == nil {
		return nil
	}
	claims := []map[string]interface{}{}
	for _, cl := range c.Claims {
		cits := []map[string]interface{}{}
		for _, cit := range cl.Citations {
			cits = append(cits, map[string]interface{}{
				"passage_id":     cit.PassageID,
				"passage_hash":   hex.EncodeToString(cit.PassageHash[:]),
				"verbatim_quote": cit.VerbatimQuote,
			})
		}
		claims = append(claims, map[string]interface{}{
			"id":        cl.ID,
			"text":      cl.Text,
			"citations": cits,
		})
	}
	return map[string]interface{}{
		"claims":    claims,
		"narrative": c.Narrative,
	}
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
