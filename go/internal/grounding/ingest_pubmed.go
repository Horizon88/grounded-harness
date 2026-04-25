package grounding

import (
	"context"
	"crypto/sha256"
	"encoding/xml"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/google/uuid"
)

// PubMedIngest fetches papers from PubMed E-utilities and writes them into
// the store as SourceDocuments + Passages.
//
// E-utilities is free, no auth, but has a soft rate limit (3 req/sec without
// API key, 10/sec with). We default to 3 req/sec.
//
// Two-phase: esearch returns PMIDs, efetch returns the abstracts.
// Each abstract is split into a single Passage (whole abstract); paragraph-
// level chunking can be added later.
type PubMedIngest struct {
	HTTPClient *http.Client
	APIKey     string // optional; raises rate limit
	UserAgent  string // contact email is NCBI-recommended
	BaseURL    string // override for tests; defaults to NCBI E-utilities

	// MaxResults caps per-query results.
	MaxResults int
}

// DefaultPubMedIngest constructs a PubMedIngest with sensible defaults.
func DefaultPubMedIngest() *PubMedIngest {
	return &PubMedIngest{
		HTTPClient: &http.Client{Timeout: 30 * time.Second},
		UserAgent:  "grounded-harness (mailto:research@example.com)",
		BaseURL:    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils",
		MaxResults: 50,
	}
}

// Ingest runs an esearch + efetch + persist cycle for `query`. Returns the
// number of documents successfully ingested and the first error encountered
// (if any). Already-ingested PMIDs are upserted.
func (p *PubMedIngest) Ingest(ctx context.Context, store *SQLiteStore, query string) (int, error) {
	pmids, err := p.esearch(ctx, query)
	if err != nil {
		return 0, fmt.Errorf("esearch: %w", err)
	}
	if len(pmids) == 0 {
		return 0, nil
	}
	articles, err := p.efetch(ctx, pmids)
	if err != nil {
		return 0, fmt.Errorf("efetch: %w", err)
	}
	count := 0
	for _, a := range articles {
		if err := p.persist(ctx, store, a); err != nil {
			return count, fmt.Errorf("persist PMID %s: %w", a.PMID, err)
		}
		count++
	}
	return count, nil
}

func (p *PubMedIngest) esearch(ctx context.Context, query string) ([]string, error) {
	q := url.Values{}
	q.Set("db", "pubmed")
	q.Set("term", query)
	q.Set("retmode", "json")
	q.Set("retmax", fmt.Sprintf("%d", p.MaxResults))
	q.Set("sort", "relevance")
	if p.APIKey != "" {
		q.Set("api_key", p.APIKey)
	}
	resp, err := p.get(ctx, p.BaseURL+"/esearch.fcgi?"+q.Encode())
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != 200 {
		return nil, fmt.Errorf("esearch http %d: %s", resp.StatusCode, truncate(string(body), 200))
	}
	// minimalist parse: extract idlist
	type esearchResp struct {
		ESearchResult struct {
			IDList []string `json:"idlist"`
		} `json:"esearchresult"`
	}
	var er esearchResp
	if err := jsonDecodeStrict(body, &er); err != nil {
		return nil, fmt.Errorf("esearch decode: %w", err)
	}
	return er.ESearchResult.IDList, nil
}

// pubmedArticle is the subset of EFetch XML we keep.
type pubmedArticle struct {
	PMID        string
	DOI         string
	Title       string
	Abstract    string
	Authors     []string
	Year        int
	URL         string
	IsRetracted bool
}

func (p *PubMedIngest) efetch(ctx context.Context, pmids []string) ([]pubmedArticle, error) {
	q := url.Values{}
	q.Set("db", "pubmed")
	q.Set("id", strings.Join(pmids, ","))
	q.Set("retmode", "xml")
	if p.APIKey != "" {
		q.Set("api_key", p.APIKey)
	}
	resp, err := p.get(ctx, p.BaseURL+"/efetch.fcgi?"+q.Encode())
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("efetch http %d: %s", resp.StatusCode, truncate(string(body), 200))
	}
	// XML schema: PubmedArticleSet > PubmedArticle > MedlineCitation > Article
	type author struct {
		LastName string `xml:"LastName"`
		ForeName string `xml:"ForeName"`
		Initials string `xml:"Initials"`
	}
	type articleID struct {
		IDType string `xml:"IdType,attr"`
		Value  string `xml:",chardata"`
	}
	type abstractText struct {
		Label string `xml:"Label,attr"`
		Value string `xml:",chardata"`
	}
	type pubDate struct {
		Year string `xml:"Year"`
	}
	type articleNode struct {
		Title    string         `xml:"ArticleTitle"`
		Abstract []abstractText `xml:"Abstract>AbstractText"`
		Authors  []author       `xml:"AuthorList>Author"`
		Journal  struct {
			Issue struct {
				PubDate pubDate `xml:"PubDate"`
			} `xml:"JournalIssue"`
		} `xml:"Journal"`
	}
	type publicationStatus struct {
		Status string `xml:",chardata"`
	}
	type pubmedArticleNode struct {
		Article    articleNode `xml:"MedlineCitation>Article"`
		PMID       string      `xml:"MedlineCitation>PMID"`
		ArticleIDs []articleID `xml:"PubmedData>ArticleIdList>ArticleId"`
		History    struct {
			PubMedPubDate []struct {
				Status string `xml:"PubStatus,attr"`
			} `xml:"PubMedPubDate"`
		} `xml:"PubmedData>History"`
		PublicationStatus publicationStatus `xml:"PubmedData>PublicationStatus"`
	}
	type pubmedSet struct {
		XMLName  xml.Name            `xml:"PubmedArticleSet"`
		Articles []pubmedArticleNode `xml:"PubmedArticle"`
	}
	var set pubmedSet
	if err := xml.NewDecoder(resp.Body).Decode(&set); err != nil {
		return nil, fmt.Errorf("xml decode: %w", err)
	}
	out := make([]pubmedArticle, 0, len(set.Articles))
	for _, art := range set.Articles {
		var doi string
		for _, aid := range art.ArticleIDs {
			if strings.EqualFold(aid.IDType, "doi") {
				doi = strings.TrimSpace(aid.Value)
			}
		}
		// abstract: concatenate sectioned text
		var abs strings.Builder
		for i, t := range art.Article.Abstract {
			val := strings.TrimSpace(t.Value)
			if val == "" {
				continue
			}
			if i > 0 {
				abs.WriteString("\n\n")
			}
			if t.Label != "" {
				abs.WriteString(t.Label + ": ")
			}
			abs.WriteString(val)
		}
		authors := make([]string, 0, len(art.Article.Authors))
		for _, a := range art.Article.Authors {
			full := strings.TrimSpace(a.LastName + " " + a.Initials)
			if full != "" {
				authors = append(authors, full)
			}
		}
		year := 0
		_, _ = fmt.Sscanf(art.Article.Journal.Issue.PubDate.Year, "%d", &year)
		// Detect retraction signal in publication status (rare; many cases need PubMed RetractionIn linkage)
		retracted := false
		if strings.Contains(strings.ToLower(art.PublicationStatus.Status), "retract") {
			retracted = true
		}
		pmid := strings.TrimSpace(art.PMID)
		if pmid == "" {
			continue
		}
		out = append(out, pubmedArticle{
			PMID:        pmid,
			DOI:         doi,
			Title:       strings.TrimSpace(art.Article.Title),
			Abstract:    abs.String(),
			Authors:     authors,
			Year:        year,
			URL:         "https://pubmed.ncbi.nlm.nih.gov/" + pmid + "/",
			IsRetracted: retracted,
		})
	}
	return out, nil
}

func (p *PubMedIngest) persist(ctx context.Context, store *SQLiteStore, art pubmedArticle) error {
	if art.Abstract == "" {
		return nil // no usable text; skip
	}
	// Normalize whitespace
	body := strings.Join(strings.Fields(art.Abstract), " ")
	hash := sha256.Sum256([]byte(body))
	pubAt := time.Time{}
	if art.Year > 0 {
		pubAt = time.Date(art.Year, 1, 1, 0, 0, 0, 0, time.UTC)
	}
	docID := uuid.NewString()
	doc := &SourceDocument{
		ID:            docID,
		SourceSystem:  "pubmed",
		ExternalID:    art.PMID,
		URL:           art.URL,
		Title:         art.Title,
		Authors:       art.Authors,
		PublishedAt:   pubAt,
		RetrievedAt:   time.Now().UTC(),
		ContentHash:   hash,
		ContentLength: len(body),
		Status:        DocActive,
	}
	if art.IsRetracted {
		doc.Status = DocRetracted
	}
	if err := store.PutSourceDocument(ctx, doc); err != nil {
		return err
	}
	// Single passage = whole abstract.
	passageID := uuid.NewString()
	pHash := ComputePassageHash(hash, 0, len(body), body)
	p2 := &Passage{
		ID:          passageID,
		DocumentID:  docID,
		StartByte:   0,
		EndByte:     len(body),
		Text:        body,
		PassageHash: pHash,
	}
	return store.PutPassage(ctx, p2)
}

func (p *PubMedIngest) get(ctx context.Context, u string) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, "GET", u, nil)
	if err != nil {
		return nil, err
	}
	if p.UserAgent != "" {
		req.Header.Set("User-Agent", p.UserAgent)
	}
	return p.HTTPClient.Do(req)
}
