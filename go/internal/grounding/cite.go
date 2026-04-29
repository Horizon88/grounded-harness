package grounding

import (
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os/exec"
	"strings"
	"time"

	"github.com/google/uuid"
)

// CiteRequest is the input to RunCitationAgent.
type CiteRequest struct {
	Question     string      // research question
	Hits         []SearchHit // passages the agent is allowed to cite from
	Model        string      // claude model alias (e.g. "opus", "sonnet")
	ClaudeBin    string      // path to `claude` binary (defaults to "claude")
	Timeout      time.Duration
	SystemAppend string // optional extra system-prompt content
}

// CiteResult bundles what the CitationAgent loop produced.
type CiteResult struct {
	// Grounded is set if validation passed.
	Grounded *GroundedOutput
	// Candidate is always set (may be nil only on transport error before the
	// model returned anything).
	Candidate *CandidateOutput
	// ValidationErr is set if the candidate failed the Validator.
	ValidationErr *ValidationError
	// RawResult is the raw text from claude -p (already JSON-decoded into
	// Candidate when possible) — useful for debugging schema-violating output.
	RawResult string
	// CostUSD / Duration / TokensIn / TokensOut from claude -p metadata.
	CostUSD   float64
	Duration  time.Duration
	TokensIn  int
	TokensOut int
}

// citationSchema is the JSON Schema enforced via `claude -p --json-schema`.
// The model can produce only a CandidateOutput-shaped object.
const citationSchema = `{
  "type": "object",
  "additionalProperties": false,
  "required": ["claims"],
  "properties": {
    "claims": {
      "type": "array",
      "minItems": 1,
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["id", "text", "citations"],
        "properties": {
          "id": {"type": "string", "minLength": 1, "maxLength": 64},
          "text": {"type": "string", "minLength": 1},
          "citations": {
            "type": "array",
            "minItems": 1,
            "items": {
              "type": "object",
              "additionalProperties": false,
              "required": ["passage_id", "passage_hash"],
              "properties": {
                "passage_id": {"type": "string", "minLength": 1},
                "passage_hash": {"type": "string", "pattern": "^[0-9a-fA-F]{64}$"},
                "verbatim_quote": {"type": "string"}
              }
            }
          }
        }
      }
    },
    "narrative": {"type": "string"}
  }
}

EXAMPLE OF A VALID OUTPUT:
{
  "claims": [
    {"id": "c1", "text": "BaEV uses ASCT1 and ASCT2 as entry receptors.",
     "citations": [{"passage_id": "psg-abc", "passage_hash": "0bdee89b...", "verbatim_quote": "BaEVRLess targets the neutral amino acid transporters ASCT1 and ASCT2"}]}
  ],
  "narrative": "BaEV enters HSCs via ASCT1/2 [[claim:c1]]. (Optional framing transitions are tagged [[nonfactual]].)"
}`

// citationSystem is the system prompt that frames the task. The Grounding
// Contract is described in plain language; the JSON Schema is enforced
// post-emission by the Validator.
const citationSystem = `You are the CitationAgent in a grounded research harness.

Your task: answer the user's question by emitting a CandidateOutput with one
or more atomic Claims, where every Claim is supported by at least one Citation
referencing one of the Passages provided to you.

OUTPUT FORMAT — STRICT:
- Output ONLY a single JSON object. No prose. No commentary. No markdown
  fences. No "here is the JSON:" prefix. The first character of your output
  MUST be '{' and the last character MUST be '}'.
- The JSON object must conform to this schema:
  {
    "claims": [
      {
        "id": "<short string>",
        "text": "<atomic factual claim>",
        "citations": [
          {
            "passage_id": "<exact PassageID from the Available passages block>",
            "passage_hash": "<exact 64-char hex hash from the Available passages block>",
            "verbatim_quote": "<optional: literal substring of the passage text>"
          }
        ]
      }
    ],
    "narrative": "<optional prose; every factual sentence must contain a [[claim:ID]] marker referencing a Claim.id>"
  }

Strict content rules — every output is post-validated; violations are rejected:

1. You may ONLY cite Passages from the "Available passages" block in this
   prompt. If a Passage is not listed there, you do not have it.
2. Every passage_hash you emit MUST be the exact hex hash shown for that
   PassageID in the prompt. Do NOT invent or modify hashes.
3. If you include a verbatim_quote, it MUST be a literal substring of the
   passage text shown.
4. If the available passages do not support a claim, OMIT the claim. Returning
   a partial-but-grounded answer is correct; fabricating a citation is failure.
5. Keep each Claim atomic — one assertion per claim.
6. Use opaque PassageIDs only. Do NOT include DOIs, PMIDs, URLs, or author
   names in claim text.
7. NARRATIVE IS OPTIONAL. If you include a "narrative" field, every factual
   sentence in it MUST end with at least one [[claim:ID]] marker that points
   to a Claim.id you defined above. Pure framing/transition sentences MUST
   end with [[nonfactual]]. If you cannot reliably tag every sentence, OMIT
   the narrative — return only "claims" and skip "narrative" entirely.

Begin output with '{' now.`

// RunCitationAgent shells out to `claude -p --json-schema ...` with a system
// prompt listing the available passages, then validates the returned
// CandidateOutput against the supplied store-backed Validator.
func RunCitationAgent(ctx context.Context, store *SQLiteStore, req CiteRequest) (*CiteResult, error) {
	if len(req.Hits) == 0 {
		return nil, fmt.Errorf("at least one passage hit is required")
	}
	if req.Model == "" {
		req.Model = "opus"
	}
	if req.ClaudeBin == "" {
		req.ClaudeBin = "claude"
	}
	if req.Timeout == 0 {
		req.Timeout = 5 * time.Minute
	}

	// Build the passage block.
	var pb strings.Builder
	pb.WriteString("Available passages (you may only cite from these):\n\n")
	for _, h := range req.Hits {
		pb.WriteString(fmt.Sprintf("[%s] hash=%s\n", h.Passage.ID, hex.EncodeToString(h.Passage.PassageHash[:])))
		pb.WriteString("text: ")
		pb.WriteString(strings.ReplaceAll(h.Passage.Text, "\n", " "))
		pb.WriteString("\n\n")
	}

	system := citationSystem
	if req.SystemAppend != "" {
		system = system + "\n\n" + req.SystemAppend
	}
	system = system + "\n\n" + pb.String()

	user := "Question: " + req.Question + "\n\nProduce a JSON CandidateOutput now. Cite only the passages listed above."

	// Invoke claude -p
	cctx, cancel := context.WithTimeout(ctx, req.Timeout)
	defer cancel()
	cmd := exec.CommandContext(cctx, req.ClaudeBin,
		"-p",
		"--model", req.Model,
		"--output-format", "json",
		"--json-schema", citationSchema,
		"--append-system-prompt", system,
		"--permission-mode", "bypassPermissions",
		"--tools", "",
	)
	cmd.Stdin = strings.NewReader(user)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	t0 := time.Now()
	runErr := cmd.Run()
	dur := time.Since(t0)
	// Don't fail fast on non-zero exit — claude -p emits JSON envelopes with
	// is_error:true on auth/policy failures, which is more useful to surface.
	if runErr != nil && stdout.Len() == 0 {
		return nil, fmt.Errorf("claude -p failed (no stdout): %v\nstderr: %s",
			runErr, truncate(stderr.String(), 800))
	}

	// Parse the outer claude-JSON envelope.
	type claudeUsage struct {
		InputTokens  int `json:"input_tokens"`
		OutputTokens int `json:"output_tokens"`
	}
	type claudeJSON struct {
		Result           string          `json:"result"`
		StructuredOutput json.RawMessage `json:"structured_output"`
		IsError          bool            `json:"is_error"`
		APIErrorStatus   *int            `json:"api_error_status"`
		StopReason       string          `json:"stop_reason"`
		TotalCost        float64         `json:"total_cost_usd"`
		Usage            claudeUsage     `json:"usage"`
		SessionID        string          `json:"session_id"`
		DurationMS       int             `json:"duration_ms"`
	}
	var cj claudeJSON
	if err := json.Unmarshal(stdout.Bytes(), &cj); err != nil {
		return nil, fmt.Errorf("decode claude envelope: %v\nstdout head: %s", err, truncate(stdout.String(), 800))
	}
	if cj.IsError {
		hint := ""
		if cj.APIErrorStatus != nil && *cj.APIErrorStatus == 401 {
			hint = " — Claude Max auth has expired; run `claude` interactively to re-auth, then retry."
		} else if cj.StopReason == "refusal" {
			hint = " — model declined the task; try a different model (e.g., --model sonnet) or narrow the question."
		}
		return nil, fmt.Errorf("claude error: stop_reason=%s api_status=%v%s\nresult: %s",
			cj.StopReason, cj.APIErrorStatus, hint, truncate(cj.Result, 400))
	}

	// When --json-schema is used, claude -p emits structured_output rather
	// than result. Pick whichever we got.
	rawJSON := string(cj.StructuredOutput)
	if rawJSON == "" || rawJSON == "null" {
		rawJSON = cj.Result
	}

	res := &CiteResult{
		RawResult: rawJSON,
		CostUSD:   cj.TotalCost,
		Duration:  dur,
		TokensIn:  cj.Usage.InputTokens,
		TokensOut: cj.Usage.OutputTokens,
	}
	if rawJSON == "" {
		return res, fmt.Errorf("claude returned empty output (stop_reason=%s) — likely a refusal or schema-rejection", cj.StopReason)
	}

	// Decode the inner JSON (the schema-enforced CandidateOutput).
	type wireCit struct {
		PassageID     string `json:"passage_id"`
		PassageHash   string `json:"passage_hash"`
		VerbatimQuote string `json:"verbatim_quote,omitempty"`
	}
	type wireClaim struct {
		ID        string    `json:"id"`
		Text      string    `json:"text"`
		Citations []wireCit `json:"citations"`
	}
	type wireOut struct {
		Claims    []wireClaim `json:"claims"`
		Narrative string      `json:"narrative,omitempty"`
	}
	var w wireOut
	if err := json.Unmarshal([]byte(rawJSON), &w); err != nil {
		// Fallback: extract the first balanced {...} from the result. Models
		// occasionally emit JSON with stray prose despite the prompt.
		if extracted, ok := extractFirstJSONObject(rawJSON); ok {
			if err2 := json.Unmarshal([]byte(extracted), &w); err2 != nil {
				return res, fmt.Errorf("decode CandidateOutput (after extract): %v\nresult: %s",
					err2, truncate(rawJSON, 1200))
			}
		} else {
			return res, fmt.Errorf("decode CandidateOutput: %v\nresult: %s",
				err, truncate(rawJSON, 1200))
		}
	}

	cand := &CandidateOutput{Narrative: w.Narrative}
	for _, wc := range w.Claims {
		// assign a UUID if the model used short IDs (defensive)
		id := wc.ID
		if id == "" {
			id = uuid.NewString()
		}
		c := Claim{ID: id, Text: wc.Text, GeneratedAt: time.Now().UTC()}
		for _, wcit := range wc.Citations {
			var hash [32]byte
			if h, err := hex.DecodeString(wcit.PassageHash); err == nil && len(h) == 32 {
				copy(hash[:], h)
			}
			c.Citations = append(c.Citations, Citation{
				PassageID:     wcit.PassageID,
				PassageHash:   hash,
				VerbatimQuote: wcit.VerbatimQuote,
			})
		}
		cand.Claims = append(cand.Claims, c)
	}
	res.Candidate = cand

	// Run the validator.
	v := &Validator{Store: store}
	out, err := v.Validate(ctx, *cand)
	if err != nil {
		if verr, ok := err.(*ValidationError); ok {
			res.ValidationErr = verr
			return res, nil
		}
		return res, err
	}
	res.Grounded = out
	return res, nil
}

// extractFirstJSONObject finds the first balanced {...} substring in s.
// Brace-aware (counts depth) but does NOT parse strings, so it can be fooled
// by `}` inside string literals. Good enough as a fallback when the model
// stuck a "Here is the JSON:" prefix on otherwise-valid output.
func extractFirstJSONObject(s string) (string, bool) {
	start := strings.IndexByte(s, '{')
	if start < 0 {
		return "", false
	}
	depth := 0
	inString := false
	escape := false
	for i := start; i < len(s); i++ {
		c := s[i]
		if inString {
			if escape {
				escape = false
				continue
			}
			if c == '\\' {
				escape = true
				continue
			}
			if c == '"' {
				inString = false
			}
			continue
		}
		switch c {
		case '"':
			inString = true
		case '{':
			depth++
		case '}':
			depth--
			if depth == 0 {
				return s[start : i+1], true
			}
		}
	}
	return "", false
}
