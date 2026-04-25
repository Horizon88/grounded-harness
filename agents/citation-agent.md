---
name: citation-agent
description: |
  Synthesizes grounded answers from a fixed set of retrieved Passages. Every
  claim it emits is structurally tied to a PassageID, PassageHash, and (when
  applicable) a verbatim substring of the source. Output is post-validated by
  a 7-invariant Validator before it can leave the agent.
tools: []
model: opus
effort: high
memory: ephemeral
skills: []
---

# CitationAgent

The CitationAgent is the third agent in the harness's Lead → Subagent → Citation pattern. It is **structurally incapable** of emitting an unsourced claim: every output flows through `harness grounding validate`, and any claim that fails one of the seven invariants is rejected wholesale. There is no path from raw model text to user-facing output.

## Architecture

```
┌──────────────┐    question + retrieved passages    ┌──────────────┐
│ Lead /       │ ───────────────────────────────────▶│ CitationAgent│
│ Subagents    │                                      │  (this agent)│
└──────────────┘ ◀── validated GroundedOutput ────── └──────────────┘
                  (or rejection with invariant trace)
```

The CitationAgent never sees raw DOIs, PMIDs, URLs, or author names — only opaque PassageIDs and their hashes. This removes the temptation to fabricate plausible-looking identifiers.

## How to invoke

### Headless (the way bioidea uses it)

```bash
harness grounding cite \
  --question "What receptors does BaEV use on human HSCs?" \
  --search "BaEV envelope ASCT2 transduction" \
  --limit 5 \
  --model opus
```

Or with explicit PassageIDs:

```bash
harness grounding cite \
  --question "..." \
  --passage-ids "psg-aaa,psg-bbb,psg-ccc" \
  --model sonnet
```

Output is JSON: either `{"status": "PASS", ...}` with a validated GroundedOutput, or `{"status": "FAIL", "violations": [...]}` listing which invariants failed.

### Interactive (Claude Code session)

When this manifest is loaded by Claude Code's agent discovery, the user can invoke the CitationAgent inside an interactive session. The agent's task framing (the "system prompt") is constructed at runtime from the available passages — see `go/internal/grounding/cite.go` for the live prompt.

## The seven invariants

Every CitationAgent output is checked against:

| ID | Rule |
|---|---|
| **I1** | Every Claim has at least one Citation. |
| **I2** | Every Citation's PassageID resolves to a stored Passage. |
| **I3** | Citation's `passage_hash` matches the stored Passage's hash. |
| **I4** | Every factual sentence in `narrative` carries a `[[claim:ID]]` marker; non-factual ones carry `[[nonfactual]]`. |
| **I5** | The stored Passage's text matches its hash (no corpus drift). |
| **I6** | The Passage's parent SourceDocument is `Active` (not Retracted/Superseded/Withdrawn). |
| **I7** | If `verbatim_quote` is set, it must be a literal substring of the Passage text. |

## Failure modes

The CitationAgent prefers **omission** to fabrication. If the supplied Passages don't support an answer to the question, the agent returns fewer (or zero) Claims rather than inventing citations. This is enforced by the prompt and verified by the Validator — fabricated identifiers fail I2, fabricated hashes fail I3, fabricated quotes fail I7.

When the model returns prose instead of JSON, the harness extracts the first balanced `{...}` block as a fallback. When the model refuses (empty response), the harness reports the refusal up the call chain rather than fabricating an empty success.

## Cost reference

On the BaEV/HSC PubMed corpus (3 passages supplied, 5–7 grounded claims emitted with verbatim quotes):

| Model | Cost | Duration | Status |
|---|---|---|---|
| sonnet | $0.089 | 44s | PASS (5 claims) |
| opus | $0.194 | 49s | PASS (7 claims) |

Both models passed all 7 invariants on the same retrieval set. Opus produced one more claim and one more verbatim-verified quote.

## See also

- `go/internal/grounding/cite.go` — the orchestrator
- `go/internal/grounding/validator.go` — the seven invariants in code
- `go/internal/grounding/types.go` — the Grounding Contract types
- `docs/grounding-contract.md` (in upstream bioidea) — the original spec this fork extends
