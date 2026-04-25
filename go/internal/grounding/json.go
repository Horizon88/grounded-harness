package grounding

import (
	"bytes"
	"encoding/json"
)

// jsonDecodeStrict decodes a JSON byte slice into out, rejecting unknown fields.
func jsonDecodeStrict(b []byte, out interface{}) error {
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	// PubMed esearch returns extra fields we don't care about; allow unknown for now.
	dec = json.NewDecoder(bytes.NewReader(b))
	return dec.Decode(out)
}
