# DocCheck AI Architecture

## Architecture decision

Build a small, local-first Streamlit application that runs as one Python process. Use PaddleOCR on the machine running the app, deterministic rules for document classification and field extraction, explicit checks for the three supported document types, and a downloadable PDF report. Process files in memory or in a temporary per-session directory. Do not send document content to external services or require paid APIs.

This is a document-checking aid, not an official verification service. It reports what it can read and which configured checks passed or need review. It must not claim that a document is genuine, that an admission decision is correct, or that a student is eligible under rules that have not been supplied.

The workspace had no separate proposal to compare against. This finalized design fits one beginner developer and a five-day deadline.

## Scope and simplifying decisions

- Support image files and PDFs containing Class 10 marksheets, Class 12 marksheets, and college admission forms.
- Use PaddleOCR locally. No LLM, model training, vector database, cloud service, database, queue, microservice, login system, or persistent document store is needed for the first version.
- Let the user select or confirm each document type. Rule-based classification may suggest a type; if evidence is uncertain or conflicting, ask the user rather than silently guessing.
- Compare identity only across documents uploaded in the same review, and initially compare only student/applicant name and date of birth (DOB). Never compare roll numbers, registration numbers, application IDs, or other identifiers across documents; those identifiers can refer to unrelated systems or purposes.
- Treat checks as transparent document-level consistency checks, not universal education policy. Use only rules that are unambiguous and supported by visible document content. Mark unavailable or unclear checks Review rather than inventing thresholds.
- Generate one PDF per review. Do not retain source documents or reports on the server after the session ends, except for temporary processing files. Offer the report as a download.

## Component layout and responsibilities

Keep a small set of readable modules; do not introduce framework layers, generic plugin systems, or unnecessary classes.

| Module | Responsibility |
|---|---|
| `app.py` | Streamlit upload and review screens, document-type selection/correction, result display, and PDF download. Calls the pipeline; contains no OCR or validation rules. |
| `pipeline.py` | Coordinates one review: validate inputs, prepare pages, run OCR, classify/extract, validate, compare identities, and assemble the structured result. |
| `document_io.py` | Check file type, file size and page count; render PDF pages to images; apply only necessary orientation/size handling; clean up temporary files. |
| `ocr_engine.py` | Load PaddleOCR once per app process and normalize its output into ordered OCR blocks with page, bounding box, text, and confidence. Keep OCR-specific result handling here. |
| `rules.py` | Define three explicit document profiles: classification clues, field labels/aliases, required fields, extraction rules, and supported checks. Return fields with evidence references. |
| `identity.py` | Normalize and compare only name and DOB across documents. Return the compared source values, outcome, and explanation. |
| `report.py` | Render the structured result into a readable PDF with document summaries, extracted fields, evidence, checks, comparisons, limitations, and review date. Escape untrusted text and handle missing values. |

The filenames are a suggested minimal layout. Small helpers can remain together when that makes the code easier to follow.

## Structured result format

Use ordinary dictionaries/lists (or simple equivalents) with one predictable shape from pipeline through UI and report. Do not create a generic schema framework. Each review has a review-level object containing `documents`, `identity_comparisons`, and `warnings`.

Each document result contains:

| Key | Meaning |
|---|---|
| `document_id` | Temporary identifier unique within this review, such as `doc_1`; not a student or system identifier. |
| `source_name` | Uploaded filename for display only. |
| `document_type` | Confirmed value: `class10_marksheet`, `class12_marksheet`, `college_admission_form`, or `unknown`. |
| `type_source` | `user` or `rules`, plus a short explanation of the classification evidence. |
| `ocr_blocks` | Ordered OCR evidence blocks described below. |
| `fields` | Mapping from canonical field name to a field result. |
| `validations` | List of document-specific validation results. |
| `warnings` | Input, OCR, ambiguity, or unsupported-layout warnings. |

Each `ocr_blocks` item contains `block_id`, `page_number` (1-based), `reading_order` (1-based within the page), `text`, `confidence` (0–1 if provided by OCR), and `bbox` (four page-image coordinates: `x_min`, `y_min`, `x_max`, `y_max`). Keep the original OCR text. Coordinates are in the rendered page image's coordinate system; page number and order make evidence traceable in the report. If PaddleOCR does not return a confidence, use `null`, not a fabricated value.

Each field result contains `value` (the selected raw value or `null`), `normalized_value` (only when safe and applicable), `status` (`Pass`, `Review`, `Fail`, or `Not comparable`), and `evidence` (one or more `block_id` references plus the relevant text). Include a short `reason` when a field is absent, ambiguous, or uncertain. For dates, also include `original_value`, `normalized_value` when unambiguous, and `date_interpretations` when more than one valid reading exists.

Each validation result contains `check_id`, `label`, `status`, `reason`, and `evidence` references (possibly empty when the check could not be performed). Each identity comparison contains `field` (`name` or `dob`), the two `document_id` values and original field values, `status`, and `reason`. This common shape lets Streamlit and PDF output present the same decisions and supporting evidence.

## OCR layout and spatial extraction

OCR output is more than a page-wide text string. Preserve each detected line/region as an OCR block with its text, page number, confidence score, bounding box, and reading order. Use page-local coordinates, with the top-left as the origin. Keep blocks in PaddleOCR's reading sequence where available; otherwise sort conservatively by vertical position and then horizontal position, and retain that sequence as `reading_order`.

For the first version, extract fields using nearby labels and values: match a known label/alias, then inspect the same block and nearby blocks on the same page. Use bounding boxes to identify same-line values and nearby right-side or next-line values; do not join text from distant regions or different pages just because it appears next in a flattened string. Keep a small, readable proximity rule in `rules.py`; do not build a general layout engine. If multiple candidate values are similarly plausible, mark the field Review and show the candidate evidence rather than guessing. Evidence references must point back to OCR blocks so a person can trace each extracted value to its page and location.

## Data flow

1. The user uploads one or more supported documents and selects or confirms each type. A rules-based suggestion may preselect a type, but the user can override it.
2. Input handling checks extension, file size, page count, and readability. Render PDFs page by page to images. Set explicit size/page limits to bound local processing time and memory.
3. PaddleOCR processes each page locally. Cache model initialization for the app process, but never put document contents or OCR output in a process-wide shared cache.
4. Rules suggest one of the three types or `unknown`. The user-confirmed type selects its extraction and validation profile.
5. Spatial field extraction uses OCR block text, page, reading order, confidence, and bounding box to associate values with nearby labels. Store evidence references, preserve raw text, and leave low-confidence or ambiguous values for review.
6. Document-specific checks produce Pass, Review, Fail, or Not comparable with a reason and evidence. Missing or uncertain OCR yields Review or Not comparable; it is not treated as a contradiction.
7. Compare name and DOB only between documents in the current review. Preserve original values and comparison outcomes. Never compare unrelated identifiers.
8. Show the structured results and create the PDF. Remove temporary page images and processing artifacts when practical. Keep only current-review state needed for the Streamlit screen and download.

## Date handling and identity comparison

Preserve every date exactly as OCR read it. Normalize only when the date has one clear interpretation under a documented format rule for that field/document. For example, `2025-04-03` is unambiguous ISO year-month-day; `03/04/2025` can mean 3 April or 4 March. If multiple valid interpretations remain, retain the original string, list the possible interpretations, set no single normalized date, and mark the field/comparison Review. Do not guess from locale, neighboring dates, or another document. Invalid or incomplete dates also remain unnormalized and require review.

For identity comparison, normalize names only by trimming, collapsing repeated whitespace, and case-folding. Do not reorder name parts, remove meaningful punctuation, use edit-distance/fuzzy matching, or treat initials as equal to full names. Exact normalized equality may be Pass; a clear difference is Fail; missing, low-confidence, or ambiguous values are Not comparable or Review as appropriate. DOB comparison requires both dates to have one safe normalized value. A mismatch between two unambiguous DOBs is Fail; an ambiguous or unreliable date is Review/Not comparable. Show both original values and the reason. Never compare roll numbers, registration numbers, application IDs, or any other identifiers, even if labels appear similar.

## Standard validation outcomes

Every validation and identity comparison uses exactly these outcomes:

- **Pass**: the configured check was performed using sufficiently reliable evidence and satisfied.
- **Review**: the check or extracted value is ambiguous, low confidence, or needs a person to resolve it.
- **Fail**: reliable evidence clearly contradicts a configured check or an exact identity comparison.
- **Not comparable**: the check cannot be performed because a needed field/value is absent or unusable.

Do not convert OCR confidence into an overall document score. Show per-field and per-check evidence so the user can judge it. Keep checks grouped by document type and add institution-specific rules only when grounded in an explicit source with a stated scope.

## Unnecessary complexity to avoid

- Separate frontend/backend services, containers, Kubernetes, queues, or distributed OCR workers for a local prototype.
- A database or account system when reviews are temporary and exportable.
- LLM extraction, paid APIs, embeddings, vector search, fine-tuning, or custom OCR training.
- A generic schema engine, arbitrary rule DSL, plugin architecture, or elaborate dependency injection. Three explicit profiles are simpler to debug.
- Face recognition, authenticity detection, handwriting verification, web searches, or automated admission decisions.
- Batch dashboards, audit trails, admin portals, or multi-tenant permissions.

## Main technical risks and mitigations

| Risk | Mitigation |
|---|---|
| OCR quality varies with scans, skew, handwriting, stamps, and layouts. | Start with clear printed documents; display evidence and confidence; allow type correction; return Review when uncertain. Test representative samples. |
| Layout and field names vary across schools, boards, and colleges. | Keep label aliases narrow and explicit. Do not claim broad coverage. Show unknown fields and ambiguous candidates for human review. |
| Flattened OCR text loses label/value proximity. | Preserve page, bounding boxes, confidence, and reading order; use simple same-line/nearby-block rules; avoid distant cross-page associations. |
| Date formats can be ambiguous. | Preserve original dates; normalize only unambiguous dates; list interpretations and request review when more than one is valid. |
| Education/admission rules are not universal. | Implement only checks supported by visible fields and confirmed requirements. Do not invent thresholds or policies. |
| PaddleOCR setup or initial model download may take time or fail offline. | Verify local setup on Day 1. Document model availability and show a clear error; never fall back to a remote provider. |
| Large PDFs can exhaust memory or take too long. | Enforce upload/page limits, render at bounded resolution, process sequentially, and surface progress/errors. |
| OCR output contains sensitive personal data. | Process locally, minimize retention, avoid logging text, clean temporary files, and explain session retention. |
| PDF generation can fail on Unicode or untrusted OCR text. | Use a PDF library with a Unicode-capable font; escape text, handle page breaks/long values, and cover non-ASCII names in tests. |
| Streamlit reruns can repeat work or mix session state. | Cache OCR initialization only; keep each review's documents/results in session-scoped state and key processing to file plus confirmed type. |

## Five-day implementation sequence

1. **Day 1:** Confirm Python and local PaddleOCR setup; OCR a few representative image/PDF pages. Set input limits and the structured result shape.
2. **Day 2:** Implement image/PDF loading, ordered OCR blocks with spatial metadata, and type selection with rules-based suggestions.
3. **Day 3:** Add spatial label/value extraction and transparent document-specific checks. Keep supported fields narrow and dependable.
4. **Day 4:** Add conservative name/DOB comparison, Streamlit result display, and downloadable PDF report.
5. **Day 5:** Run the three test groups below, fix high-impact issues, verify cleanup/offline behavior, and document supported layouts and limitations.

If local PaddleOCR cannot run by the end of Day 1, resolve that setup issue and reduce supported layout/input scope before adding features. Do not substitute remote OCR.

## Testing strategy

Keep three test groups separate so fast deterministic checks do not depend on OCR startup and UI tests remain focused. Use synthetic or consented, redacted fixtures.

### Unit tests

Test deterministic functions without starting PaddleOCR or Streamlit: classification including unknown/ambiguous cases; label and spatial candidate selection; result-shape consistency; name normalization; date normalization including ambiguous/invalid dates; only name/DOB identity comparison; each standard outcome; rule checks; and report text escaping/formatting helpers.

### OCR integration tests

Run PaddleOCR locally against a small fixture set: clear scan, rotated/low-quality scan, and page with irrelevant text. Check that blocks retain page number, bounding box, reading order, and confidence when supplied, and that key fields can be found with reasonable tolerance. Do not assert exact full-page OCR strings. Keep this group separate because model startup is slower and may require local model files.

### End-to-end tests

Exercise the Streamlit flow and report output for one document of each type, a multi-document exact name/DOB match, a clear mismatch, ambiguous DOB, uncertain OCR, and unknown type. Confirm displayed evidence and PDF outcomes match the structured result, and verify user correction of the suggested type. Keep these tests separate from unit and OCR integration tests.

### Manual acceptance and privacy checks

Confirm a user can upload, correct type, inspect evidence/check explanations, and download a readable report including a non-ASCII name and multi-page document. Confirm no external API calls occur, document text is not logged, temporary files are removed, and separate Streamlit sessions do not share review data.
