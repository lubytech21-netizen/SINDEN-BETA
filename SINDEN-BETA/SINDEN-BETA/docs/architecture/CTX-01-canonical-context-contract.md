# CTX-01 — Canonical Context Contract v1

**Status: DRAFT — awaiting owner approval.**
Nothing in this document is implemented in the runtime path. The accompanying
module `sinden.context.contract` defines and validates the data model only; it
is not wired into the API, `MemoryContextBuilder`, or the Rust engine.
Wiring is RTM-01. Persistence is PST-01, which depends on approval of this
document.

Contract identifier: `sinden.context/1`

---

## 1. Purpose

Define one provider-independent, SINDEN-native description of "what the model
is shown", so that:

1. Every piece of context carries its **kind**, **trust level**, **owner** and
   **provenance**.
2. Instructions and reference data cannot be confused.
3. Personal memory and shared knowledge keep separate trust boundaries.
4. PST-01 can derive a persistence schema from a settled contract instead of
   from ad-hoc dictionaries.
5. CTX-02 (budget) and ENG-01 (Rust engine) have a defined input and a defined
   record of what they changed.

## 2. What exists today (audited)

| Area | Current behaviour | Gap against this contract |
|---|---|---|
| `ContextManager` (`cognition/context.py`) | Lossless; engine output must equal input. | Operates on untyped `dict` messages. |
| `MemoryContextBuilder` | Merges memories + history + query. Memories are labelled "untrusted reference data" in text. | Memories are **appended to the system message**, so reference data sits in the highest-authority role. Personal memory and shared knowledge are not distinguished. |
| `store.save_message` | Stores whatever `role` it is given. | The HTTP layer restricts `role` to `user`, but the store does not enforce it. History is replayed with its stored role. |
| `KnowledgeRepository` / `RetrievalService` | Rich provenance fields (chunk, document, revision, license, sha256). | Provenance is not carried into the prompt. |
| `WorkingMemory`, `EpisodicMemory` | In-process, session-scoped. | Not part of any context description. |
| Rust `prepare_context` | Validates dicts and returns them unchanged. | Passthrough only; no compression. |
| `ModelRequest.messages` | Tuple of plain dicts. | Fine as the **output** format; this contract sits upstream of it. |

## 3. Normative rules

Key words MUST / MUST NOT / MAY are used as in RFC 2119.

### 3.1 Segment kinds and trust

Every item of context is a **segment** with exactly one kind. Trust is
**derived from the kind** and cannot be supplied by the caller.

| Kind | Trust | Owner | Notes |
|---|---|---|---|
| `system_instruction` | `instruction` | system | Only kind allowed to render in the system role. |
| `user_input` | `instruction` | requester | The current authenticated request. |
| `conversation_turn` (role `user`) | `instruction` | requester | Prior turn by the same authenticated principal. |
| `conversation_turn` (role `assistant`) | `reference` | requester | Prior model output; context, not authority. |
| `personal_memory` | `reference` | requester | Owner-scoped. |
| `shared_knowledge` | `reference` | none | Never owner-scoped; MUST carry provenance. |
| `episodic_event` | `reference` | requester | Optional in v1. |
| `working_state` | `reference` | requester | Optional in v1. |
| `tool_result` | `reference` | requester | Output of a tool is data, never an instruction. |

Rules:

1. A `conversation_turn` MUST have role `user` or `assistant`. Role `system`
   (or anything else) is rejected, regardless of what the store contains.
2. Content of any `reference` segment MUST NOT be interpreted as an instruction,
   a tool request, a permission grant or an approval. A model response that
   asks for an action is never authorization (README §2, "Tool and Execution
   Layer"; authorization stays in the security layer).
3. `reference` segments MUST NOT be rendered into the system role.
4. A `personal_memory`, `conversation_turn`, `episodic_event`, `working_state`
   or `tool_result` segment MUST have `owner_id` equal to the bundle's
   `requester_id`. A mismatch is a hard error, not a filter.
5. A `shared_knowledge` segment MUST NOT have an `owner_id` and MUST carry
   non-empty provenance including `source` and `content_sha256`.
6. `owner_id`, `requester_id` and `agent_id` remain distinct identities. This
   contract only ever uses `requester_id` (the authenticated principal) and
   never infers an agent identity from it.
7. A bundle with no `requester_id` MUST be rejected (fail closed).

### 3.2 Bundle

A **bundle** is the ordered, immutable set of segments for one model call.

- `contract_version` MUST equal `sinden.context/1`.
- `session_id` and `requester_id` are required, non-empty strings.
- Segment order is significant and is preserved exactly.
- `segment_id` values MUST be unique within a bundle.
- Exactly one `user_input` segment, and it MUST be the last segment of the
  bundle (the current request is the final item; reference segments such as
  memories and knowledge come before it).
- At most one `system_instruction` segment, and if present it MUST be first.

### 3.3 Losslessness and decisions

v1 is **lossless**: any transformation (Python engine, Rust engine) MUST return
a bundle whose segments are identical, in the same order. This is the current
runtime behaviour, made explicit.

For CTX-02, the contract already defines how a *lossy* step must report itself
without changing the segment model: a `ContextDecision` record
(`segment_id`, `action` in `keep | drop | summarize`, `reason`). In v1 only
`keep` is valid; `drop` and `summarize` are reserved and rejected until CTX-02
is approved. This keeps "lossy" an explicit, auditable, versioned decision
rather than an engine side effect.

### 3.4 Content integrity

`content_sha256` is the SHA-256 of the UTF-8 bytes of `content`. When present it
MUST match. For `shared_knowledge` it is mandatory (rule 5).

### 3.5 Rendering (informative in v1)

Rendering a bundle to provider messages is **not** part of CTX-01 code.
Normative expectations for RTM-01:

- `system_instruction` → one system message.
- `instruction` segments → their natural role (`user`, `assistant` history as
  recorded).
- `reference` segments → delimited, JSON-encoded blocks, each carrying its kind
  and provenance identifiers, in a non-system role (see D1).
- The renderer MUST NOT concatenate reference content into the system
  message.

## 4. Open decisions (owner approval required)

These are **not** decided by this draft. The module and tests are written so
that none of them is baked in.

| ID | Decision | Options | Impact |
|---|---|---|---|
| D1 | Role used to render `reference` segments | (a) `user` role in a clearly delimited block; (b) a provider-specific tool/context role where available; (c) keep today's system-message placement with JSON encoding | (c) is a smaller change but leaves reference data in the system role, which contradicts rule 3. |
| D2 | Are `episodic_event` and `working_state` model-visible by default? | default off / default on / per-request | Affects prompt size and leakage surface. v1 allows them in the model but does not require them. |
| D3 | `assistant` turns as `reference` | keep as reference / treat as instruction | Chosen here: reference, because model output is not authority. Reversible. |
| D4 | `segment_id` scheme | caller-supplied stable id / content-hash id | Draft requires a caller-supplied stable id (it maps to store document ids) and keeps the hash separate. |
| D5 | Enforcement point for rule 1 | contract only / also `store.save_message` | Recommend also enforcing in the store (defence in depth) in PST-01. |
| D6 | Cross-process format for ENG-01 | JSON dict per segment | Draft assumes JSON-compatible dicts via `to_dict`/`from_dict`. |

## 5. Out of scope for CTX-01

Token budgeting (CTX-02), persistence schema and migrations (PST-01, MIG-01),
runtime wiring (RTM-01), Rust changes (ENG-01), and any change to model
specifications (Dense 546B baseline and Sparse MoE target are untouched).

## 6. Acceptance for CTX-01

- [ ] Owner approves rules 3.1–3.4 and decides D1–D6 (or defers explicitly).
- [ ] `tests/unit/test_context_contract.py` passes.
- [ ] No existing test changes behaviour; no existing module is modified.
- [ ] Version string `sinden.context/1` frozen; any later change is `/2`.
