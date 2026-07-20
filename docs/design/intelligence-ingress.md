# Hermes Intelligence Ingress

## Goal

Hermes should own ingestion of human-context sources such as Granola and Grain.
When a meeting recording completes, Hermes should pick it up, normalize it,
extract useful candidate work and context, create Linear candidate issues, and
stop there. Symphony remains the downstream execution engine and should only act
after Linear triage/workflow state says the work is implementation-ready.

## Product Boundary

Hermes is the intelligence ingress service:

- listen to or poll external human-context sources
- normalize provider payloads into canonical meeting packets
- interpret completed recordings
- plan candidate outputs
- create Linear candidate issues
- preserve source provenance and idempotency

Hermes must not:

- write code or open PRs
- invoke Symphony execution directly
- move Linear issues into implementation-ready states
- decide that implementation is required unless the source explicitly says so
- use Linear labels as a hard workflow gate

Linear is the durable handoff boundary. Symphony and later triage/implementation
agents consume Linear state, not raw meeting-provider data.

## First Slice

Implement a minimal but real `intelligence` service inside Hermes:

1. Add a Python package under `hermes_cli/intelligence/`.
2. Add a CLI command: `hermes intelligence`.
3. Support subcommands:
   - `hermes intelligence run --source granola --dry-run`
   - `hermes intelligence run --source grain --dry-run`
   - `hermes intelligence run --all --dry-run`
   - `hermes intelligence run --all --create-linear`
   - `hermes intelligence run --all --review-slack`
   - `hermes intelligence approve <candidate_key>`
   - `hermes intelligence daemon --interval 600`
4. Default to dry-run for manual CLI runs.
5. Require `--create-linear` for direct Linear writes from `run`, or
   `--review-slack` / `intelligence.slack.review_before_linear` when the
   operator wants to approve candidates before Linear creation.
6. Keep `daemon` opt-in; starting Hermes gateway/dashboard must not silently
   poll meeting providers just because credentials exist.
   On first daemon startup, persist the current provider listing as a baseline
   and route only subsequently observed recordings. Use manual `run` for an
   intentional historical backfill.
7. Create Linear issues only in the configured candidate state, defaulting to
   `Triage`.
8. Keep issue creation idempotent across reruns and across Granola/Grain
   recordings for the same meeting.

The first provider slice deliberately excluded Notion, auto-routing to
implementation states, and any Symphony changes. The Slack review slice adds a
durable approval queue, approve/edit/reject Block Kit actions through the
existing Socket Mode gateway, and a CLI approval fallback.

## Configuration

Behavioral settings live in `config.yaml`, under:

```yaml
intelligence:
  enabled: false
  poll_interval_seconds: 600
  default_sources: ["granola", "grain"]
  participant_emails: []
  create_linear: false
  linear:
    team_key: null
    project_name: null
    state_name: "Triage"
    issue_label_names: ["hermes-intelligence"]
  slack:
    channel: null
    review_before_linear: false
  interpreter:
    provider: null
    model: null
    max_transcript_chars: 120000
    temperature: 0
    force_reinterpret: false
  sources:
    granola:
      enabled: false
    grain:
      enabled: false
```

Credentials stay in `.env`:

```dotenv
GRANOLA_API_KEY=...
GRAIN_WORKSPACE_API_KEY=...
LINEAR_API_KEY=...
```

Rationale:

- Hermes repo policy says `.env` is for secrets only.
- Polling and write behavior are operational settings, so they belong in
  `config.yaml`.
- `enabled: false` and `create_linear: false` prevent accidental writes when
  credentials are present.
- `linear.team_key: null` avoids shipping Truewind-specific defaults in the
  open-source product. A configured team is required before writes.
- `participant_emails: []` preserves legacy processing. When non-empty, Hermes
  processes a meeting only when a normalized participant email exactly matches
  a configured address.

`intelligence.enabled` gates only automatic daemon work. Manual
`hermes intelligence run` remains available when `enabled: false` so operators
can test and backfill without enabling automation. `sources.<name>.enabled`
controls default source selection for `--all` and daemon mode; an explicit
`--source <name>` manual run may use that source even when its config flag is
false.

The participant filter is a root intelligence-ingress policy, not a Slack-only
delivery preference. Hermes trims and case-folds configured and provider email
addresses, then applies the filter after normalization and the existing
secret-metadata screen, but before packet persistence, interpretation, caching,
or any sink. Meetings without a matching email—including meetings whose
provider payload omits participant email—fail closed. In daemon `new_only`
mode, filtered source refs are marked observed so they are not fetched again on
every poll.

## Module Shape

```text
hermes_cli/intelligence/
  __init__.py
  cli.py
  config.py
  models.py
  normalizer.py
  ledger.py
  interpreter.py
  planner.py
  runner.py
  adapters/
    __init__.py
    base.py
    granola.py
    grain.py
  sinks/
    __init__.py
    linear.py
    slack_review.py
```

### Source Adapter Interface

Each source adapter implements:

```python
class MeetingSourceAdapter(Protocol):
    source_name: str

    def list_completed(self, *, since: datetime | None, limit: int) -> list[SourceRecordingRef]:
        ...

    def fetch(self, ref: SourceRecordingRef) -> SourceRecording:
        ...
```

The adapter must hide provider-specific API details. Callers should not know
whether Granola or Grain stores notes, transcripts, speakers, or links
differently.

### Canonical Meeting Packet

All adapters normalize into:

```python
@dataclass(frozen=True)
class MeetingPacket:
    provider: str
    external_id: str
    title: str
    completed_at: datetime | None
    started_at: datetime | None
    participants: tuple[str, ...]
    source_url: str | None
    transcript_blocks: tuple[TranscriptBlock, ...]
    note_blocks: tuple[TextBlock, ...]
    content_hash: str
```

`content_hash` is computed from stable source content after provider-specific
normalization.

### Interpreter Output

The first slice uses an LLM interpreter through Hermes' existing model routing,
not new provider-specific model code. The interpreter config resolves in this
order:

1. CLI `--provider` / `--model` overrides when present
2. `intelligence.interpreter.provider` and `intelligence.interpreter.model`
3. existing Hermes model/provider config

The interpreter runs at `temperature: 0` by default and asks for strict JSON.
Long transcripts are bounded by `max_transcript_chars` and summarized in
deterministic chunks before final extraction when needed. The prompt must
request stable, source-anchored item ids based on transcript positions or note
block indexes when available.

The interpreter returns candidate items, not implementation tickets:

```python
@dataclass(frozen=True)
class CandidateItem:
    kind: Literal["action_item", "bug", "feature_request", "decision", "context", "reminder"]
    title: str
    summary: str
    reason: str
    source_refs: tuple[SourceRef, ...]
    confidence: Literal["low", "medium", "high"]
    sensitivity: Literal["normal", "possibly_sensitive", "private"]
```

Coverage is prioritized. The first version should block only `private` items
and obvious credential/secret leakage. Normal internal business context should
be captured.

### Interpretation-Time Data Egress

Transcript and note content are sent to the configured Hermes model provider
during interpretation. Sensitivity labels are produced by that interpretation
call and therefore gate outputs, persistence, and Linear writes; they cannot
prevent the initial model call from receiving the transcript.

This is acceptable for the first slice only because:

- ingestion is opt-in via config or explicit CLI command
- writes are opt-in via `--create-linear` or daemon configuration
- model routing follows the user's existing Hermes provider configuration unless
  `intelligence.interpreter` overrides it
- the ledger and Linear sink still avoid raw transcript persistence

The CLI should print an egress warning before any manual run that will send
transcript content to a model provider. The daemon should log the same warning
at startup.

### Reinterpretation And Rerun Idempotency

The ledger is authoritative for unchanged content. If a recording has already
completed interpretation for the same `(meeting_key, content_hash)`, the runner
must reuse the stored candidate metadata and sink results instead of calling the
interpreter again. This makes reruns idempotent even when the LLM would word an
item differently.

`intelligence.interpreter.force_reinterpret: true` or a CLI
`--force-reinterpret` flag may bypass this cache for operator-driven repair.
Forced reinterpretation creates a new interpretation version in the ledger and
does not delete prior sink records.

### Output Planner

The planner decides which candidate items create Linear issues:

- `action_item`, `bug`, `feature_request`, and time-sensitive `reminder` can
  create Linear issues.
- `decision` and `context` are recorded in dry-run output and ledger metadata
  but do not create Linear issues until a Notion/knowledge sink exists.
- `private` items do not create Linear issues.
- Low-confidence items are included in dry-run output but skipped by default for
  writes.

The planner does not create implementation plans or acceptance criteria unless
the source explicitly contains them.

### Linear Sink

The Linear sink creates candidate issues with:

- title
- source/provider refs
- public source URL when available
- brief summary
- reason this may matter
- confidence and source metadata
- idempotency marker

The issue body must not dump full raw transcripts.

Linear target resolution rules:

1. Resolve configured team by `team_key`.
2. Resolve state by `state_name`, default `Triage`.
3. Resolve configured project by exact `project_name` only if set.
4. If team, state, or project resolution fails, fail closed before creating
   issues.
5. Never infer a project from unrelated issue history.

For manual `run`, writes require the CLI `--create-linear` flag even when
`intelligence.create_linear: true` is present. For `daemon`, writes require
both `intelligence.create_linear: true` and the daemon command's
`--create-linear` flag unless `--dry-run` is supplied. This intentionally makes
long-running automation require one durable config opt-in and one process-level
opt-in.

The Linear sink should use raw Linear GraphQL over HTTPS with `LINEAR_API_KEY`;
do not depend on Linear MCP for this service path. Tests should inject a fake
HTTP transport and assert request construction without live network calls.

Linear GraphQL responses whose structured error code is `RATELIMITED` are
retried at the shared transport boundary with at most three total attempts and
fixed 1-second then 2-second waits. HTTP error bodies and successful HTTP
responses with GraphQL `errors` use the same typed classification. Other
failures are not retried. An exhausted rate limit remains visible and retryable
from the Slack approval message; the existing approval claim is released so a
later click can safely try again.

### Ledger

The ledger stores metadata only under:

```text
{HERMES_HOME}/intelligence/ledger.sqlite
```

Tables:

- `source_runs`
- `source_recordings`
- `candidate_items`
- `sink_writes`

It stores:

- provider
- external id
- content hash
- meeting identity key
- duplicate group key
- interpretation version
- candidate key
- sanitized candidate fields needed for idempotent sink writes:
  `kind`, `title`, `summary`, `reason`, `confidence`, `sensitivity`, and
  source refs
- sink type
- Linear issue id/url
- run timestamps
- statuses/errors

It must not store raw transcripts, full provider payloads, full model prompts,
raw model responses, or unbounded interpretation text. Sanitized CandidateItem
fields are allowed because they are the bounded artifact needed to make
dry-run-then-write and reruns idempotent without calling the interpreter again.

Idempotency keys:

- meeting key: first slice uses provider-scoped identity
  (`{provider}:{external_id}`) for source processing
- duplicate group key: normalized title, five-minute start/completed time
  bucket, and participant overlap, used to merge likely duplicate Granola/Grain
  recordings
- candidate key: duplicate group key + provider-neutral interpreter stable item
  id when available; fallback to duplicate group key + normalized candidate
  title/summary + anchored source ref. If no duplicate group key exists, use
  provider-scoped meeting key + provider source refs.
- sink marker: written into Linear body as an HTML comment or clearly hidden
  marker such as `<!-- hermes-intel:candidate_key=... -->`

Cross-source duplicate detection is active for Linear/Slack review writes in the
first slice. When Granola and Grain likely describe the same meeting and produce
the same planned candidate identity, Hermes should create or queue one candidate
and skip the duplicate sink write. The ledger still stores candidate rows per
provider-scoped meeting so reruns can reuse each source's interpretation. This
biases toward avoiding duplicate Slack/Linear review work; the accepted risk is
that a fuzzy title/time/participant heuristic can suppress an equivalent-looking
candidate from the second provider. The five-minute bucket avoids common
provider timestamp drift, but timestamps straddling bucket boundaries can still
produce duplicate review items.

The Linear sink should also search existing candidate markers before writing.
The ledger is the fast local guard; the Linear marker is the recovery guard when
the ledger is missing, HERMES_HOME changes, or a second host runs the same
source.

## Runtime Behavior

Manual dry-run:

```bash
hermes intelligence run --all --dry-run
```

Manual write:

```bash
hermes intelligence run --all --create-linear
```

Manual Slack review queue:

```bash
hermes intelligence run --all --review-slack
hermes intelligence approve <candidate_key>
```

Daemon:

```bash
hermes intelligence daemon --interval 600 --create-linear
```

Slack review messages lead with the recording link and use the meeting title
as the link label, for example `Recording: <url|Client onboarding follow-up>`.
When no safe HTTP(S) recording URL is available, the same line retains the
meeting title and provider/source reference while marking the link unavailable.

Daemon must:

- run only when explicitly started
- acquire a process lock under `HERMES_HOME/intelligence/.lock`
- poll enabled sources
- process only completed recordings
- back off on provider/API failures
- never crash-loop on one bad recording
- log concise status to Hermes logs

## Testing Plan

Add focused tests for:

- config defaults: disabled and no Linear writes by default
- source adapter contract with fake Granola/Grain payloads
- canonical normalization and content hashing
- cross-source duplicate meeting detection suppresses duplicate sink writes for
  equivalent planned candidates while keeping per-meeting candidate cache rows
- metadata-only ledger persistence
- unchanged `(meeting_key, content_hash)` reuses stored candidates without
  calling the interpreter
- candidate key idempotency
- planner write/no-write decisions
- Linear sink request construction without network calls
- Slack review sink request construction without network calls
- Linear sink marker lookup prevents duplicate writes when the local ledger is
  missing
- Slack review queue prevents direct Linear writes when review is required
- `hermes intelligence approve <candidate_key>` creates Linear once from a
  queued review item
- CLI dry-run never writes Linear
- `--create-linear` is required for writes

Use `scripts/run_tests.sh`, not direct `pytest`.

## Verification Commands

Focused verification:

```bash
scripts/run_tests.sh tests/hermes_cli/test_intelligence_*.py
python -m hermes_cli.main intelligence run --all --dry-run
```

If the CLI dry-run needs credentials and they are absent, verify with fixture
JSON via a test-only/fake adapter path instead of making live network required
for CI.

## Risks

- Provider APIs may be unofficial or unstable, especially Granola. Adapters
  should isolate API drift behind fake-transport tests.
- Grain and Granola may record the same meeting. The first slice actively
  suppresses duplicate sink writes for equivalent planned candidates in the same
  duplicate group. The false-positive risk is bounded by title, participant, and
  five-minute time grouping, and future live smoke should revisit the merge
  policy if real data shows missed distinct follow-ups.
- Linear project/state mis-resolution can route issues incorrectly; target
  resolution must fail closed.
- Raw transcripts are useful for interpretation but should not be persisted in
  the ledger or dumped into Linear.
- Raw transcripts are sent to the configured model provider for interpretation;
  this egress is opt-in through running intelligence and is disclosed by CLI
  dry-run output.
- Slack review messages include planned issue metadata and a CLI approval
  command, not raw transcript persistence. Future inbound button handling must
  verify the Slack signing secret before it calls the approval path.
- Polling must be opt-in to avoid surprise external writes.

## Rollback

- Disable `intelligence.enabled`.
- Stop any `hermes intelligence daemon` service.
- Set `intelligence.slack.review_before_linear: false` to restore direct
  `--create-linear` behavior.
- Leave ledger metadata in place for audit/idempotency.
- Remove created Linear issues manually if a dry-run/write mistake occurs.

## Deferred Work

- Notion knowledge sink
- Slack notification sink
- UI dashboard controls
- webhook-based providers
- richer triage-agent integration
- live Granola/Grain smoke tests in AWS
- automatic service installation
