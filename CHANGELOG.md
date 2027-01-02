# Changelog

All notable changes to Kindex are documented here. Format follows [Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added
- `prime.exclude_types` keeps the listed node types out of the "Key concepts"
  section of `kin prime`, and out of the MCP `prime` prompt, for example
  `[session]` when auto-captured session nodes titled after the working
  directory crowd out real concepts. Excluded
  types are filtered as text and recall-cue candidates are admitted, so the
  next matches fill their slots; an imported fact still keeps its open
  Unknowns when `question` is excluded. The default is empty and leaves the
  prime unchanged; an unknown type name, or a longer
  setting path, is refused by `kin config set`, and an unknown type when the
  config loads. Only the user's config may set it: a
  repository's `.kin/config` cannot hide node types from the prime.
- `/crib_clear` for Claude Code 2.1.287 or newer: `kin setup-crib-clear` installs
  it, beside either adapter. It saves a session's crib notes in Kindex, clears the
  conversation and gives the notes to the fresh session, so a long session stops
  rereading its whole history on every call. If the notes can't be saved and
  read back whole, or the conversation went on meanwhile, nothing is cleared.
  Something that arrives in the last milliseconds before the clear can still go
  with it; the fresh session is then told, and `/resume` has the old conversation.
  `kin crib show` prints saved notes again.

### Changed
- The MCP server instructions, for both `kin-mcp` and `kindex-lite`, open with
  how to look something up: `search`, then `show` the relevant results, because
  search returns only the start of each node. They also point to `list_nodes`
  for listing a tag, which `search` can miss, and to `trusted_only` before a
  consequential step. The blocks from `kin setup-claude-md` and
  `kin setup-agents-md` now mention `show` too.
- The `kin-mcp` instructions fit in 4,096 characters, where Claude Code cuts
  them off by default. Agents there now see all of them.

### Fixed
- A note captured at compaction is no longer lost when the model describes one of
  its links badly (an unknown link type, a missing title, an unusable `why`) or
  one of its own fields (an unknown note type, unusable `domains`, control
  characters). The link is left out, or the field is, and the note is saved.
  Content over the limit is still refused and reported, not cut.
- What the model got wrong is recorded in `degraded.jsonl`. A type it proposed is
  named only when it is a single word, so no other text from the session is.
- `learn` and `kin add` leave out links whose type is not one of Kindex's link
  types. Links already in the graph are not changed, and a link that the model
  proposes again keeps the weight and reason it already has.
- An unknown note type no longer stops `kin add` partway, and the model can no
  longer make it create a task, session or project.
- A model reply that is not in the expected form is not taken for a text with
  nothing in it: keyword extraction is used for notes that cannot be read, or for
  the whole text when nothing in the reply can be used. Links that cannot be read
  are left out.
- `kin learn --from-inbox` leaves an item for the next run when the model's answer
  could not be had or read and nothing was found in the item without it. An item is
  kept whole as a note when its concepts don't hold what it says: it gave none with
  any text, one is already known with other text, or keywords had to stand in for
  the model. It used to be marked processed without that text.
- `kin compact-hook` prints `staged 0 capture candidate(s)` when it was given text
  and found nothing in it, so a caller can tell that from a failure (#124). Run as
  an agent's own hook it still prints nothing then.
- The extraction prompt now lists the allowed link types.

## [0.58.0] - 2027-01-01

### Added
- After the upgrade, a hook or MCP server that can't tell which graph you meant
  opens none. It says which command saves the choice, at every session start and
  in every MCP answer, until you run it:
  - You have profiles, no `default_profile`, and nothing else selects a graph:
    run `kin config --global set default_profile NAME`. To keep a default graph
    that belongs to no profile, run
    `kin config --global set default_graph_confirmed true`.
  - You have a `default_profile`, but hooks worked before on the graph of another
    profile without `roots`: run the same command with the one you mean.

  A place that would tell but can't be read (a closed folder, a link to nothing, a
  broken or locked database, a broken config file, a repository that git can't
  read) counts as a maybe: no graph opens, and the message names the place. Only a
  place where nothing is counts as no. An empty or comment-only config file still
  sets nothing.

  With one graph, or when a saved default, `roots`, the project's `profile:` or
  `KIN_PROFILE` decides, nothing changes.
- An MCP server asks for `agent_id` before it locks or claims, when a lock that
  0.57.0 or earlier made is still open under another name, or can't be read.
  Session start says so too.
- The commands that install hooks warn when `KIN_PROFILE` or `KIN_AGENT_ID` is
  set in the shell they run from, because a hook sees them only if the agent was
  started with them.

### Changed
- Commands in a terminal stop, too, at a config file that is a link to nothing,
  not a file, or a value without settings such as `[]` or `false`. Kindex took it
  for no file, or an empty one, and used the default graph. This also goes for a
  file that a project's config inherits, for `inherits` itself when it is not a
  list of files, and for a `profile` or `data_dir` that is there but blank or not a
  name. `profile:` with nothing after it still names none. The setup commands open
  no graph, so they go on.
- A profile with a blank `data_dir` or root is an error. A blank one meant the
  config file's folder, or whatever folder Kindex ran in.
- `kin profile create` stops at a config file or a `profiles` value that it can't
  read. It took a falsy one for none and wrote over it.
- No hook that Kindex installs loads `~/.profile` any more: Claude Code, Codex,
  Antigravity, Cursor, OpenCode, Grok Build and the packaged Claude plugin all
  run `kin` directly, in the environment the agent was started with.
- **Check what only your profile sets.** The hooks no longer have it, mostly
  without an error, unless the agent was started from a shell that does:
  - `KIN_PROFILE`: hooks and the MCP server stop and ask, as above. Kindex can't
    tell when you have a `default_profile` and the other profile has `roots`, or
    was used only by Codex or Cursor: the default is used. Save your choice.
    A repository with a Kindex store of its own uses that one.
  - `KIN_AGENT_ID`: locks and claims use `user@host`. With no lock open from
    before the upgrade, Kindex can't tell. Set `agent_id` in `kin.yaml`.
  - API keys: the hooks make no model calls that need one. Capture falls back to
    matching phrases and stages fewer notes for review, or none.
  - Folders on `PATH`: reviews that run on a subscription don't find `claude`,
    `codex`, `agy` or `tmux` there.
- **Run setup again for each agent you use, before you start it:** the hooks
  already installed keep loading the profile until you do. The README lists the
  commands under "Upgrading from 0.57.0 and earlier". Setup replaces only the
  hooks that Kindex wrote.
- **Trust the Codex hooks again** after setup, when Codex asks at startup or in
  `/hooks`. Codex does not run changed hooks until you do.
- The packaged Claude plugin's MCP server no longer loads `~/.profile` either. It
  looks for an installed `kin-mcp`, then for `uvx`, on `PATH` and where pipx, uv
  and Homebrew put them. Update the plugin and restart Claude Code to get it.
- The instructions that Kindex writes for agents (`AGENTS.md`, `GEMINI.md`, the
  Cursor rule and the Grok Build rule) no longer tell them to source
  `~/.profile`. Running the same setup command again with `--install` takes that
  section out of Kindex's own block and leaves the rest of the file as it is,
  the same words elsewhere included.
- The modern Claude adapter no longer skips a turn that ends while another is
  being captured, nor one whose supervisor call fails. Turns that overlap can therefore mean more calls to your model
  provider. Run `kin setup-hooks --mode modern` again to get it.
- `kin mask` says `No stored occurrences of known secret values in scanned
  tables.` when it could not read every table, and names the ones it skipped. A
  script that looks for the old sentence may miss it.

### Fixed
- The Stop hook that setup installs starts Dream when `kin` is not on the agent's
  `PATH`, as in an agent started from the desktop. It also works when Python is
  in a folder with a space in its name.
- `kin dream --detach` with `--profile` or `--data-dir` works on that graph. It
  used the default one.
- A commit whose subject or author holds a `|` is imported with the right title
  and author. Commits already imported stay as they are.
- A lock lasts its full time over a daylight saving change, and for a reader in
  another time zone.
- `kindex-remote --host` works with a loopback address other than `127.0.0.1`.
- An OpenAI stream that ends without its response is reported as an error, not
  taken as an empty answer.
- Background logs keep the time at the start of each line after a failed write.
- Many small faults in how evidence is read, ranked and checked, and in how
  search excerpts are cut at blank lines.

## [0.57.0] - 2026-12-31

### Added
- A note says whether it still holds wherever it is read: search, ask, context,
  show, lists, recent, status and session start, over MCP and the command line,
  and in tasks, watches, modes, rooms and a resumed session.
  It has ended (with the day, the reason and what replaced it), has not begun,
  is disputed by another current note, or describes a file that changed since.
  The state is worked out on each read from what the note already records, so
  there is nothing to migrate. JSON output carries it as `state`.
- Search, ask and context name the matching notes that no longer hold, up to
  five, apart from the results: `No longer in force (these match, but don't act
  on them)`. A search that finds only those says so instead of "No results".
  They take only the room that the current notes leave in a token budget. With
  no room at all `[N ended]` still says that they exist, a few tokens over.
- A state never names a note that the read itself withholds (another client's,
  one the tag filter leaves out, an unverified one under `trusted_only`). It says
  `another note, not shown here`.
  `trusted_only` still returns verified notes alone.
- `add` takes `expires`, the last day a note holds, over MCP as `edit` and
  `supersede` already did. On the command line `kin add --expires` works for
  every type of note. A dated note is saved as written: with the type and tags
  it was given, and without extraction, guessed domains, merging by title or
  automatic links, which could move the text away from its date.

### Changed
- `[stale-referent]` in search and context reads
  `[check: the file it describes has changed since]`.
- Session start shows up to ten constraints and ten directives, not three, and
  says how many it leaves out. Context blocks say how many they leave out too.
- The tools that change notes (`add`, `edit`, `supersede`, `invalidate`,
  `verify`, `link`, `learn`) refuse a field they don't have, name it and list
  the ones they take. They used to ignore it and report success.
- `kin add --expires` refuses a date that isn't YYYY-MM-DD, an empty one too.

### Fixed
- A withdrawn note (`invalidate`) no longer reads as live. Search, ask, context,
  status, attention and session start took a note's archive status and `expires`
  into account but not `invalid_at` or `valid_at`, so a rule that had been lifted
  came back as a current one, and one dated for later applied at once.
- `invalidate` keeps its reason (`disposition_code`) with the note, where every
  read shows it. It was only written to the activity log. A reason logged before
  this version is read from there.
- A withdrawn, replaced or expired task, watch, mode or room is not offered as an
  active one. A rule lifted after the attention review chose it is not handed
  over, up to the moment the hook prints, nor recorded as delivered.
- An attention hook whose next review fails still says the notes it already has.
  A note it could not print is not recorded as delivered and can be chosen again.
- Hooks and reviews that run at once in one conversation no longer undo each
  other's record of what was said, reserved, counted or switched off.
- Notes that no longer hold take no place in the keyword, semantic or recent
  window that current notes compete for. `kin codebook` and predicted notes
  leave them out.
- An export for the organisation or the public leaves out the reason a note was
  withdrawn, as it already did for a replacement.
- A stored date that no calendar can place (year 1 or 9999 with an offset) no
  longer stops a read. The note counts as ended, or as not begun.
- Expired notes no longer fill the search window and push live matches out.
- The compact hook stages decisions and open questions for review along with
  concepts. It found all three and kept only the concepts.
- What the compact hook found is kept until it is stored. The hook marked a
  transcript as read before it staged the notes, so one failed write lost them.
  Now the next run stages the ones that are waiting, without extracting again.
  The hook says how many are waiting or were refused. A note leaves the waiting
  list as it is staged, so one that was reviewed since is not staged again, also
  when two hooks read one transcript at once.
- A captured title of more than one line no longer gets its note refused.
- Many small faults in how search excerpts are cut, how dates with an offset are
  read and ordered, how extracted text is matched to its source and how imported
  evidence is checked.

## [0.56.0] - 2026-12-29

### Added
- Grok Build (xAI's `grok` CLI) is a supported client: `kin setup-grok-mcp`,
  `kin setup-grok-hooks` and `kin setup-grok-rules --install`. The graph context
  arrives with the session's first tool call, because Grok Build discards hook
  output at session start. Grok Build also runs the hooks it finds in the Claude
  and Cursor settings; once its own are installed, Kindex's hooks for those
  clients stay silent there. Reminders can wake it (`--wake grok`), supervision
  health reads its receipts, and `kin attach` reports it as a sixth harness.
- `kin attach` reports, for each agent client on the machine, whether Kindex is
  connected and used, and `kin attach --plan` lists the steps that would connect
  it. Neither writes anything.
- `kin task copy` keeps what the tool that plans a task last said about it, read
  as `planned-task/1` messages from standard input (`task_copy` over MCP). The copy shows whose task it
  is, who has it and when that was read. Claiming, changing, releasing or
  finishing it here is refused (`task_copy`), with or without force, because the
  planner would never hear of it. The highest version wins, whichever arrives last.
  Tasks that start in Kindex work as before.

### Changed
- The [function-hooks guide](docs/claude-function-hooks.md) no longer installs
  signet-eval. It installs only Kindex's hooks, says how the two work together
  where signet-eval is already there, and covers taking it off a machine.

### Fixed
- `kin kinbase sync`, `kinbase_explain` and `kinbase_status` ask Kinbase what
  stands as of the newest signed snapshot it has verified. Left to its default,
  current Kinbase answers as of the clock it recorded when the machine was set
  up, so sync archived facts signed since. A Kinbase too old for that word is
  asked without it, and sync leaves alone any key it answered as of an instant
  before one of that key's facts took effect, listing it as `answered_too_early`.
- Dream marks a pending suggestion `stale` once an endpoint has left the graph
  (deleted, archived, moved to another graph or retitled), when that endpoint
  must once have existed: a `node_id` endpoint, or a title the cross-component
  producer took from a node. These could never apply, stayed in `kin suggest`,
  and drew a "suggestions were not auto-applied" warning on every run. Other
  titles may name a concept still to be added and stay pending. The dream
  result reports `suggestions_retired`. A retired pair can be raised again
  once both nodes are back.
- A readable SQLite file without archive tables in the archive directory (a
  graph backup left there, say) no longer makes every node fail to archive
  with "Archive collision check failed". An unreadable file still refuses,
  and the failure now names it.
- A suggestion that names a superseded node by title resolves to the node
  that superseded it. The successor keeps the same title, so both matched,
  and the suggestion was refused as ambiguous in `kin suggest --accept` and
  warned about on every dream run. Only a superseded node whose successor
  answers the same name gives way; two current nodes of one title, or a node
  that reuses a retitled node's old title, are still ambiguous.

## [0.55.0] - 2026-12-26

### Added
- Read-only selected evidence manifests and shadow proposal replay. Their
  commitments do not authorize promotion or establish delivery or use.
- Chronological shadow evaluation for decision utility and read-only capture of
  prospective evidence.
- Opt-in task admission bound to current Signet receipts, with local proof and
  read-only observation records; no new grant of authority.
- Synthetic channel, topic, and decider fixtures and an owner-local versioned
  draft metadata plan editor. These are not live authorization or channel changes.

### Fixed
- `kin cron` no longer repeats its two most expensive passes when they have
  nothing to do. Graph hygiene skips an orphan whose title search found no
  connected node until its title changes or 24 hours pass, so auto-linking an
  orphan to a newly connected node can now lag by up to a day. The stale
  embedding scan judges freshness in bulk instead of joining to the vector
  table once per node.

## [0.54.3] - 2026-12-14

### Fixed
- The Claude plugin's MCP launcher (`scripts/claude-plugin/kin-mcp`) is executable
  again. Without the exec bit Claude Code failed to start the plugin's `kindex`
  server (EACCES), agents concluded Kindex was down, fell back to the `kin` CLI,
  and Signet's Kindex edit gate (which counts MCP calls) refused every edit.
- `scripts/sync-version.sh` keeps each file's mode. It renamed a `mktemp` copy
  (mode 600) over every file it versioned, which is how the launcher lost its exec
  bit at release; `test_claude_plugin_launchers_are_executable` now guards it.
- Cursor sessions now get the session-start prime like Claude, Codex, Antigravity
  and OpenCode. `kin setup-cursor-hooks` adds `kin prime --for hook --adapter cursor`
  on `sessionStart` beside the supervisor hook, and `kin prime` renders Cursor's
  `additional_context` envelope. Reinstalling is idempotent; uninstall removes both.

## [0.54.2] - 2026-11-12

### Fixed
- Incompatible embedding fingerprints and unknown legacy index identity now fail
  closed without erasing vectors, metadata or pending work. Explicit provider
  settings and ordinary indexing commands do not authorize index replacement.
  Restore matching settings to reuse the index; migration is a separate procedure.
- Semantic CLI/MCP retrieval surfaces actionable fingerprint errors instead of
  silently hiding incompatible vector results. Scheduled drains fail without
  prompts or provider calls, and unexpected embedding CLI failures exit nonzero.
- A stale `vec_meta` identity without a vector table no longer blocks creating a
  fresh index. An uninitialized optional index reports 0/N coverage as a doctor
  warning. Read-only secondary graphs retain lexical/graph results with an
  explicit warning when their vector identity differs; nonsemantic task-nearby
  and optional compact-hook context remain available.
- Fingerprint errors show stored and current provider/model/dimension/strategy,
  and `kin embed status` prints the same coverage and identity details in human
  output as it already did in JSON.

### Added
- `kin doctor` and `kin embed status` report embedding coverage, content
  freshness, quarantine and the latest retained vector update. Timestamp age alone is not
  an error, and diagnostics do not reindex, including under `doctor --fix`.

## [0.54.1] - 2026-11-09

### Fixed
- MCP Registry publication retries transient publisher download failures within
  a bounded time limit and extracts only after a successful download. The 0.54.0
  package reached PyPI, but its registry job failed on an upstream HTTP 504.

## [0.54.0] - 2026-11-09

### Changed
- Linked Git worktrees and Factory clones marked with
  `.kindex-no-index` are excluded from automatic project/session
  discovery and paid project maintenance, without an establishment bypass.
  Local context, generated artifacts, data and queued work are preserved.
- Ordinary canonical checkouts retain indexing without new approval. New
  `kin project status|wip|establish` commands manage explicit local classification.
  Existing Factory clones require marker backfill from their lifecycle records;
  existing profile/global content and queues are not reclassified. See README
  migration and Factory integration notes.
- Explicit content-indexing commands and ingestion adapters enforce the same
  transient boundary, including marked descendants and source files ingested
  into another graph. Query embeddings, local capture and generated artifacts
  remain available; exclusion does not retire existing code records.
- Session discovery resolves cwd-less encoded canonical paths when unambiguous.
  Unknown historical provenance is deferred with durable local attribution and
  visible status/cron diagnostics; unchanged transcripts can be retried after
  canonical evidence is restored. Observed transient sessions remain excluded.

### Fixed
- Embedding queue drains skip fresh complete generations and archived nodes;
  identical content/configuration can reuse local vectors despite uncertain provenance.
- Completed contextual groups survive later failures and process interruption in
  durable local checkpoints, without exposing partial generations to search.
- Drain time budgets apply between provider requests within large documents.
  Concurrent paid writers are serialized per graph without holding SQLite locks
  over network calls. Older workers must be stopped when upgrading.
- Authentication failures stop the current embedding pass; failures now include
  nonsecret diagnostics and counters, propagate into cron results, and make the
  embedding CLI exit nonzero. Checkpointing reduces replay but cannot guarantee
  exactly-once provider charges across response/commit or timeout windows.

## [0.53.0] - 2026-11-05

### Added
- `llm.timeout` configures the compact-hook extraction timeout. Kindex now derives
  the installed Claude hook's kill timeout from it (`llm.timeout` + 4s, floor 10s).
  Existing installs keep their previous 10-second hook until the Claude hook setup
  is rerun.

## [0.52.0] - 2026-11-02

### Changed
- Kindex is licensed under the Business Source License 1.1 instead of MIT.
  Production use is allowed except offering Kindex to others as a hosted or
  managed service; each version becomes available under the Apache License
  2.0 four years after its release. Releases up to and including 0.51.0
  remain available under MIT, and `LICENSE-MIT` keeps the MIT notice for
  them and for code contributed under it.

### Fixed
- Antigravity sessions launched with `agy --add-dir` (every Factory seat) got no
  Kindex context, no supervisor reviews and no health receipts, because each hook
  refused a session with several workspaces. A session now belongs to the first
  workspace in a Git worktree, in the order Antigravity reports them (launch
  directory first).
- Antigravity priming chose its topic from the directory holding `hooks.json`, so
  every session got notes about Kindex's own configuration. It now uses the workspace.
- Health counted no Antigravity Kindex use: agy reports MCP calls as one generic
  `call_mcp_tool`, and shell calls as `run_command` with `CommandLine`. Sessions that
  called Kindex hundreds of times raised `missing_use`.
- Registered automation (Kinbase's classifier) no longer exhausts the Antigravity
  health scan's bound, which left live sessions unobserved. More than 512 stored
  conversations no longer does either.
- Health no longer calls a session's identity conflicting because its receipts sit
  under both the repository and its launch directory, or because it has `--add-dir`
  workspaces. Antigravity's own record of the workspace outranks a hook receipt.
- A hook diagnostic is sent to an Antigravity model once per turn, not before every
  model call, where agents chased it instead of the user's work.
- The supervisor hook no longer tells the model to pick a profile in a workspace
  outside Git. It stays quiet and leaves a `no_worktree` health receipt.
- `kin setup-antigravity-mcp` replaces a dangling `mcp_config.json` symlink.

## [0.51.0] - 2026-11-02

### Added
- Independent reminder notification output to HTTP(S) POST, absolute file/device
  paths or inherited descriptors; new defaults discard via `/dev/null`. CLI
  `--destination` and MCP `destination` override the selected notification channel.
- Explicit headless wake/resume targets for Claude, Antigravity, Cursor and Muse,
  alongside Codex and OpenCode, retaining the creation-time session and directory.

### Changed
- Reminders with no explicit `reminders.default_channels` no longer send desktop
  notifications: the default is now the `output` channel writing to `/dev/null`.
  Explicit channel settings are unaffected. To keep desktop notifications, set
  `default_channels: [system]`.
- Codex queue outcomes are explicit. Accepted queues remain `queued`; uncertain
  submissions are parked separately from completed turns and are not
  automatically resent. Recurrences retain the prior delivery receipt and advance
  to their next distinct occurrence.
- Notifications describe the due item and intended wake separately. Output
  delivery failures are retained in reminder metadata without noisy fallback.
- Legacy system notifications now treat nonzero `osascript` exits as failures,
  retain failed-attempt receipts, and distinguish submission from confirmed display.
- Legacy unpinned `last` wake targets are refused; recreate them with a concrete
  session rather than risking delivery to an unrelated newer session.

### Fixed
- A subscription review whose saved provider conversation no longer exists
  retires it, so the next review starts fresh. AGY prunes old transcripts, and
  these sessions previously failed every review until the allowance ran out.
- Dream reports unresolvable pending suggestions once per run instead of one
  line each. They are retried on every cycle, which grew the cron log without
  bound.

## [0.50.1] - 2026-11-01

### Fixed
- Node edits now commit field changes, expiry updates, and their required
  changelog entry in one transaction. A failed write rolls back the edit;
  lock and lifecycle checks use committed state, and concurrent appends
  retain both additions or report an explicit SQLite conflict.
- Node edits return the snapshot captured inside the edit transaction, so
  post-commit access-time bookkeeping cannot report a durable append as
  failed and cause a duplicate on retry. Deferred embedding-queue failures
  remain observable as warnings without undoing the committed edit.
- A refused nested edit leaves the caller's existing transaction untouched.
  Direct edits retain access-time refresh inside the atomic transaction,
  including successful no-op edits, without adding a spurious changelog entry.
- User-level configuration paths follow the current HOME, including isolated
  invocations that change it after importing Kindex.
### Changed
- Codex reminders queue prompts to a target session when it has an active
  writer. A successful queue response confirms acceptance, not consumption or
  execution; a prompt can remain pending until the session resumes.

## [0.50.0] - 2026-10-30

### Changed
- `kin ask` and MCP `ask` defaults are for agents asking about their own
  graph again. 0.49.0 made the configuration measured on LoCoMo,
  LongMemEval-S and BEAM (F25) the default without noting it here; on a
  coding graph it read about 16k tokens of evidence per question, answered
  at reasoning effort xhigh once a graph passed 1,000 nodes, could take
  "today" from the date of the last imported conversation, and applied
  answering rules written for those benchmarks' judges. That configuration
  is now `ask.preset: benchmark` (every option set explicitly still wins),
  and the published scores are reproduced with it and `--as-of`. The agent
  defaults:
  - The wall clock, unless `--as-of` is given (`fixed_clock`,
    `archive_clock` and `archival_time` off).
  - No reasoning escalation: `hard_effort`, `large_effort` and
    `dialogue_effort` are empty, and the named-dialogue planner is off.
  - No second reading of a declining draft (`reread` off), so answers
    stream again.
  - The judge-oriented rules (`details`, `recall_only`, `episode_scope`,
    `dialogue_focus`, `inference_candidates`, the LongMemEval question-shape
    rules) and every large-memory (BEAM) option off.
  - `wide_context_tokens` 8000, `max_output_tokens` 4000 and
    `timeout_seconds` 120.
  - A question that gets a detail wrong is told what the record says
    (`ask.premise_corrections`).
- MCP `ask` without `answer` returns about 4,000 tokens of evidence (8,000
  for a count, list or summary), the size `context(level="evidence")`
  returns, instead of the answer model's budget.
- Directives `kin digest` reads from imported chats stay out of the
  session-start prime, attention's candidates and the standing directives
  until confirmed
  (`kin set-state <id> confirmed true`; `ask.digest_directives` takes them
  all). Per-person profiles are written only with `conversations.profiles:
  true`.
- Kindex reads and writes text files as UTF-8, including project `.kin/config`,
  inbox items, and scheduler state. On Windows, older Kindex versions could
  write non-ASCII text using the system code page. Files containing only ASCII
  need no conversion. An invalid UTF-8 inbox item is left pending, and invalid
  scheduler state is left unchanged; Kindex reports the affected path so it can
  be repaired manually.

  If a previously written text file reports an encoding error, stop Kindex's
  background jobs and back up the original file and the selected Kindex graph
  database. Confirm the file's original encoding before conversion; cp1252 is
  common on older Western Windows installations but is not guaranteed. For a
  file confirmed to be cp1252, create a UTF-8 copy with Python:

  ```python
  from pathlib import Path

  source = Path("PATH_FROM_THE_ERROR")
  raw = source.read_bytes()
  try:
      raw.decode("utf-8")
  except UnicodeDecodeError:
      pass
  else:
      raise SystemExit("Already valid UTF-8; inspect its text instead")
  candidate = source.with_name(source.name + ".utf8")
  candidate.write_bytes(raw.decode("cp1252").encode("utf-8"))
  print(candidate)
  ```

  Review the copy's text and, for a Git-tracked file, its diff before replacing
  the original. Then restart Kindex and retry the failed operation. Git tracks
  selected `.kin` artifacts, but `.kin/local/` and database files are ignored;
  generated `.kin/index.json` and `.kin/code-map.json` are not complete database
  backups. Preserve those local files during repair.

  Git attributes can also transform tracked `.kin` text during checkout or
  `git add`. Kindex now adds UTF-8/LF rules to `.gitattributes` when creating
  tracked `.kin` text. Commit that file with the artifacts.

### Added
- Explicit read-only source preparation through `kin context-query` and MCP
  `query_context`, with independently budgeted retained handoff. Session evidence
  capture, inspection and projection preserve exact source bindings; resume
  includes evidence only with `--include-evidence` and its original session ID.
  Ordinary search, resume and hooks retain their defaults.
- Experimental practical-memory and correction-reference CLI/MCP operations for
  explicit source-span indexes, retained evidence, exact references and selective
  expansion. Practical-memory features require explicit request flags; optional
  handoff and incoming-note navigation remain off, and metadata encoding defaults
  to `full`. `lossless_common` is an explicit encoding option. No automatic
  capture, dreaming scheduler, provider call or human beta is activated. Packing
  can reduce serialized bytes; the fresh comparison found no recall improvement,
  and organizer effectiveness remains unproven.
- Optional offline recall cues (`recall_cues.enabled`, disabled by default):
  bounded explicit CLI/MCP build and status operations maintain a separate
  lexical sidecar with exact source support and source-only answer evidence.
  Source changes invalidate cues until rebuilt. Forward migration v16 adds
  sidecar metadata and FTS tables without changing authoritative nodes.
- Optional adaptive Sim cadence (`sim.adaptive.enabled`): bounded intervals,
  quiet-result backoff, provider failure cooldowns, and finite scoped controls.
  `kin sim attention|backoff --duration-seconds N` requires `--conversation-id ID`
  or explicit `--store`; `clear-control` removes that override. Matching local
  MCP controls use the selected graph. Attention never overrides enablement,
  privacy, or budget gates. Advice expires and tracks generated, emitted, and
  explicitly acknowledged states; `kin sim ack --conversation-id ID --review-id ID`
  acknowledges an emitted receipt. `control-status` shows sanitized state.

- `kindex-remote` serves the graph to agents on other machines over streamable
  HTTP behind Cloudflare Access (extra `kindex[remote]`). It binds loopback
  only, verifies the Access JWT on every request, refuses a foreign Host
  header, and serves an allowlist of graph tools; nothing that runs a
  command, reads a host path or ingests from the host is reachable.

### Fixed
- Conversation claim revisions now include source expiry, and retraction clears
  that conversation's claim bookkeeping so identical re-imports can regenerate
  claims. Legacy revision keys refresh once on the next explicit claims backfill,
  which may use the configured model budget; claims remain off by default.
- Query handoff now rejects an entire selection containing an unknown evidence
  ID, including mixed valid/unknown selections, without returning retained text.
  The independent source baseline remains available, with bounded missing-ID
  omissions in the empty handoff.
- Session evidence rejects durable locators with mismatched selected project or
  profile. New source-context/evidence CLI commands report SQLite failures as
  generic unavailable errors instead of exposing traceback or SQL details.
- `kin ask` counts only imported conversations and their digests as a large
  memory, not code, notes and sessions, and reads the wide evidence budget
  only for conversation text that has no digested facts.
- Named-dialogue detection reads only conversation chunks: two "Key:"
  lines in a code module or a decision ("Language:", "Rationale:") no longer
  count as two people talking, and no longer move "today" or pull in
  dialogue rules. Speaker names are stripped from search terms only there.
- MCP `ask` with `answer=true` applies the same per-question reading rules
  as `kin ask`.
- Expiry is checked against real time, never against a fixed archive clock.
- `--as-of` dates search recency as well as the prompt, with or without
  `fixed_clock`.
- A reread or verification with `hard_effort` unset uses `ask.effort`, as
  documented, instead of high.
- MCP `ask` with `answer=true` drafts from the same answer prompt as `kin
  ask` (particulars, count readings and the other per-question guidance).
- Scoring search candidates no longer records them as used: only returned
  nodes are, so a deep search does not reset hundreds of nodes' decay.
- Attention no longer treats a mutating `git` command as pure read-only
  inspection. The read-only list named subcommands, so `git stash`, `git tag
  v1`, `git branch feature`, `git config key value`, `git remote add` and
  `git reflog expire` counted as inspection and the reminders for them never
  fired. Those subcommands are read-only only in their inspecting form
  (`git stash list`, `git tag -l`, `git branch`, `git config key`,
  `git remote -v`, `git reflog`).
- Attention tells a `git branch` listing from a `git branch` creation. A
  verbosity flag is not a listing switch: `git branch -v feature/x` creates
  the branch, and `-v` only makes a listing louder. The listing switches
  (`--list`, `--merged`, `--contains`, `--points-at`, `--remotes`) take a
  pattern or a commit-ish, so their argument is never a name to create. The
  option-shaped writes are writes too: `git branch --set-upstream-to=<upstream>`,
  `--unset-upstream` and `--edit-description` change the branch configuration
  without naming a branch, and `git config edit`, `git config -e` and
  `git config --edit` open the file for editing, while `git config get <key>`
  reads a single value.
- Attention also treats `git reflog drop` and `git reflog write` as actions,
  while `git config --get-color` and `--get-colorbool` remain read-only even
  when given an optional second argument.
- Embedding replacement validates complete vectors and publishes atomically;
  failed jobs rotate behind untouched jobs. Vector search refills candidates up
  to SQLite's 4,096-candidate limit and batches node hydration without access writes.
- Cron isolates store failures and maintains registered project queues using
  trusted execution settings and bounded passes. Busy hooks skip within a short
  lock deadline and record degraded health instead of waiting for a worker.
- Storage rejects invalid node types before insertion, import, restore or derived
  copies. Archive collisions preserve both copies for explicit review, including
  legacy edge restore conflicts. Existing malformed data is not rewritten.

## [0.49.0] - 2026-10-14

### Added
- `code_ingest.exclude` in `.kin/config` lists fnmatch globs that `kin ingest
  code` leaves out, on top of the built-in and Unity excludes rather than in
  place of them. Patterns match each file's path relative to the git
  repository root, so `client/Assets/Licensed/*` names the same files whether
  the ingest targets the root or `client/`. A single string is read as one
  pattern and an empty `exclude:` as none. The next full ingest retires nodes for files a new pattern covers
  and restores them if the pattern is removed; nodes archived by hand stay
  archived, and a run cut short by `--limit` retires nothing.
- Optional known-secret masking. `secret_mask: {files: [~/.profile]}` in the
  user config makes every value of a selected `NAME=VALUE` line become `$NAME`
  wherever Kindex stores or shows text: all store writes, ingestion, MCP tools,
  hooks, FTS and embedding inputs, and every output path, so older rows come
  out masked too. `keys` selects names (case-insensitive substring, `*` glob;
  default: names containing KEY, TOKEN, SECRET, PASSWORD and similar) and
  `min_length` (default 8) skips short values. A project's `.kin/config`
  cannot set it. `kin mask scan` (MCP `mask_scan`) counts stored occurrences
  per key name and location without printing values; `--apply` snapshots each
  database, rewrites them, rebuilds FTS and requeues embeddings. kindex-lite
  reads this one setting from the user config.
- `kin setup-muse-mcp` registers `kin-mcp` as an optional stdio server in Muse's
  `~/.config/muse/settings.json` (`--uninstall`, `--dry-run`). It refuses to write
  while a legacy `mcp_servers` key is present, because Muse then ignores every MCP
  server, and uses the absolute `kin-mcp` path because Muse passes MCP children a
  small environment allowlist.
- Turn-level conversation claims (`conversations.claims`, off by default).
  `kin digest` reads a user/assistant conversation message by message and
  records atomic claims in place of its per-conversation facts, each tied to
  the message it came from (its place in the conversation and its words).
  Dialogue between named speakers keeps its facts. `kin digest --claims` gives
  conversations digested earlier claims without digesting them again.
- `kin ask` options, all off by default: `ask.rank_order` (evidence most
  relevant first), `position_order`, `position_labels`, `fact_sources` (a
  claim shown with the words it came from), `surface_first` /
  `surface_first_asked` (the earliest matching statement instead of the
  latest), and `evidence_only` (return the assembled evidence with no answer
  or verification call).
- Reasoning effort `none` is accepted by `ask.effort`, `plan_effort` and
  `hard_effort`.

### Changed
- Supervisor health counts Kindex use by a Claude session's subagents as use by
  the session, so a session that delegates its Kindex work is no longer
  reported `missing_use`. A recent session's `subagents/agent-*.jsonl` files
  are scanned for Kindex calls only: their work does not make the session look
  active, they never form a session of their own, a row naming a different
  session than its directory is ignored. The newest 16 per session (64 in all)
  are read; older ones are skipped, never a reason to report Claude
  observation unavailable. A flat `agent-*.jsonl` beside the sessions is no
  longer read as a session.

### Fixed
- Under a bound root, `kin config set --global` and `kin profile create` no
  longer write the real `$HOME/kin.yaml` when the root's config directory
  cannot be created (a `.config` that is a file, say); they write
  `<root>/kin.yaml`. `kin profile create --config` resolves its path beneath
  the bound root, as `kin config set --config` already did.
- `kin setup-codex-hooks` says that Codex runs new or changed hooks only once
  they are trusted, at its startup review prompt or in `/hooks`; until then
  they do not run, SessionStart included.
- Supervisor health no longer raises `observation_unavailable` for a healthy
  Claude session whose first prompt (a pasted image, say) is larger than the
  64 KiB the checker reads from the start of a transcript. It takes the
  session's project and id from the latest rows instead, if they match.
- A model that rejects a low reasoning effort (`minimal`, `none`) keeps the
  higher efforts it accepts. The rejection used to mark the model as taking no
  effort at all, so every later call on it, high-effort ones included, was
  sent without one.
- An ignored reminder no longer re-notifies every 20 minutes forever. Each
  consecutive automatic snooze doubles the last (15 min, 30 min, 1 h, ...) up
  to `reminders.auto_snooze_max` (default 24 h). A manual snooze, or a
  recurring reminder's next occurrence, starts the backoff over.
- Packaged Claude plugin hooks expand `${CLAUDE_PLUGIN_ROOT}`.  The generated
  commands single-quoted it, so bash ran the literal path relative to the
  session's cwd and every hook failed with "No such file or directory".

## [0.48.1] - 2026-10-06

### Fixed
- MCP Registry confirmation retries transient failures and propagation delays with
  bounded attempts, and requires the exact server name, release version, and
  official latest flag. Registry backfills load the verifier from the workflow
  commit while publishing the selected release tag.
- The public MCP server card lists all 70 registered tools, with a parity test
  preventing omissions, and the release guide points at the current repository.

## [0.48.0] - 2026-10-06

### Added
- `kindex-lite --repo PATH` starts an MCP endpoint bound to one repository's
  local graph, with no global/profile fallback, a fixed tool allowlist, and
  repository-bound Kinbase operations. Local memory, tasks, sessions, and
  coordination remain available without host-history ingestion or executable
  reminders. Kinbase defaults to sync/explain reads; `--allow-kinbase-submit`
  enables submission and write-capable status, while `--no-kinbase` omits all
  Kinbase tools. `kinbase_submit` / `kin kinbase submit` submit explicit agent
  evidence through Kinbase's native intake, retaining its derivation/admission
  receipt without requesting authority ratification.
- `kin ingest conversations --directory DIR` stores chat transcripts (JSON or
  JSONL: `{"id", "date", "messages": [{"role", "content", "name"}]}`) without
  loss: whole messages packed into dated `document` nodes of at most 4,000
  characters, linked in order. A digest pass (`kindex.conversations`) records
  the user's standing instructions as `directive` nodes and summarizes
  conversations of 6,000 tokens or more; short conversations are read from the
  user's side only, and task setups ("respond only with OK until ...") are not
  directives.
- The digest pass also writes down each conversation's facts as dated nodes
  (`conversations.facts`, on by default): self-contained statements with
  names, numbers and the date they happened (relative dates resolved against
  the conversation date), including what the assistant recommended. `kin ask`
  lists retrieved facts by date above the conversation excerpts. A fact is a
  sentence where an excerpt is a page, so they let `kin ask` answer from a
  small context; the pass reads each conversation in full once. From the facts
  it also writes a profile of each person they are mostly about (what was
  recorded, then conclusions marked likely), rebuilt when those facts change
  and removed with a retracted conversation; `kin ask` shows the profiles of
  the people a question names, except for dates, counts, orderings and
  summaries, where the dated evidence is the better source.
- A conversation file entry may carry `"expires": "YYYY-MM-DD"` (its nodes and
  everything derived from them stop surfacing after that date) or
  `"retracted": true` (it, its summary and facts, and directives no other
  conversation gave are removed). Re-ingesting a conversation reconciles it:
  appended, edited and removed messages update the stored nodes and links, and
  a changed conversation is digested again.

### Changed
- Agent instructions preserve Kindex databases as durable state, commit project
  `.kin/config` and `.kin/index.json` with code, and use `kin repo-memory publish`
  only for explicitly selected shareable evidence. Complete JSONL serialization,
  reconstruction, and source-reference rebinding remain planned work; this update
  does not migrate databases or make them disposable.
- Snapshot merge guidance now states that same-ID conflicts can select one side.
  Preserve the input snapshots and relevant knowledge before regeneration;
  successful merging or selected exports do not prove complete recovery.
- The [knowledge migration guide](docs/canonical-knowledge-migration.md) separates
  current preservation steps from the planned canonical JSONL architecture.
  Reinstall client instruction blocks to receive the corrected guidance. If
  both `.kin/knowledge.json` and `.kin/knowledge.jsonl` exist, publication and
  import refuse until their records are explicitly reconciled into one artifact.
- `kin ask` answers from dated evidence in one model call (`kindex.answer`).
  The question's wording sets its kind (a single fact, a count or list, a
  date, an ordering, a summary, advice), which picks the evidence budget, the
  answering rules sent and the answer's form; an LLM planner that writes the
  searches is optional (`ask.plan`). The model sees the matching nodes dated
  and oldest first, with today's date (`--as-of`) and the standing directives,
  within 5,000 tokens for a single answer and 16,000 for counts, lists,
  orderings, advice and judgements (summaries half again; the wide budget too when the
  graph holds no facts). Conversation excerpts show only the messages that
  share a word with the question, with one message either side, and relative
  dates in them carry the date they mean ("next month [= October 2023]"). In
  a terminal the answer is shown sentence by sentence as it is written. A question
  that points at a time ("10 days ago", "last month") brings that span
  forward; a count lists facts ahead of excerpts; a question naming several
  things searches for each. Previously it saw five results truncated to 500
  characters, with no dates. Settings live under `ask:` (`plan`, `top_k`,
  `context_tokens`, `wide_context_tokens`, `excerpt`, `rules`, `samples`,
  `effort`, `readings`). Without an LLM it still prints search results. The
  LLM budget is checked before every model call; the context budget covers
  every section, and what did not fit is reported to the caller. Stored text
  is escaped so evidence cannot pose as a directive. The `ask:` and
  `conversations:` sections decide LLM spend, so a repository's `.kin/config`
  cannot set them, and `ask:` values are bounded.
- The MCP `ask` tool returns what `kin ask` answers from: the matching nodes
  dated and oldest first, with today's date and the standing directives,
  within `kin ask`'s budgets (or `max_tokens`), each named by its title and
  ref. Counting, listing and ordering questions search deeper and say when the
  evidence may be incomplete. It makes no model call unless `answer=true`,
  which drafts the answer with `kin ask`'s pipeline. `context` gains
  `level="evidence"` for the same form; its default tier is unchanged.
  Directives read from Kinbase are not standing instructions, and Kinbase
  evidence keeps its governance note in both.
- The OpenAI provider passes system instructions, reasoning effort and JSON
  schemas. It retries rate limits and server errors only for callers that ask
  (`kin ask`, `kin digest`), within an optional overall deadline; hooks get no
  retries.

## [0.47.0] - 2026-10-03

### Added
- Kindex is a Claude plugin you can install by name:
  `claude plugin marketplace add wandercom/kindex`, then
  `claude plugin install kindex@kindex`. Its MCP server uses an installed
  `kin-mcp` and otherwise runs this release through `uvx`, so the plugin works
  without a separate install. Its hooks do nothing until `kin` is installed,
  instead of failing every prompt. The manifest is ready for Anthropic's plugin
  directory.
- New repo knowledge artifacts are written as `.kin/knowledge.jsonl`; an existing
  `.kin/knowledge.json` keeps its format. Publish and import refuse a repo that
  has both until they are merged, so neither file's records are dropped.
- MCP captures record graph-bound source references that survive restarts, and
  `show` can resolve them read-only (`resolve_sources`).
- Prices for Claude Opus 4.8, 5 and 5.5, Sonnet 5 and 5.5, and Fable 5.1.

### Changed
- The Claude mod (`kin setup-hooks --mode modern`) installs on Claude Code
  2.1.287 and newer when that host's `claude plugin validate` accepts it; it
  previously refused everything but 2.1.274. Last verified on 2.1.288.
- An unpriced model is costed at the highest known rate, so budget caps fail
  closed; prices resolve through `us.anthropic.` prefixes and date suffixes.
- Prompt text audited for current Claude models: the MCP instructions, prime
  directives, tool descriptions, skills and generated CLAUDE.md/AGENTS.md blocks
  use plain wording, and the `learn` tool describes what it actually creates.

### Fixed
- `kin` imports again on Python 3.10 and 3.11, which `requires-python` has always
  promised: a 3.12-only f-string in `cli.py` (since 0.36.1) and `datetime.UTC` in
  `vectors.py` broke every command there. CI now byte-compiles the package on 3.10.
- LLM replies are read by block type. On models that think by default the first
  block is a thinking block, and a refusal has no text, so extraction, `kin ask`,
  attention, Sim and reinforcement silently returned nothing there. Those models
  also get `max_tokens` headroom for thinking.
- `kin ask` uses each model's real minimum cacheable prompt length.
- Opening a graph created before graph identities no longer fails with
  "database is locked" while another process is writing.

## [0.46.0] - 2026-10-01

### Added
- MCP reads in a repository-local session can consult both the selected project
  graph and configured user graph, with explicit per-call `auto`, `project`, and
  `global` scopes on retrieval, listings, and diagnostics. Session-qualified
  references keep results usable for follow-up node, task, and watch operations.
- Scheduler logs (`cron.log`, `cron-error.log`, `reminders.log`,
  `reminders-error.log`, `dream.log`) now stamp every line with the local
  time it was written, e.g. `2026-09-29T14:36:02-07:00 Checked [hoo3]: 0
  fired`. The launchd plists, crontab lines and detached dream runs set
  `KIN_LOG_TIMESTAMPS=1`, and `kin` prefixes its stdout/stderr lines when
  that variable is set. Interactive and piped output is unchanged. Re-run
  `kin setup-cron` to pick it up on an existing install.
- `kin export --active-only` excludes retired and superseded nodes, including
  predecessors replaced by a successor outside the selected audience.

### Fixed
- Session-tag `update`, `segment`, `pause`, and `end` require an explicit tag
  name in the CLI and MCP tool. Missing or blank CLI names now exit with status
  2 instead of silently selecting another active session.
- Graph exports use a stable schema per audience and deterministic node/edge
  ordering. Directed relationships retain their stored direction on import;
  public/org exports preserve existing privacy omissions.
- Derived MCP writes route qualified global evidence to the user graph and
  refuse ambiguous or cross-store links before creating nodes. Contextual
  tasks routed outward retain the selected project association for `task_list`.
- Repository `edit_policy` no longer governs an explicitly selected profile,
  global, or external primary store; it still applies to repository-owned local
  storage. Graph diagnostics remain source-separated and global reads stay
  read-only.

## [0.45.0] - 2026-09-28

### Added
- Two Kinbase query tools sit beside `kinbase_sync`: `kinbase_status` reports a
  repository's certification, trusted fact count and open Unknowns, and
  `kinbase_explain` answers one exact logical key with the reducer steps and the
  evidence that would change it. A withheld Company snapshot degrades a
  projection to repository evidence without failing, so a repository that lost
  Company and one that never had direction read alike until `kinbase_status` is
  asked. Neither records the asking; `kinbase_status` does run Kinbase's own
  due-maintenance sweep, which closes apologies already past their deadline and
  is bounded by what is overdue rather than by how often it is called.
  Generating a whole task brief stays `kinbase project`, outside the tool
  surface: it records the query and may open an Unknown, which an agent calling
  it in a loop would turn into noise in the queue people read.

### Fixed
- Desktop health alerts identify the agent session they came from, so an alert
  names which session is unhealthy rather than leaving it to be guessed (#66).

## [0.44.1] - 2026-09-23

### Fixed
- `kin doctor` now reports legacy bare-`claude` task ownership in the current
  project store; `--fix-task-owners` opt-in repairs only old task-execute or
  unmarked records, releases expired claims, and preserves modern hook claims.
- Store selection is intentionally ordered: `--project-path`,
  `KIN_PROJECT_PATH`, or `KIN_PROJECT`; then a present repository-local
  store; then configured `data_dir`; then `~/.kindex`. Git tracking never
  filters lookup: a selected tracked `.kin/local` is explicitly refused with
  the cleanup remedy instead of silently falling back to another store.

## [0.44.0] - 2026-09-21

### Added
- Routed capture-candidate creation is available through both `kin candidate
  create` and the MCP `candidate_create` tool. The CLI accepts one bounded,
  strict JSON envelope on standard input and both surfaces return redacted
  receipts, keeping unreviewed capture text quarantined.

### Fixed
- Per-prompt Kindex context reaches the model again on Claude Code 2.1.274.
  The modern adapter's `prompt.submit` hook attached retrieval and supervisor
  context after `next()` resolved, which 2.1.274 discards ("not attached, the
  prompt had entered"). It now computes the context first and passes it down
  with the prompt. The kin side still redacts the query and lookback, and
  session state keeps only the text that entered after inner redaction.
- Supervisor health no longer reports `missing_use` for sessions that use
  Kindex through the CLI. Native observation now counts `kin <subcommand>` run
  through Bash or Codex's shell tools, the kindex-modern `memory` and `task`
  tools, and `supersede`, `verify`, `invalidate` and `changelog`. Command text
  is classified in memory and never stored.

### Changed
- The modern Claude adapter is qualified on Claude Code 2.1.274; `kin
  setup-hooks --mode modern` now requires that version.

## [0.43.2] - 2026-09-17

### Added
- `kin supervisor-register --agent <host> --session <id> [--project <dir>]`
  lets a tool that drives a host non-interactively register the session it
  started as automation. Supervisor health excludes it as it does Kindex's
  own review sessions; Kinbase's Antigravity classifier runs were reported
  as unscoped host activity (`observation_unavailable`).

### Fixed
- On macOS the maintenance job no longer unloads itself. `kin cron` repacks
  its interval at the end of each run, and the synchronous `launchctl
  unload` ended that run before the `load` that followed, so the job stayed
  unloaded and the applied interval was never recorded; every `kin
  setup-cron` repeated it. The reload now runs from a detached helper once
  launchd reports the job idle.
- `kin setup-cron` keeps the interval the adaptive repack last applied, as a
  crontab re-install already did, instead of writing `check_interval` over
  it.
- A launchd plist already at the wanted interval is reported unchanged and
  the interval recorded; it was reported as an unrecognized plist, so the
  interval was never recorded.

## [0.43.1] - 2026-09-17

### Fixed
- An empty project store (any read creates one) no longer makes every
  unscoped call in the repository ambiguous while the home store holds work;
  the home store is used until the project store has work of its own. The
  ambiguity refusal names the kin-mcp remedy (`KIN_PROJECT`, or `data_dir` in
  the user config).
- An absolute or trailing-slash spelling of `~/.kindex` no longer turns
  `--project-path` and `KIN_PROJECT` into no-ops.
- `kin config set` (without `--global`) writes only the project's own
  `.kin/config`, `kin.yaml` or `conv.yaml`; it wrote into the first ancestor
  `.kin/config` it found, reconfiguring every sibling repository.
- A new store is created and version-stamped in one transaction. A store an
  earlier build left half-created (tables but no version) is finished on
  open, with its full-text index rebuilt; it was migrated from v1 on every
  open and never opened.
- The full-text index is updated only when a node's text changes (title,
  content, aka, intent, domains); every weight and access-time write rewrote
  the node's indexed text. Existing stores get the narrower trigger on open
  as a definition-only repair (no data changes, so no versioned migration
  or full-database snapshot; see REVIEW.md).
- Reading a node records its access at most once every ten minutes instead of
  taking the write lock on every read.

## [0.43.0] - 2026-09-17

### Changed
- Coordination belongs to its participants: only a conversation's creator or
  members may end it while it is live, or set or clear its standing
  messages, and only the creator may clear another agent's message
  (`coord_end` and `coord_inject` take `agent`; `kin coord ... --force` acts
  as the operator). Standing messages expire with the conversation's TTL,
  and no TTL exceeds 7 days.
- A wake reminder's `last` session is resolved when the reminder is created
  (the current host session, or the newest Codex rollout) rather than when
  it fires; an OpenCode `last` with no current session is refused. Wake
  options without `--wake` are refused, and the wake directory defaults to
  the creator's.
- The prime's token budget is a ceiling on everything drawn from the graph.
  Key concepts keep at least 40% of it, the other sections give way in a
  fixed order (due reminders last), and one closing line says what was left
  out. Kindex's own session directives sit outside the budget.
- Search confidence is each source's score over its best match: the only,
  tied or weakest real match is no longer reported as 0.000.
- A missing `--config` file or project path is refused instead of falling
  through to the home store; every relative profile `data_dir` is anchored
  to the config that declared it, so cron and routing open the same graphs.
  A symlinked `.kin` chain is never selected implicitly.
- The activity log keeps 365 days (cron prunes it).
- Schema v15 indexes Kinbase rows by repository on existing stores (only
  fresh stores had the index) and rebuilds an early-v7
  `injection_pheromone` table with its `(node_id, context)` key, keeping its
  rows; `kin doctor --fix` performs the same rebuild on a current store.
- The MCP `kinbase_sync` tool runs only the `kinbase` found on PATH and stops at a
  time budget, which also caps each `kinbase explain` call.

### Fixed
- The reminder sweep holds its lock through a whole action; renewed to the
  120-second base TTL, it expired under a 300-second action, and another
  sweep could fire the same reminder.
- A manual `kin remind exec` settles the reminder, so a completed one-shot
  stops firing; the MCP `remind_exec` no longer lifts a stale poller's pause.
- A wake session id, model or agent that could be read as an option never
  reaches the agent's argv, including from rows written before this check.
  A failed claude action keeps its stderr, and action results keep both ends
  of a long output.
- Ending an ended conversation keeps its message count; conversation
  lookups, membership and cleanup are filtered in SQL rather than in a
  500-row window; starting a conversation archives expired ones.
- Collab and activity hook paths no longer write `last_accessed` on every
  SessionStart and prompt, and prompt cooldown rows are pruned.
- A failed prime or prompt-check section (collabs, reminders, tasks, the
  session tag), and a malformed conversation, is recorded in the degraded
  ledger instead of being swallowed.
- Context evidence notes name their node and appear only for rows the tier
  rendered. The trusted-only note counts every omission reason, including a
  stale referent. The token estimate counts text with few spaces by its
  size.
- MCP: a node is never merged into itself; the prime header counts the
  graph; `add` and `learn` create only addable types; `changelog` keeps the
  boundary day (and `kin changelog --actor` filters in SQL); every refusal
  form counts as a failed health outcome; list, search and orphan outputs are
  clamped; `invalidate` honours locks and names the server's actor;
  resources and prompts answer memory-unavailable; `status` shows schema
  drift; `search` applies the client scope; one project-path resolver
  replaces the `getcwd`/`$PWD` reads.
- `prompt-check` context is plain text with graph text neutralised and
  actions summarised. A malformed hook command exits 1 rather than
  argparse's blocking 2, and `supervisor-hook` degrades like the other hook
  surfaces.
- Codex hook timeouts are seconds (SessionStart was 5000). The Claude
  PreCompact hook no longer computes context the host discards. A legacy
  install writes no `enabledPlugins` key.
- `kin doctor --fix` adds the columns a current-version store lacks,
  backfilling expression defaults, and a store with a meta table but no
  version row is migrated from v1. Read helpers treat only a missing table
  as empty.
- Loading config reads a legacy `.kin` file in place; opening a repo-local
  store upgrades it to `.kin/config` (a store cannot be created beneath the
  file), moving it aside before writing so a failure never loses it.
- `cron` reports failing steps, runs one pass at a time, and skips the
  embedding coverage scan. A failed cron or remind check says why on stderr.
- Health failures are signalled and their receipts kept pending; the
  supervisor notice re-arms after a good state; review-failure alerts carry
  their reasons and survive a wording change.
- Sim and Advocate output is bounded; only a failed Advocate command counts
  as an escalation failure; an evicted review is marked and its admission
  key released. The Sim drain worker keeps the caller's stamp decision.
- Dream stages dedup near-misses for review, checks merge guards before
  snapshotting (counting a refused pair once), and bounds deep-dream
  prompts; MCP refuses deep dreams.
- Suggestions are deduplicated in either order and against rejected pairs.
  Merge-mode graph import ignores decayed local weight. Sessions link to
  hyphenated project names. The attention lock no longer leaks a descriptor
  when contended.
- `scripts/sync-version.sh` works with GNU sed, and
  `make validate-mcp-registry` fails unless `ALLOW_SKIP_REGISTRY=1`.
- Tests: CI installs tmux and tree-sitter-rust so those tests run, and sets
  job and per-test timeouts; subprocess tests run with an isolated HOME.

### Security
- The Linear adapter sends its API key in-process instead of on a `curl`
  command line.
- GitHub Pages no longer publishes `docs/reviews`.

## [0.42.0] - 2026-09-17

### Changed
- A task claim is held by a host session (`<agent>:<session_id>` on the
  modern lane, with `%` and `:` escaped in the agent): completing,
  cancelling or reopening a task another agent or session has a live claim
  on is refused (`task_claimed`) unless forced (`--force`, `force=true`),
  and the holder may refresh its own claim.
  `task_done`, `task_update` and `task_cancel` take `agent` and `force`.
- Publishing refuses a release tag that does not name the committed project
  version (`scripts/check-release-version.py`), instead of rendering the tag
  into `pyproject.toml` and shipping a wheel whose own version and changelog
  named the previous release.

### Fixed
- Host hooks (`prime --for hook`, `compact-hook`, `prompt-check`,
  `stop-guard`, `attention-hook`) never run a schema migration: a pending
  one is reported on the degraded line with its remedy (`kin doctor --fix`)
  instead of copying the whole database inside the host's timeout. A
  migration snapshot is written under a `.partial` name and renamed when it
  validates, and a partial left by a killed process is removed by the next
  snapshot.
- The prime's recent activity names only nodes that still exist, are
  active and unexpired, under their current title; a deleted node, an
  archived one or a reminder is counted without its title. Only the scan
  for titles is capped; the per-action totals count every entry.
- The prime summarises a reminder's action (mode, the size of its command
  and instructions, a digest over both and a preview marked when cut)
  instead of showing a truncated command beside a call to run it, and names
  the real commands (`--reminder-id`).
- `task_execute` answers scope, store and policy refusals, database
  errors and Git timeouts as `{ok: false, error}` instead of raising them as
  tool errors.
- Scheduled maintenance finds repo-local graphs the modern lane opened (and
  any `.kin/local` graph a scan walks, choosing the populated layout as the
  store does), fires their reminders, and prunes their expired candidates,
  nodes, claims and locks. The registry honours `KIN_NO_SCHEDULER_WRITES`
  (`1`, `true`, `yes`) and locks portably.
- A session enqueued for reinforcement while a drain is grading is kept, and
  two drains never pay to grade the same conversation. A drain leases its
  jobs in the queue, so a drain that dies loses none; a retried job goes
  behind the rest, and one whose trace never fits the per-call estimate is
  set aside after three attempts (`reinforce.dead_letter`).
- A weight-decay run no longer rewrites a snapshot row for every node and
  edge: a suppressed row's snapshot is created once and kept until the row is
  written, and snapshots of deleted rows are removed. A row written since its
  snapshot decays from the last run.

### Security
- Stored graph text in the prime and in context blocks is marked as data,
  and cannot open or close a tag, start or underline a heading, or open or
  close a code fence (backtick or tilde), so a node cannot pose as Kindex's
  own directives. This covers every rendered field: titles, content,
  aliases, domains, tags, provenance, edge types and a rule's fields.

## [0.41.1] - 2026-09-17

0.41.0 was tagged but never published (its publish workflow failed on a
timing-sensitive test, now made independent of runner load); 0.41.1
supersedes it.

### Fixed
- The Stop/PreCompact capture hook extracts only transcript text it has not
  extracted before. It read the transcript from the top on every turn, paying
  for the same LLM extraction each time and never reaching later turns.
- Hook LLM requests are bounded by the hook's budget with no retries, and
  every other request by a 60-second timeout (the SDK default was ten
  minutes with two retries); a timed-out extraction counts its input against
  the budget. `prompt-check` queues its attention review and waits at most
  `--deadline-ms` (default 1000) instead of judging inline.
- Antigravity hooks that cannot resolve their workspace still answer in the
  protocol (a PreToolUse decision, JSON on PreInvocation and Stop), and the
  permission gate runs before the workspace is resolved.
- kin-mcp returns the remedy with a configuration refusal ("Ambiguous Kindex
  scope ... Select --project-path ..."), and `task_execute` no longer needs
  the legacy store to name the agent.
- A queued attention review (from `attention-hook` or `prompt-check`) is
  judged with its client's and instance's `agents` overrides; one an instance
  enabled was dropped as disabled by the background drain.
- Search names only neighbours a reader may see: an archived, expired,
  other-client or (under `trusted_only`) untrusted neighbour's title no longer
  appears beside a result, in the prime or in any context format.
- Standing orders the query's own text matches; a graph neighbour or vector
  hit that does not match the query no longer outranks the best match
  because it has any standing. The whole-table standing probe on every
  search is gone.
- `trusted_only` recall filters every candidate before the result window,
  so verified matches ranked below a page of unverified rows are found (the
  matches are ranked once, however many are refused), and the withheld
  count covers them, each node once.
- The session prime's topic comes from the project (its root directory and
  git remote) instead of every word of the absolute working directory.
- The budget ledger is shared safely: every write re-reads the file under a
  lock and replaces it atomically, and spend checks follow the file, so a
  concurrent worker's spend is no longer erased (two $0.40 calls used to
  leave one entry under a $0.50 limit). An unreadable ledger is kept beside
  the file (which stays in place), reported in the degraded ledger, and
  replaced by one that stops spending for the rest of that day, instead of
  failing every LLM feature or forgetting what was spent. A ledger that can
  be neither read nor kept is left alone and stops spending on every day.
- Reminder actions:
  - an action is claimed from the stored reminder, so a sweep never reruns
    an action finished meanwhile (by `kin remind exec` or another sweep), and
    a reminder cancelled while its action runs stays cancelled;
  - a failing action gets three attempts per occurrence (a recurring
    reminder stays on its occurrence, retried after the automatic snooze,
    and a worker that died mid-run used its attempt) and is then set aside
    (`exhausted`) until the next occurrence or a manual exec;
  - claude actions are capped by `max_budget_usd` (`--max-budget-usd`), not
    by five turns, and a spent budget or turn limit is final;
  - a runner finishes when its command exits even if the command started a
    background service, decodes output leniently, and kills the whole process
    group on timeout (also when the command closed its output first) or when
    the runner itself is interrupted;
  - one reminder the store refuses to rewrite is paused and reported instead
    of ending the sweep for every reminder after it.
- Scheduled jobs (launchd and cron) run with the installing shell's PATH and
  the agent CLIs' directories, and launchd jobs start in the home directory;
  agent CLIs are also looked up in the usual install locations. Re-run
  `kin setup-cron` to update an installed scheduler; each re-run refreshes
  the PATH and keeps a crontab line's schedule.
- Coordination names address one conversation: starting a second live
  conversation with an active one's name is refused (it silently took over
  every post, read, inject and end addressed by that name), a name that
  reaches more than one live conversation is refused with their ids, and the
  hooks point at the conversation's id.
- `coord_read` honours an explicit `since_id` for a member (it was raised to
  the member's read cursor, so a re-read from 0 printed "No messages.") and
  leaves the cursor alone; a cursor read that finds nothing says how many
  messages were already read.
- The scheduler interval is decided for the machine, not per store: the
  job runs at the shortest interval any store that reported in the last day
  wants (recorded in `$XDG_STATE_HOME/kindex/scheduler-state.json`), and with
  no reminder pending anywhere it keeps an hourly maintenance cadence. A profile (or the only graph) with no pending
  reminder used to unload the single launchd job, and nothing reloaded it,
  so reminders, ingest, embedding, decay and dream all stopped.
- `kin setup-codex-hooks` (and uninstall) change only handlers whose command
  is exactly one Kindex installed (recorded in `kindex-hooks.json`, so a
  moved `kin` executable still owns them), keep other handlers in the same
  entry, back up `hooks.json` before rewriting it, and leave an unchanged
  file alone. A handler that merely mentioned "kindex", or shared an entry with a
  Kindex handler, was replaced.
- The test suite no longer touches the machine's scheduler: creating a
  reminder in a test repacked the developer's real launchd job or crontab
  (and, with a fresh store, unloaded it). `KIN_NO_SCHEDULER_WRITES=1`
  leaves the scheduler untouched, including for child processes.
- The claude-web adapter writes its concept and project edges (every one
  failed on an unknown keyword and was swallowed), and re-ingesting a grown
  conversation updates only its content, domains and metadata, keeping the
  weight, audience, aka, intent, standing and a title renamed by hand.
- The code adapter retires modules and classes whose file or definition is
  gone (and restores them if they return), so deleted and renamed files no
  longer live on in the graph or in `.kin/index.json`. A run cut short by
  `--limit` retires nothing, and a node archived by hand stays archived.
- `kin watch` ingests current Claude Code transcripts (its reader knew only
  the old top-level shape), and session scans skip subagent and workflow
  transcripts, which were titled after their directory and crowded real
  sessions out of every scan.
- `verify`, `invalidate`, `edit`, `supersede`, `link`, `lock`/`unlock` and
  `coord_attach` (MCP and CLI) resolve a title to the one active node that
  carries it and refuse a title that names more than one
  (`title_collision`); a verification by title could land on an archived
  twin while the live node stayed unverified. An id still names its node,
  and title lookups prefer an active node, then the most recently updated.
- cron no longer re-suggests a cross-component pair that was already raised,
  in any state (once 100 newer suggestions existed it re-inserted the same
  pairs every pass, and it re-suggested rejected pairs); accepted
  suggestions older than 90 days are pruned.
- The session prime shows an imported Kinbase node's governance label and
  open Unknowns on the node's own entry, as context blocks already did.
- A session launched from a repository subdirectory no longer reports
  `missing_hooks`: the hook receipt is also recorded under the launch
  directory, where native activity is observed.
- The stale-embedding reindex applies its limit to stale nodes; it took the
  limit first, re-selected the same fresh top rows every pass, and never
  reached the rest.

### Security
- Collab text from peers (authors, lock holders, standing-message setters,
  titles, focus, bodies) is rendered on one bounded line with `<`, `>` and
  `#` neutralized, so it cannot close the hook's context envelope or forge a
  Kindex heading.

## [0.40.0] - 2026-09-17

### Fixed
- Hook surfaces (`prime`, `prompt-check`, `attention-hook`, `stop-guard`,
  `compact-hook`, agent hooks, `cron`) degrade per R2.1 on a configuration or
  scope refusal (such as "Ambiguous Kindex scope") instead of exiting 2 and
  blocking the host on every tool call; the refusal is recorded in
  `degraded.jsonl`. Commands still print the remedy and exit 2. Scripts that
  keyed on a hook's exit 2 for a configuration error must read the ledger.
- `attention-hook` records a failure in the degraded ledger instead of
  swallowing it.
- A refusal recorded before any configuration loaded goes to
  `~/.kindex/degraded.jsonl` (an explicit `--data-dir` keeps its own ledger),
  and `kin status` / `kin doctor` read every ledger an event may have been
  written to, merged in time order.
- `degraded.jsonl` timestamps carry microseconds, so events merged from two
  ledgers keep their order.
- The degraded ledger keeps mode 0600 when its size cap rewrites it.
- A supervisor review allowance that runs out is no longer reported as a
  sustained review failure.
- The slow-graph archive keeps each node's and edge's whole stored row, and
  `kin archive restore` puts it back: audience, standing, aka, intent,
  referent, the clocks, verification and the original provenance survive a
  round trip (the archive kept 15 of 28 node columns and deleted the rest).
  Restore no longer turns `prov_who` into a string or mints a person node per
  character, restores edges with their weight and provenance, keeps an edge
  to a still-archived node until that node returns (from any archive file),
  and refuses to overwrite a node that is already live. Archives written
  before this change restore their preserved columns correctly.
- Archival no longer fails on a node that has pheromone or co-activation
  rows, and one node that cannot move is skipped and reported (`kin status`,
  `kin archive run`) instead of stopping every later cycle; a failed cycle is
  reported by `kin cron` instead of read as zero.

### Security
- Content a `git clone` delivers is no longer authority for the legacy CLI,
  `kin-mcp` or the cron sweep (the modern hook lane already refused it):
  - a store whose files a repository tracks (a committed `.kin/local`, or a
    tracked directory a repo's `.kin/config` names as `data_dir`) is refused,
    and cron neither registers nor sweeps one (a registered graph that becomes
    tracked leaves the registry), so a reminder shipped in a clone can no
    longer run its shell action. Inside a worktree, a store git cannot vouch
    for (git missing, timed out, or refusing the repository) is refused too.
    Only the store actually selected is checked: `--data-dir` or a user
    profile replaces the repository's. The refusal gives a quoted
    `git rm -r --cached` command for a store that is your own.
  - a repository's `.kin/config` (and anything it inherits) can no longer set
    `sim`, `llm`, `embedding`, `budget`, `agents`, `attention`, `profiles`,
    `default_profile`, `project_dirs`, the host transcript directories, `user`
    or `agent_id`, nor any `reminders` setting except `remind_kindex_usage`
    (channels, actions and scheduling); these come only from
    `~/.config/kindex/kin.yaml`, and `kin doctor` names any the repository
    tried to set. Repositories that set these keys must move them to the user
    config.
  - a new `.kin/local` store is always git-ignored.

## [0.39.2] - 2026-09-17

### Added
- Schema v14: `suggestions.identity_kind` is added, with its node-id backfill, to
  stores that were already at v12 or v13 when the column was introduced;
  `kin doctor` no longer reports drift that `--fix` cannot repair.
- A supervisor hook refused for a non-worktree scope leaves a `refused` health
  receipt, so `missing_hooks` stops firing on deliberate non-repo sessions, and
  session summaries show `hook_state`.

### Fixed
- The pre-commit version sync counts MCP tools registered through the `_tool`
  guard, no longer fails half way on a zero count, and syncs every release
  surface from `pyproject.toml`.

### Notes
- Every store takes its usual pre-migration snapshot on first open with this
  version; restart long-lived `kin-mcp` servers after upgrading, since an older
  build refuses a migrated store.
- 0.39.0 and 0.39.1 were tagged but never published (their publish workflows
  failed on release-metadata drift); 0.39.2 supersedes them.

## [0.38.0] - 2026-09-13

### Added
- Subscription-backed supervisor reviews through installed Antigravity, Codex,
  and Claude clients, with private stdin prompts, explicit native session resume,
  scoped health exemptions, and no automatic API fallback.
- Fully offline supervisor reviews through installed local Ollama weights.
  Loopback transport rejects cloud-backed models and redirects, bounds lock waits,
  total request time and output, and persists reported token counts without a
  dollar charge. Offline grounding uses local full-text search and graph data.
- Shared durable conversation and daily attempt limits for installed-agent and
  Ollama reviews, with low-allowance notices and live conversation overrides.

### Fixed
- Conversation-specific cadence and budgets now apply consistently. Trusted
  settings can be inspected without repository configuration hiding them.
- Native reviewer identities survive first-turn interruption when supplied by
  the client; optional health-registration failures preserve valid results.
- Intentional reviewer hook exemptions match exact registered sessions.

### Changed
- Copyright and repository links identify Wander. The canonical MCP Registry
  name is now `io.github.wandercom/kindex`; the PyPI package remains `kindex`.
- API dollar budgets remain separate from review-attempt limits. Reviews can be
  disabled or switched among API, installed-client, and offline modes without
  resetting recorded usage. Existing backend selections remain unchanged.

### Qualification boundaries
- A small local model qualified offline queue, inference, receipt persistence,
  next-hook delivery, and allowance notifications; advice quality is not certified.
- Ollama is a trusted local service, not an operating-system network sandbox.
  Installed clients remain subject to their providers' availability and quotas.

See [supervision and notifications](docs/supervisor-health.md).

## [0.37.0] - 2026-09-12

### Added
- Shared periodic goal, trajectory, adherence, and validation reviews for Claude,
  Codex, OpenCode, Antigravity, and Cursor. Trusted configuration controls review
  providers, cadence, budgets, and optional Advocate escalation.
- Independent health monitoring distinguishes hook execution, agent use, review
  outcomes, advice delivery, and explicit usefulness feedback. A durable inbox
  and native macOS desktop alerts surface sustained issues without a mail daemon;
  root mail remains a separate opt-in. Acknowledgment, recurrence, cooldowns, and
  transport retries persist across checker restarts.
- Kinbase interoperability verifies signed source bytes, preserves source identity
  and effective times, and distinguishes raw evidence from reduced snapshots.
  Schema 13 adds provenance-limited standing. Shared exports scrub nested private
  paths and contact data without rewriting signed source events.

### Fixed
- Project hooks and MCP resolve the same durable project store; conflicting
  populated stores are diagnosed and preserved instead of silently selecting an
  empty graph. Explicit personal and company scopes remain separate.
- Implicit home/project ambiguity requires an explicit scope selection. Modern
  Claude sessions reset their review windows and fence stale asynchronous work.
- Shared graph exports redact local `file:` URLs, including nested metadata and
  identity keys, while preserving HTTPS evidence and stable associations.
- JSON/JSONL graph transfers are atomic, preserve lifecycle and provenance, and
  keep imported verification as evidence rather than granting local authority.
  Replays are idempotent; conflicting claims fail without partial writes.
- Doctor checks actual FTS postings, repairs corruption transactionally, and keeps
  repeated repairs idempotent.
- Stale, evicted, and superseded reviews receive exact terminal receipts. Idle
  sessions do not acquire false missing-hook alerts solely from elapsed time.
- Trusted historical recall applies the requested evaluation date consistently.
  Native session scans report incomplete coverage when a scan limit is reached.
- Durable review claims and worker handoff preserve queued work through crashes
  and overlapping admissions. Recovery reports uncertain paid attempts without
  automatically repeating them. Persisted alert payloads are validated on read.
- Explicit Kinbase unknowns retain their source identity across raw and reduced
  refreshes; signed-source and graph-transfer timestamps share strict validation.

### Qualification boundaries
- Native advisory delivery was exercised in Claude, Codex, OpenCode, and
  Antigravity. Cursor's adapter and session metadata have automated coverage;
  authenticated model delivery and IDE activity discovery remain unverified.
- Desktop submission and advisory delivery do not prove a person read the output
  or found it useful. Explicit feedback records that distinction.

See [supervision and notifications](docs/supervisor-health.md).

## [0.36.2] - 2026-09-10

### Added
- Optional Claude function-hook adapter, qualified against 2.1.263, with repo-local
  task routing, contextual retrieval, quarantined turn capture and visible owner
  health. Modern and legacy adapters are separately selected; no legacy handlers
  run through the modern adapter.
- Versioned typed task service with scoped operation IDs, atomic mutation/receipt/
  audit-outbox commits, optimistic versions, durable replay, cancellation and
  explicit reconciliation. Native task-state tools do not fall back to Claude's
  ephemeral list. Agent execution controls are unaffected.
- signet-eval capability negotiation and pre-effect semantic admission. Kindex owns
  task/knowledge data; signet-eval owns local coding-model policy and host redaction.
  Signet's outward-world product is not an installation dependency.
- `.kin/knowledge.json` transport for explicitly selected shareable semantic
  evidence and relationships. Clone imports remain quarantined; no implicit
  Personal fallback or unsigned Company authority.

### Fixed
- Legacy Claude hooks migrate from explicitly supported prior executable locations
  while preserving custom commands.
- Full pytest validation runs on pull requests and main pushes using the same job
  that gates release builds and PyPI publication.
- Automatic reminder snoozes preserve the action execution cutoff, preventing
  stale actions from being revived by notification retries.
- Claude advisory context no longer emits a permission auto-allow.
- Shared credential sanitizer protects Kindex-owned persistence, logging, export,
  candidate, model and embedding boundaries without entropy-based destruction of
  ordinary hashes/IDs. Historical cleanup and host pre-hook logs remain separate.
- Task reopen/terminal-claim transitions, claim ownership, scoped pagination,
  dependency validation, atomic linked creation, date parsing and CLI error codes.
- Hook installation tracks exact owned commands, preserves foreign siblings,
  reports unknown wrappers, backs up settings and uses correct Claude timeout units.

See [function-hook boundaries and migration](docs/claude-function-hooks.md).

## [0.36.0] - 2026-09-02

### Added
- **Real paused-session resume and reversible lifecycle retirement.** `kin tag
  resume` and MCP `tag_resume` now reactivate a paused tag for the exact project
  before rendering its bounded trusted context. Completed, unlinked session leaves
  become eligible for the slow archive after 60 days during `kin cron` step 8 or
  `kin archive run`, and restore with their lifecycle history intact. Active,
  paused, linked, and newer sessions remain in the fast graph. Archive cycles
  and `kin archive list` report IDs found in both fast and slow stores after an
  interrupted move; both copies are preserved rather than reconciled from ID
  equality alone.
- **Bounded, reviewable Dream domain links.** Dream, Kindex's background
  knowledge-consolidation pass, now emits sparse representative
  proposals instead of writing every shared-domain pair as a semantic edge. Dry-run
  output lists the exact proposed pairs. The pending queue is capped per graph by
  `reminders.dream_max_domain_link_suggestions` (default 50), rotates across
  domains, and never recreates an accepted or rejected pair.

### Changed
- **Breaking metric semantics: graph health now measures semantic topology.**
  Session lifecycle nodes and legacy `dream-cycle domain co-membership` edges are
  retained for history but excluded from traversal, components, bridges, and
  orphan counts. CLI and MCP output distinguish semantic node/edge counts from
  stored counts and emit `metrics_schema: 2`; consumers of the old metrics
  should recalibrate their baselines.
- **Deep Dream suppresses redundant summaries across runs.** Candidate clusters are
  deduplicated by overlap and stable member signature before generation, and active
  summary nodes' recorded members prevent the same cluster from being summarized
  again. Candidate and representative ordering is stable across weight decay.
- **Schema v12 creates an automatic recovery point before migration.** The first
  open of an older graph uses SQLite's backup API to snapshot the complete
  pre-migration state under the database's dedicated `snapshots/.../migrations/`
  directory, validates its SQLite integrity and source schema, records the path
  durably in database metadata (and in `kin changelog` on normal stores), and
  refuses to migrate if any safety step fails. Snapshot directories/files are
  owner-only, failed partial files are removed, concurrent new-version processes
  serialize through a dedicated rollback-journal SQLite lock and recheck the
  schema, and migration snapshots are not subject to
  the ten-file rotation used for automated-merge snapshots. The migration
  canonicalizes project paths and preserves duplicate active sessions as paused
  history, marks them
  `duplicate-active-session-migration-v12`, then creates the partial unique
  active-tag index and suggestion-pair index. Suggestions also persist whether
  endpoints are titles or immutable node IDs; ambiguous title resolution is
  refused instead of selecting a row arbitrarily. `kin tag list --status paused`
  exposes the reason, while `kin status` exposes the recovery point. A Kindex
  build also refuses to open a schema newer than it understands instead of
  operating on it silently. Do not run v0.35.x against a migrated database as a
  rollback: stop all Kindex processes and restore the recorded pre-migration
  snapshot after moving the live database's `-wal` and `-shm` sidecars aside.

### Removed
- **New Dream domain-clique writes.** Existing `dream-cycle domain co-membership`
  rows remain stored for audit, but v0.36.0 neither creates more nor treats them
  as semantic topology. Review and accept bounded domain-link suggestions instead.

### Fixed
- Session lookup filters status and exact project before applying limits, reused
  names resolve deterministically, and schema enforcement prevents concurrent
  duplicate active tags without replacing the incumbent row.
- Hook lifecycle calls carry one sampled project path and record degraded failures
  instead of silently losing session state.
- Fuzzy and domain Dream suggestions respect all prior resolution states, so
  accepted and rejected pairs stay resolved.
- Suggestion acceptance uses its durable endpoint identity rather than guessing
  between a node ID and a display title, and refuses duplicate-title ambiguity.

## [0.35.0] - 2026-09-02

### Added
- **OpenCode SessionStart hook parity.** OpenCode sessions got the Kindex MCP tools
  but no hooks, so nothing primed automatically — because the MCP server's cwd is not
  the project's, MCP cannot know which repo a session is in. Hooks can: they run in
  the agent's process at the project cwd. `kin setup-opencode-hooks` now installs an
  auto-loaded OpenCode plugin (`~/.config/opencode/plugin/kindex.js`) that runs
  `kin prime` **in the working directory** once per session and injects the result
  into the system prompt via `experimental.chat.system.transform` (the OpenCode
  analog of Claude's SessionStart context), plus `experimental.session.compacting`
  for compaction context — matching the priming Claude and Codex already get. New
  `--adapter opencode` on `prime`/`attention-hook`/`agent-prime-hook`/`agent-stop-hook`
  emits plain text for the plugin to inject.

### Changed
- **Sim supervisory review now weighs alignment and trajectory, with graduated
  effort.** The optional async Sim check-in judged only whether the work itself was
  sound; it now also asks whether the work still serves what the **user** actually
  asked (spirit over letter; a newer instruction can supersede an older one, an aside
  should not) and where the current course **leads** (does it reach the goal or
  diverge; what are the side-effects). Effort is self-calibrated by reading the
  window: banter is skipped before it costs anything; ordinary work gets the grounded
  single-persona review; a high-stakes, hard-to-reverse move (money, a large workflow,
  an architecture lock-in) is a **reversibility trip-wire** that can recommend — or,
  opt-in, run and verify — a deeper Advocate/Helland review. Notes are framed as
  considerations to weigh, not verdicts.

### Fixed
- **`.kin` artifacts are now anchored at the git root with repo-relative paths.**
  `kin export code-map` auto-detects the git root of the cwd and relativizes against
  it, so a tracked `.kin/code-map.json` never carries machine-local absolute paths —
  in-repo absolute provenance is **recovered** as a repo-relative path instead of
  dropped, and nothing outside the repo leaks. `kin index` writes `.kin/` at the git
  **root** (not the cwd), so running it from a subdirectory no longer scatters `.kin/`
  directories through the tree.

## [0.34.0] - 2026-08-31

### Added
- **Retrieval grounding — the graph can now say it knows nothing.** `vector_search`
  returned the top-k nearest neighbours for any query however nonsensical, and
  `ask()` could only reach its "no relevant knowledge" branch when the result list
  was empty — which vector search made unreachable. New `kindex.grounding` emits a
  `RetrievalVerdict` (`grounded` / `weak` / `ungrounded` / `uncalibrated`) that
  `hybrid_search` reports via a `grounding=` out-param and `format_context_block`
  stamps onto the block — the single place rows become context text, so the verdict
  is a gate rather than something each caller must remember. The similarity floor is
  an **immutable versioned calibration record** keyed by `provider:model` carrying
  the corpus it was measured against; config holds only the percentile policy, never
  the number. New `kin embed calibrate [--show] [--percentile]`. **Shadow mode is the
  default** (`grounding.enforce: false`): the verdict is computed and reported while
  every row still flows, because silent false negatives are worse than loud false
  positives. Near-misses are recorded so a disputed refusal has evidence.
- **Bounded multi-hop graph expansion.** `hybrid_search` walked exactly one hop from
  the top five FTS hits regardless of `graph_hops`. New `Store.expand_multihop`
  honours the requested depth with per-hop score decay and a **mandatory beam** whose
  ordering is total and stable (score desc, then node id asc) — an unspecified beam
  makes traversal nondeterministic, which in a provenance-first graph is worse than
  slow. Measured on a 113k-edge graph: 3 hops in 0.7 ms, 4.8x the reach of 1 hop.
  New `ranking.hop_decay`, `ranking.graph_beam`.
- **Learned pair co-activation** (schema v11, `node_coactivation`). A third retrieval
  channel with its own table, its own auto-ramp, and a bounded update
  `w <- w + eta*(1-w)` that saturates instead of running away. Deposits are gated on
  **confirmed use**, never co-retrieval. It is never folded into `edges.weight`,
  which is asserted topology — merging a learned correction there would destroy the
  told/inferred distinction.
- **Extraction engines and an eval gate.** New `kindex.extractors` defines an
  `Extractor` protocol with a shared `ExtractionResult`; `stage_candidates` is the
  only sanctioned path from an extractor into storage and writes to
  `capture_candidates`, never `nodes`/`edges`. New `kin extract eval|engines` scores
  engines against the local corpus with a **two-part gate**: grounding precision as a
  hallucination floor, title recall as the discriminator — either alone is gameable.
  New optional `kindex[talon]` extra for LLM-free deterministic extraction, excluded
  from `all` and degrading to keyword extraction with a warning when absent.
- `kin doctor` now reports **column-level schema drift**, oversized nodes, and
  silently-recovered failure counters.
- `Store.bump_meta_counter`, `Store.schema_drift`.

### Fixed
- **The stigmergic pheromone channel was dead on every upgraded install.** The
  `missed` column was added to the v7 `CREATE TABLE IF NOT EXISTS` after v7 shipped,
  so any store that had already run v7 never received it and never would — while
  `schema_version` still read current. `deposit_pheromone` raised
  `no such column: missed`, the attention hook swallowed it with
  `except Exception: pass`, and session state recorded the deposit as successful
  anyway. Fixed by schema v10 (idempotent, atomic, `PRAGMA`-verified), a
  **column-level** drift check (a table-existence check is blind to this failure
  class), a logged and counted failure in place of the silent swallow, and a caller
  that records only what the store accepted.
- **Unbounded dream-cycle merge growth.** `merge_nodes` appended source content into
  the target with no cap, and `content_overlap` compares only the first 500 chars —
  where machine-generated files are identical. Minified symbols, one class defined in
  twenty files, a vendored LICENSE and generated schemas are mutually similar by
  construction, so each merge was a false positive that grew the target without
  bound. Added size and absorption caps that **refuse rather than truncate**, with
  refusals counted for `kin doctor`.
- **LLM extraction was silently disabled on multi-key configs.** `extract.py` did a
  bare `os.environ.get(config.llm.api_key_env)` while `llm.py` correctly parses the
  comma-separated fallback list the config documents, so a config naming two env vars
  matched nothing and fell back to keyword extraction forever. It also hardcoded the
  Anthropic SDK while ignoring `llm.provider`. Both now delegate to `llm.py`.
- `vector_search` accepts `min_similarity` and exposes `vec_similarity`.

### Changed
- SQLite schema v9 -> v11.
- `similarity_from_distance` uses the L2 identity `cos = 1 - d^2/2`. `sqlite-vec`'s
  `vec0` returns **L2 distance, not cosine**; the naive `1 - d` collapses the entire
  useful range to zero and calibrates a floor that can never fire.

## [0.33.0] - 2026-08-24

### Added
- **Referent binding + two clocks (R0).** A node can bind the external thing its
  claim describes — `{path|url, content_digest, digest_scope}` — plus
  `asserted_at` (claim time) and `true_of` (when the referent was observed in
  the digested state). `kin add --referent` / MCP `add(referent=...)` bind at
  capture; `kin stale` / MCP `stale_check` re-hash file-scope referents, demote
  moved-or-missing referents from `trusted_only` recall (new machine reason
  `stale_referent`), mark them `[stale-referent]` in search/context, and list
  them as re-verification candidates; `--rebind` re-verifies (moves `true_of`,
  never re-dates the claim). Detection never deletes or rewrites content.
  Export/import and the `.kin` index carry the binding (absolute local paths
  redacted from the git-tracked projection, digest kept).
- **Pre-merge DB snapshots.** Every automated destructive merge (`graph_merge`,
  dream-cycle auto-merges) first copies the SQLite store via the backup API to
  `$XDG_STATE_HOME/kindex/snapshots/` (ten kept per database) and logs a
  `db_snapshot` changelog entry with a restore hint. Fail-closed: no snapshot,
  no merge.
- **`.kin` schema versioning.** `.kin/index.json` advances to schema v2:
  unknown top-level fields now pass through the `kin merge-kin` driver via a
  3-way field merge, and a side declaring a newer schema version makes the
  driver decline (normal git conflict) instead of silently rewriting it.

### Changed
- The SQLite schema advances from v8 to v9 (atomic, rollback-safe): nodes gain
  nullable `referent`, `asserted_at`, `true_of`.

### Fixed
- `_migrate_v8` stamped the code's current `SCHEMA_VERSION` instead of the
  literal `8`, which would have marked v9+ migrations applied before they ran
  on any multi-step upgrade.

### Documentation
- `docs/spec-contradiction-check.md`: reviewed v1 contract for the
  `contradiction_check` tool (spec only). `docs/prd-lineage-grounding-2026-08.md`:
  the reviewed PRD behind this line of work. Human/MCP guides and README cover
  referent binding, staleness, and snapshot restore.

## [0.32.0] - 2026-08-18

### Added
- Automatic hook capture now enters a quarantined candidate queue instead of writing directly to durable memory. Candidates expose exact review payloads and freshness tokens, require explicit accept or reject decisions, expire on a configurable TTL, and can be erased completely.
- Nodes can carry typed verification provenance, asserted valid-time intervals, and explicit invalidation records. Search and context expose opt-in trusted-only projections, while session resume admits trusted state by default and stays inside deterministic character and token budgets.
- CLI and MCP surfaces now expose candidate review, verification, invalidation, and trusted retrieval operations with one captured operation clock per time-dependent request.

### Changed
- The SQLite schema advances from v7 to v8 through an atomic, rollback-safe migration that preserves existing graphs while introducing trust and candidate state.
- PreCompact extraction stages untrusted proposals for review and never promotes automatic model output directly into graph nodes or edges.

### Fixed
- Release and test targets now pin imports to this checkout's absolute `src` directory, so a stale editable-install `.pth` cannot make subprocess tests execute an older Kindex or make distribution verification look for the previous version's wheel.

### Documentation
- README, human guide, LLM guides, MCP server card, and public site material now document the reviewed-memory boundary and bounded trusted resume behavior.

## [0.30.1] - 2026-08-11

### Fixed
- The `all` extra still carried an unbounded `mcp[cli]>=1.26.0`, so `pip install kindex[all]` continued to resolve mcp 2.0.0 and produce an MCP server that could not start — the same defect 0.30.0 fixed for the `mcp` extra alone. Both extras are now pinned below 2.0, and the release isolation gate exercises the `[all]` install path so this class of gap cannot recur unnoticed.

## [0.30.0] - 2026-08-11

### Fixed
- **End-of-session capture actually runs.** The installed Stop hook passed `--text "Session ended"`, which preempted the hook envelope on stdin, so `kin compact-hook` extracted knowledge from a 13-character literal instead of the session transcript — and could spend an LLM call doing it. Stdin envelopes (parseable JSON carrying `hook_event_name` and `transcript_path`) now take precedence over `--text`, `kin setup` installs the Stop entry without `--text`, and re-running setup migrates existing broken entries. Hook-shaped JSON without a transcript pointer is treated as metadata, never routed into extraction.
- **Memory failure degrades the turn instead of crashing it.** Hook-surface commands (`prime`, `compact-hook`, guards, scheduler entries) previously tracebacked with a nonzero exit on any store failure, visible only in transient hook stderr. They now emit a shaped degraded output, exit 0, and append one JSON event per failed invocation to `degraded.jsonl` in the base data directory — a plain file append that works when SQLite is what broke. `kin status` and `kin doctor` surface the 7-day count; `doctor` warns when it is non-zero. Priming tolerates a poisoned node per section rather than losing the whole context block, and every MCP tool returns `Error: memory unavailable (<ErrClass>)` instead of a protocol error, including for corruption SQLite only surfaces at first query.
- **Archived and superseded nodes stay out of retrieval.** Search fenced only superseded nodes, so archived content remained a first-class candidate in FTS, vector, and hybrid results, in context formatters, and in topicless MCP context/prime/orient pulls. All default retrieval paths now fence both states; `--include-archived` / `include_archived=True` restores the previous behavior, and a short result set says how many results were fenced so the escape hatch is discoverable. `hybrid_search` backfills after drop-filtering instead of silently returning fewer results than requested.
- **Weight decay is cadence-independent.** Each cron pass re-applied a decay factor computed from a node's full age to its already-decayed weight, so the effective half-life depended on how often cron ran — at a five-minute cadence, weights collapsed roughly fifty times faster than the documented 90 days. Decay now folds only the interval since the last recorded run (`decay.last_run`), the first run after upgrade establishes the checkpoint without decaying anything, and the read/decay/stamp sequence is serialized.

### Changed
- The `mcp` extra is pinned to `mcp[cli]>=1.26.0,<2.0`. The unbounded pin resolved to mcp 2.0.0, which is incompatible with the MCP server module, so fresh `pip install kindex[mcp]` installs produced a server that could not start.

## [0.27.1] - 2026-07-02

### Added
- Reminder actions can now wake headless Codex or OpenCode runs when due. `kin remind create --wake codex|opencode` stores first-class wake metadata, can resume a host session via `--session last` or an explicit session id, and passes through working directory/model/agent options where the host CLI supports them.
- MCP `remind_create` exposes matching `wake`, `wake_session`, `wake_cwd`, `wake_model`, and `wake_agent` arguments so agent clients can create Codex/OpenCode wake reminders directly.

### Documentation
- README, website docs, MCP agent guide, and session guidance now distinguish daemon-triggered headless wakeups from same-thread TUI interruption.

## [0.27.0] - 2026-07-01

### Changed
- Voyage embeddings now default to `voyage-context-4` (1024 dimensions) for users configured with `embedding.provider: voyage`. Contextual Voyage models use the `/v1/contextualizedembeddings` endpoint with document/query `input_type`; explicitly configured standard Voyage models such as `voyage-3.5` continue to use the regular `/v1/embeddings` endpoint.
- Embedding maintenance now tracks provider/model/strategy fingerprints, supports provider-gated contextual chunk groups for Voyage context models, stores multiple chunk vectors per node, and aggregates chunk hits back to parent nodes during vector search. `kin embed` gained `status`, `plan`, `enqueue`, `drain`, and `reindex` subcommands with tag/type/project/`.kin`/stale selectors so large graphs can be updated gradually instead of one all-or-nothing run. Cron auto-enqueues bounded stale batches only when the configured model supports contextual embeddings.

## [0.26.1] - 2026-06-27

### Changed
- `kin index` now registers the `.kin` structured merge driver automatically on first run — when inside a git repo and not already registered in that clone — so a freshly written `.kin/index.json` is conflict-safe without a separate setup step. Idempotent and guarded; opt out with `kin index --no-merge-driver`. `kin setup-merge` remains the explicit (re)install path.

### Documentation
- The AI-usage instruction files (`kin setup-claude-md` / `setup-agents-md`), the README, the website, and the project `CLAUDE.md` now document the `.kin` merge driver in the `.kin/` contract: generated `.kin/index.json` and `.kin/code-map.json` are never hand-resolved — `kin index` wires the union merge driver that resolves them.

## [0.26.0] - 2026-06-27

### Added
- **Structured merge driver for `.kin` artifacts.** `.kin/index.json` and `.kin/code-map.json` are generated, id-keyed JSON snapshots — git's line-based merge conflicts on them needlessly. The new `kin merge-kin` git merge driver does a structured 3-way **union** instead: for `index.json`, union nodes by id (newer `updated_at` wins, base detects deletions) and recompute the derived header; for `code-map.json`, union nodes/edges/layer members and recompute the tour. This preserves distinct identities across machines; conflicting same-ID records can select one side (regenerating `index.json` from one machine's local DB would drop the other branch's nodes), and the result is byte-identical to what `kin index` would emit, so a later regeneration produces no spurious diff. Install per repo with `kin setup-merge`, which registers the driver in `.git/config` and points `.kin/index.json` / `.kin/code-map.json` at it via `.gitattributes` (repos without the driver registered fall back to git's default merge).

### Changed
- `.kin/index.json` no longer carries a volatile `source_updated_at` timestamp. It changed on every regeneration — churning git history and conflicting on every concurrent merge — while the commit time already records snapshot freshness and each node keeps its own `updated_at`.

## [0.25.6] - 2026-06-27

### Fixed
- Client scoping now also covers the pull-based context surfaces. `format_context_block`'s full/abridged tiers drop operational nodes — constraints, watches, directives — scoped to a different client when a client is known, so the MCP `context`/`ask` tools no longer surface (for example) an Antigravity-scoped constraint to a Claude session. The MCP server resolves its client from the `KIN_CLIENT` environment variable (a per-client MCP config can set it); unset means no scoping — the unchanged default. Human-facing `kin context` / `kin status` continue to show every node.
- `prime`'s 24h "Recent activity" section no longer echoes the titles of nodes scoped to a different client; the aggregate activity counts remain complete.

## [0.25.5] - 2026-06-27

### Fixed
- **Attention and context injections are now scoped to the running agent client.** A graph node tagged for a specific client — e.g. an `antigravity` directive documenting Antigravity's nested `toolCall`/`toolCall.args` PreToolUse hook protocol — previously surfaced as a tool-boundary advisory and as SessionStart context in *every* client, so Claude and Codex received instructions about a hook schema they do not use. The running client is now threaded from the hook through both the synchronous and asynchronous (queue → drain, including the status-retry hop) attention pipeline into candidate selection, and through `prime` / `agent-prime-hook` SessionStart context, so any node scoped to a different client is dropped.
- Client scope is declared with an explicit `client:<name>` / `agent:<name>` tag (authoritative for any known client) or a bare tag for a coined client name (`antigravity`, `opencode`). Names that double as topical subjects — `claude`, `codex`, `gemini`, `cursor`, and the 2-char `ag` alias — are **not** inferred from a bare tag, so a node tagged `gemini` about the Gemini API is never hidden from a Claude session. Nodes that name no client are unaffected and surface everywhere. A `plain`/unlabeled hook caller scopes as Claude (the default install).

### Performance
- Node embedding is deferred off the `add`/`edit`/`supersede` hot path, so those operations return without blocking on vector generation (#9).

## [0.25.4] - 2026-06-23

### Fixed
- `learn` (MCP) no longer creates unlinked, title-only concept nodes that inflated the orphan count. The keyword-extraction fallback emits content-less concepts whose connections never resolve to edges; these accumulated as orphans on repeated ingestion. `learn` now rejects low-information concepts (no content and no domains) and grounds every surviving concept to a freshly created source node via `context_of` edges, so extracted concepts can never orphan.
- Flaky test `test_capture_session_end_with_existing_nodes` is now deterministic — it mocks extraction to exercise the dedup path instead of depending on live LLM output.

## [0.25.3] - 2026-06-14

### Fixed
- Attention hooks now return within a bounded internal deadline instead of consuming Codex's 5-second hook timeout while waiting on LLM arbitration.
- Slow attention reviews are queued asynchronously and injected later only when the result remains relevant to the conversation.
- Hook setup now migrates attention commands to `--deadline-ms 3500`, leaving room inside the host hook timeout for process and SQLite overhead.

## [0.25.2] - 2026-06-13

### Fixed
- Antigravity quiet-mode prompt checks now preserve the Antigravity hook protocol instead of emitting a Claude `hookSpecificOutput` envelope that agy rejects.
- macOS system reminder delivery now honors `reminders.channels.system.enabled=false`, so disabling system notifications actually suppresses desktop popups.
- Codex no longer receives unsupported `suppressOutput` fields from Kindex quiet-mode hook output; Codex still receives the required SessionStart prime context.

## [0.25.0] - 2026-06-12

### Added
- **Google Antigravity support** — `kin setup-antigravity-mcp` writes Kindex MCP config to both Antigravity global MCP config locations (`~/.gemini/config/mcp_config.json` and `~/.gemini/antigravity-cli/mcp_config.json`), while `kin setup-antigravity-hooks` installs PreInvocation context priming, PreToolUse attention and config-write permission gating, and Stop-time reinforcement enqueue.
- **Agent adapter layer** — hook output and tool payload translation now lives behind a client adapter boundary, with Antigravity `injectSteps`, PreToolUse `allow`/`force_ask`, and nested `toolCall` payload parsing alongside existing Claude/Codex envelopes.
- **Per-agent tuning** — `agents.clients.<client>` and `agents.instances.<client>:<instance>` overlays can tune Kindex behavior by client family or individual conversation/instance. `kin agent-config show|set` writes only approved behavior keys (`attention.*`, `sim.*`, `collab.*`, `hooks.prime_tokens`) so agents can propose tuning through the host permission flow without silently mutating arbitrary config.

### Changed
- Agent setup docs now cover Claude Code, Codex, Gemini CLI, Google Antigravity, OpenCode, and Cursor consistently across README, `/docs`, and `kindex.tools` surfaces.

## [0.23.0] - 2026-06-09

### Added
- **Grounded Sim** — the supervisory check-in now reviews WITH relevant graph context instead of blind. `build_sim_grounding` injects top related concepts/decisions (hybrid search) plus active constraints/watches into the supervisor prompt, deduped and char-capped by `sim.grounding_chars` (default `1500`; `0` disables). Sim can now flag a constraint being violated, a known watch, or a decision being contradicted that the conversation window alone wouldn't reveal. (Outcome of a Sim-vs-multi-lens review experiment: grounding the single persona beat building a panel.)

### Fixed
- Hermetic test fixture now covers the default embedding provider (Voyage): provider keys are derived from `vectors.PROVIDER_DEFAULTS`, so `VOYAGE_API_KEY` (and future providers) can't leak in from the environment and trigger live embedding calls during tests.

## [0.22.0] - 2026-06-08

### Added
- **Codex SessionStart parity** — `kin setup-codex-hooks` now installs a SessionStart hook so Codex sessions begin with the same auto-primed context and "use kindex" directive as Claude Code. `kin prime` gained `--adapter {plain,claude,codex}`; `--adapter codex` emits the `hookSpecificOutput.additionalContext` envelope Codex ingests.
- **`reminders.remind_kindex_usage`** (default `true`) — toggle the injected "use kindex" session directive; set `false` per-project in `.kin/config [reminders]` to suppress the nudge.
- **Project-graph (`.kin/`) guidance** in the session directive — agents are told to discover the `.kin/` directory for the files they touch (not just the cwd root) and to stage/commit `.kin/` changes alongside the related code.
- **Stigmergic pheromone ranking and session-end reinforcement** — injection trails (deposit / reinforce / decay) feed an auto-ramping ranking signal, and an opt-in session-end grader reinforces the injections the agent actually used (`attention.pheromone_*`, `attention.reinforce_*`).
- **Sim supervisory check-in** (opt-in) — an async supervisor that periodically reviews the conversation window and surfaces guidance through the attention channel (`kin sim`, `[sim]` config).

### Fixed
- Test suite is now hermetic: provider API keys no longer leak from the ambient environment into tests, fixing a flaky extraction-dedup test and preventing accidental live-API calls (and spend) during `pytest`.

## [0.21.3] - 2026-05-30

### Changed
- Generated `.kin/index.json` now uses canonical stable ordering, sorted domains/JSON keys, and source-derived time metadata instead of wall-clock generation time.
- Code-map export now sorts nodes and edges canonically and derives `analyzedAt` from Git commit time or latest code-node time.
- Current-user provenance now prefers repo-local Git `user.name`, then global Git `user.name`, then OS username.

### Fixed
- Repeated `.kin` snapshot exports of unchanged source no longer churn Git diffs because of run-time timestamps or unstable ordering.

## [0.21.2] - 2026-05-28

### Fixed
- Lightweight dream no longer repeatedly scans and sorts the pending suggestion backlog while creating duplicate suggestions.
- Scheduled dream runs now cap new suggestion writes per run with `reminders.dream_max_new_suggestions` (default `100`).

### Changed
- Schema v6 adds suggestion indexes for recent pending reads and pair-existence checks.
- Dream duplicate detection skips content similarity work when title similarity is too low to meet the configured threshold.

## [0.20.0] - 2026-05-19

### Added
- Short-lived agent coordination plane with `coord_start`, `coord_post`, `coord_read`, `coord_list`, and `coord_end` MCP tools plus matching `kin coord` CLI commands.
- Expiring task claims with `task_claim` and `task_release` MCP tools plus `kin task claim`, `kin task release`, and cleanup support.

### Changed
- MCP agent guidance now distinguishes operational coordination messages from durable knowledge capture.
- Task formatting shows active claim ownership when present.
- Default embedding provider is now Voyage so vector search uses the pure-HTTP first-class provider by default; local `sentence-transformers` remains available via `embedding.provider: local`.

## [0.19.0] - 2026-05-15

### Added
- Project-scoped config resolution via explicit `--project-path`, `KIN_PROJECT`, git worktree root, then cwd.
- `work_policy` config model and `kin policy [show|check]` for opt-in project policy enforcement.
- Git hook install now adds a pre-commit policy check and pre-push policy check before surfacing constraints.
- `.kin/.gitignore` pattern for tracking project context while ignoring local/private runtime state.

### Changed
- `.kin/config` is now treated as a git-shipped project contract rather than local-only cache.
- MCP agent guidance now tells agents to read tracked `.kin/config`, check policy when shell access exists, and enforce Linear only when the repo opts in.
- MCP server metadata updated to current package version and tracked `.kin` behavior.

## [0.18.0] - 2026-05-03

### Added
- Codex support: `kin setup-codex-mcp` registers `kin-mcp` in `~/.codex/config.toml`.
- Codex-facing `AGENTS.md` directives via `kin setup-agents-md`, including proactive search, capture, tasks, and session lifecycle guidance.
- `codex-sessions` adapter for ingesting saved Codex JSONL sessions from `~/.codex/sessions`.
- Agent-facing MCP usage guide at `docs/mcp-agent-guide.md`.

### Changed
- README, static docs, privacy copy, and MCP server description now present Kindex as an MCP memory layer for Claude Code, Codex, and other MCP-capable agents.

## [0.17.0] - 2026-04-11

### Added
- **Voyage AI embedding provider** (`vectors.py::_embed_voyage`) — Anthropic's officially recommended embeddings provider. Pure-HTTP via `urllib.request`, no native dependencies. Default model `voyage-3.5` (1024-dim), supports `voyage-3-large`, `voyage-3.5-lite`, `voyage-finance-2`, `voyage-law-2`, `voyage-code-3`. Configure via `embedding.provider: voyage` in `kin.yaml` and set `VOYAGE_API_KEY` in the environment. Generous free tier (200M tokens) makes it effectively free for typical use.

### Changed
- **`vectors` extra no longer pulls `sentence-transformers`.** The code already handled the import gracefully (try/except ImportError with fallback to FTS5), but the pyproject declaration was unconditionally installing it and transitively pulling `torch` and `scikit-learn`. On macOS, those two wheels ship incompatible `libomp.dylib` install names and crash Python with an OpenMP duplicate-registration abort when both load together. Users who want local embeddings now opt in explicitly: `pip install sentence-transformers`. API-based providers (voyage, openai, gemini) are the first-class path and require no native deps.
- `all` extra similarly no longer pulls `sentence-transformers`.

### Fixed
- `__version__` in `src/kindex/__init__.py` was stuck at 0.16.1 despite 0.16.2 shipping; now synced to 0.17.0.
- README version badge was stuck at 0.16.1; now 0.17.0.

## [0.15.0] - 2026-03-24

### Added
- YAML frontmatter on all skill SKILL.md files (kindex-capture, kindex-learn, kindex-prime) so they register properly when loaded as a Claude Code plugin
- `UserPromptSubmit` hook in plugin hooks.json (migrated from global settings)

### Changed
- Plugin version synced with package version (was 0.4.0, now matches 0.15.0)

## [0.14.1] - 2026-03-24

### Added
- `dream` MCP tool — knowledge consolidation available natively in Claude Code sessions
- CHANGELOG.md — retroactive changelog covering all releases from 0.4.0

## [0.14.0] - 2026-03-24

### Added
- **Dream cycle** (`kin dream`) — post-session knowledge consolidation: fuzzy dedup, suggestion auto-apply, domain edge strengthening
- `dream_deep.py` — LLM-powered cluster summarization via `claude -p` (structurally separated)
- `dream` MCP tool — consolidation available natively in Claude Code sessions
- Dream integrated into cron cycle (step 11, lightweight mode)
- Stop hook spawns detached dream on session exit (`start_new_session=True`)
- File locking (`fcntl.flock`) prevents concurrent dream cycles
- Pact contract-first artifacts (task.md, sops.md, constraints.yaml)
- 32 new tests (980 total)

## [0.13.0] - 2026-03-24

### Added
- `.kin/` directory migration — old `.kin` config files auto-upgrade to `.kin/config`
- Repo-scoped index writes (filter by code-mod/code-sym prefix)

### Fixed
- `.kin` directory vs config file collision in `config.py`

## [0.12.0] - 2026-03-23

### Added
- Multi-provider embedding support (local sentence-transformers, OpenAI, Gemini)
- Configurable via `embedding.provider` in kin.yaml

## [0.11.0] - 2026-03-22

### Added
- **Conversation modes** — reusable session-priming artifacts based on research (5.4x improvement over direct instruction)
- Five built-in modes: collaborate, code, create, research, chat
- `kin mode [activate|list|show|create|export|import|seed]`
- PII-free export for team sharing

## [0.10.0] - 2026-03-21

### Added
- **Code adapter** — ingest repository structure via ctags, cscope, tree-sitter
- Module nodes (artifact) with structural summaries
- Symbol nodes (concept) with method signatures
- Import/inheritance/call-graph edges
- Incremental re-ingest via file hashing

### Fixed
- `.kin/` directory collision with `.kin` config file

## [0.9.0] - 2026-03-18

### Added
- `--tags` support for `add`, `search`, and `list` across CLI and MCP
- Task lifecycle with graph-connected work items
- Slow graph archive with rotation (50MB or 365d)
- Graph health tools (`graph_heal`, `graph_merge`, `suggest`)
- Mechanical smoke tests (258 tests, 34 files via Pact adopt)
- Claude-web adapter for ingesting Claude.ai conversations

### Fixed
- Missing mcp dependency error now shows graceful message
- CI installs mcp dependency for smoke tests

## [0.7.0] - 2026-03-14

### Added
- **Reminders** — natural language scheduling, recurring rules, multi-channel notifications
- Actionable reminders with shell commands and `claude -p` execution
- Stop guard — blocks session exit when actionable reminders pending
- Adaptive scheduling (launchd/crontab interval adjusts to nearest reminder)

## [0.5.0] - 2026-03-10

### Added
- **Session tags** — named work context handles replacing resume files
- `kin tag [start|update|segment|pause|end|resume|list|show]`
- 16 MCP tools

## [0.4.2] - 2026-03-08

### Added
- Cache-optimized LLM retrieval — three-tier prompt architecture with Anthropic caching
- Layered config (global -> local merge, like git config)
- Adapter protocol for extensible ingestion with entry-point discovery

### Fixed
- FTS5 search failing on natural language questions
- Terminal block formatting (white-space: pre)

## [0.4.1] - 2026-03-07

### Fixed
- Schema migration for existing databases
- Server.json description within 100-char registry limit

## [0.4.0] - 2026-03-06

### Added
- Initial public release
- SQLite + FTS5 knowledge graph
- Hybrid search (FTS5 + graph BFS + RRF merge)
- Five context tiers (full, abridged, summarized, executive, index)
- MCP server for Claude Code integration
- CLI with core commands (search, add, context, show, list, ask)
- Node types: concept, document, session, person, project, decision, question, artifact, skill
- Operational types: constraint, directive, checkpoint, watch
- Weight decay and audience scoping
