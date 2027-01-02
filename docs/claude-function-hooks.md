# Claude function hooks (development preview)

Kindex owns persistent knowledge and task state. **signet-eval** owns policy and
host-wide redaction for local coding agents. **Signet** is the separate product
for models acting outside the local coding environment; it is not a third
installation dependency for this integration.

The optional modern adapter is a Claude Code
[mod](https://code.claude.com/docs/en/plugins/mods/overview): a plugin whose
`hooks/hooks.json` names a TypeScript hooks module. Mods ship enabled from Claude
Code **2.1.287**; the adapter was last type-checked and validated on **2.1.288**.
The mod API is still early access, so the installer accepts a newer host only
when that host's own `claude plugin validate` accepts the plugin, and refuses
releases between 2.1.274 and 2.1.287. On the early-access **2.1.274** it still
sets `CLAUDE_CODE_ENABLE_FUNCTION_HOOKS=1` in Claude's user settings. A normal
stable Homebrew cask may lag the `claude-code@latest` channel.

## Install or roll back

```sh
kin setup-hooks --mode modern --dry-run
kin setup-hooks --mode modern
claude
kin integration-doctor

# Return to the compatible command-hook adapter:
kin setup-hooks --mode legacy
```

The modern plugin is installed at `~/.claude/skills/kindex-modern/`, following
Claude's [skills-directory plugin contract](https://code.claude.com/docs/en/plugins-reference#skills-directory-plugins).
Restart or `/reload-plugins` after changing the plugin. Function-hook activation
is a launch setting: installation alone does not prove it is running. The
installer removes exact owned legacy handlers, preserves foreign sibling
handlers, disables known legacy plugin identities, and backs up settings before
changing them. Unknown wrappers need explicit operator review. Modern execution
does not import or invoke the old shell hooks. Legacy remains the default during
the transition and can be uninstalled independently.

This installs no tool-call guard, and Kindex is none: it runs without signet-eval, but
then nothing here checks or stops a tool call. Where signet-eval is already installed
and active, the two work together as described below.

The signet-eval installer keeps backups under `~/.claude/signet-adapter-backups/` and
does not change the enforcement disabled marker. Kindex keeps its own adapter and settings
backups. Restore the matching settings and plugin backups to undo a
Signet adapter migration; `kin setup-hooks --mode legacy` handles the Kindex lane.
An old signet-eval binary without `integration` must be upgraded first, not treated
as absent. A reviewed custom Kindex wrapper can be retired with the exact
`--retire-command COMMAND` option; unrelated handlers are preserved.

## /crib_clear

Every call in a long session rereads the whole conversation. `/crib_clear` starts
it afresh without losing the thread:

1. Claude writes crib notes in one reply over the conversation: where things
   stand, what clearing may stop and how to start it again, and longer references.
2. Kindex saves them as a paused session tag with linked nodes, recognized secrets
   redacted, together with Claude Code's own list of scheduled prompts and
   background work. They are kept like any other Kindex note, so an embedding
   provider that you have set up gets their redacted text too.
3. The notes are read back whole, and the conversation is cleared. If a step before
   this fails, or the conversation went on meanwhile, nothing is cleared. For a few
   milliseconds after that last look something can still slip in, such as the word
   that background work is done. It is cleared with the rest, and the fresh session
   is told that something is missing.
4. The fresh session gets the notes as its first prompt: the state in full, and the
   references by id, to open only when needed.

```sh
kin setup-crib-clear --dry-run
kin setup-crib-clear               # again after an upgrade of Kindex
# in Claude Code:
/crib_clear
/crib_clear keep the order of the samples   # what the notes must cover
```

It is a plugin of its own, at `~/.claude/skills/kindex-crib/`, and works beside
either adapter. It needs Claude Code 2.1.287 or newer. `/resume` brings the old
conversation back, `kin crib show` prints the notes again, and
`kin setup-crib-clear --uninstall` turns the command off.

## Taking signet-eval off a machine that it guards

This removes the machine's guard. Kindex doesn't take its place, so do it only once
another guard has:

1. Keep signet-eval running. Register the new guard in each agent program that
   signet-eval guards, and restart it.
2. In each of them, check that the new guard itself refuses: its own message or record
   names the call, once for a call it must refuse and once with its service stopped.
   That nothing happened proves nothing while signet-eval still runs, since it may
   have been the one that refused. A separate, empty configuration of the program
   with only the new guard in it shows which one did.
3. Then turn off signet-eval's own Claude plugin: set
   `signet-eval-functions@skills-dir` to `false` under `enabledPlugins` in Claude's
   settings. Take out its hooks in the other programs too. With its program gone,
   that plugin blocks every tool call.
4. Remove the program, run `kin setup-hooks --mode modern` again, because Kindex's
   plugin remembers where the program was, and restart Claude.

## Ownership and persistence

| Concern | Owner |
| --- | --- |
| Task state, claims, dependencies, versions, operation replay | Kindex |
| Local-model admission policy and host interception | signet-eval |
| Kindex's own storage, log and model-egress credential minimization | Kindex |
| Company knowledge authority | Guildhall, when separately available/configured |

Each coding session binds the actual Git worktree and session explicitly. The
modern lane uses `.kin/local/kindex`; `.kin/.gitignore` excludes `local/`. It does
not read clone-controlled `data_dir` values or silently fall back to Personal
memory. Tracked local databases and linked storage targets are refused. Existing
profile-based CLI and legacy MCP interfaces remain available; modern mode does
not silently move their data. Worktree-local tasks are intentionally not shared
with another worktree's local database.

Supported native `TaskCreate`, `TaskGet`, `TaskList`, and `TaskUpdate` operations
route to Kindex. `TodoWrite` is denied with a durable alternative. Unsupported
native metadata/dependency merge requests are denied rather than partly applied;
use the registered Kindex task tool's explicit fields and `expected_version`.
`TaskStop`, `TaskOutput`, and `Agent` are execution controls, not task-list tools,
and this adapter does not intercept them. Native lists over 500 items direct the
caller to the paginated typed service. Cancelled tasks are absent from the native
view and remain available as cancelled through Kindex.

Typed mutations accept `operation_id`; supply the same ID to retry an uncertain
outcome. The host call ID is the default, not a guarantee that another model call
will reuse it. A different payload under the same scoped ID is rejected. Task
effect, receipt, and any signet-eval outcome-delivery entry commit in one SQLite
transaction. Delivery is retried without repeating the task effect. Receipt
lookup confirms a past effect even after admission expires; it does not grant a
new effect or certify execution independently. These are local process records,
not Guildhall signatures or a defense against another process with the same
OS user's privileges.

`kin integration-reconcile` retries pending outcome delivery from earlier
sessions in the same worktree using their original receipts. It does not
authorize new task effects. Recovery is bounded to 16 attempts and a 20-second
delivery deadline; pending or corrupt records remain visible for operator repair.
Receipts and pending outcomes currently have no automatic retention pruning.

When signet-eval is active and ready, the bridge requests authorization for the
exact semantic Kindex operation before mutation. A missing/malformed owner or
owner loss blocks the operation; it never executes an ephemeral Claude fallback.
Changing a selected owner requires explicit plugin reload. An explicitly disabled
signet-eval remains disabled; installation does not re-enable it.

## Knowledge with the repository

Prompt-time retrieval uses the prompt against the repo-local graph. The status
row reports actual retrieval and open-task results, not a claim of completeness.
Turn summaries enter `capture_candidates`, not trusted graph nodes. Large captures
are bounded and marked truncated; review the full source before promotion.
Candidate review uses Kindex's existing exact-content promotion contract.

This preview's automatic lifecycle coverage is prompt retrieval and turn-end
candidate capture. It does not run the legacy Stop dream/reinforcement jobs,
PreCompact capture, reminder stop-guard, or coordination polling. Their existing
CLI/MCP/background interfaces remain available; use legacy mode if those automatic
events are required. Modern mode intentionally does not silently keep their shell
handlers alive. Reminder/coordination UI and full lifecycle parity remain separate
qualification work before choosing a new default.

```sh
# Explicit public/team nodes only; no private graph dump:
kin repo-memory publish NODE_ID ANOTHER_NODE_ID
# In another clone: stage evidence for review, never install it as policy:
kin repo-memory import
```

New repos use `.kin/knowledge.jsonl` for semantic text and selected-peer
relationships; repos with `.kin/knowledge.json` keep that format.
Publication preserves a content-addressed union instead of regenerating from an
incomplete database. Different versions of one logical node remain distinct
records. Hashes check bytes, not trust. Imports are quarantined candidates and
cannot immediately influence authoritative context. This is not a replacement
for Guildhall's signed repository manifests/events. No Company federation or
cross-worktree synchronization is implied.

## Redaction boundaries

Kindex minimizes recognized credential formats and explicit sensitive fields
before its named storage/logging/export/model-egress boundaries. Hashes, task IDs,
email addresses, and IP addresses are not erased merely for length or entropy.
Literal secrets in executable stored actions or identity-bearing references may
be refused rather than silently changing their meaning. Prefer environment
references and a secret manager for execution credentials.

This does **not** promise every Claude log is secret-free. Actual 2.1.263 probes
show raw prompt enqueue records preceding function hooks. Hook-load failures are
also controlled by the host. Kindex does not rewrite that host history, rotate
credentials, or sanitize arbitrary external application logs. Its sink sanitizer
remains active even with signet-eval installed; Kindex does not register a duplicate
host redactor. Historical secrets require a separately authorized remediation.

## Version and Rust boundary

A future 1.0 can promise Kindex's typed operations and data formats; it must not
promise that Anthropic's early-access API is stable. Adapter qualification is
versioned separately and a host upgrade requires requalification. This preview
does not cut or publish a 1.0 release. The enforcement/redaction host adapter is
in the existing Rust signet-eval product; Kindex's task/graph engine stays Python
pending measured reasons to port it. No second Rust task or knowledge database
is introduced.
