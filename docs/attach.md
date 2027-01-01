# `kin attach`

Kindex has one installer per part per harness (`kin setup-*`) and a private
registry of hook and tool-call receipts. Nothing put them side by side, so nobody
could say which bot is covered. `kin attach` does that, read-only:

    kin attach (--check | --plan) [--days N] [--now TIME] [--config FILE]

- `--check` reports, for Claude Code, Codex, Cursor, Antigravity, Muse and
  Grok Build (always in that order), three parts each (`mcp`, `hooks`, `instructions`) and how much
  Kindex was used in the last `--days` days (1 to 30, default 7).
- `--plan` lists the existing installer commands that would fill the gaps, and
  the files each would write. It runs none of them.
- `--now` is the clock, `YYYY-MM-DDTHH:MM:SS` followed by `Z`, an offset such as
  `+02:00`, or nothing (UTC). Offsets allow hours 00–23 and minutes 00–59.
  Output times are UTC and must fall in years 0001 through 9999.
- `--json` is accepted and changes nothing; output is always one JSON object.

It attaches nothing and enforces nothing. It writes no file, makes no directory,
runs no program, uses no network and does not open the graph. Every report or
plan exits 0, whatever it says; only a usage error (neither or both of
`--check`/`--plan`, a bad `--days` or `--now`, an unresolvable `--config` or
`--profile`) exits 2.

Attach reads only the explicit `--config FILE` when supplied. Otherwise it
uses the first available user config, checking `~/.config/kindex/kin.yaml`
then `~/.config/conv/conv.yaml`, with defaults for missing settings.
It skips project configuration and Git discovery. Empty files, comments alone, a bare
`---` or a YAML null value supply no settings. Invalid YAML, multiple documents
and other non-mapping values give a usage error naming the file without excerpts.
A user config file that is a link loop, or lies below a directory that is one
(`link-loop`, below), is not available: it is skipped like one that does not
exist, and the next is tried, then the defaults. An explicit `--config FILE` in
that state is the usage error of a file that does not exist, naming the file as
given. A plan made after such a file was skipped offers no step whose installer
would read it (`config-link-loop`, below).

## Example

Both runs below were made on a made-up HOME in a temporary directory with
`HOME` and `KIN_HEALTH_DIR` pointing inside it, after running only
`install_codex_mcp`, `install_codex_hooks` and `install_cursor_mcp` there. The
temporary directory prefix was replaced by `/home/demo` (HOME) and `/tmp/demo`;
nothing else was edited.

    kin attach --check --now 2026-12-28T10:00:00Z

```json
{
  "schema": "kindex-attach/1",
  "mode": "check",
  "at": "2026-12-28T10:00:00+00:00",
  "window_days": 7,
  "registry": {
    "path": "/tmp/demo/health/health.sqlite3",
    "state": "absent",
    "monitoring_enabled": false
  },
  "harnesses": [
    {
      "harness": "claude",
      "attached": false,
      "mcp": {
        "state": "absent",
        "why": "no-file",
        "paths": [
          "/home/demo/.claude.json",
          "/home/demo/.claude/settings.json"
        ],
        "missing": []
      },
      "hooks": {
        "state": "absent",
        "why": "no-file",
        "paths": [
          "/home/demo/.claude/settings.json"
        ],
        "missing": []
      },
      "instructions": {
        "state": "absent",
        "why": "no-file",
        "paths": [
          "/home/demo/.claude/CLAUDE.md"
        ],
        "missing": []
      },
      "use": {
        "state": "no-evidence",
        "why": "registry-absent",
        "sessions": 0,
        "hook_events": 0,
        "tool_calls": 0,
        "session_tags": 0,
        "searches": 0,
        "captures": 0,
        "last_use_at": null
      }
    },
    {
      "harness": "codex",
      "attached": true,
      "mcp": {
        "state": "present",
        "why": "",
        "paths": [
          "/home/demo/.codex/config.toml"
        ],
        "missing": []
      },
      "hooks": {
        "state": "present",
        "why": "",
        "paths": [
          "/home/demo/.codex/hooks.json"
        ],
        "missing": []
      },
      "instructions": {
        "state": "absent",
        "why": "no-file",
        "paths": [
          "/home/demo/.codex/AGENTS.md"
        ],
        "missing": []
      },
      "use": {
        "state": "no-evidence",
        "why": "registry-absent",
        "sessions": 0,
        "hook_events": 0,
        "tool_calls": 0,
        "session_tags": 0,
        "searches": 0,
        "captures": 0,
        "last_use_at": null
      }
    },
    {
      "harness": "cursor",
      "attached": false,
      "mcp": {
        "state": "present",
        "why": "",
        "paths": [
          "/home/demo/.cursor/mcp.json"
        ],
        "missing": []
      },
      "hooks": {
        "state": "absent",
        "why": "no-file",
        "paths": [
          "/home/demo/.cursor/hooks.json"
        ],
        "missing": []
      },
      "instructions": {
        "state": "absent",
        "why": "no-file",
        "paths": [
          "/home/demo/.cursor/rules/kindex.mdc"
        ],
        "missing": []
      },
      "use": {
        "state": "no-evidence",
        "why": "registry-absent",
        "sessions": 0,
        "hook_events": 0,
        "tool_calls": 0,
        "session_tags": 0,
        "searches": 0,
        "captures": 0,
        "last_use_at": null
      }
    },
    {
      "harness": "antigravity",
      "attached": false,
      "mcp": {
        "state": "absent",
        "why": "no-file",
        "paths": [
          "/home/demo/.gemini/config/mcp_config.json",
          "/home/demo/.gemini/antigravity-cli/mcp_config.json"
        ],
        "missing": []
      },
      "hooks": {
        "state": "absent",
        "why": "no-file",
        "paths": [
          "/home/demo/.gemini/config/hooks.json"
        ],
        "missing": []
      },
      "instructions": {
        "state": "absent",
        "why": "no-file",
        "paths": [
          "/home/demo/.gemini/GEMINI.md"
        ],
        "missing": []
      },
      "use": {
        "state": "no-evidence",
        "why": "registry-absent",
        "sessions": 0,
        "hook_events": 0,
        "tool_calls": 0,
        "session_tags": 0,
        "searches": 0,
        "captures": 0,
        "last_use_at": null
      }
    },
    {
      "harness": "muse",
      "attached": false,
      "mcp": {
        "state": "absent",
        "why": "no-file",
        "paths": [
          "/home/demo/.config/muse/settings.json"
        ],
        "missing": []
      },
      "hooks": {
        "state": "unsupported",
        "why": "no-native-hooks",
        "paths": [],
        "missing": []
      },
      "instructions": {
        "state": "absent",
        "why": "no-file",
        "paths": [
          "/home/demo/.codex/AGENTS.md",
          "/home/demo/.claude/CLAUDE.md"
        ],
        "missing": []
      },
      "use": {
        "state": "no-evidence",
        "why": "not-attributed",
        "sessions": 0,
        "hook_events": 0,
        "tool_calls": 0,
        "session_tags": 0,
        "searches": 0,
        "captures": 0,
        "last_use_at": null
      }
    },
    {
      "harness": "grok",
      "attached": false,
      "mcp": {
        "state": "absent",
        "why": "no-file",
        "paths": [
          "/home/demo/.grok/config.toml"
        ],
        "missing": []
      },
      "hooks": {
        "state": "absent",
        "why": "no-file",
        "paths": [
          "/home/demo/.grok/hooks/kindex.json"
        ],
        "missing": []
      },
      "instructions": {
        "state": "absent",
        "why": "no-file",
        "paths": [
          "/home/demo/.grok/rules/kindex.md"
        ],
        "missing": []
      },
      "use": {
        "state": "no-evidence",
        "why": "registry-absent",
        "sessions": 0,
        "hook_events": 0,
        "tool_calls": 0,
        "session_tags": 0,
        "searches": 0,
        "captures": 0,
        "last_use_at": null
      }
    }
  ],
  "unattributed": {
    "sessions": 0,
    "tool_calls": 0
  },
  "summary": {
    "harnesses": 6,
    "attached": 1,
    "used": 0
  },
  "limits": [
    "A file on disk does not prove the harness loaded it; Codex runs a new hook only after it is trusted.",
    "Only user-level files are read, not a repository's own.",
    "The use registry is opt-in, and a tool call with no named client is unattributed.",
    "Muse use cannot be attributed: the registry stores it as unknown."
  ]
}
```

    kin attach --plan --now 2026-12-28T10:00:00Z

```json
{
  "schema": "kindex-attach/1",
  "mode": "plan",
  "at": "2026-12-28T10:00:00+00:00",
  "steps": [
    {
      "harness": "claude",
      "part": "mcp",
      "command": [
        "claude",
        "mcp",
        "add",
        "--scope",
        "user",
        "--transport",
        "stdio",
        "kindex",
        "--",
        "kin-mcp"
      ],
      "writes": [
        "/home/demo/.claude.json"
      ],
      "also_writes": []
    },
    {
      "harness": "claude",
      "part": "hooks",
      "command": [
        "kin",
        "setup-hooks"
      ],
      "writes": [
        "/home/demo/.claude/settings.json"
      ],
      "also_writes": [
        "/home/demo/.claude/kindex-adapter.json"
      ]
    },
    {
      "harness": "claude",
      "part": "instructions",
      "command": [
        "kin",
        "setup-claude-md",
        "--install"
      ],
      "writes": [
        "/home/demo/.claude/CLAUDE.md"
      ],
      "also_writes": []
    },
    {
      "harness": "codex",
      "part": "instructions",
      "command": [
        "kin",
        "setup-agents-md",
        "--install",
        "--global"
      ],
      "writes": [
        "/home/demo/.codex/AGENTS.md"
      ],
      "also_writes": []
    },
    {
      "harness": "cursor",
      "part": "hooks",
      "command": [
        "kin",
        "setup-cursor-hooks"
      ],
      "writes": [
        "/home/demo/.cursor/hooks.json"
      ],
      "also_writes": []
    },
    {
      "harness": "cursor",
      "part": "instructions",
      "command": [
        "kin",
        "setup-cursor-rules",
        "--install"
      ],
      "writes": [
        "/home/demo/.cursor/rules/kindex.mdc"
      ],
      "also_writes": []
    },
    {
      "harness": "antigravity",
      "part": "mcp",
      "command": [
        "kin",
        "setup-antigravity-mcp"
      ],
      "writes": [
        "/home/demo/.gemini/config/mcp_config.json",
        "/home/demo/.gemini/antigravity-cli/mcp_config.json"
      ],
      "also_writes": []
    },
    {
      "harness": "antigravity",
      "part": "hooks",
      "command": [
        "kin",
        "setup-antigravity-hooks"
      ],
      "writes": [
        "/home/demo/.gemini/config/hooks.json"
      ],
      "also_writes": []
    },
    {
      "harness": "antigravity",
      "part": "instructions",
      "command": [
        "kin",
        "setup-antigravity-md",
        "--install"
      ],
      "writes": [
        "/home/demo/.gemini/GEMINI.md"
      ],
      "also_writes": []
    },
    {
      "harness": "muse",
      "part": "mcp",
      "command": [
        "kin",
        "setup-muse-mcp"
      ],
      "writes": [
        "/home/demo/.config/muse/settings.json"
      ],
      "also_writes": []
    },
    {
      "harness": "muse",
      "part": "instructions",
      "command": [
        "kin",
        "setup-agents-md",
        "--install",
        "--global"
      ],
      "writes": [
        "/home/demo/.codex/AGENTS.md"
      ],
      "also_writes": []
    },
    {
      "harness": "grok",
      "part": "mcp",
      "command": [
        "kin",
        "setup-grok-mcp"
      ],
      "writes": [
        "/home/demo/.grok/config.toml"
      ],
      "also_writes": []
    },
    {
      "harness": "grok",
      "part": "hooks",
      "command": [
        "kin",
        "setup-grok-hooks"
      ],
      "writes": [
        "/home/demo/.grok/hooks/kindex.json"
      ],
      "also_writes": []
    },
    {
      "harness": "grok",
      "part": "instructions",
      "command": [
        "kin",
        "setup-grok-rules",
        "--install"
      ],
      "writes": [
        "/home/demo/.grok/rules/kindex.md"
      ],
      "also_writes": []
    }
  ],
  "not_planned": [
    {
      "harness": "muse",
      "part": "hooks",
      "why": "no-native-hooks"
    }
  ],
  "limits": [
    "A file on disk does not prove the harness loaded it; Codex runs a new hook only after it is trusted.",
    "Only user-level files are read, not a repository's own.",
    "The use registry is opt-in, and a tool call with no named client is unattributed.",
    "Muse use cannot be attributed: the registry stores it as unknown."
  ]
}
```

## What the states mean

A part is worked out in this order, stopping at the first that holds.

| `state` | Meaning | `why` |
| --- | --- | --- |
| `present` | The rule holds. | `""`; `plugin` (Claude only: `enabledPlugins` holds `kindex@kindex` or `kindex-modern@skills-dir` as `true`); `shared-rules` (Muse `instructions`, borrowed from the Codex or Claude file) |
| `unreadable` | A directory on the way to a file is a link loop, a path is blocked, a file cannot be read as required, or the installer refuses a link, record or JSON structure. | First match wins in this order — `link-loop`, `not-parsed`, `linked`, `record-unreadable`, `wrong-shape` |
| `partial` | Some hook events are covered and some not, or only one of the two Antigravity MCP files has the entry. `missing` lists the uncovered events, or the files without the entry. | `""` |
| `absent` | None of the above. | `no-file` (no file of the part exists), `no-entry`, `installer-skips` (Codex, Grok Build), or `legacy-key` (Muse settings has a top-level `mcp_servers`, which Muse treats as voiding all MCP servers) |
| `unsupported` | Muse `hooks`: Kindex installs none. | `no-native-hooks` |

An MCP file needs `mcpServers.kindex`. Codex and Grok Build need a line equal to
`[mcp_servers.kindex]` after trimming whitespace. If the text occurs only inside
other lines, even in a comment, the installer skips it (`installer-skips`).
Instructions need a Kindex block marker. Cursor's `rules/kindex.mdc` and Grok
Build's `rules/kindex.md` only need to be regular files.

A hook event needs a `command` string beneath it that runs `kin S` for the
required subcommand S. The program must be `kin` or a path ending in `/kin`
followed by S, or a Python interpreter followed by `-m kindex.cli S`.
Quoted paths and installer scripts inside `bash -lc` count, including commands
after `exec` or a pipe. Arguments like `echo kin prime` and longer names like
`kin prime-extra` do not count. Cursor needs `supervisor-hook` on all six events
and also `prime` on `sessionStart`.

`link-loop` means a directory on the way to one of the part's files is a link
loop: a link to itself, or links that lead back to each other, so that
following them never ends and the operating system answers "too many levels of
symbolic links". However many links the loop has, it is the same loop: one
link, two, or more than a thousand give the same answer, in `--check` and in
`--plan`.

A name can also fail to be followed without the operating system calling it a
loop: a link whose target goes through a directory that does not exist and
straight back out with `..`, such as `missing/../ring`, where `ring` is a link
loop. The operating system stops at `missing`. Kindex's own path resolution
passes over a part that does not exist, so the `..` drops it as text and the
name arrives in the loop. Such a name is a link loop wherever this document
speaks of one, under the same name: the link itself is reported, not the loop it
leads to. A `..` after a part that exists, also one that is a link, is followed
as the operating system follows it, so a link the operating system can follow to
a directory is never a loop.

Nothing below such a directory can be read. It is decided
after `present` and before every other `unreadable` reason. A part whose rule
holds from the files that can be read stays `present`, with the `why` it has
without the loop: Claude `mcp` when the HOME file holds the entry, and Muse
`instructions` when the one of its two files that can be read holds a Kindex
block.

For `link-loop`, `paths` does not list the part's files. It holds each looping
directory once, in the order of the part's files, and `missing` is empty. The
looping directory is the shortest leading part of the directory's name that
loops. The name is the one a plan step uses (below): HOME, resolved, then the
harness directory as configured, with no link below HOME followed. This is the
Cursor `mcp` part in real output from a made-up HOME where `.cursor` was a link
to itself, with the prefix replaced as in the example:

```json
{
  "state": "unreadable",
  "why": "link-loop",
  "paths": [
    "/home/demo/.cursor"
  ],
  "missing": []
}
```

- `<HOME>/.cursor` is also the looping directory when `.cursor` is one of two
  links that point at each other, or a link to a self-link somewhere else: the
  name that cannot be followed is reported, not where the loop closes.
- A directory set in a config file to a path below a self-link gives the
  self-link, as written there.
- Which parts a looping directory reaches follows from their files. `.claude`
  reaches the three Claude parts and Muse `instructions`, which reads the Claude
  instructions file; `.codex` the three Codex parts and Muse `instructions`;
  `.cursor` the three Cursor parts and `.grok` the three Grok Build parts.
  `.gemini` reaches the three Antigravity parts,
  `.gemini/config` alone its `mcp` and `hooks`, `.gemini/antigravity-cli` alone
  its `mcp`; `.config/muse`, or `.config` above it, Muse `mcp`. Muse `hooks` stays
  `unsupported`.
- Every part with no file below a looping directory is worked out as it would
  be with the link taken away.
- When HOME itself is a link loop, or lies below one, nothing below HOME can be
  read. Every part with a file below HOME is `link-loop` with the looping
  directory of HOME's own path, the user config files are skipped and the
  defaults apply, and the registry is read only when `KIN_HEALTH_DIR` names a
  directory outside HOME.
- Only a directory on the way counts. A loop at a file in the part's `paths`,
  at a hook record, or below the harness directory (Cursor's `rules`) keeps the
  reason it had: `not-parsed`, `linked` for the Claude record, or
  `record-unreadable` for the Codex record. A `missing/../ring` link at one of
  those, or at the registry file, is a link to nothing to the operating system
  and is reported as one.

`not-parsed` includes invalid UTF-8 and JSON that fails to parse as an object.
It applies only to files in the part's `paths`. A Claude settings link to a
directory or a file that cannot be read as a JSON object gives `not-parsed`.

`linked` applies only to Claude hooks. A settings link gives `linked` if it
points to a readable JSON object or is dangling. A link at the ownership
record gives `linked` without reading its target. A link at the parent
directory is allowed.

`record-unreadable` concerns the hook installer's ownership record beside
the hooks file. A missing record is fine. An existing record must be a regular
file. Claude needs a readable UTF-8 JSON object with an array of strings for
`commands` if that key exists. An empty Claude record gives `record-unreadable`.
Codex ignores the contents and can replace a write-only record.
A Codex record with neither read nor write access blocks
the step. Records appear in planned steps under `also_writes`, never in `paths`.

`wrong-shape` applies when an existing `mcpServers` in Cursor, either Antigravity
file or Muse, or `hooks` in a Claude, Codex or Cursor hooks file is not an
object. A non-object `mcpServers` in the Claude HOME file still gives
`absent` / `no-entry` and a `claude mcp add` step unless the plugin covers it.
When Cursor needs a hooks repair, each existing event among the six must be
an array and any `version` must be the number 1. Full coverage wins even if
these shape checks would fail. Claude's plugin and Muse's legacy key take precedence.
Antigravity can replace its `kindex` hooks key.

Claude checks every event under `hooks` for `wrong-shape`. Codex checks only
`SessionStart`, `UserPromptSubmit` and `PostToolUse`. Both reject null, numeric
and boolean event values. Strings and objects are allowed. For event arrays,
only object entries matter.

- Codex rejects an entry whose `hooks` is `true` or a nonzero number.
- When an entry's `hooks` is an array, Codex rejects any handler object whose
  `command` is an array or object. Claude does so only for handlers with
  `"type": "command"`.

`attached` is true when `mcp` is `present` and `hooks` is `present` or
`unsupported`.

### Use

| `use.state` | Meaning |
| --- | --- |
| `used` | At least one tool call by an agent in the window. |
| `hooks-only` | Hook events but no tool call. |
| `idle` | Registry read; neither. |
| `no-evidence` | `registry-absent`, `registry-unreadable`, or `not-attributed` (Muse, always). Every count is 0. |

A tool call counts when its kind is `use`, its outcome `success` or `observed`,
and its initiator missing or `agent`. A use event whose details cannot be parsed
has no outcome and is not counted. Calls with no named client are stored as
`unknown` and shown under `unattributed`. The registry is
`health.sqlite3` in the health directory. Attach reads the SQLite header first.
Rollback-journal databases use SQLite `mode=ro` with normal locking and a
one-second lock timeout. Both modes have a two-second query deadline.
A short header, invalid database, missing `scopes` or `events` table, refused
query or timeout gives `registry.state` of `unreadable`.

WAL databases use `mode=ro&immutable=1` to avoid creating sidecars. The
`-wal` file must be absent or empty before and after the query. Otherwise
the registry is `unreadable` because committed events may still be in the log.
These checks can miss a writer that opens, writes and checkpoints entirely
between them. A nonregular monitoring config gives
`monitoring_enabled: null` without opening it.

When the health directory (`KIN_HEALTH_DIR`, or `~/.kindex/health`) is a link
loop, or lies below a directory that is one, the registry cannot be read:
`registry.path` is the health directory as given followed by `health.sqlite3`,
`registry.state` is `unreadable` and `monitoring_enabled` is `null`. Use is then
`no-evidence` / `registry-unreadable` as for any unreadable registry. The parts
are not affected, and neither is `--plan`, which does not read the registry.

### Plan

One step for each part that is `partial`, or `absent` with `no-file` or
`no-entry`, in harness order then `mcp`, `hooks`, `instructions`, unless its
installer would stop reading the user configuration (`config-link-loop`, below)
or could not write what the step names (`not-writable`, below). `writes`
is the part's files that lack the entry. In the same order, `not_planned` lists each
`unreadable` part (`link-loop`, `not-parsed`, `linked`, `record-unreadable` or
`wrong-shape`), each `unsupported` part, each part marked `installer-skips` or
`legacy-key`, each `config-link-loop` part and each `not-writable` part, with
its `why`. A `present` part is in neither list.

A `link-loop` part has no step: no installer could write below a directory
that cannot be followed. Its `not_planned` entry has a fourth key, `path`, the
looping directory (the first one, when the part's files lie below more than
one). This entry is real output from the made-up HOME above, where `.cursor`
was a link to itself:

```json
{
  "harness": "cursor",
  "part": "mcp",
  "why": "link-loop",
  "path": "/home/demo/.cursor"
}
```

Each step lists other files it creates or replaces under `also_writes`.
Claude hooks write `kindex-adapter.json` and Codex hooks write `kindex-hooks.json`.
When the primary file already exists, the second path is a backup beside it,
`settings.kindex-backup-D.json` or `hooks.kindex-backup-D.json` respectively.
D is the first 12 hex digits of the SHA-256 of the file's bytes at plan time.
All other steps have an empty list. Directories are omitted.

An explicit `--config` and its expanded absolute path are appended to each
`kin` command. When an in-process caller binds a root, both the config reader
and the plan expand `~` under that root. The Claude MCP command stays unchanged. Graph selectors
`--profile` and `--data-dir` are omitted because these installers write no graph.

#### `config-link-loop`: a step whose installer could not read the user configuration

A `kin` step carries no `--config` unless the plan was made with one, so its
installer loads the user configuration itself: `~/.config/kindex/kin.yaml`, then
`~/.config/conv/conv.yaml`, the first that is a file. `kin attach` skips a
candidate that is a link loop or lies below one. The installers do not: on
Python 3.12 and earlier they stop on it with an error and write nothing.

So in a plan made without `--config`, when `kin attach` skipped such a
candidate (it comes before the file in use, or the defaults apply after one was
skipped), each part that would get a step whose installer reads the user
configuration has no step. It is in `not_planned`, at its usual place, with
`why` `config-link-loop` and a fourth key, `path`: the shortest leading part of
that candidate's name that cannot be followed, written as a looping directory
is (HOME, resolved, then the name), for the first such candidate when both are
skipped. That is `<HOME>/.config/kindex/kin.yaml` when the file is the loop,
`<HOME>/.config/kindex` when its directory is, and `<HOME>/.config` when that
is. This entry is real output from a made-up HOME where
`~/.config/kindex/kin.yaml` was a link to itself, with the prefix replaced as in
the example:

```json
{
  "harness": "codex",
  "part": "mcp",
  "why": "config-link-loop",
  "path": "/home/demo/.config/kindex/kin.yaml"
}
```

- Every `kin` step reads the user configuration except the Claude
  `instructions` step, `kin setup-claude-md --install`, which stays planned.
  The Claude `mcp` step runs `claude mcp add`, which is not a Kindex installer,
  and stays planned too. In that made-up HOME, otherwise empty, those two steps
  were the whole plan and the other fifteen parts were `config-link-loop`.
- A part's own state is decided first. A `present` part is in neither list, and
  a part that is in `not_planned` for a reason of its own keeps that entry.
  With `.config` a link loop, Muse `mcp` is `link-loop` and the other fourteen are
  `config-link-loop`, all with `<HOME>/.config` as `path`.
- `config-link-loop` is decided before `not-writable`.
- Only a candidate the installers would reach counts. With a valid `kin.yaml`
  and `conv.yaml` a link loop, the installers never look at the second file and
  every step stays planned. A `kin.yaml` that is a link to nothing is not a
  loop: the installers go on to the next candidate, as `kin attach` does.
- An explicit `--config FILE` avoids it. Each step then carries `--config`, and
  its installer does not look at the user config files.
- The refusal is the same on every Python version. On Python 3.13 and later
  the installers get past such a file and would finish; the plan refuses the
  step all the same.
- The steps that stay are the ones the plan would offer without the loop, and
  `--check` is not affected.

#### `not-writable`: a step the installer could not finish

When the plan is made, each part that would get a `kin` step is held against
what its installer needs to write. A part whose installer would stop on a
permission error has no step. It is in `not_planned` with `why` `not-writable`
and a fourth key, `path`: the absolute path of the one file or directory that
cannot be written. A `link-loop` entry has `path` too, for the looping
directory, and so has a `config-link-loop` entry, for the part of the user
config file's name that cannot be followed (both above). Every other
`not_planned` entry has exactly `harness`, `part` and `why`. This entry is real
output from a made-up HOME where the Codex
`config.toml` was read-only, with the prefix replaced as in the example:

```json
{
  "harness": "codex",
  "part": "mcp",
  "why": "not-writable",
  "path": "/home/demo/.codex/config.toml"
}
```

What an installer needs depends on how it writes.

- Every installer but `kin setup-hooks` writes each file in place. For each
  path the step names, `writes` first and then `also_writes`: a file that exists
  must itself be writable, and its directory does not matter (a writable file in
  a read-only directory is written, so the step stays planned); for a file that
  does not exist, the nearest directory above it that exists must be writable,
  because the installer makes the missing directories below it. `path` is the
  first that fails: that file, or that directory.
- The Codex hook step names up to three paths: the hooks file, its record
  `kindex-hooks.json` and, when the hooks file exists, the backup beside it. All
  three are held to the rule above. So a writable hooks file in a read-only
  directory is `not-writable` with the directory as `path`, because the backup
  cannot be made; and a read-only record is `not-writable` with the record as
  `path`, because the installer would rewrite the hooks file and then stop on
  the record.
- `kin setup-hooks` (Claude) never writes the settings file or its record in
  place. It makes a new file beside the old one and swaps them. For those two
  it needs the directory of the settings file to be writable, or the nearest
  directory above that exists when that one does not, and nothing else. A
  read-only settings file or record in a writable directory is replaced, so the
  step stays planned. A writable settings file in a read-only directory is
  `not-writable` with the directory as `path`.
- The backup is not swapped. When nothing exists at the backup name,
  `kin setup-hooks` copies the settings file to that name in place, as
  `kin setup-codex-hooks` does with its hooks file. So a backup name that is a
  link to nothing makes the part `not-writable` with that name as `path`: run,
  the installer would copy the settings file to wherever the link points, a
  file the step does not name, or stop. A backup that already exists is left
  alone by the installer, and the Claude step stays planned.
- The Claude `mcp` step runs `claude mcp add`, which is not a Kindex installer.
  How that program writes is not known, so its step is never refused as
  `not-writable` and never marked as writing through a link.

"Writable" is what the operating system answers at that moment: the user
running `kin attach` may write the file, or may create a file in the directory
(write and search permission). Nothing is created, opened for writing or changed
to find out.

The reasons a part already has are decided first, as before: `link-loop`,
`not-parsed`, `linked`, `record-unreadable`, `wrong-shape`, `installer-skips`,
`legacy-key` and `no-native-hooks`, and after them `config-link-loop`.
`not-writable` is only ever given to a part that would otherwise have had a
step. A `present` part is never looked at this way, whatever its permissions.

#### `through_links`: a step that writes through a link

A step names each path the way the configuration gives it: HOME, resolved,
then the harness directory as configured, then the file. `~/.cursor` is
`<HOME>/.cursor`; a directory set in a config file is named as written there,
with `~` for HOME and an absolute path unchanged. No link below HOME is followed
to make the name.

A path a step names resolves elsewhere when following links, in its last name or
in a directory above it, leads to a different path. Outside the last name of
the Claude settings file and of its record, the installers follow such a link,
finish, and the bytes change in the file the link leads to. The step stays
planned and says so: in `writes` or `also_writes` the path as named is followed
directly by the absolute path of the file the bytes go to, and the step has one
more key, `through_links`, a list of `{"path": ..., "resolves_to": ...}` with
one entry per such path, in the order they appear. A link to a link is followed
to the end, and a relative link is resolved; every path is absolute. A step with
no such path has no `through_links` key. This step is real output from a made-up
HOME where the Cursor `mcp.json` was a link to `elsewhere/real.json`:

```json
{
  "harness": "cursor",
  "part": "mcp",
  "command": [
    "kin",
    "setup-cursor-mcp"
  ],
  "writes": [
    "/home/demo/.cursor/mcp.json",
    "/home/demo/elsewhere/real.json"
  ],
  "also_writes": [],
  "through_links": [
    {
      "path": "/home/demo/.cursor/mcp.json",
      "resolves_to": "/home/demo/elsewhere/real.json"
    }
  ]
}
```

- A harness directory that is a link, or a directory above it that is, is
  therefore shown. With `.cursor` in HOME a link to another directory, each
  Cursor step names `<HOME>/.cursor/...` followed by the file in that other
  directory. The same holds for `.codex`, `.gemini`, `.config` (above the Muse
  directory) and `.claude`, in `writes` and `also_writes` alike: with `.codex` a
  link and a hooks file present, the Codex hook step names the hooks file, the
  record and the backup, each followed by where it really is, and has three
  `through_links` entries. `kin setup-hooks` allows a link at the Claude
  directory and swaps the files in the directory it leads to, so its step is
  marked the same way. The Muse instructions step writes the Codex `AGENTS.md`,
  so it is marked when `.codex` is a link.
- Links above HOME, in HOME's own path, are not shown: HOME is resolved first.
- `--check` lists each file where the configuration resolves it, with the links
  in the harness directory followed. For a file under a linked harness
  directory that is the second path of the pair, not the name (unless the file
  is itself a link, which leads further). The Claude instructions file is the
  exception: `--check` lists it by its name under HOME, the first path of the
  pair.
- Write permission is asked of the file the bytes go to, never of the link. A
  link to a read-only file is `not-writable` with the resolved file as `path`. A
  link to a writable file in a read-only directory stays planned and marked.
  Where the directory above the file is a link to a read-only directory and the
  file is missing, `path` is that directory as resolved.
- The Codex backup is made beside the link, not beside the file it points to. It
  is named as before and must be writable there.
- A backup that already exists, as a regular file, a link to a file or a link
  to a directory, is left alone by the installer. The step names it once, as
  the plan names it, with no path after it and no `through_links` entry for it.
- A link that points to nothing makes the part `not-writable`: no step, and
  `path` is the link itself as the plan names it, not where it points. This
  holds for `writes`, for the Codex record and for the Claude and Codex backups
  alike, whether or not the directory the link points into exists or is
  writable. An in-place installer would follow the link and make the file when
  that directory is there; the plan does not offer that, for the reason given
  under the next heading.
- The `path` of a `not-writable` entry is given as before, also under a linked
  harness directory: the file or directory where the configuration resolves it,
  not the name a step would have used. One case is left open under Limits.
- One installer does not follow a link that points to nothing.
  `kin setup-antigravity-mcp` removes such a link at either of its two files and
  writes a regular file in its place. That step is planned as if no file were
  there: no second path and no `through_links` for that link, and the link's
  own directory must be writable. A link to an existing file at those paths is
  followed like everywhere else.
- Unchanged: the Claude settings file or its record as a link is `unreadable` /
  `linked`, with no step. A link to a directory, or one that leads back to
  itself, is `not-parsed`. Cursor's `rules/kindex.mdc` as a link to an existing
  file is `present`.

#### The plan refuses some steps the installer would finish

This is deliberate. Refusing to plan a step that would replace someone's file,
or make a file somewhere the plan did not name, is the safer side.

- The first Antigravity MCP file, the Antigravity hooks file and the Muse
  settings file, each holding no bytes at all, `null`, `[]`, `5` or `"x"`, are
  `unreadable` / `not-parsed`. They have no step and are in `not_planned` with
  `not-parsed`. The installer would read such a file as empty and replace it.
- A Claude record whose `commands` is a string, an object or an array of
  numbers is `unreadable` / `record-unreadable`, though `kin setup-hooks` would
  finish.
- A link that points to nothing is `not-writable`, as above, though an in-place
  installer would finish when the directory it points into can be written.
- A `config-link-loop` part has no step on Python 3.13 and later either, though
  its installer would get past the user config file there.

#### What `--check` does not show

Neither of the two. A file that cannot be written, or a link, says nothing about
whether Kindex is attached; it only matters to someone about to run the step. So
both are worked out when the plan is made, and `--check` reports the same
`state`, `why`, `paths` and `missing` for each part, the same `attached` and the
same summary as it would without them. The same goes for `config-link-loop`: a
user config file that was skipped changes no part in `--check`.

## Limits

- **Nothing here was run against real harness files.** Every run, by hand and in
  this document, used a made-up HOME.
- A file on disk does not prove the harness loaded it. Codex runs a new hook only
  after it is trusted. That Claude Code reads the HOME file `kin attach` names for
  its MCP entry is an assumption, not checked here.
- Only user-level files are read, not a repository's own.
- The registry is opt-in, and a tool call with no named client is unattributed.
  Muse use cannot be attributed at all.
- The `claude mcp add` step is not checked for write access or for links. How
  that program writes is not known.
- Write access is the operating system's answer when the plan is made, and it
  can change before the step is run. Permissions the mode bits do not show
  (access lists, a read-only volume, file flags) are not covered: a planned
  step can still fail on them.
- The plan does not look at who owns a file or a directory: in a sticky
  directory that belongs to someone else, `kin setup-hooks` cannot replace a
  settings file or record that also belongs to someone else, and the plan would
  still offer the step.
- Not specified for `not-writable`, so either answer may come out: whether a
  Codex backup that already exists and cannot be written keeps the part from
  being planned (the installer leaves it alone and would finish); a
  directory that may be written but not searched, or searched but not listed;
  a link in a directory above the file that points to nothing; for a file that
  is a link to nothing inside a harness directory that is itself a link,
  whether `path` shows the directory as named or as resolved.
- The plan refuses a `config-link-loop` step; it does not mend the installers.
  Run by hand on Python 3.12 and earlier in a home whose user config file is a
  link loop or lies below one, every `kin` installer that reads the user
  configuration still stops on that file with an error and writes nothing.
  That is in the configuration loader, not in `kin attach`.
- The plan does not look at the data directory. Where `~/.kindex`, or a
  `data_dir` set in the configuration, cannot be followed, the same installers
  stop on it on Python 3.12 and earlier, and the plan still offers their steps.
- Not specified for `config-link-loop`: a user config file reached through a
  chain of links that ends but is longer than the operating system follows.
- Not specified for the name a step gives a path: a harness directory
  configured as a relative path, or with `..` in it.
- Not specified for `link-loop`: a harness directory configured as a relative
  path, or with `..` in it; a chain of links longer than the operating system
  follows that is not a loop, which gets the same answer from it; a
  `missing/../...` link that leads as text into a chain of about a thousand
  links or more that ends, which Python 3.12 and earlier cannot follow and
  report as a loop, and 3.13 and later follow; how a part
  that is `present` beside a loop spells the file below the looping directory
  in `paths`; whether links above the looping name in HOME's own path are
  followed in the reported path.
- In a part's `paths`, a directory or other non-regular file where a regular
  file is expected is `unreadable`. A zero-length file is not specified, except
  for the first Antigravity MCP file, the Antigravity hooks file and the Muse
  settings file, which are `unreadable` / `not-parsed` as said above.
- The output never contains a file's contents, a command string or an error
  message; only paths, states, event names, counts and times.
