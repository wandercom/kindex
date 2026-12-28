# `kin attach`

Kindex has one installer per part per harness (`kin setup-*`) and a private
registry of hook and tool-call receipts. Nothing put them side by side, so nobody
could say which bot is covered. `kin attach` does that, read-only:

    kin attach (--check | --plan) [--days N] [--now TIME] [--config FILE]

- `--check` reports, for Claude Code, Codex, Cursor, Antigravity and Muse (always
  in that order), three parts each (`mcp`, `hooks`, `instructions`) and how much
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
    }
  ],
  "unattributed": {
    "sessions": 0,
    "tool_calls": 0
  },
  "summary": {
    "harnesses": 5,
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
| `unreadable` | A path is blocked, a file cannot be read as required, or the installer refuses a link, record or JSON structure. | First match wins in this order — `not-parsed`, `linked`, `record-unreadable`, `wrong-shape` |
| `partial` | Some hook events are covered and some not, or only one of the two Antigravity MCP files has the entry. `missing` lists the uncovered events, or the files without the entry. | `""` |
| `absent` | None of the above. | `no-file` (no file of the part exists), `no-entry`, `installer-skips` (Codex), or `legacy-key` (Muse settings has a top-level `mcp_servers`, which Muse treats as voiding all MCP servers) |
| `unsupported` | Muse `hooks`: Kindex installs none. | `no-native-hooks` |

An MCP file needs `mcpServers.kindex`. Codex needs a line equal to
`[mcp_servers.kindex]` after trimming whitespace. If the text occurs only inside
other lines, even in a comment, the installer skips it (`installer-skips`).
Instructions need a Kindex block marker. Cursor's `rules/kindex.mdc` only needs
to be a regular file.

A hook event needs a `command` string beneath it that runs `kin S` for the
required subcommand S. The program must be `kin` or a path ending in `/kin`
followed by S, or a Python interpreter followed by `-m kindex.cli S`.
Quoted paths and installer scripts inside `bash -lc` count, including commands
after `exec` or a pipe. Arguments like `echo kin prime` and longer names like
`kin prime-extra` do not count. Cursor needs `supervisor-hook` on all six events
and also `prime` on `sessionStart`.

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

### Plan

One step for each part that is `partial`, or `absent` with `no-file` or
`no-entry`, in harness order then `mcp`, `hooks`, `instructions`. `writes` is the
part's files that lack the entry. In the same order, `not_planned` lists each
`unreadable` part (`not-parsed`, `linked`, `record-unreadable` or `wrong-shape`),
each `unsupported` part and each part marked `installer-skips` or `legacy-key`,
with its `why`. A `present` part is in neither list.

Each step lists other files it creates or replaces under `also_writes`.
Claude hooks write `kindex-adapter.json` and Codex hooks write `kindex-hooks.json`.
When the primary file already exists, the second path is a backup beside it,
`settings.kindex-backup-D.json` or `hooks.kindex-backup-D.json` respectively.
D is the first 12 hex digits of the SHA-256 of the file's bytes at plan time.
All other steps have an empty list. Directories are omitted.

An explicit `--config` and its expanded absolute path are appended to each
`kin` command. The Claude MCP command stays unchanged. Graph selectors
`--profile` and `--data-dir` are omitted because these installers write no graph.

## Limits

- **Nothing here was run against real harness files.** Every run, by hand and in
  this document, used a made-up HOME.
- A file on disk does not prove the harness loaded it. Codex runs a new hook only
  after it is trusted. That Claude Code reads the HOME file `kin attach` names for
  its MCP entry is an assumption, not checked here.
- Only user-level files are read, not a repository's own.
- The registry is opt-in, and a tool call with no named client is unattributed.
  Muse use cannot be attributed at all.
- Outside Claude hook settings and their record, installers can follow links,
  including links at instruction files and the Codex record. The plan names
  the link, and running the step can change its target.
- The plan does not guarantee write access. An unwritable directory or file
  can still cause a planned step to fail.
- In a part's `paths`, a directory or other non-regular file where a regular
  file is expected is `unreadable`. A zero-length file is not specified.
- The output never contains a file's contents, a command string or an error
  message; only paths, states, event names, counts and times.
