# `kin attach`

Kindex has one installer per part per harness (`kin setup-*`) and a private
registry of hook and tool-call receipts. Nothing put them side by side, so nobody
could say which bot is covered. `kin attach` does that, read-only:

    kin attach (--check | --plan) [--days N] [--now TIME]

- `--check` reports, for Claude Code, Codex, Cursor, Antigravity and Muse (always
  in that order), three parts each (`mcp`, `hooks`, `instructions`) and how much
  Kindex was used in the last `--days` days (1 to 30, default 7).
- `--plan` lists the existing installer commands that would fill the gaps, and
  the files each would write. It runs none of them.
- `--now` is the clock, `YYYY-MM-DDTHH:MM:SS` followed by `Z`, an offset such as
  `+02:00`, or nothing (UTC). Output times are UTC.
- `--json` is accepted and changes nothing; output is always one JSON object.

It attaches nothing and enforces nothing. It writes no file, makes no directory,
runs no program, uses no network and does not open the graph. Every report or
plan exits 0, whatever it says; only a usage error (neither or both of
`--check`/`--plan`, a bad `--days` or `--now`, an unresolvable `--config` or
`--profile`) exits 2.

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
      ]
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
      ]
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
      ]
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
      ]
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
      ]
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
      ]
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
      ]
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
      ]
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
      ]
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
      ]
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
| `unreadable` | A file of the part exists but is not UTF-8 text or, where JSON is expected, not a JSON object, and nothing made the part `present`. | `not-parsed` |
| `partial` | Some hook events are covered and some not, or only one of the two Antigravity MCP files has the entry. `missing` lists the uncovered events, or the files without the entry. | `""` |
| `absent` | None of the above. | `no-file` (no file of the part exists), `no-entry`, or `legacy-key` (Muse settings has a top-level `mcp_servers`, which Muse treats as voiding all MCP servers) |
| `unsupported` | Muse `hooks`: Kindex installs none. | `no-native-hooks` |

What counts as the entry: an MCP file has `mcpServers.kindex` (Codex: a line that
is exactly `[mcp_servers.kindex]`); a hook event is covered when a string under a
`command` key beneath it runs `kin <subcommand>`; instructions are present when the
text holds one of Kindex's block markers; Cursor's `rules/kindex.mdc` only has to be
a regular file. A JSON file that is an object but holds the wrong kind of value
where the entry is looked for simply has no entry.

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
`health.sqlite3` in the health directory, opened with SQLite `mode=ro` with a
one-second lock timeout and a two-second query deadline, and only if the file
exists. `registry.state` is `unreadable` when the file is not a SQLite database
with the `scopes` and `events` tables, or the query is refused or times out.

### Plan

One step for each part that is `partial`, or `absent` with `no-file` or
`no-entry`, in harness order then `mcp`, `hooks`, `instructions`. `writes` is the
part's files that lack the entry. `not_planned` holds every `unreadable`,
`unsupported` and `legacy-key` part, in the same order, with its `why`. A
`present` part is in neither list.

## Limits

- **Nothing here was run against real harness files.** Every run, by hand and in
  this document, used a made-up HOME.
- A file on disk does not prove the harness loaded it. Codex runs a new hook only
  after it is trusted. That Claude Code reads the HOME file `kin attach` names for
  its MCP entry is an assumption, not checked here.
- Only user-level files are read, not a repository's own.
- The registry is opt-in, and a tool call with no named client is unattributed.
  Muse use cannot be attributed at all.
- A directory or other non-regular file where a regular file is
  expected is `unreadable`. A zero-length file is not specified.
- The output never contains a file's contents, a command string or an error
  message; only paths, states, event names, counts and times.
