"""Offline contracts for the modern hook's durable task and session callbacks."""

import os
from pathlib import Path
import subprocess


HOOK = Path(__file__).resolve().parents[1] / "src/kindex/claude_modern/hooks/kindex.ts"

DRIVER = r"""
import assert from "node:assert/strict";
import {register} from "./kindex.mts";
import runtime from "./runtime.mts";

const callbacks = new Map();
register((name, callback) => callbacks.set(name, callback));
const commands = [], requests = [], statuses = [], invalidations = [];
let downstream = 0;
let owner = "kindex";
let describeOK = true;
let reply = {ok: true};
let taskResponder;
let exitCode = 0;
let width = 0;
const host = {
  session: {cwd: async () => process.cwd(), id: async () => "sample-session"},
  tool: {register: async ({name}) => ({tool: "host_" + name})},
  ui: {
    status: message => statuses.push(message),
    invalidate: name => invalidations.push(name),
  },
  process: {
    async run(argv, {stdin}) {
      commands.push(argv);
      const request = JSON.parse(stdin);
      requests.push(request);
      if (request.action === "describe" || request.action === "context") {
        return {exitCode: 0, stdout: JSON.stringify({
          ok: request.action === "context" || describeOK, policy_owner: owner, context: "notes",
        })};
      }
      if (request.action === "supervisor") return {exitCode: 0, stdout: '{"ok":true}'};
      if (request.action === "task" && taskResponder) return taskResponder(request);
      // Trailing JSON whitespace changes the wire length without changing the result.
      return {exitCode, stdout: JSON.stringify(reply).padEnd(width)};
    },
  },
};
const emit = (name, event, next = async e => e) => callbacks.get(name)(host, event, next);
const native = {tool: "TaskCreate", tool_use_id: "native-id", subject: "Sort samples",
                description: "Order samples by label"};
const task = {tool: "host_task", tool_use_id: "custom-id", operation: "create",
              args: {title: "Sort samples"}};
async function call(event) {
  return emit("tool.call", event, async () => {
    downstream++;
    return {result: "unexpected fallback"};
  });
}
function denied(response) {
  assert.deepEqual(Object.keys(response), ["deny"]);
  assert.match(response.deny, /\S/);
}
const start = () => emit("session.start", {});
"""


def run_hook(tmp_path, scenario):
    # Node ESM needs an explicit extension for the host's relative runtime import.
    source = HOOK.read_text(encoding="utf-8").replace('from "./runtime"', 'from "./runtime.mts"')
    (tmp_path / "kindex.mts").write_text(source, encoding="utf-8")
    runtime = HOOK.with_name("runtime.ts").read_text(encoding="utf-8")
    (tmp_path / "runtime.mts").write_text(runtime, encoding="utf-8")
    # Check outside the hook so its RPC error handling cannot swallow assertions.
    checks = """
assert.equal(downstream, 0);
for (const argv of commands) assert.deepEqual(argv, [...runtime.argv, "hook-rpc"]);
"""
    result = subprocess.run(
        ["node", "--input-type=module"],
        input=DRIVER + scenario + checks,
        cwd=tmp_path,
        env={"HOME": str(tmp_path), "PATH": os.environ["PATH"]},
        encoding="utf-8",
        capture_output=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr


def test_native_rpc_exit_and_size_boundary(tmp_path):
    run_hook(tmp_path, r"""
await start();
reply = {ok: true, native_result: {task: {id: "sample", subject: native.subject}}};
exitCode = 1;
denied(await call(native));
exitCode = 0;
width = 1048577;
denied(await call(native));
assert.deepEqual(invalidations, []);
width = 1048576;
assert.deepEqual(await call(native), {result: reply.native_result});
assert.deepEqual(invalidations, ["prompt.context"]);
assert.deepEqual(requests.map(r => r.action), ["describe", ...Array(3).fill("native-task")]);
for (const r of requests.slice(1)) {
  assert.equal(r.operation_id, native.tool_use_id);
  assert.equal(r.source_tool, native.tool);
  assert.deepEqual(r.input, {subject: native.subject, description: native.description});
}
""")


def test_task_ownership_requires_recognized_and_unchanged_owner(tmp_path):
    run_hook(tmp_path, r"""
async function blocked() {
  const count = requests.length;
  denied(await call(native));
  denied(await call(task));
  assert.equal(requests.length, count);
}
describeOK = false;
await start();
await blocked();
describeOK = true;
owner = "unknown";
await start();
await blocked();
reply = {ok: true, native_result: {task: {id: "sample", subject: native.subject}}};
async function allowed() {
  const count = requests.length;
  assert.deepEqual(await call(native), {result: reply.native_result});
  assert.deepEqual(JSON.parse((await call(task)).result), reply);
  assert.deepEqual(requests.slice(count).map(r => [r.action, r.expected_owner]),
                   [["native-task", owner], ["task", owner]]);
}
for (const recognized of ["kindex", "signet-eval"]) {
  owner = recognized;
  await start();
  await allowed();
  await emit("prompt.submit", {text: "Refresh samples"});
  assert.equal(requests.at(-1).action, "context");
  await allowed();
  owner = recognized === "kindex" ? "signet-eval" : "kindex";
  await emit("prompt.submit", {text: "Check samples"});
  await blocked();
}
""")


def test_task_refusal_without_error_uses_default_denial(tmp_path):
    run_hook(tmp_path, r"""
await start();
reply = {ok: false};
const refusal = {deny: "Kindex refused the operation; no native task fallback was executed"};
assert.deepEqual(await call(native), refusal);
assert.deepEqual(await call(task), refusal);
assert.deepEqual(requests.map(r => r.action), ["describe", "native-task", "task"]);
assert.deepEqual(invalidations, []);
""")


def test_concurrent_creates_use_each_calls_tool_use_id(tmp_path):
    run_hook(tmp_path, r"""
await start();
const ids = ["first", "second"];
const results = await Promise.all(ids.map(tool_use_id =>
  call({...task, tool_use_id, args: {title: "Sort " + tool_use_id}})
));
for (const response of results) assert.deepEqual(JSON.parse(response.result), reply);
assert.deepEqual(requests.map(r => r.action), ["describe", "task", "task"]);
const creates = requests.filter(r => r.action === "task" && r.operation === "create");
assert.deepEqual(creates.map(r => [r.args.title, r.args.operation_id]).sort(),
                 [["Sort first", "first"], ["Sort second", "second"]]);
""")


def test_overlapping_retry_and_fresh_create_keep_distinct_receipts(tmp_path):
    run_hook(tmp_path, r"""
await start();
// Identical titles do not imply the same write. Finish the fresh call first.
const pending = Promise.withResolvers();
const replay = {ok: true, replayed: true, task: {id: "previous", title: task.args.title}};
const fresh = {ok: true, task: {id: "new", title: task.args.title}};
taskResponder = request => request.args.operation_id === "stable-write"
  ? pending.promise : {exitCode: 0, stdout: JSON.stringify(fresh)};
const retry = call({...task, tool_use_id: "retry", args: {...task.args, operation_id: "stable-write"}});
const created = await call({...task, tool_use_id: "fresh"});
pending.resolve({exitCode: 0, stdout: JSON.stringify(replay)});
const retried = await retry;
for (const [response, expected] of [[created, fresh], [retried, replay]]) {
  assert.equal(typeof response.result, "string");
  assert.deepEqual(JSON.parse(response.result), expected);
}
assert.deepEqual(requests.slice(1).map(r => [r.action, r.operation, r.args]), [
  ["task", "create", {title: "Sort samples", operation_id: "stable-write"}],
  ["task", "create", {title: "Sort samples", operation_id: "fresh"}],
]);
""")


def test_explicit_empty_operation_id_is_left_for_backend_validation(tmp_path):
    run_hook(tmp_path, r"""
await start();
// The registered schema allows any string. Only an absent ID gets a new identity.
reply = {ok: false, error: {message: "Invalid operation_id"}};
assert.deepEqual(await call({...task, args: {...task.args, operation_id: ""}}),
                 {deny: "Invalid operation_id"});
assert.deepEqual(requests.map(r => r.action), ["describe", "task"]);
assert.equal(requests.at(-1).args.operation_id, "");
assert.deepEqual(invalidations, []);
""")


def test_invalid_success_flag_cannot_confirm_writes(tmp_path):
    run_hook(tmp_path, r"""
await start();
reply = {ok: "false", native_result: {task: {id: "sample", subject: native.subject}}};
denied(await call(native));
denied(await call(task));
assert.deepEqual(requests.map(r => r.action), ["describe", "native-task", "task"]);
assert.deepEqual(invalidations, []);
""")


def test_retry_identity_refusals_and_registered_results(tmp_path):
    run_hook(tmp_path, r"""
await start();
reply = {ok: false, error: {message: "Version conflict"}};
assert.deepEqual(await call(native), {deny: "Version conflict"});
assert.deepEqual(await call(task), {deny: "Version conflict"});
assert.equal(requests.at(-1).args.operation_id, task.tool_use_id);
assert.deepEqual(invalidations, []);

const args = {...task.args, operation_id: "stable-write"};
exitCode = 2;
reply = {ok: true, id: "sample"};
denied(await call({...task, args}));
exitCode = 0;
reply = {...reply, replayed: true};
const response = await call({...task, args, tool_use_id: "retry"});
assert.equal(typeof response.result, "string");
assert.deepEqual(JSON.parse(response.result), reply);
assert.deepEqual(requests.map(r => r.action), ["describe", "native-task", "task", "task", "task"]);
for (const r of requests.slice(-2)) {
  assert.equal(r.operation, "create");
  assert.equal(r.source_tool, task.tool);
  assert.deepEqual(r.args, {title: "Sort samples", operation_id: "stable-write"});
}
""")


def test_only_accepted_work_reaches_history_and_answers_are_captured(tmp_path):
    run_hook(tmp_path, r"""
await start();
await emit("prompt.submit", {text: "Rejected"}, async e => ({...e, drop: "blocked"}));
await emit("prompt.submit", {text: "Raw"}, async e => ({...e, text: "Accepted"}));
await emit("prompt.submit", {text: "Follow up"});
const count = requests.length;
await emit("turn.complete", {answer: "  "});
assert.equal(requests.length, count);

const answer = "Finished sorting the sample set.";
reply = {ok: false};
const before = statuses.length;
assert.deepEqual(await emit("turn.complete", {answer}), {answer});
assert.match(statuses.slice(before).join(" "), /unavailable/);
assert.deepEqual(requests.slice(count).map(r => r.action), ["supervisor", "capture"]);
const [review, capture] = requests.slice(count);
assert.equal(review.initial_goal, "Accepted");
assert.equal(review.text, "\nUSER: Accepted\nUSER: Follow up\nASSISTANT: " + answer);
assert.equal(review.deliver, false);
assert.equal(capture.text, answer);
assert.equal(capture.scope.session_id, "sample-session");

reply = {ok: true};
await emit("turn.complete", {answer: "Verified the sorted samples."});
assert.deepEqual(requests.filter(r => r.action === "capture").map(r => r.text),
                 [answer, "Verified the sorted samples."]);
""")
