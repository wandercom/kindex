"""Offline turn capture contracts when the advisory supervisor exits nonzero."""

from test_modern_hook_contract import run_hook


PENDING_SUPERVISOR = r"""
const green = "Saved the green seed inventory.";
const yellow = "Updated the yellow seed inventory.";
const forwarded = [];
const complete = answer => emit("turn.complete", {answer}, async event => {
  forwarded.push(event.answer);
  return event;
});

// Let the host record each request, holding only the first supervisor reply.
const run = host.process.run;
const started = Promise.withResolvers();
const pending = Promise.withResolvers();
host.process.run = async (argv, options) => {
  const response = await run(argv, options);
  if (JSON.parse(options.stdin).action !== "supervisor") return response;
  host.process.run = run;
  started.resolve();
  return pending.promise;
};

await start();
const scope = {project_path: process.cwd(), session_id: await host.session.id(), agent: "claude"};
const first = complete(green);
await started.promise;

async function finishTurns() {
  pending.resolve({exitCode: 1, stdout: ""});
  assert.deepEqual(await first, {answer: green});
  assert.deepEqual(await complete(yellow), {answer: yellow});
  assert.deepEqual(forwarded, [green, yellow]);
  return requests.filter(r => r.action === "capture").map(r => [r.text, r.scope]);
}
"""


def test_failed_supervisor_still_captures_each_answer_once(tmp_path):
    run_hook(tmp_path, PENDING_SUPERVISOR + r"""
assert.deepEqual(await finishTurns(), [[green, scope], [yellow, scope]]);
assert.deepEqual(requests.map(r => r.action),
                 ["describe", "supervisor", "capture", "supervisor", "capture"]);
""")


def test_session_replaced_during_failed_supervisor_discards_old_answer(tmp_path):
    run_hook(tmp_path, PENDING_SUPERVISOR + r"""
host.session.id = async () => "replacement-session";
await start();
assert.deepEqual(await finishTurns(), [[yellow, {...scope, session_id: "replacement-session"}]]);
assert.deepEqual(requests.map(r => r.action),
                 ["describe", "supervisor", "describe", "supervisor", "capture"]);
""")
