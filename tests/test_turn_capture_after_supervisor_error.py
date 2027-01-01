"""Offline contracts for turn capture and ordered supervisor updates."""

from test_modern_hook_contract import run_hook


TURN_HOST = r"""
const green = "Saved the green seed inventory.";
const yellow = "Updated the yellow seed inventory.";
const blue = "Counted the blue seed inventory.";
const forwarded = [];
const complete = answer => emit("turn.complete", {answer}, async event => {
  forwarded.push(event.answer);
  return event;
});

// Let the host record the request before delaying its reply.
function holdNext(action, override) {
  const run = host.process.run;
  const started = Promise.withResolvers();
  const pending = Promise.withResolvers();
  host.process.run = async (argv, options) => {
    const response = await run(argv, options);
    if (JSON.parse(options.stdin).action !== action) return response;
    host.process.run = run;
    started.resolve();
    await pending.promise;
    return override ?? response;
  };
  return {started: started.promise, release: pending.resolve};
}

await start();
const scope = {project_path: process.cwd(), session_id: await host.session.id(), agent: "claude"};
const captures = () => requests.filter(r => r.action === "capture").map(r => [r.text, r.scope]);
const supervisorWindows = () => requests.filter(r => r.action === "supervisor").map(r => r.text);
"""

PENDING_SUPERVISOR = TURN_HOST + r"""
const supervisor = holdNext("supervisor", {exitCode: 1, stdout: ""});
const first = complete(green);
await supervisor.started;

async function finishTurns() {
  supervisor.release();
  assert.deepEqual(await first, {answer: green});
  assert.deepEqual(await complete(yellow), {answer: yellow});
  assert.deepEqual(forwarded, [green, yellow]);
  return captures();
}

// A background agent and the main loop can finish in the same session.
async function overlapCapture(override) {
  const capture = holdNext("capture", override);
  supervisor.release();
  await capture.started;
  const second = complete(yellow);
  return {second, release: capture.release};
}

async function checkOverlap(second) {
  assert.deepEqual(await Promise.all([first, second]), [{answer: green}, {answer: yellow}]);
  assert.deepEqual(forwarded.toSorted(), [green, yellow].toSorted());
  assert.deepEqual(captures(), [[green, scope], [yellow, scope]]);
}
"""


def test_failed_supervisor_still_captures_each_answer_once(tmp_path):
    run_hook(tmp_path, PENDING_SUPERVISOR + r"""
assert.deepEqual(await finishTurns(), [[green, scope], [yellow, scope]]);
assert.deepEqual(requests.map(r => r.action),
                 ["describe", "supervisor", "capture", "supervisor", "capture"]);
""")


def test_main_turn_arriving_during_background_capture_keeps_both_answers(tmp_path):
    run_hook(tmp_path, PENDING_SUPERVISOR + r"""
const {second, release} = await overlapCapture();
release();
await checkOverlap(second);
assert.deepEqual(requests.map(r => r.action),
                 ["describe", "supervisor", "capture", "supervisor", "capture"]);
""")


def test_failed_capture_still_releases_the_waiting_turn(tmp_path):
    run_hook(tmp_path, PENDING_SUPERVISOR + r"""
const {second, release} = await overlapCapture({exitCode: 1, stdout: ""});
release();
await checkOverlap(second);
""")


def test_overlapping_turns_keep_capture_order_when_first_supervisor_is_slow(tmp_path):
    run_hook(tmp_path, PENDING_SUPERVISOR + r"""
const second = complete(yellow);
await new Promise(setImmediate);
assert.deepEqual(supervisorWindows(), ["\nASSISTANT: " + green]);
supervisor.release();
await checkOverlap(second);
assert.deepEqual(supervisorWindows(),
                 ["\nASSISTANT: " + green, "\nASSISTANT: " + green + "\nASSISTANT: " + yellow]);
""")


def test_successful_supervisor_updates_wait_for_each_earlier_snapshot(tmp_path):
    run_hook(tmp_path, TURN_HOST + r"""
const firstWindow = "\nASSISTANT: " + green;
const secondWindow = firstWindow + "\nASSISTANT: " + yellow;
const firstSupervisor = holdNext("supervisor");
const first = complete(green);
await firstSupervisor.started;
const second = complete(yellow);
const third = complete(blue);

// Drain runnable callbacks while the older snapshot is still in flight.
await new Promise(setImmediate);
assert.deepEqual(supervisorWindows(), [firstWindow]);
const secondSupervisor = holdNext("supervisor");
firstSupervisor.release();
await secondSupervisor.started;
await new Promise(setImmediate);
assert.deepEqual(supervisorWindows(), [firstWindow, secondWindow]);
secondSupervisor.release();

await Promise.all([first, second, third]);
assert.deepEqual(supervisorWindows(), [firstWindow, secondWindow, secondWindow + "\nASSISTANT: " + blue]);
assert.deepEqual(captures(), [[green, scope], [yellow, scope], [blue, scope]]);
assert.deepEqual(forwarded.toSorted(), [green, yellow, blue].toSorted());
""")


def test_session_replaced_during_failed_supervisor_discards_old_answer(tmp_path):
    run_hook(tmp_path, PENDING_SUPERVISOR + r"""
host.session.id = async () => "replacement-session";
await start();
assert.deepEqual(await finishTurns(), [[yellow, {...scope, session_id: "replacement-session"}]]);
assert.deepEqual(supervisorWindows(), ["\nASSISTANT: " + green, "\nASSISTANT: " + yellow]);
assert.deepEqual(requests.map(r => r.action),
                 ["describe", "supervisor", "describe", "supervisor", "capture"]);
""")


def test_replacement_session_does_not_wait_for_or_inherit_pending_captures(tmp_path):
    run_hook(tmp_path, PENDING_SUPERVISOR + r"""
const {second, release} = await overlapCapture();
host.session.id = async () => "replacement-session";
await start();
assert.deepEqual(await complete(blue), {answer: blue});
release();
assert.deepEqual(await Promise.all([first, second]), [{answer: green}, {answer: yellow}]);
assert.deepEqual(forwarded.toSorted(), [blue, green, yellow].toSorted());
assert.deepEqual(supervisorWindows(), ["\nASSISTANT: " + green, "\nASSISTANT: " + blue]);
assert.deepEqual(captures(), [[green, scope], [blue, {...scope, session_id: "replacement-session"}]]);
""")
