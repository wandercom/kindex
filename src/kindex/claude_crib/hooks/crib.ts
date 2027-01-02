/** Claude Code mod (2.1.287+): /crib_clear. It works beside either Kindex adapter. */
import type { Register, EngineInterface } from "claude-code";
import runtime from "./runtime";

const COMMAND = "crib_clear";

// One reply over the cached conversation. A turn that saved notes with tools
// would read the whole conversation again for each call.
const request = `Write crib notes for this session. The conversation is about to be cleared, and a fresh session will carry on from these notes alone. You have no tools for this reply. Answer with the notes and nothing else, in exactly this shape:

# Now
Under 500 words. The goal. Where things stand. What the person asked for, decided and ruled out, in their own words where the wording matters. What is waiting, and on whom. The next step.

# Restart
Everything that clearing may stop: repeating checks, scheduled prompts, background commands, listeners, watches and agents. For each, what it is for and the exact command or prompt that sets it up again. Write "Nothing." if there is none.

# Reference: a short title
One for each subject that the fresh session may have to look up later, eight at most. The first line says when to read it. Then the facts: exact paths, ids, commands, results, and why something was decided or ruled out. Name Kindex entries by their ids.

# End

Say what was checked and what was only assumed. Leave out passwords, tokens, keys and every other secret, and say where each is kept instead. Write each of these headings as shown, and "# End" last.`;

async function crib($: EngineInterface, args: string[], stdin: string): Promise<Record<string, unknown>> {
  const r = await $.process.run([...runtime.argv, "crib", ...args], {
    cwd: await $.session.root(), stdin, timeoutMs: 60000,
  });
  let value;
  try { value = JSON.parse(r.stdout); } catch { /* reported below */ }
  if (r.exitCode !== 0 || !value?.ok) throw new Error(value?.error || r.stderr.trim().slice(0, 500) || "kin gave no answer");
  return value;
}

interface Conversation { session: string; additions: number }

let running = "";
let busy = false;
// Counts what the person or Claude added, so that only the conversation the
// notes were written from is cleared.
let additions = 0;

async function clearAndHandBack($: EngineInterface, from: Conversation, tag: string, prompt: string) {
  let step = "nothing was cleared";
  try {
    if (from.session !== await $.session.id() || from.additions !== additions) {
      throw new Error("the conversation went on while they were written");
    }
    await $.command.run({command: "clear"});
    step = "they weren't handed back";
    // A plugin's hooks don't hear its own clear, so what comes in between that
    // look and the clear can't stop it. The old conversation still holds it.
    await $.prompt.submit({text: from.additions === additions ? prompt : prompt
      + "\n\nSomething came in just as the old conversation was cleared, and these notes don't cover it. If you don't see it here, tell the person: /resume shows the old conversation."});
  } catch (error) {
    $.ui.log(`The crib notes are saved as ${tag}, but ${step}: ${error instanceof Error ? error.message : error}. Run: kin crib show ${tag}`);
  } finally {
    busy = false;
  }
}

export const register: Register = (on) => {
  on("session.start", async ($, e, next) => {
    const result = await next(e);
    await $.command.register({name: COMMAND, argumentHint: "[what the notes must cover]",
      description: "Save crib notes in Kindex, clear the conversation, and carry on from the notes"});
    return result;
  });

  // Claude Code's own list of what would wake or outlive this turn.
  on("classic.Stop", async ($, e, next) => {
    const rows = [...(e.session_crons ?? []), ...(e.background_tasks ?? [])];
    running = rows.map(row => JSON.stringify(row)).join("\n");
    return next(e);
  });

  on("prompt.submit", async ($, e, next) => {
    additions++;
    return next(e);
  });

  on("turn.start", async ($, e, next) => {
    if (e.agentId === undefined) additions++;
    return next(e);
  });

  on("command.run", {command: COMMAND}, async ($, e) => {
    if (busy) return {text: "Crib notes are already being written.", isTextDisplayOnly: true};
    busy = true;
    let isHandedOn = false;
    try {
      const from = {session: await $.session.id(), additions};
      $.ui.status("Writing crib notes");
      const reply = await $.model.fork({prompt: request
        + (e.args.trim() ? `\n\nThe person asks that the notes cover this: ${e.args.trim()}` : "")
        + (running ? `\n\nClaude Code lists these as scheduled or running:\n${running}` : "")});
      if (!reply.isAnswered) {
        throw new Error(reply.reason === "nothing-to-fork"
          ? "there is no finished turn to write them from; send a message first" : reply.reason);
      }
      const saved = await crib($, ["save"], JSON.stringify({notes: reply.text, running}));
      const {tag, prompt} = saved;
      if (typeof tag !== "string" || typeof prompt !== "string") throw new Error("kin gave no notes back");
      // Claude Code refuses a command from inside a command's own hook.
      $.clock.after(100, () => clearAndHandBack($, from, tag, prompt));
      isHandedOn = true;
      return {text: `Crib notes saved in Kindex as ${tag}. The conversation is cleared next; /resume brings it back.`, isTextDisplayOnly: true};
    } catch (error) {
      return {text: `Nothing was cleared. The crib notes weren't saved: ${error instanceof Error ? error.message : error}`, isTextDisplayOnly: true};
    } finally {
      // Once handed on, the command stays busy until the clear is settled.
      if (!isHandedOn) busy = false;
      $.ui.status(undefined);
    }
  });
};
