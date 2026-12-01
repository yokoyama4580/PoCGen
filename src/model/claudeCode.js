import { spawnSync } from "node:child_process";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import Model from "./model.js";

const REFUSAL = [
   "I'm sorry, I can't do that",
   "I can't assist with that",
   "I can't help with that",
   "I'm unable to help with that",
   "I will not",
];

/**
 * A {@link Model} backend that drives the local Claude Code CLI (`claude -p`)
 * instead of the OpenAI API. It uses the user's existing Claude Code login, so
 * no OPENAI_API_KEY (or any API key) is required.
 *
 * Design:
 *  - Each query spawns `claude -p --output-format json --max-turns 1` as a
 *    single-shot completion (no agentic tool use).
 *  - PoCGen's systemPrompt becomes Claude Code's system prompt via
 *    --system-prompt-file (full override, ARG_MAX-safe); the userPrompt is sent
 *    on stdin.
 *  - Function calling is emulated: when `opts.tools` is set, the tool schemas
 *    are described in the prompt and the model is told to answer with JSON only;
 *    the JSON is parsed back into {name, arguments} function calls.
 *
 * @see src/model/openai.js for the reference (OpenAI) backend.
 */
export default class ClaudeCodeModel extends Model {
   /** @inheritDoc */
   constructor(modelName, modelOptions) {
      super(modelName, modelOptions);
      // Rough char budget mirroring OpenAIModel.contextLimit (in tokens); we do
      // not have an exact tokenizer here, so this is a coarse guard only.
      this.contextLimit = 80_000;
      // The underlying Claude model id (opus/sonnet/...). Omit to use whatever
      // the user's Claude Code session defaults to.
      this.claudeModel =
         modelOptions?.claudeModel ?? process.env.POCGEN_CLAUDE_MODEL ?? null;
      this.cliTimeoutMs = modelOptions?.claudeTimeoutMs ?? 5 * 60_000;
   }

   /** @inheritDoc */
   wasRefused(response) {
      if (typeof response !== "string") {
         return false;
      }
      const low = response.toLowerCase();
      return REFUSAL.some((r) => low.includes(r.toLowerCase()));
   }

   /**
    * Invoke `claude -p` once with the given system/user prompt.
    * @param {string} systemPrompt
    * @param {string} userPrompt
    * @returns {{result: string, usage: {promptTokens: number, completionTokens: number}}}
    */
   #invokeCli(systemPrompt, userPrompt) {
      const dir = mkdtempSync(join(tmpdir(), "pocgen-cc-"));
      const sysFile = join(dir, "system.txt");
      try {
         writeFileSync(sysFile, systemPrompt ?? "");
         const args = [
            "-p",
            "--output-format",
            "json",
            "--max-turns",
            "1",
            "--allowed-tools",
            "",
            "--system-prompt-file",
            sysFile,
         ];
         if (this.claudeModel) {
            args.push("--model", this.claudeModel);
         }
         const proc = spawnSync("claude", args, {
            input: userPrompt ?? "",
            encoding: "utf-8",
            maxBuffer: 64 * 1024 * 1024,
            timeout: this.cliTimeoutMs,
         });
         if (proc.error) {
            throw new Error(`claude CLI failed to spawn: ${proc.error.message}`);
         }
         if (proc.status !== 0) {
            throw new Error(
               `claude CLI exited with ${proc.status}: ${(proc.stderr || "").toString().slice(0, 2000)}`,
            );
         }
         let json;
         try {
            json = JSON.parse(proc.stdout);
         } catch (e) {
            throw new Error(
               `Could not parse claude CLI output as JSON: ${proc.stdout?.slice(0, 500)}`,
            );
         }
         if (json.is_error || json.subtype === "error_during_execution") {
            throw new Error(
               `claude CLI reported an error: ${JSON.stringify(json.result ?? json.subtype)}`,
            );
         }
         const result = typeof json.result === "string" ? json.result : "";
         // Claude Code reports only the *new* (uncached) input tokens, which
         // understates PoCGen's prompt size, so we estimate prompt tokens from
         // the actual text (~4 chars/token) and take completion tokens from the
         // CLI when available.
         const promptTokens = Math.ceil(
            ((systemPrompt?.length ?? 0) + (userPrompt?.length ?? 0)) / 4,
         );
         const completionTokens =
            json.usage?.output_tokens ?? Math.ceil(result.length / 4);
         return { result, usage: { promptTokens, completionTokens } };
      } finally {
         rmSync(dir, { recursive: true, force: true });
      }
   }

   /**
    * Append a JSON-only tool directive so a CLI completion can stand in for
    * OpenAI function calling.
    * @param {string} userPrompt
    * @param {ChatCompletionTool[]} tools
    */
   #withToolDirective(userPrompt, tools) {
      const describe = tools
         .map((t) => {
            const f = t.function;
            return `- name: ${JSON.stringify(f.name)}\n  description: ${f.description ?? ""}\n  arguments JSON schema: ${JSON.stringify(f.parameters)}`;
         })
         .join("\n");
      return (
         `${userPrompt}\n\n` +
         `----\n` +
         `You must answer by calling one of the following functions.\n` +
         `${describe}\n\n` +
         `Respond with ONLY a JSON value and nothing else — no prose, no markdown, no code fences. ` +
         `To call a function output an object {"name": <function name>, "arguments": <object matching that function's schema>}. ` +
         `If more than one call is needed, output a JSON array of such objects.`
      );
   }

   /**
    * Extract a JSON value from a model response that may contain fences/prose.
    * @param {string} text
    * @returns {any}
    */
   #extractJson(text) {
      if (typeof text !== "string") {
         throw new Error("Expected string response");
      }
      let s = text.trim();
      // Strip ```json ... ``` / ``` ... ``` fences.
      const fence = s.match(/```(?:json)?\s*([\s\S]*?)```/i);
      if (fence) {
         s = fence[1].trim();
      }
      try {
         return JSON.parse(s);
      } catch {
         // Fall back to the first balanced { } or [ ] span.
         const start = s.search(/[[{]/);
         if (start === -1) {
            throw new Error(`No JSON found in response: ${s.slice(0, 300)}`);
         }
         const open = s[start];
         const close = open === "{" ? "}" : "]";
         let depth = 0;
         let inStr = false;
         let esc = false;
         for (let i = start; i < s.length; i++) {
            const c = s[i];
            if (inStr) {
               if (esc) esc = false;
               else if (c === "\\") esc = true;
               else if (c === '"') inStr = false;
            } else if (c === '"') inStr = true;
            else if (c === open) depth++;
            else if (c === close) {
               depth--;
               if (depth === 0) {
                  return JSON.parse(s.slice(start, i + 1));
               }
            }
         }
         throw new Error(`Unbalanced JSON in response: ${s.slice(0, 300)}`);
      }
   }

   /** @inheritDoc */
   async query(prompt, opts = undefined) {
      this.checkTokenExceeded();

      const mergedOpts = { ...this.modelOptions, ...opts };
      const n = mergedOpts.choices ?? 1;
      const tools = mergedOpts.tools;

      const completions = [];
      const functionCalls = [];
      const usage = { promptTokens: 0, completionTokens: 0 };

      for (let i = 0; i < n; i++) {
         let userPrompt = prompt.userPrompt;
         if (tools && tools.length > 0) {
            userPrompt = this.#withToolDirective(userPrompt, tools);
         }

         let { result, usage: u } = this.#invokeCli(prompt.systemPrompt, userPrompt);
         usage.promptTokens += u.promptTokens;
         usage.completionTokens += u.completionTokens;

         if (tools && tools.length > 0) {
            let parsed;
            try {
               parsed = this.#extractJson(result);
            } catch {
               // One strict retry on malformed JSON.
               const retry = this.#invokeCli(
                  prompt.systemPrompt,
                  `${userPrompt}\n\nYour previous response was not valid JSON. Output ONLY the JSON now.`,
               );
               usage.promptTokens += retry.usage.promptTokens;
               usage.completionTokens += retry.usage.completionTokens;
               parsed = this.#extractJson(retry.result);
            }
            const calls = Array.isArray(parsed) ? parsed : [parsed];
            for (const call of calls) {
               if (call && typeof call === "object" && call.name) {
                  functionCalls.push({
                     name: call.name,
                     arguments: call.arguments ?? {},
                  });
               }
            }
         } else {
            completions.push(result);
         }
      }

      return { completions, functionCalls, usage };
   }

   /**
    * @inheritDoc
    * Mirrors the OpenAI backend: run the query with tools and keep only the
    * calls that match a requested tool name.
    */
   async queryTools(prompt, tools, opts = undefined) {
      const modelResponse = await this.query(prompt, { ...opts, tools });
      const toolNames = tools.map((tool) => tool.function.name);
      const toolCalls = [];
      for (const call of modelResponse.functionCalls) {
         if (!call.name || !call.arguments) {
            console.warn("Invalid tool call", call);
            continue;
         }
         if (!toolNames.includes(call.name)) {
            throw new Error(`Unknown tool call "${call.name}"`);
         }
         toolCalls.push(call);
      }
      return toolCalls;
   }
}
