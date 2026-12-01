import ClaudeCodeModel from "../claudeCode.js";

export const name = "claude-code";

/**
 * Drives the local Claude Code CLI instead of the OpenAI API (no API key
 * needed). The underlying Claude model follows the user's Claude Code session
 * default unless POCGEN_CLAUDE_MODEL (or modelOptions.claudeModel) is set.
 */
export default class ClaudeCodeDefaultModel extends ClaudeCodeModel {
   /** @inheritDoc */
   constructor(modelOptions) {
      super(name, modelOptions);
   }
}
