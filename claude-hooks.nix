{
  SessionEnd = [
    {
      hooks = [
        {
          type = "command";
          command = "agent-wiki record";
          timeout = 5;
        }
      ];
    }
  ];
  SessionStart = [
    {
      hooks = [
        {
          type = "command";
          command = "agent-wiki context --hook";
        }
      ];
    }
  ];
  # With wikiBin set, merge-settings.jq in nixos-config matches command hooks
  # by exact string: one of five argument lists after either bare agent-wiki
  # or the shell-quoted profile path. Explicit legacy commands also match.
  UserPromptSubmit = [
    {
      hooks = [
        {
          type = "command";
          command = "agent-wiki remind --hook";
        }
      ];
    }
  ];
  # Event reminders share the interval counter and fail open.
  # Activation removes managed commands before merging the current hooks.
  # Other hooks survive, including calls with unlisted arguments.
  PostToolUse = [
    {
      matcher = "Bash";
      hooks = [
        {
          type = "command";
          command = "agent-wiki remind --event";
          timeout = 2;
        }
      ];
    }
    {
      matcher = "Bash";
      hooks = [
        {
          type = "command";
          command = "agent-wiki recall --hook";
          timeout = 5;
        }
      ];
    }
  ];
  PreCompact = [
    {
      hooks = [
        {
          type = "command";
          command = "agent-wiki remind --event";
          timeout = 2;
        }
      ];
    }
  ];
  # A failure's exact error text and a skill's tag identify useful knowledge;
  # ordinary calls and successful output mostly identify the topic already in hand.
  # When changing arguments, add the new form to managed_commands in the
  # consumer and retain the old form so activation can remove stale hooks.
  PreToolUse = [
    {
      matcher = "Skill";
      hooks = [
        {
          type = "command";
          command = "agent-wiki recall --hook";
          timeout = 5;
        }
      ];
    }
  ];
  PostToolUseFailure = [
    {
      hooks = [
        {
          type = "command";
          command = "agent-wiki recall --hook";
          timeout = 5;
        }
      ];
    }
    # A separate entry preserves the existing recall entry during array union.
    {
      hooks = [
        {
          type = "command";
          command = "agent-wiki remind --event";
          timeout = 2;
        }
      ];
    }
  ];
}
