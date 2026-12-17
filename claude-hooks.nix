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
  # Keep the command string stable: array entries are unioned on merge, so a
  # changed command would be added next to the old one instead of replacing it.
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
  # Event reminders share the interval counter; keep these command strings
  # stable because activation unions hook entries. Event processing fails open.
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
  # Keep the command string stable: array entries are unioned on merge, so a
  # changed command would be added next to the old one instead of replacing it.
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
