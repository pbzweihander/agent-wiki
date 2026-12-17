import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent


class RecapTests(unittest.TestCase):
    def test_recap_uses_new_settings_and_legacy_paths(self):
        with tempfile.TemporaryDirectory() as home:
            base = Path(home)
            data = base / "data"
            old, new = data / "claude-wiki", data / "agent-wiki"
            env = {k: v for k, v in os.environ.items() if not k.startswith(("AGENT_WIKI_", "CLAUDE_WIKI_"))}
            env.update(HOME=home, XDG_DATA_HOME=str(data), XDG_CACHE_HOME=str(base / "cache"))
            def check(expected, extra=None):
                result = subprocess.run(["fish", "--no-config", str(ROOT / "wiki-recap.fish"), "--update"],
                                        env={**env, **(extra or {})}, capture_output=True, text=True, check=True)
                self.assertIn(f"no wiki at {expected}", result.stderr)
            check(new)
            old.mkdir(parents=True)
            check(old)
            new.mkdir()
            check(new)
            check("/legacy", {"CLAUDE_WIKI_DIR": "/legacy"})
            check("/primary", {"CLAUDE_WIKI_DIR": "/legacy", "AGENT_WIKI_DIR": "/primary"})
