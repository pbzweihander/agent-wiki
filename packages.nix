{ pkgs }:
let
  inherit (pkgs) lib;
  agent-wiki = pkgs.rustPlatform.buildRustPackage {
    pname = "agent-wiki";
    version = "0.1.0";
    src = ./agent-wiki;
    cargoLock.lockFile = ./agent-wiki/Cargo.lock;
    nativeBuildInputs = [ pkgs.makeWrapper ];
    nativeCheckInputs = [
      pkgs.clippy
      pkgs.rustfmt
      pkgs.util-linux
      pkgs.jq
    ];
    preCheck = ''
      cargo fmt --check
      cargo clippy --offline --all-targets -- -D warnings
    '';
    # Legacy defaults preserve explicit settings under either environment name.
    postInstall = ''
      wrapProgram $out/bin/agent-wiki \
        --suffix PATH : ${
          lib.makeBinPath [
            pkgs.git
            pkgs.util-linux
          ]
        } \
        --run ${lib.escapeShellArg ''
          if [ -z "''${AGENT_WIKI_CODEX_SESSIONS_DIRS+x}''${CLAUDE_WIKI_CODEX_SESSIONS_DIRS+x}" ]; then
            export AGENT_WIKI_CODEX_SESSIONS_DIRS="''${CODEX_HOME:+$CODEX_HOME/sessions:}$HOME/.codex/sessions"
          fi
          if [ -z "''${AGENT_WIKI_SESSIONS_DIRS+x}''${CLAUDE_WIKI_SESSIONS_DIRS+x}" ]; then
            export AGENT_WIKI_SESSIONS_DIRS="''${CLAUDE_CONFIG_DIR:+$CLAUDE_CONFIG_DIR/projects:}$HOME/.claude/projects"
          fi
        ''}
      ln -s agent-wiki $out/bin/claude-wiki
    '';
    doInstallCheck = true;
    nativeInstallCheckInputs = [
      pkgs.git
      pkgs.sqlite
    ];
    installCheckPhase = ''
      runHook preInstallCheck
      bash smoke-test.sh $out/bin/agent-wiki
      test "$(readlink $out/bin/claude-wiki)" = agent-wiki
      sed 's/AGENT_WIKI_/CLAUDE_WIKI_/g' smoke-test.sh > smoke-test-legacy.sh
      bash smoke-test-legacy.sh $out/bin/claude-wiki
      runHook postInstallCheck
    '';
  };

  # Runs without the user's fish config: the terminal greeting calls it on every new shell.
  wiki-recap =
    pkgs.runCommand "wiki-recap"
      {
        nativeBuildInputs = [ pkgs.makeWrapper ];
      }
      ''
        install -Dm644 ${./wiki-recap/wiki-recap.fish} $out/libexec/wiki-recap.fish
        ${lib.getExe pkgs.fish} --no-config --no-execute $out/libexec/wiki-recap.fish
        makeWrapper ${lib.getExe pkgs.fish} $out/bin/wiki-recap \
          --add-flags "--no-config $out/libexec/wiki-recap.fish" \
          --suffix PATH : ${
            lib.makeBinPath [
              agent-wiki
              pkgs.coreutils
              pkgs.git
              pkgs.util-linux
            ]
          }
      '';

  resources = pkgs.runCommand "agent-wiki-resources" { } ''
    dest=$out/share/agent-wiki
    mkdir -p $dest/{rules,skills}
    cp -r ${./skills/agent-wiki} $dest/skills/agent-wiki
    cp ${./rules/agent-wiki.md} $dest/rules/agent-wiki.md
    cp ${pkgs.writeText "claude-hooks.json" (builtins.toJSON (import ./claude-hooks.nix))} $dest/claude-hooks.json
    cp -r ${./codex-hooks} $dest/codex-hooks
    cp -r ${./antigravity-hooks} $dest/antigravity-hooks
  '';
  wiki-embed = pkgs.callPackage ./wiki-embed/package.nix { };
  wiki-curator = pkgs.callPackage ./wiki-curator/package.nix { };
  bundle =
    name: extra:
    pkgs.buildEnv {
      inherit name;
      paths = [
        agent-wiki
        wiki-recap
        resources
      ]
      ++ extra;
      meta.mainProgram = "agent-wiki";
    };
in
{
  inherit
    agent-wiki
    wiki-recap
    resources
    wiki-curator
    ;
  default = bundle "agent-wiki" [ ];
}
// lib.optionalAttrs pkgs.stdenv.hostPlatform.isx86_64 {
  inherit wiki-embed;
  full = bundle "agent-wiki-full" [
    wiki-embed
    wiki-curator
  ];
}
