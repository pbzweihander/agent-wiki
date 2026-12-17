{
  inputs.nixpkgs.url = "github:nixos/nixpkgs?ref=nixos-26.05";
  outputs =
    { self, nixpkgs }:
    let
      systems = nixpkgs.lib.genAttrs [
        "x86_64-linux"
        "aarch64-linux"
      ];
    in
    {
      packages = systems (system: import ./packages.nix { pkgs = nixpkgs.legacyPackages.${system}; });
      checks = systems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          packages = self.packages.${system};
          checkBundle =
            name:
            pkgs.runCommand "check-agent-wiki-${name}" { } ''
              root=${packages.${name}}
              for bin in agent-wiki claude-wiki wiki-recap; do
                test -x "$root/bin/$bin"
              done
              for file in skills/agent-wiki/SKILL.md rules/agent-wiki.md claude-hooks.json codex-hooks/merge.py antigravity-hooks/merge.py; do
                test -s "$root/share/agent-wiki/$file"
              done
              for bin in wiki-embed wiki-embed-client wiki-curator; do
                if [ "${name}" = full ]; then
                  test -x "$root/bin/$bin"
                else
                  test ! -e "$root/bin/$bin"
                fi
              done
              touch "$out"
            '';
          python = pkgs.python3.withPackages (ps: [ ps.tomlkit ]);
        in
        {
          inherit (packages) wiki-curator;
          default = checkBundle "default";
          hooks =
            pkgs.runCommand "hook-tests"
              {
                nativeBuildInputs = [
                  python
                  pkgs.fish
                ];
              }
              ''
                export PYTHONDONTWRITEBYTECODE=1
                python -m unittest discover -s ${./wiki-recap}
                python -m unittest discover -s ${./codex-hooks}
                python -m unittest discover -s ${./antigravity-hooks}
                touch $out
              '';
        }
        // nixpkgs.lib.optionalAttrs (packages ? full) { full = checkBundle "full"; }
      );
    };
}
