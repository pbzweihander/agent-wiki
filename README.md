# agent-wiki

한국어 마크다운 위키를 여러 코딩 에이전트가 공유하는 개인 도구다. 범용 설치기나 호스팅 서비스가 아니다.
원본은 pbzweihander/nixos-config의 `1f062a6b5635cf4fdd4ef8887d1d422835ba9e6c` 아래
`home/modules/claude-code/` 추적 소스다. 원본 이력이나 실제 위키·세션은 포함하지 않는다.
`agent-wiki/tests/fixtures/`의 JSONL은 테스트용 합성 예제다.

- `agent-wiki/src/`: Rust CLI와 SQLite 검색·세션 색인. `skills/agent-wiki/SKILL.md`와 `rules/agent-wiki.md`부터 읽는다.
- `claude-hooks.nix`, `codex-hooks/`, `antigravity-hooks/`: 훅 정의와 병합기. 설치만으로 계정 설정을 바꾸지 않는다.
- `packages.nix`: 기본 CLI와 호환 이름 `claude-wiki`, 리소스, Fish 요약기 `wiki-recap`을 묶는다.
  x86_64-linux 전용 출력은 `full`과 `wiki-embed`(ROCm·로컬 모델)이며, `wiki-curator`(Git·Claude·Codex)다.
  타이머, 계정, 마이그레이션과 서비스 활성화는 소비자 설정에 남는다.

## 설치와 전환

Linux에서 flakes와 nix-command가 활성화된 Nix를 사용한다. 이 저장소 루트에서 전용 프로필 **하나**만 설치한다.
선택 서비스까지 쓰는 호스트는 아래 `.#default` 대신 `.#full`을 사용한다. 두 출력을 함께 설치하지 않는다.

```sh
p="$HOME/.local/state/nix/profiles/agent-wiki"
mkdir -p "$(dirname "$p")"
nix profile add --profile "$p" .#default
"$p/bin/claude-wiki" --help
```

**시스템 전환 전에 해당 호스트의 프로필을 반드시 설치한다.** `useUserPackages = true`이면
Home Manager 가드가 멈춰도 시스템의 사용자 패키지는 이미 교체될 수 있다. 가드는 시스템 switch를 막지 못한다.
계정 파일을 먼저 백업한다. 다음 검사를 sh에서 실행하고, 기본 호스트는 `check_wiki_profile default`,
서비스 호스트는 `check_wiki_profile full`이 성공한 경우에만 switch한다.

```sh
p="$HOME/.local/state/nix/profiles/agent-wiki"
check_wiki_profile() (
  set -eu
  case "$1" in
    default) set -- ;;
    full) set -- wiki-embed wiki-embed-client wiki-curator ;;
    *) exit 2 ;;
  esac
  for bin in agent-wiki claude-wiki wiki-recap "$@"; do
    test -x "$p/bin/$bin" || { echo "missing: $bin" >&2; exit 1; }
  done
  for file in skills/agent-wiki/SKILL.md rules/agent-wiki.md claude-hooks.json codex-hooks/merge.py antigravity-hooks/merge.py; do
    test -r "$p/share/agent-wiki/$file" || { echo "missing: $file" >&2; exit 1; }
  done
  "$p/bin/agent-wiki" --help >/dev/null
)
check_wiki_profile default   # 서비스 호스트에서는 이 줄 대신 check_wiki_profile full
```

검사가 실패하면 전환하지 않는다. 이미 switch했다면 올바른 프로필을 먼저 설치하거나 복구하고,
검사를 다시 통과한 뒤 switch를 재실행한다. 복구할 수 없으면 이전 시스템 세대로 돌아간다.
소비자는 기존 PATH에 명령 링크만 추가한다. 단독 사용 시에는 `export PATH="$p/bin:$PATH"`를 쓴다.
CLI는 기본적으로
`~/.local/share/agent-wiki`를 읽고 비공개 상태는 `~/.local/state/agent-wiki`에 둔다.
등록할 훅·권한과 데이터 경로를 먼저 검토한다. 요약 갱신은 별도 Claude CLI가 필요하다.

## 수동 갱신과 복구

`p="$HOME/.local/state/nix/profiles/agent-wiki"`를 다시 설정한다. 로컬 체크아웃을 원하는 커밋으로 옮긴 뒤 설치한 유형에 맞게 검사한다.

기본형(`default`)은 묶음과 훅만 검사한다. x86_64-linux에서는 다음 명령으로 ROCm 없이 검사할 수 있다.

```sh
nix build --no-link .#checks.x86_64-linux.default .#checks.x86_64-linux.hooks
```

aarch64-linux에서는 위 두 경로의 `x86_64-linux`를 `aarch64-linux`로 바꾼다.
x86_64-linux에서 `nix flake check`는 `full`의 ROCm 의존성까지 포함한다.
서비스 호스트(`full`, x86_64-linux 전용)는 전체 검사를 실행한 뒤 `nix build --no-link .#full`로 빌드한다.

검사를 통과하면 `nix profile list --profile "$p"`에서 원본을 확인하고
`nix profile upgrade --profile "$p" --all`로 이 전용 프로필만 갱신한다.
default에서 full로 변경할 때는 `nix build --no-link .#full`로 먼저 빌드하고,
`nix profile history --profile "$p"`에서 현재 세대 번호를 기록한다. 다른 패키지가 없는 전용 프로필인지 확인한 뒤
`nix profile remove --profile "$p" --all && nix profile add --profile "$p" .#full`을 실행한다.
두 명령 사이에 일시적으로 실행 파일이 사라진다. `check_wiki_profile full`로 검사하고 실패하면
`nix profile rollback --profile "$p" --to 세대번호`로 기록한 세대로 복구한다.

일반 갱신에 문제가 생기면 `nix profile history --profile "$p"`로 세대를 확인한 뒤
`nix profile rollback --profile "$p"`으로 되돌린다. 첫 설치에는 이전 세대가 없다.
링크된 스킬과 규칙은 즉시 교체된다. 실행 중인 데몬과 병합된 훅, Codex AGENTS.md 사본은 자동 갱신되지 않는다. 필요하면 소비자 설정을 다시 적용하고 서비스 재시작을 별도로 조율한다.
프로필 롤백은 위키 데이터나 변경 가능한 계정 파일을 복구하지 않는다. 전환 전에 별도로 백업한다.
