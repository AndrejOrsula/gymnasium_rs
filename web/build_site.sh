#!/usr/bin/env bash
set -euo pipefail

# Build the public demo site: the gymnasium_rs page (web/site) plus Oniro's CPU
# playground, assembled into one static tree.
#
#   web/build_site.sh --output DIR [--oniro-dir DIR] [--allow-oniro-mismatch]
#   web/build_site.sh --check-pins [--oniro-dir DIR]
#
# Layout of DIR:  /  (web/site)   /oniro/  (oniro_web)
#
# Oniro's detached web crates resolve gymnasium_rs through ../../../gymnasium_rs,
# so the Oniro checkout must sit beside a directory named gymnasium_rs that is
# this checkout. web/oniro.revision pins the Oniro commit; a different checkout
# is refused unless --allow-oniro-mismatch is given (local experiments only).
# The pin cycle's reverse half: Oniro's gymnasium-rs.revision names the
# gymnasium_rs commit Oniro was verified against, and the trees Oniro consumes
# from it (Cargo.toml, crates/) must equal this checkout's, clean;
# the same flag downgrades that check to a warning. --check-pins runs only the
# pin checks, without Trunk, so CI can refuse a stale pin before compiling.

TRUNK_BIN=${TRUNK_BIN:-trunk}
TRUNK_VERSION=0.21.14
WEB_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
REPO_DIR=$(cd "$WEB_DIR/.." && pwd -P)
ONIRO_DIR=$(cd "$REPO_DIR/.." && pwd -P)/oniro
OUTPUT_DIR=
ALLOW_MISMATCH=0
CHECK_PINS=0

fail() {
    printf 'build_site: error: %s\n' "$*" >&2
    exit 1
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --output) OUTPUT_DIR=${2:?--output needs a directory}; shift 2 ;;
        --oniro-dir) ONIRO_DIR=${2:?--oniro-dir needs a directory}; shift 2 ;;
        --allow-oniro-mismatch) ALLOW_MISMATCH=1; shift ;;
        --check-pins) CHECK_PINS=1; shift ;;
        -h|--help) sed -n '4,21p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) fail "unknown argument: $1" ;;
    esac
done
if [ "$CHECK_PINS" -eq 1 ]; then
    [ -z "$OUTPUT_DIR" ] && [ "$ALLOW_MISMATCH" -eq 0 ] ||
    fail "--check-pins takes neither --output nor --allow-oniro-mismatch"
else
    [ -n "$OUTPUT_DIR" ] || fail "--output is required"
    command -v "$TRUNK_BIN" >/dev/null 2>&1 || fail "Trunk $TRUNK_VERSION is required; not found: $TRUNK_BIN"
    actual=$("$TRUNK_BIN" --version 2>&1 || true)
    [ "$actual" = "trunk $TRUNK_VERSION" ] || fail "expected trunk $TRUNK_VERSION, got: $actual"
fi

ONIRO_DIR=$(cd "$ONIRO_DIR" 2>/dev/null && pwd -P) || fail "Oniro checkout not found: $ONIRO_DIR"
[ "$(cd "$ONIRO_DIR/crates/oniro_web/../../../gymnasium_rs" 2>/dev/null && pwd -P)" = "$REPO_DIR" ] ||
fail "Oniro at $ONIRO_DIR does not resolve ../gymnasium_rs to this checkout ($REPO_DIR)"

pinned=$(tr -d '[:space:]' < "$WEB_DIR/oniro.revision")
[[ "$pinned" =~ ^[0-9a-f]{40}$ ]] || fail "web/oniro.revision is not a 40-hex commit: $pinned"
oniro_rev=$(git -C "$ONIRO_DIR" rev-parse HEAD)
# Captured by assignment, so a failing `git status` stops the build instead of reading as clean.
oniro_status=$(git -C "$ONIRO_DIR" status --porcelain)
if [ "$oniro_rev" != "$pinned" ] || [ -n "$oniro_status" ]; then
    [ "$ALLOW_MISMATCH" -eq 1 ] ||
    fail "Oniro checkout is $oniro_rev (clean=$([ -z "$oniro_status" ] && echo yes || echo no)), pinned $pinned"
    printf 'build_site: warning: building unpinned Oniro %s\n' "$oniro_rev" >&2
fi
gym_rev=$(git -C "$REPO_DIR" rev-parse HEAD)
# Reverse pin: what Oniro's graph takes from this checkout (path dependencies, workspace
# inheritance) must be what Oniro verified at its pinned commit. The commits
# themselves differ: this repository's pin bump always lands after Oniro's.
gym_pin=$(tr -d '[:space:]' < "$ONIRO_DIR/gymnasium-rs.revision") ||
fail "Oniro at $ONIRO_DIR has no readable gymnasium-rs.revision"
[[ "$gym_pin" =~ ^[0-9a-f]{40}$ ]] || fail "Oniro's gymnasium-rs.revision is not a 40-hex commit: $gym_pin"
git -C "$REPO_DIR" cat-file -e "$gym_pin^{commit}" 2>/dev/null ||
fail "Oniro pins gymnasium_rs $gym_pin, which this clone lacks; fetch it first"
consumed_drift=
for path in Cargo.toml crates; do
    pinned_tree=$(git -C "$REPO_DIR" rev-parse --verify --quiet "$gym_pin:$path") || pinned_tree=missing
    [ "$pinned_tree" = "$(git -C "$REPO_DIR" rev-parse --verify "HEAD:$path")" ] ||
    consumed_drift="$consumed_drift $path"
done
# Captured by assignment, so a failing `git status` stops the build instead of reading as clean.
consumed_status=$(git -C "$REPO_DIR" status --porcelain -- Cargo.toml crates)
[ -z "$consumed_status" ] || consumed_drift="$consumed_drift (uncommitted changes)"
if [ -n "$consumed_drift" ]; then
    [ "$ALLOW_MISMATCH" -eq 1 ] ||
    fail "Oniro pins gymnasium_rs $gym_pin, whose consumed trees differ from this checkout:$consumed_drift"
    printf 'build_site: warning: Oniro pins gymnasium_rs %s; consumed trees differ:%s\n' \
        "$gym_pin" "$consumed_drift" >&2
fi
if [ "$CHECK_PINS" -eq 1 ]; then
    printf 'build_site: pins agree: Oniro %s, gymnasium_rs %s\n' "$oniro_rev" "$gym_pin"
    exit 0
fi
gym_status=$(git -C "$REPO_DIR" status --porcelain -- crates web Cargo.lock Cargo.toml)
gym_dirty=false
[ -z "$gym_status" ] || gym_dirty=true
# The page footer shows the build date only when this is 1; it is hidden by default. Set
# SHOW_BUILD_DATE=1 here (or in the environment) to show it again.
SHOW_BUILD_DATE=${SHOW_BUILD_DATE:-0}
[[ "$SHOW_BUILD_DATE" =~ ^[01]$ ]] || fail "SHOW_BUILD_DATE must be 0 or 1, got: $SHOW_BUILD_DATE"
# The commit date, not the wall clock, so a rebuild of one revision is byte-identical.
built=null
[ "$SHOW_BUILD_DATE" -eq 0 ] || built="\"$(git -C "$REPO_DIR" log -1 --format=%cs)\""

# Published WASM must not embed builder paths (panic locations name source files).
# RUSTFLAGS would replace each crate's .cargo/config.toml target rustflags rather
# than extend them, so refuse it; the target-specific variable is appended.
for variable in RUSTFLAGS CARGO_ENCODED_RUSTFLAGS; do
    [ -z "${!variable:-}" ] || fail "$variable would override .cargo/config.toml rustflags; unset it"
done
TARGET_BASE=${DEMO_TARGET_DIR:-$REPO_DIR/target/web}
mkdir -p "$TARGET_BASE"
TARGET_BASE=$(cd "$TARGET_BASE" && pwd -P)
remap=${CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS:-}
declare -a leak_needles=()
add_remap() {
    local from=$1 to=$2
    [ -n "$from" ] && [ -d "$from" ] || return 0
    from=$(cd "$from" && pwd -P)
    case "$from" in
        *[[:space:]]*) fail "cannot remap a path with whitespace: $from" ;;
        /) fail "refusing to remap /" ;;
    esac
    remap="${remap:+$remap }--remap-path-prefix=$from=$to"
    leak_needles+=("$from")
}
# Later remaps win, so the most specific prefix goes last.
add_remap "${HOME:-}" /home
add_remap "${RUSTUP_HOME:-${HOME:+$HOME/.rustup}}" /rustup
add_remap "${CARGO_HOME:-${HOME:+$HOME/.cargo}}" /cargo
add_remap "$ONIRO_DIR" /oniro
add_remap "$(dirname "$ONIRO_DIR")/world_model" /world_model
add_remap "$REPO_DIR" /gymnasium_rs
add_remap "$TARGET_BASE" /target
export CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS=$remap

out_parent=$(dirname "$OUTPUT_DIR")
mkdir -p "$out_parent"
OUTPUT_DIR="$(cd "$out_parent" && pwd -P)/$(basename "$OUTPUT_DIR")"
case "$OUTPUT_DIR" in
    /|"$HOME"|"$REPO_DIR"|"$REPO_DIR"/web|"$REPO_DIR"/web/*|"$REPO_DIR"/crates*|"$ONIRO_DIR"|"$ONIRO_DIR"/*)
        fail "refusing output inside a source tree: $OUTPUT_DIR" ;;
esac
# Only ever replace an empty directory or a previous output of this script.
if [ -e "$OUTPUT_DIR" ]; then
    [ -d "$OUTPUT_DIR" ] && [ ! -L "$OUTPUT_DIR" ] || fail "output exists and is not a directory: $OUTPUT_DIR"
    if [ -n "$(ls -A "$OUTPUT_DIR")" ] && ! grep -qs '"gymnasium_rs": "' "$OUTPUT_DIR/build-info.json"; then
        fail "refusing to replace $OUTPUT_DIR: it is not empty and is not a previous site build"
    fi
fi
staging=$(mktemp -d "$out_parent/.site-build.XXXXXXXX")
trap 'rm -rf "$staging"' EXIT

# With TRUNK_OFFLINE=true (CI), Trunk uses only the wasm-bindgen and wasm-opt already on PATH
# and runs Cargo offline too, so each bundle's crates are fetched first.
build_bundle() {
    local crate_dir=$1 dist=$2 name=$3
    printf 'build_site: building %s\n' "$name" >&2
    if [ "${TRUNK_OFFLINE:-false}" = true ]; then
        (cd "$crate_dir" && cargo fetch --locked --quiet)
    fi
    (cd "$crate_dir" && CARGO_TARGET_DIR="$TARGET_BASE/$name" "$TRUNK_BIN" build --release --locked --dist "$dist")
    [ -f "$dist/index.html" ] || fail "$name produced no index.html"
    compgen -G "$dist/*_bg.wasm" >/dev/null || fail "$name produced no WASM"
}

# The page's Content-Security-Policy (web/site/index.html) admits inline code only by hash, and
# Trunk writes its WebAssembly loader inline with content-hashed file names. Prints the CSP hash
# source of every inline (src-less) element named $2 in the page text $1, space-separated.
inline_hashes() {
    local rest=$1 tag=$2 open body digest sources=
    while [[ $rest == *"<$tag"* ]]; do
        rest=${rest#*"<$tag"}
        open=${rest%%">"*}
        rest=${rest#*">"}
        [[ $rest == *"</$tag>"* ]] || fail "unterminated <$tag> in the built page"
        body=${rest%%"</$tag>"*}
        rest=${rest#*"</$tag>"}
        if [[ $open == *src=* ]]; then continue; fi
        digest=$(printf '%s' "$body" | sha256sum) || fail "could not hash an inline <$tag>"
        digest=$(printf '%b' "$(printf '%s' "${digest%% *}" | sed 's/../\\x&/g')" | base64 -w0) ||
        fail "could not encode an inline <$tag> hash"
        sources="${sources:+$sources }'sha256-$digest'"
    done
    printf '%s' "$sources"
}
# Fills the policy's INLINE_SCRIPT_HASHES and INLINE_STYLE_HASHES markers (one each, required).
fill_csp_hashes() {
    local file=$1 page scripts styles marker
    page=$(<"$file")
    for marker in INLINE_SCRIPT_HASHES INLINE_STYLE_HASHES; do
        [ "$(grep -o "$marker" "$file" | wc -l)" -eq 1 ] || fail "$file must name $marker exactly once"
    done
    scripts=$(inline_hashes "$page" script)
    styles=$(inline_hashes "$page" style)
    [ -n "$scripts" ] || fail "$file has no inline loader script to admit"
    page=${page/INLINE_SCRIPT_HASHES/"$scripts"}
    page=${page/INLINE_STYLE_HASHES/"$styles"}
    printf '%s\n' "$page" > "$file"
    printf 'build_site: CSP admits inline scripts %s; styles %s\n' "$scripts" "${styles:-none}" >&2
}

build_bundle "$WEB_DIR/site" "$staging/site" site
fill_csp_hashes "$staging/site/index.html"
build_bundle "$ONIRO_DIR/crates/oniro_web" "$staging/site/oniro" oniro_web

printf '{"gymnasium_rs": "%s", "gymnasium_rs_dirty": %s, "oniro": "%s", "built": %s}\n' \
    "$gym_rev" "$gym_dirty" "$oniro_rev" "$built" > "$staging/site/build-info.json"

# grep exits 1 for no match; any other failure means the scan did not happen.
for needle in "${leak_needles[@]}"; do
    status=0
    grep -rlF -- "$needle" "$staging/site" > "$staging/leaks" || status=$?
    case "$status" in
        0) cat "$staging/leaks" >&2; fail "output embeds the builder path $needle" ;;
        1) ;;
        *) fail "could not scan the output for $needle (grep exit $status)" ;;
    esac
done

rm -rf "$OUTPUT_DIR"
mv "$staging/site" "$OUTPUT_DIR"
files=$(find "$OUTPUT_DIR" -type f | wc -l)
printf 'build_site: wrote %s files to %s (gymnasium_rs %s, Oniro %s)\n' "$files" "$OUTPUT_DIR" "$gym_rev" "$oniro_rev" >&2
