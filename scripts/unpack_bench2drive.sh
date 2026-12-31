#!/usr/bin/env bash
# Parallel, resumable extraction of Bench2Drive clip archives.
#
# Usage:
#   SRC_DIR=/home/asherding/data/bench2drive_raw DST_DIR=/scratch/bench2drive JOBS=16 \
#       bash scripts/unpack_bench2drive.sh
#
# Every $SRC_DIR/*.tar.gz is extracted into $DST_DIR/v1/. Completion of each
# archive is recorded as $DST_DIR/.extracted/<name>.done, so an interrupted run
# can simply be restarted: finished archives are skipped, partially extracted
# ones are extracted again.
#
# Options (env vars):
#   JOBS=16                 parallel tar processes
#   RGB_ONLY=0              1 = extract only the 6 surround-view RGB camera
#                           folders (~71 GB instead of ~500 GB full unpack),
#                           which is all B2D3DDataset needs with prebuilt pkls
#   TRUST_EXISTING_DIRS=0   1 = treat a non-empty $DST_DIR/v1/<name> without a
#                           .done marker as already extracted (e.g. data that
#                           was unpacked by hand); marker is backfilled
#   LINK_INTO_REPO=1        1 = point data/bench2drive -> $DST_DIR (only if
#                           data/bench2drive is not a real non-empty directory)
set -euo pipefail

SRC_DIR=${SRC_DIR:?set SRC_DIR to the directory holding the *.tar.gz archives}
DST_DIR=${DST_DIR:?set DST_DIR to the extraction target (v1/ is created inside)}
JOBS=${JOBS:-16}
RGB_ONLY=${RGB_ONLY:-0}
TRUST_EXISTING_DIRS=${TRUST_EXISTING_DIRS:-0}
LINK_INTO_REPO=${LINK_INTO_REPO:-1}

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ ! -d "$SRC_DIR" ]]; then
    echo "[ERROR] SRC_DIR does not exist: $SRC_DIR" >&2
    exit 1
fi

mkdir -p "$DST_DIR/v1" "$DST_DIR/.extracted"
DST_DIR="$(cd "$DST_DIR" && pwd)"
V1_DIR="$DST_DIR/v1"
MARK_DIR="$DST_DIR/.extracted"

TOTAL=$(find "$SRC_DIR" -maxdepth 1 -type f -name '*.tar.gz' | wc -l | tr -d ' ')
if [[ "$TOTAL" -eq 0 ]]; then
    echo "[ERROR] No *.tar.gz archives found in $SRC_DIR" >&2
    exit 1
fi
echo "[INFO] Found $TOTAL archive(s) in $SRC_DIR -> $V1_DIR (jobs=$JOBS)"

extract_one() {
    local archive="$1"
    local name
    name="$(basename "$archive" .tar.gz)"
    local marker="$MARK_DIR/$name.done"
    local target="$V1_DIR/$name"

    if [[ -f "$marker" ]]; then
        return 0
    fi
    if [[ "$TRUST_EXISTING_DIRS" == "1" && -d "$target" ]] \
        && [[ -n "$(ls -A "$target" 2>/dev/null)" ]]; then
        touch "$marker"
        return 0
    fi
    if [[ "$RGB_ONLY" == "1" ]]; then
        if tar --wildcards -xzf "$archive" -C "$V1_DIR" \
            '*/camera/rgb_front/*' \
            '*/camera/rgb_front_left/*' \
            '*/camera/rgb_front_right/*' \
            '*/camera/rgb_back/*' \
            '*/camera/rgb_back_left/*' \
            '*/camera/rgb_back_right/*'; then
            touch "$marker"
            echo "[OK]   $name (rgb_only)"
        else
            echo "[FAIL] $name" >&2
            return 1
        fi
    elif tar -xzf "$archive" -C "$V1_DIR"; then
        touch "$marker"
        echo "[OK]   $name"
    else
        echo "[FAIL] $name" >&2
        return 1
    fi
}
export -f extract_one
export V1_DIR MARK_DIR TRUST_EXISTING_DIRS RGB_ONLY

status=0
find "$SRC_DIR" -maxdepth 1 -type f -name '*.tar.gz' -print0 \
    | xargs -0 -n 1 -P "$JOBS" bash -c 'extract_one "$1"' _ || status=$?

DONE=$(find "$MARK_DIR" -maxdepth 1 -type f -name '*.done' | wc -l | tr -d ' ')
CLIPS=$(find "$V1_DIR" -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ')
if [[ "$RGB_ONLY" == "1" ]]; then
    NO_RGB=0
    while IFS= read -r -d '' clip; do
        [[ -d "$clip/camera/rgb_front" ]] || NO_RGB=$((NO_RGB + 1))
    done < <(find "$V1_DIR" -mindepth 1 -maxdepth 1 -type d -print0)
    echo "================ Bench2Drive unpack summary (RGB_ONLY=1) ================"
    echo " archives (.tar.gz)      : $TOTAL"
    echo " extracted (.done)       : $DONE"
    echo " clip dirs in v1/        : $CLIPS"
    echo " clips without rgb_front : $NO_RGB"
    echo "========================================================================="
else
    NO_ANNO=0
    while IFS= read -r -d '' clip; do
        [[ -d "$clip/anno" ]] || NO_ANNO=$((NO_ANNO + 1))
    done < <(find "$V1_DIR" -mindepth 1 -maxdepth 1 -type d -print0)
    echo "================ Bench2Drive unpack summary ================"
    echo " archives (.tar.gz) : $TOTAL"
    echo " extracted (.done)  : $DONE"
    echo " clip dirs in v1/   : $CLIPS"
    echo " clips without anno/: $NO_ANNO"
    echo "============================================================"
fi

if [[ "$status" -ne 0 || "$DONE" -lt "$TOTAL" ]]; then
    echo "[ERROR] Some archives failed to extract; re-run this script to resume." >&2
    exit 1
fi
if [[ "$RGB_ONLY" != "1" && "${NO_ANNO:-0}" -ne 0 ]]; then
    echo "[WARN] $NO_ANNO clip dir(s) in $V1_DIR have no anno/ subdirectory." >&2
fi

if [[ "$LINK_INTO_REPO" == "1" ]]; then
    LINK="$REPO_ROOT/data/bench2drive"
    mkdir -p "$REPO_ROOT/data"
    if [[ -L "$LINK" ]]; then
        ln -sfn "$DST_DIR" "$LINK"
        echo "[INFO] Updated symlink $LINK -> $DST_DIR"
    elif [[ -d "$LINK" ]]; then
        if [[ -z "$(ls -A "$LINK")" ]]; then
            rmdir "$LINK"
            ln -s "$DST_DIR" "$LINK"
            echo "[INFO] Replaced empty dir with symlink $LINK -> $DST_DIR"
        else
            echo "[WARN] $LINK is a non-empty directory; leaving it untouched." >&2
        fi
    elif [[ -e "$LINK" ]]; then
        echo "[WARN] $LINK exists and is not a directory; leaving it untouched." >&2
    else
        ln -s "$DST_DIR" "$LINK"
        echo "[INFO] Created symlink $LINK -> $DST_DIR"
    fi
fi
