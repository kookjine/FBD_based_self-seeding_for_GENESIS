#!/bin/bash
set -euo pipefail

BASE_DIR="/home4/pal/kmoon/GENESIS/built_in_tests/SS_10keV_36fs/without_chirp/1st_UND_section"
TEMPLATE_DIR="${BASE_DIR}/shot_1"

cd "$BASE_DIR"

for i in $(seq 2 30); do
    SHOT_DIR="${BASE_DIR}/shot_${i}"

    if [[ -d "$SHOT_DIR" ]]; then
        echo "[skip] $SHOT_DIR already exists"
    else
        echo "[make] $SHOT_DIR"
        cp -r "$TEMPLATE_DIR" "$SHOT_DIR"
    fi

    # set the seed number same as the shot number
    sed -i -E "s/^(seed[[:space:]]*=[[:space:]]*).*/\1${i}/" "${SHOT_DIR}/built_in_10keV.in"

    # log/output
    rm -f "${SHOT_DIR}/genesis.log"
    rm -f "${SHOT_DIR}"/*.o*
    rm -f "${SHOT_DIR}"/*.e*

    # make empty inside outputs, pngs
    if [[ -d "${SHOT_DIR}/outputs" ]]; then
        find "${SHOT_DIR}/outputs" -mindepth 1 -delete
    fi
    if [[ -d "${SHOT_DIR}/pngs" ]]; then
        find "${SHOT_DIR}/pngs" -mindepth 1 -delete
    fi
done

# shot_1 seed도 혹시 모르니 다시 고정
sed -i -E "s/^(seed[[:space:]]*=[[:space:]]*).*/\11/" "${BASE_DIR}/shot_1/built_in_10keV.in"

echo "Done: shot_1 ~ shot_10 prepared."
