#!/bin/bash
set -euo pipefail

# ---------------------------------------------------------------------------
# Clone shot_1 into shot_2 ... shot_$NSHOTS and give each shot its own GENESIS
# shot-noise seed (seed = shot number).
#
# Defaults are derived from this script's own location, so a fresh clone of the
# repository works without editing anything.  Override with environment
# variables:
#
#   BASE_DIR   : section directory holding shot_1 (default: this script's dir)
#   NSHOTS     : number of shots to prepare       (default: 30)
#   INPUT_NAME : GENESIS4 input file name         (default: built_in_10keV.in)
#
# Example:  NSHOTS=60 ./make_shots.sh
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${BASE_DIR:-${SCRIPT_DIR}}"
NSHOTS="${NSHOTS:-30}"
INPUT_NAME="${INPUT_NAME:-built_in_10keV.in}"
TEMPLATE_DIR="${BASE_DIR}/shot_1"

if ! [[ "$NSHOTS" =~ ^[0-9]+$ ]] || [[ "$NSHOTS" -lt 1 ]]; then
    echo "ERROR: NSHOTS must be a positive integer; got ${NSHOTS}" >&2
    exit 1
fi

[[ -d "$BASE_DIR" ]]      || { echo "ERROR: BASE_DIR not found: ${BASE_DIR}" >&2; exit 1; }
[[ -d "$TEMPLATE_DIR" ]]  || { echo "ERROR: template shot_1 not found: ${TEMPLATE_DIR}" >&2; exit 1; }
[[ -f "${TEMPLATE_DIR}/${INPUT_NAME}" ]] || { echo "ERROR: input file not found: ${TEMPLATE_DIR}/${INPUT_NAME}" >&2; exit 1; }

cd "$BASE_DIR"

echo "BASE_DIR   = ${BASE_DIR}"
echo "NSHOTS     = ${NSHOTS}"
echo "INPUT_NAME = ${INPUT_NAME}"

for i in $(seq 2 "$NSHOTS"); do
    SHOT_DIR="${BASE_DIR}/shot_${i}"

    if [[ -d "$SHOT_DIR" ]]; then
        echo "[skip] $SHOT_DIR already exists"
    else
        echo "[make] $SHOT_DIR"
        cp -r "$TEMPLATE_DIR" "$SHOT_DIR"
    fi

    # set the seed number same as the shot number
    sed -i -E "s/^(seed[[:space:]]*=[[:space:]]*).*/\1${i}/" "${SHOT_DIR}/${INPUT_NAME}"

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

# pin the shot_1 seed as well
sed -i -E "s/^(seed[[:space:]]*=[[:space:]]*).*/\11/" "${TEMPLATE_DIR}/${INPUT_NAME}"

echo "Done: shot_1 ~ shot_${NSHOTS} prepared."
