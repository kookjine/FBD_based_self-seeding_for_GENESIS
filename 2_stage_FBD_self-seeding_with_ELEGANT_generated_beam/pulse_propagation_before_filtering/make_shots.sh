#!/bin/bash
set -euo pipefail

# Defaults are derived from this script's location; override with env vars.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${BASE_DIR:-${SCRIPT_DIR}}"
# Where the unfiltered 1st-section field dumps live (one shot_i per shot).
SOURCE_FIELD_BASE="${SOURCE_FIELD_BASE:-$(cd "${BASE_DIR}/../1st_UND_section" 2>/dev/null && pwd || echo "${BASE_DIR}/../1st_UND_section")}"
NSHOTS="${NSHOTS:-10}"
INPUT_NAME="${INPUT_NAME:-HH_10keV.in}"
LATTICE_NAME="${LATTICE_NAME:-HH_10keV.lat}"
TEMPLATE_DIR="${BASE_DIR}/shot_1"

clean_generated_files() {
    local shot_dir="$1"

    rm -f "${shot_dir}/genesis.log"
    rm -f "${shot_dir}"/*.o* "${shot_dir}"/*.e*

    # Remove common GENESIS output files copied from the template.
    find "${shot_dir}" -maxdepth 1 -type f \
        \( -name "*.out.h5" -o -name "*.fld.h5" -o -name "*.par.h5" \
           -o -name "*.dpa.h5" -o -name "*.dfl.h5" \) -delete

    if [[ -d "${shot_dir}/outputs" ]]; then
        find "${shot_dir}/outputs" -mindepth 1 -delete
    fi

    # Keep the plotting scripts under pngs, but remove already generated figures.
    if [[ -d "${shot_dir}/pngs" ]]; then
        find "${shot_dir}/pngs" -type f \
            \( -name "*.png" -o -name "*.jpg" -o -name "*.jpeg" \
               -o -name "*.pdf" -o -name "*.gif" \) -delete
    fi
}

update_input_file() {
    local shot_dir="$1"
    local shot_num="$2"
    local input_file="${shot_dir}/${INPUT_NAME}"

    if [[ ! -f "${input_file}" ]]; then
        echo "ERROR: input file not found: ${input_file}" >&2
        exit 1
    fi

    sed -i -E "s/^([[:space:]]*seed[[:space:]]*=[[:space:]]*).*/\1${shot_num}/" "${input_file}"

    if grep -qE "^[[:space:]]*lattice[[:space:]]*=" "${input_file}"; then
        sed -i -E "s|^([[:space:]]*lattice[[:space:]]*=[[:space:]]*).*|\1${LATTICE_NAME}|" "${input_file}"
    fi

    if grep -qE "^[[:space:]]*file[[:space:]]*=" "${input_file}"; then
        sed -i -E "s|^([[:space:]]*file[[:space:]]*=[[:space:]]*).*|\1${SOURCE_FIELD_BASE}/shot_${shot_num}/HH_10keV.1560.fld.h5|" "${input_file}"
    fi
}

update_genesis_wrapper() {
    local shot_dir="$1"
    local wrapper="${shot_dir}/genesis.sh"

    if [[ -f "${wrapper}" ]]; then
        sed -i -E "s|^INPUT_FILE=.*|INPUT_FILE=\"\\${INPUT_FILE:-${INPUT_NAME}}\"|" "${wrapper}"
        chmod +x "${wrapper}" || true
    fi
}

if [[ ! -d "${BASE_DIR}" ]]; then
    echo "ERROR: BASE_DIR does not exist: ${BASE_DIR}" >&2
    exit 1
fi

if [[ ! -d "${TEMPLATE_DIR}" ]]; then
    echo "ERROR: template directory does not exist: ${TEMPLATE_DIR}" >&2
    exit 1
fi

if [[ ! -f "${TEMPLATE_DIR}/${INPUT_NAME}" ]]; then
    echo "ERROR: template input file does not exist: ${TEMPLATE_DIR}/${INPUT_NAME}" >&2
    exit 1
fi

cd "${BASE_DIR}"

for i in $(seq 1 "${NSHOTS}"); do
    SHOT_DIR="${BASE_DIR}/shot_${i}"

    if [[ "${i}" -eq 1 ]]; then
        echo "[keep] ${SHOT_DIR}"
    elif [[ -d "${SHOT_DIR}" ]]; then
        echo "[sync] ${SHOT_DIR}"
        cp -a "${TEMPLATE_DIR}/." "${SHOT_DIR}/"
        clean_generated_files "${SHOT_DIR}"
    else
        echo "[make] ${SHOT_DIR}"
        cp -a "${TEMPLATE_DIR}" "${SHOT_DIR}"
        clean_generated_files "${SHOT_DIR}"
    fi

    update_input_file "${SHOT_DIR}" "${i}"
    update_genesis_wrapper "${SHOT_DIR}"
done

echo "Done: shot_1 ~ shot_${NSHOTS} prepared under ${BASE_DIR}."
