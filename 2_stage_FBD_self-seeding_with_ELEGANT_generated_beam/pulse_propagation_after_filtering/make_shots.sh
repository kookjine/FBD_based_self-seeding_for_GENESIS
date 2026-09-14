#!/bin/bash
set -euo pipefail

# Prepare shot_1 ... shot_N by copying shot_1 as the template.
# All user-editable parameters are collected here.
DEFAULT_BASE_DIR="/home4/pal/kmoon/GENESIS/ESS/ESS_191pC/head_horn/delay_0fs/pulse_propagation_after_filtering"
DEFAULT_SOURCE_FIELD_BASE="/home4/pal/kmoon/GENESIS/ESS/ESS_191pC/head_horn/delay_0fs/FBD_filtering"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "${SCRIPT_DIR}/shot_1" ]]; then
    DEFAULT_BASE_DIR="${SCRIPT_DIR}"
fi

BASE_DIR="${BASE_DIR:-${DEFAULT_BASE_DIR}}"
SOURCE_FIELD_BASE="${SOURCE_FIELD_BASE:-${DEFAULT_SOURCE_FIELD_BASE}}"
NSHOTS="${NSHOTS:-${N_SHOTS:-10}}"
INPUT_NAME="${INPUT_NAME:-HH_10keV.in}"
LATTICE_NAME="${LATTICE_NAME:-HH_10keV.lat}"
FIELD_NAME="${FIELD_NAME:-genesis_fbd_filtered.fld.h5}"
TEMPLATE_DIR="${BASE_DIR}/shot_1"

clean_generated_files() {
    local shot_dir="$1"

    rm -f "${shot_dir}/genesis.log"
    rm -f "${shot_dir}"/*.o* "${shot_dir}"/*.e* 2>/dev/null || true

    # Remove common GENESIS output files copied from the template.
    find "${shot_dir}" -maxdepth 1 -type f \
        \( -name "*.out.h5" -o -name "*.fld.h5" -o -name "*.par.h5" \
           -o -name "*.dpa.h5" -o -name "*.dfl.h5" \) -delete

    if [[ -d "${shot_dir}/outputs" ]]; then
        find "${shot_dir}/outputs" -mindepth 1 -delete
    fi

    # Keep plotting scripts under pngs, but remove already generated figures.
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
    local field_file="${SOURCE_FIELD_BASE}/shot_${shot_num}/${FIELD_NAME}"

    if [[ ! -f "${input_file}" ]]; then
        echo "ERROR: input file not found: ${input_file}" >&2
        exit 1
    fi

    if ! grep -qE "^[[:space:]]*seed[[:space:]]*=" "${input_file}"; then
        echo "ERROR: seed line not found in ${input_file}" >&2
        exit 1
    fi
    sed -i -E "s|^([[:space:]]*seed[[:space:]]*=[[:space:]]*).*|\\1${shot_num}|" "${input_file}"

    if ! grep -qE "^[[:space:]]*lattice[[:space:]]*=" "${input_file}"; then
        echo "ERROR: lattice line not found in ${input_file}" >&2
        exit 1
    fi
    sed -i -E "s|^([[:space:]]*lattice[[:space:]]*=[[:space:]]*).*|\\1${LATTICE_NAME}|" "${input_file}"

    if ! grep -qE "^[[:space:]]*file[[:space:]]*=" "${input_file}"; then
        echo "ERROR: importfield file line not found in ${input_file}" >&2
        exit 1
    fi
    sed -i -E "s|^([[:space:]]*file[[:space:]]*=[[:space:]]*).*|\\1${field_file}|" "${input_file}"

    local escaped_slash_pattern
    escaped_slash_pattern="$(printf '\134/')"
    if grep -qF "${escaped_slash_pattern}" "${input_file}"; then
        echo "ERROR: escaped slash sequence found in ${input_file}" >&2
        grep -nF "${escaped_slash_pattern}" "${input_file}" >&2 || true
        exit 1
    fi
}

update_genesis_wrapper() {
    local shot_dir="$1"
    local wrapper="${shot_dir}/genesis.sh"

    if [[ -f "${wrapper}" ]]; then
        if grep -qE "genesis4[[:space:]]+" "${wrapper}"; then
            sed -i -E "s|(genesis4[[:space:]]+)[^[:space:]]+|\\1${INPUT_NAME}|" "${wrapper}"
        fi
        chmod +x "${wrapper}" || true
    fi
}

if [[ ! "${NSHOTS}" =~ ^[0-9]+$ ]] || [[ "${NSHOTS}" -lt 1 ]]; then
    echo "ERROR: NSHOTS must be a positive integer: ${NSHOTS}" >&2
    exit 1
fi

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
echo "Input field base: ${SOURCE_FIELD_BASE}/shot_i/${FIELD_NAME}"
