#!/bin/bash
set -euo pipefail

# Prepare shot_1 ... shot_N from the existing shot_1 template.
# The INPUT_H5 and CHICANE_LATTICE_PATH patterns are read from
# shot_1/run_fbd_filtering.py, then /shot_1/ is changed to /shot_i/.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${BASE_DIR:-${SCRIPT_DIR}}"
TEMPLATE_DIR="${TEMPLATE_DIR:-${BASE_DIR}/shot_1}"
TEMPLATE_RUN_PY="${TEMPLATE_RUN_PY:-${TEMPLATE_DIR}/run_fbd_filtering.py}"

N_SHOTS="${N_SHOTS:-10}"
OUTPUT_H5="${OUTPUT_H5:-./genesis_fbd_filtered.fld.h5}"
RUN_SCRIPT_NAME="${RUN_SCRIPT_NAME:-fbd_filtering.sh}"

# shared  : use the chicane lattice path in shot_1 for every shot
# per_shot: replace /shot_1/ with /shot_i/ for every shot
# auto    : use per-shot chicane lattice if it exists, otherwise use shot_1 lattice
CHICANE_LATTICE_MODE="${CHICANE_LATTICE_MODE:-auto}"

error() {
    echo "ERROR: $*" >&2
    exit 1
}

warn() {
    echo "[warn] $*" >&2
}

require_assignment() {
    local run_py="$1"
    local key="$2"
    if ! grep -qE "^${key}[[:space:]]*=" "$run_py"; then
        error "could not find assignment for ${key} in ${run_py}"
    fi
}

normalize_path_value() {
    # Repair accidental escaped slashes such as /base\/shot_1\/file.h5.
    # This keeps Python path strings as normal POSIX paths.
    printf '%s' "$1" | sed 's#\\/#/#g'
}

read_py_string_assignment() {
    local run_py="$1"
    local key="$2"
    local line
    local value

    require_assignment "$run_py" "$key"
    line="$(grep -E "^${key}[[:space:]]*=" "$run_py" | head -n 1)"
    value="${line#*=}"
    value="${value%%#*}"
    value="$(printf '%s' "$value" | sed -E 's/^[[:space:]]+//; s/[[:space:]]+$//')"

    if [[ "$value" == \"*\" ]]; then
        value="${value#\"}"
        value="${value%\"}"
    elif [[ "$value" == \'*\' ]]; then
        value="${value#\'}"
        value="${value%\'}"
    fi

    normalize_path_value "$value"
}

replace_shot_dir() {
    local template_path
    local shot_idx="$2"

    template_path="$(normalize_path_value "$1")"
    printf '%s' "$template_path" | sed "s#/shot_1/#/shot_${shot_idx}/#g"
}

resolve_chicane_lattice() {
    local shot_idx="$1"
    local per_shot_path

    per_shot_path="$(replace_shot_dir "$CHICANE_LATTICE_TEMPLATE" "$shot_idx")"

    case "$CHICANE_LATTICE_MODE" in
        shared)
            normalize_path_value "$CHICANE_LATTICE_TEMPLATE"
            ;;
        per_shot)
            normalize_path_value "$per_shot_path"
            ;;
        auto)
            if [[ -f "$per_shot_path" ]]; then
                normalize_path_value "$per_shot_path"
            else
                normalize_path_value "$CHICANE_LATTICE_TEMPLATE"
            fi
            ;;
        *)
            error "CHICANE_LATTICE_MODE must be shared, per_shot, or auto; got ${CHICANE_LATTICE_MODE}"
            ;;
    esac
}

escape_sed_replacement() {
    printf '%s' "$1" | sed -e 's/[&#]/\\&/g'
}

patch_assignment() {
    local run_py="$1"
    local key="$2"
    local value="$3"
    local escaped_value

    require_assignment "$run_py" "$key"
    value="$(normalize_path_value "$value")"
    escaped_value="$(escape_sed_replacement "$value")"
    sed -i -E "s#^${key}[[:space:]]*=.*#${key} = \"${escaped_value}\"#" "$run_py"

    if grep -qE "^${key}[[:space:]]*=.*\\\\/" "$run_py"; then
        error "escaped slash remained after patching ${key} in ${run_py}"
    fi
}

patch_run_py() {
    local shot_dir="$1"
    local input_h5="$2"
    local chicane_lattice_path="$3"
    local run_py="${shot_dir}/run_fbd_filtering.py"

    [[ -f "$run_py" ]] || error "run_fbd_filtering.py not found: ${run_py}"

    patch_assignment "$run_py" "INPUT_H5" "$input_h5"
    patch_assignment "$run_py" "OUTPUT_H5" "$OUTPUT_H5"
    patch_assignment "$run_py" "CHICANE_LATTICE_PATH" "$chicane_lattice_path"
}

clean_shot_outputs() {
    local shot_dir="$1"

    rm -f "${shot_dir}/fbd_filtering.log"
    rm -f "${shot_dir}/genesis_fbd_filtered.fld.h5"
    rm -f "${shot_dir}"/*.o* "${shot_dir}"/*.e* 2>/dev/null || true

    if [[ -d "${shot_dir}/scripts/diagnostics_fbd" ]]; then
        find "${shot_dir}/scripts/diagnostics_fbd" -mindepth 1 -delete
    fi
}

[[ -d "$BASE_DIR" ]] || error "BASE_DIR not found: ${BASE_DIR}"
[[ -d "$TEMPLATE_DIR" ]] || error "TEMPLATE_DIR not found: ${TEMPLATE_DIR}"
[[ -f "$TEMPLATE_RUN_PY" ]] || error "TEMPLATE_RUN_PY not found: ${TEMPLATE_RUN_PY}"

if ! [[ "$N_SHOTS" =~ ^[0-9]+$ ]] || [[ "$N_SHOTS" -lt 1 ]]; then
    error "N_SHOTS must be a positive integer; got ${N_SHOTS}"
fi

INPUT_H5_TEMPLATE="${INPUT_H5_TEMPLATE:-$(read_py_string_assignment "$TEMPLATE_RUN_PY" "INPUT_H5")}"
CHICANE_LATTICE_TEMPLATE="${CHICANE_LATTICE_TEMPLATE:-$(read_py_string_assignment "$TEMPLATE_RUN_PY" "CHICANE_LATTICE_PATH")}"
INPUT_H5_TEMPLATE="$(normalize_path_value "$INPUT_H5_TEMPLATE")"
CHICANE_LATTICE_TEMPLATE="$(normalize_path_value "$CHICANE_LATTICE_TEMPLATE")"

if [[ "$INPUT_H5_TEMPLATE" != *"/shot_1/"* ]]; then
    error "INPUT_H5_TEMPLATE must contain /shot_1/ so shot_i paths can be generated: ${INPUT_H5_TEMPLATE}"
fi

if [[ "$CHICANE_LATTICE_MODE" != "shared" && "$CHICANE_LATTICE_TEMPLATE" != *"/shot_1/"* ]]; then
    error "CHICANE_LATTICE_TEMPLATE must contain /shot_1/ for CHICANE_LATTICE_MODE=${CHICANE_LATTICE_MODE}: ${CHICANE_LATTICE_TEMPLATE}"
fi

cd "$BASE_DIR"

cat <<INFO
=====================================
Prepare FBD filtering shots
BASE_DIR              = ${BASE_DIR}
TEMPLATE_DIR          = ${TEMPLATE_DIR}
N_SHOTS               = ${N_SHOTS}
INPUT_H5_TEMPLATE     = ${INPUT_H5_TEMPLATE}
CHICANE_LATTICE_MODE  = ${CHICANE_LATTICE_MODE}
CHICANE_TEMPLATE      = ${CHICANE_LATTICE_TEMPLATE}
=====================================
INFO

missing_inputs=0
missing_chicanes=0

for i in $(seq 1 "$N_SHOTS"); do
    SHOT_DIR="${BASE_DIR}/shot_${i}"
    INPUT_H5="$(replace_shot_dir "$INPUT_H5_TEMPLATE" "$i")"
    CHICANE_LATTICE_PATH="$(resolve_chicane_lattice "$i")"

    if [[ "$i" -eq 1 ]]; then
        echo "[use ] ${SHOT_DIR} as template shot"
    elif [[ -d "$SHOT_DIR" ]]; then
        echo "[skip] ${SHOT_DIR} already exists"
    else
        echo "[make] ${SHOT_DIR}"
        cp -a "$TEMPLATE_DIR" "$SHOT_DIR"
    fi

    patch_run_py "$SHOT_DIR" "$INPUT_H5" "$CHICANE_LATTICE_PATH"
    clean_shot_outputs "$SHOT_DIR"
    chmod +x "${SHOT_DIR}/${RUN_SCRIPT_NAME}" "${SHOT_DIR}/run_fbd_filtering.py" 2>/dev/null || true

    if [[ ! -f "$INPUT_H5" ]]; then
        missing_inputs=$((missing_inputs + 1))
    fi
    if [[ ! -f "$CHICANE_LATTICE_PATH" ]]; then
        missing_chicanes=$((missing_chicanes + 1))
    fi

    echo "[set ] shot_${i}: INPUT_H5=${INPUT_H5}"
    echo "[set ] shot_${i}: CHICANE_LATTICE_PATH=${CHICANE_LATTICE_PATH}"
done

if [[ "$missing_inputs" -gt 0 ]]; then
    warn "${missing_inputs} input field file(s) were not found yet."
    warn "Expected input pattern is generated from: ${INPUT_H5_TEMPLATE}"
fi

if [[ "$missing_chicanes" -gt 0 ]]; then
    warn "${missing_chicanes} chicane lattice file reference(s) were not found."
    warn "Current chicane mode: ${CHICANE_LATTICE_MODE}"
fi

echo "Done: FBD_filtering shot_1 ~ shot_${N_SHOTS} prepared."
