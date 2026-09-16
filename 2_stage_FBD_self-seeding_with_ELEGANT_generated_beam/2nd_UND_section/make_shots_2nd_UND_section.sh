#!/usr/bin/env bash
set -euo pipefail

# ===================== User parameters =====================
NSHOTS="${NSHOTS:-10}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${ROOT_DIR:-${SCRIPT_DIR}}"
TEMPLATE_SHOT="${TEMPLATE_SHOT:-shot_1}"
INPUT_FILE="${INPUT_FILE:-HH_10keV.in}"

FIELD_BASE_DIR="${FIELD_BASE_DIR:-$(cd "${ROOT_DIR}/../pulse_propagation_after_filtering" 2>/dev/null && pwd || echo "${ROOT_DIR}/../pulse_propagation_after_filtering")}"
FIELD_H5_NAME="${FIELD_H5_NAME:-HH_10keV.1.fld.h5}"

BEAM_BASE_DIR="${BEAM_BASE_DIR:-$(cd "${ROOT_DIR}/../1st_UND_section" 2>/dev/null && pwd || echo "${ROOT_DIR}/../1st_UND_section")}"
BEAM_H5_NAME="${BEAM_H5_NAME:-HH_10keV.1561.par.h5}"

# Copy template files into existing shot directories without deleting result files.
# Set REFRESH_FROM_TEMPLATE=0 to only create missing shot directories.
REFRESH_FROM_TEMPLATE="${REFRESH_FROM_TEMPLATE:-1}"
# ===========================================================

info() {
    printf '[INFO] %s\n' "$*"
}

fail() {
    printf '[ERROR] %s\n' "$*" >&2
    exit 1
}

if ! [[ "$NSHOTS" =~ ^[0-9]+$ ]] || [[ "$NSHOTS" -lt 1 ]]; then
    fail "NSHOTS must be a positive integer. Current value: $NSHOTS"
fi

if [[ ! -d "$ROOT_DIR" ]]; then
    fail "ROOT_DIR does not exist: $ROOT_DIR"
fi

cd "$ROOT_DIR"

if [[ ! -d "$TEMPLATE_SHOT" ]]; then
    fail "Template directory is missing: $ROOT_DIR/$TEMPLATE_SHOT"
fi

if [[ ! -f "$TEMPLATE_SHOT/$INPUT_FILE" ]]; then
    fail "Template input file is missing: $ROOT_DIR/$TEMPLATE_SHOT/$INPUT_FILE"
fi

copy_template_contents() {
    local src_dir="$1"
    local dst_dir="$2"

    mkdir -p "$dst_dir"
    (
        cd "$src_dir"
        tar --warning=no-timestamp \
            --exclude='./genesis.log' \
            --exclude='./*.out.h5' \
            --exclude='./*.fld.h5' \
            --exclude='./*.par.h5' \
            --exclude='./*.dfl.h5' \
            --exclude='./*.dpa.h5' \
            -cf - .
    ) | (
        cd "$dst_dir"
        tar --warning=no-timestamp -xf -
    )
}

patch_input_file() {
    local input_path="$1"
    local shot_index="$2"
    local field_path="$3"
    local beam_path="$4"
    local tmp_path

    tmp_path=$(mktemp "${input_path}.tmp.XXXXXX")

    awk -v shot="$shot_index" -v field="$field_path" -v beam="$beam_path" '
        {
            gsub(/\\\//, "/")
        }
        /^[[:space:]]*&importfield([[:space:]]|$)/ {
            in_field = 1
            print
            next
        }
        /^[[:space:]]*&importbeam([[:space:]]|$)/ {
            in_beam = 1
            print
            next
        }
        in_field && /^[[:space:]]*file[[:space:]]*=/ {
            print "file = " field
            field_done = 1
            next
        }
        in_beam && /^[[:space:]]*file[[:space:]]*=/ {
            print "file = " beam
            beam_done = 1
            next
        }
        in_field && /^[[:space:]]*&end([[:space:]]|$)/ {
            if (!field_done) {
                print "file = " field
                field_done = 1
            }
            in_field = 0
            print
            next
        }
        in_beam && /^[[:space:]]*&end([[:space:]]|$)/ {
            if (!beam_done) {
                print "file = " beam
                beam_done = 1
            }
            in_beam = 0
            print
            next
        }
        /^[[:space:]]*seed[[:space:]]*=/ {
            print "seed                   = " shot
            seed_done = 1
            next
        }
        {
            print
        }
        END {
            if (!seed_done) exit 11
            if (!field_done) exit 12
            if (!beam_done) exit 13
        }
    ' "$input_path" > "$tmp_path" || {
        rm -f "$tmp_path"
        fail "Failed to patch $input_path"
    }

    mv "$tmp_path" "$input_path"
}

validate_input_file() {
    local input_path="$1"
    local shot_index="$2"
    local field_path="$3"
    local beam_path="$4"

    grep -Fq "seed                   = $shot_index" "$input_path" \
        || fail "seed was not patched correctly in $input_path"
    grep -Fq "file = $field_path" "$input_path" \
        || fail "importfield path was not patched correctly in $input_path"
    grep -Fq "file = $beam_path" "$input_path" \
        || fail "importbeam path was not patched correctly in $input_path"
    if grep -Fq '\/' "$input_path"; then
        fail "Escaped slash was found in $input_path"
    fi
}

info "ROOT_DIR = $ROOT_DIR"
info "TEMPLATE_SHOT = $TEMPLATE_SHOT"
info "NSHOTS = $NSHOTS"

for shot_index in $(seq 1 "$NSHOTS"); do
    shot_dir="shot_${shot_index}"

    if [[ "$shot_dir" != "$TEMPLATE_SHOT" ]]; then
        if [[ ! -d "$shot_dir" ]]; then
            info "Creating $shot_dir from $TEMPLATE_SHOT"
            copy_template_contents "$TEMPLATE_SHOT" "$shot_dir"
        elif [[ "$REFRESH_FROM_TEMPLATE" == "1" ]]; then
            info "Refreshing template files in $shot_dir"
            copy_template_contents "$TEMPLATE_SHOT" "$shot_dir"
        else
            info "Keeping existing $shot_dir"
        fi
    else
        info "Patching $shot_dir"
    fi

    input_path="$shot_dir/$INPUT_FILE"
    [[ -f "$input_path" ]] || fail "Input file is missing: $ROOT_DIR/$input_path"

    field_path="${FIELD_BASE_DIR}/shot_${shot_index}/${FIELD_H5_NAME}"
    beam_path="${BEAM_BASE_DIR}/shot_${shot_index}/${BEAM_H5_NAME}"

    patch_input_file "$input_path" "$shot_index" "$field_path" "$beam_path"
    validate_input_file "$input_path" "$shot_index" "$field_path" "$beam_path"
done

info "Done. Created/patched shot_1 through shot_${NSHOTS}."
