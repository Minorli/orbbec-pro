#!/usr/bin/env bash
# Unified cross-platform OpenNI2 SDK bootstrapper for Orbbec Astra Pro (0x2BC5:0x0403).
#
# - Linux (x86_64, aarch64): Downloads official orbbec/OpenNI_SDK v2.3.0.86-beta6
#   into <repo>/.cache/openni2/linux-<arch>/ and verifies shared library linkage via ldd.
# - macOS (arm64, x86_64/x64, universal2): Builds patched structureio/OpenNI2
#   via drivers/macos/build_openni2_macos.sh into <repo>/.cache/openni2/macos-<arch>/.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CACHE_ROOT="${REPO_ROOT}/.cache/openni2"

# Official Orbbec OpenNI_SDK v2.3.0.86-beta6 release URLs (upstream tag contains 'beat6' typo)
URL_LINUX_X64="https://github.com/orbbec/OpenNI_SDK/releases/download/v2.3.0.86-beat6/OpenNI_2.3.0.86_202210111154_4c8f5aa4_beta6_linux_x64.zip"
URL_LINUX_ARM64="https://github.com/orbbec/OpenNI_SDK/releases/download/v2.3.0.86-beat6/OpenNI_2.3.0.86_202210111155_4c8f5aa4_beta6_arm64.zip"

ARCH_OVERRIDE=""
FORCE=0
PREFIX_OVERRIDE=""

usage() {
    cat <<'EOF'
Usage: setup_openni2.sh [OPTIONS]

Bootstrap the OpenNI2 SDK for Orbbec Astra Pro (0x2BC5:0x0403) into .cache/openni2/.

Options:
  --arch <arch>      Override target arch:
                       Linux: x86_64 | aarch64
                       macOS: arm64 | x64 | x86_64 | universal2
  --prefix <dir>     Override install directory
  --force            Re-download/re-extract (Linux) or rebuild (macOS) even if present
  -h, --help         Show this help message
EOF
}

log() { printf '[setup_openni2] %s\n' "$*"; }
die() { printf '[setup_openni2] ERROR: %s\n' "$*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --arch)
            [[ $# -ge 2 ]] || die "--arch requires a value"
            ARCH_OVERRIDE="$2"; shift 2 ;;
        --prefix)
            [[ $# -ge 2 ]] || die "--prefix requires a value"
            PREFIX_OVERRIDE="$2"; shift 2 ;;
        --force)
            FORCE=1; shift ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            die "Unknown option: $1 (use --help for usage)" ;;
    esac
done

verify_linux_ldd() {
    local lib_path="$1"
    [[ -f "${lib_path}" ]] || die "Expected library missing: ${lib_path}"
    if ! command -v ldd >/dev/null 2>&1; then
        log "Skipping ldd check (ldd not available)."
        return 0
    fi
    local ldd_out
    ldd_out="$(ldd "${lib_path}" 2>&1)" || die "ldd failed on ${lib_path}: ${ldd_out}"
    if echo "${ldd_out}" | grep -q "not found"; then
        printf '%s\n' "${ldd_out}" >&2
        die "Missing runtime shared library dependencies for ${lib_path}. Install libusb-1.0-0 and libudev1."
    fi
    log "Verified ldd cleanly: ${lib_path}"
}

download_file() {
    local url="$1"
    local dest="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --retry 3 --retry-delay 2 -o "${dest}" "${url}"
    elif command -v wget >/dev/null 2>&1; then
        wget -q --tries=3 -O "${dest}" "${url}"
    else
        die "Neither curl nor wget found; cannot download ${url}"
    fi
}

setup_linux() {
    local host_arch="${ARCH_OVERRIDE:-$(uname -m)}"
    local norm_arch url

    case "${host_arch}" in
        x86_64|amd64|x64)
            norm_arch="x86_64"
            url="${URL_LINUX_X64}"
            ;;
        aarch64|arm64)
            norm_arch="aarch64"
            url="${URL_LINUX_ARM64}"
            ;;
        *)
            die "Unsupported Linux architecture: ${host_arch} (supported: x86_64, aarch64)"
            ;;
    esac

    local dest_dir="${PREFIX_OVERRIDE:-${CACHE_ROOT}/linux-${norm_arch}}"
    local core_lib="${dest_dir}/libOpenNI2.so"
    local drv_lib="${dest_dir}/OpenNI2/Drivers/liborbbec.so"

    if [[ "${FORCE}" -eq 0 && -f "${core_lib}" && -f "${drv_lib}" ]]; then
        log "Existing Linux OpenNI2 SDK found at ${dest_dir} (idempotent skip; pass --force to reinstall)."
        verify_linux_ldd "${core_lib}"
        verify_linux_ldd "${drv_lib}"
        log "Ready: ${dest_dir}"
        return 0
    fi

    local tmp_dir
    tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/openni2-linux-setup.XXXXXX")"
    trap 'rm -rf "${tmp_dir}"' RETURN

    local zip_path="${tmp_dir}/openni2_linux_${norm_arch}.zip"
    log "Downloading Orbbec OpenNI_SDK v2.3.0.86-beta6 for Linux ${norm_arch} ..."
    log "  URL: ${url}"
    download_file "${url}" "${zip_path}"

    local extract_dir="${tmp_dir}/extract"
    mkdir -p "${extract_dir}"
    if command -v unzip >/dev/null 2>&1; then
        unzip -q "${zip_path}" -d "${extract_dir}"
    else
        python3 -m zipfile -e "${zip_path}" "${extract_dir}"
    fi

    # Locate the directory containing libOpenNI2.so inside the archive
    local found_lib sdk_root
    found_lib="$(find "${extract_dir}" -type f -name 'libOpenNI2.so' | head -n 1 || true)"
    [[ -n "${found_lib}" ]] || die "Could not find libOpenNI2.so inside downloaded archive."
    sdk_root="$(dirname "${found_lib}")"
    [[ -f "${sdk_root}/OpenNI2/Drivers/liborbbec.so" ]] || die "Archive is missing OpenNI2/Drivers/liborbbec.so under ${sdk_root}"

    local stage_dir="${tmp_dir}/stage"
    mkdir -p "${stage_dir}"
    cp -a "${sdk_root}/." "${stage_dir}/"

    # Also copy Include/ if located alongside Redist/
    if [[ ! -d "${stage_dir}/Include" ]]; then
        local inc_dir
        inc_dir="$(find "${extract_dir}" -maxdepth 4 -type d -name 'Include' | head -n 1 || true)"
        if [[ -n "${inc_dir}" ]]; then
            cp -a "${inc_dir}" "${stage_dir}/Include"
        fi
    fi

    mkdir -p "$(dirname "${dest_dir}")"
    rm -rf "${dest_dir}"
    mv "${stage_dir}" "${dest_dir}"

    verify_linux_ldd "${core_lib}"
    verify_linux_ldd "${drv_lib}"
    log "Installed Linux OpenNI2 SDK to ${dest_dir}"
}

setup_macos() {
    local build_script="${SCRIPT_DIR}/macos/build_openni2_macos.sh"
    [[ -x "${build_script}" ]] || die "macOS build script missing or not executable: ${build_script}"

    local args=()
    if [[ -n "${ARCH_OVERRIDE}" ]]; then
        args+=("--arch" "${ARCH_OVERRIDE}")
    fi
    if [[ -n "${PREFIX_OVERRIDE}" ]]; then
        args+=("--prefix" "${PREFIX_OVERRIDE}")
    fi
    if [[ "${FORCE}" -eq 1 ]]; then
        args+=("--force")
    fi

    log "Delegating macOS build to ${build_script} ${args[*]-}"
    exec "${build_script}" ${args[@]+"${args[@]}"}
}

OS_NAME="$(uname -s)"
case "${OS_NAME}" in
    Linux)
        setup_linux
        ;;
    Darwin)
        setup_macos
        ;;
    *)
        die "Unsupported OS: ${OS_NAME} (supported: Linux, Darwin)"
        ;;
esac
