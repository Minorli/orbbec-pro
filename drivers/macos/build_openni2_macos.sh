#!/usr/bin/env bash
# Build patched structureio/OpenNI2 (libOpenNI2.dylib + libPS1080.dylib) for macOS
# supporting Orbbec Astra Pro (VID 0x2BC5, PID 0x0403) on Apple Silicon (arm64),
# Intel (x86_64), and universal2 fat binaries.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PATCH_FILE="${SCRIPT_DIR}/patches/structureio-openni2-astra-pro-macos.patch"

OPENNI2_REPO_URL="https://github.com/structureio/OpenNI2.git"
OPENNI2_COMMIT="3b787cc8b06e4129d1c5d7daf99e04413ac42266"

ARCH_INPUT=""
OUT_PREFIX=""
DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-11.0}"
BUILD_CFG="Release"
FORCE=0
KEEP_SRC=0
JOBS=""

usage() {
    cat <<'EOF'
Usage: build_openni2_macos.sh [OPTIONS]

Build patched structureio/OpenNI2 (commit 3b787cc8) with Orbbec Astra Pro
(0x2BC5:0x0403) support and Apple Silicon USB bus-0 fixes on macOS.

Options:
  --arch <arch>              Target arch: arm64 | x64 | x86_64 | universal2
                             (default: auto-detect host via uname -m)
  --prefix <dir>             Output directory (default: <repo>/.cache/openni2/macos-<tag>)
                             where <tag> is arm64, x86_64 (for x64/x86_64), or universal2
  --deployment-target <ver>  MACOSX_DEPLOYMENT_TARGET (default: 11.0)
  --cfg <Release|Debug>      Build configuration (default: Release)
  --jobs <n>                 Parallel make jobs (default: sysctl -n hw.ncpu)
  --force                    Rebuild even if target artifacts already exist
  --keep-src                 Preserve temporary source/build directory
  -h, --help                 Show this help message
EOF
}

log() { printf '[build_openni2_macos] %s\n' "$*"; }
warn() { printf '[build_openni2_macos] WARNING: %s\n' "$*" >&2; }
die() { printf '[build_openni2_macos] ERROR: %s\n' "$*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --arch)
            [[ $# -ge 2 ]] || die "--arch requires a value"
            ARCH_INPUT="$2"; shift 2 ;;
        --prefix)
            [[ $# -ge 2 ]] || die "--prefix requires a value"
            OUT_PREFIX="$2"; shift 2 ;;
        --deployment-target)
            [[ $# -ge 2 ]] || die "--deployment-target requires a value"
            DEPLOYMENT_TARGET="$2"; shift 2 ;;
        --cfg)
            [[ $# -ge 2 ]] || die "--cfg requires a value"
            BUILD_CFG="$2"; shift 2 ;;
        --jobs)
            [[ $# -ge 2 ]] || die "--jobs requires a value"
            JOBS="$2"; shift 2 ;;
        --force)
            FORCE=1; shift ;;
        --keep-src)
            KEEP_SRC=1; shift ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            die "Unknown option: $1 (use --help for usage)" ;;
    esac
done

# Ensure we are running on macOS
[[ "$(uname -s)" == "Darwin" ]] || die "This script must be run on macOS (Darwin)."

# Normalize requested architecture
if [[ -z "${ARCH_INPUT}" ]]; then
    case "$(uname -m)" in
        arm64)  ARCH_INPUT="arm64" ;;
        x86_64) ARCH_INPUT="x64" ;;
        *)      die "Unsupported host architecture: $(uname -m)" ;;
    esac
fi

case "${ARCH_INPUT}" in
    arm64)
        TARGET_ARCH="arm64"
        OUT_TAG="macos-arm64"
        BUILD_ARCHS=("arm64")
        ;;
    x64|x86_64)
        TARGET_ARCH="x64"
        OUT_TAG="macos-x86_64"
        BUILD_ARCHS=("x64")
        ;;
    universal2)
        TARGET_ARCH="universal2"
        OUT_TAG="macos-universal2"
        BUILD_ARCHS=("arm64" "x64")
        ;;
    *)
        die "Invalid --arch '${ARCH_INPUT}'. Expected arm64, x64, x86_64, or universal2."
        ;;
esac

case "${BUILD_CFG}" in
    Release|Debug) ;;
    *) die "Invalid --cfg '${BUILD_CFG}'. Expected Release or Debug." ;;
esac

[[ -f "${PATCH_FILE}" ]] || die "Patch file not found: ${PATCH_FILE}"

OUT_DIR="${OUT_PREFIX:-${REPO_ROOT}/.cache/openni2/${OUT_TAG}}"
if [[ "${FORCE}" -eq 0 && -f "${OUT_DIR}/libOpenNI2.dylib" && -f "${OUT_DIR}/OpenNI2/Drivers/libPS1080.dylib" ]]; then
    log "Already built at ${OUT_DIR} (use --force to rebuild)."
    exit 0
fi

# Verify Xcode Command Line Tools
if ! xcode-select -p >/dev/null 2>&1; then
    die "Xcode Command Line Tools not found. Install with: xcode-select --install"
fi
for tool in git make xcrun clang++ lipo install_name_tool otool codesign; do
    if command -v "${tool}" >/dev/null 2>&1; then
        continue
    fi
    if xcrun --find "${tool}" >/dev/null 2>&1; then
        continue
    fi
    die "Required build tool '${tool}' not found. Ensure Xcode Command Line Tools are installed."
done

if [[ -z "${JOBS}" ]]; then
    JOBS="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
fi

# Locate Homebrew libusb prefix(es)
find_libusb_prefix_for_arch() {
    local arch="$1"
    local candidates=()

    if [[ -n "${LIBUSB_PREFIX:-}" ]]; then
        candidates+=("${LIBUSB_PREFIX}")
    fi
    if [[ "${arch}" == "arm64" ]]; then
        if [[ "$(uname -m)" == "arm64" ]] && command -v brew >/dev/null 2>&1; then
            candidates+=("$(brew --prefix libusb 2>/dev/null || true)")
        fi
        candidates+=("/opt/homebrew/opt/libusb" "/opt/homebrew")
    else
        if [[ "$(uname -m)" == "x86_64" ]] && command -v brew >/dev/null 2>&1; then
            candidates+=("$(brew --prefix libusb 2>/dev/null || true)")
        fi
        candidates+=("/usr/local/opt/libusb" "/usr/local")
    fi
    # Fallback to whichever Homebrew or MacPorts prefix exists
    if command -v brew >/dev/null 2>&1; then
        candidates+=("$(brew --prefix libusb 2>/dev/null || true)")
    fi
    candidates+=("/opt/homebrew/opt/libusb" "/usr/local/opt/libusb" "/opt/local")

    local p dylib
    for p in "${candidates[@]}"; do
        [[ -n "${p}" && -f "${p}/include/libusb-1.0/libusb.h" ]] || continue
        for dylib in "${p}/lib/libusb-1.0.dylib" "${p}/lib/libusb-1.0.0.dylib"; do
            if [[ -f "${dylib}" ]]; then
                local archs
                archs="$(lipo -archs "${dylib}" 2>/dev/null || true)"
                if [[ "${arch}" == "arm64" && "${archs}" == *"arm64"* ]]; then
                    echo "${p}"; return 0
                elif [[ "${arch}" == "x64" && "${archs}" == *"x86_64"* ]]; then
                    echo "${p}"; return 0
                fi
            fi
        done
    done
    return 1
}

LIBUSB_ARM64=""
LIBUSB_X64=""
for arch in "${BUILD_ARCHS[@]}"; do
    if [[ "${arch}" == "arm64" ]]; then
        LIBUSB_ARM64="$(find_libusb_prefix_for_arch arm64)" || die \
            "libusb (arm64) not found. Install via Homebrew: /opt/homebrew/bin/brew install libusb"
        log "Found arm64 libusb: ${LIBUSB_ARM64}"
    else
        LIBUSB_X64="$(find_libusb_prefix_for_arch x64)" || die \
            "libusb (x86_64) not found. Install Intel Homebrew libusb (/usr/local/bin/brew install libusb) or build universal libusb (or pass LIBUSB_PREFIX=/path)."
        log "Found x86_64 libusb: ${LIBUSB_X64}"
    fi
done

# Prepare workspace
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/openni2-macos-build.XXXXXX")"
cleanup() {
    if [[ "${KEEP_SRC}" -eq 1 ]]; then
        log "Keeping build workspace (--keep-src): ${WORK_DIR}"
    else
        rm -rf "${WORK_DIR}"
    fi
}
trap cleanup EXIT

SRC_DIR="${WORK_DIR}/OpenNI2"
log "Cloning ${OPENNI2_REPO_URL} @ ${OPENNI2_COMMIT} ..."
git clone --no-checkout "${OPENNI2_REPO_URL}" "${SRC_DIR}"
git -C "${SRC_DIR}" checkout --detach "${OPENNI2_COMMIT}"

log "Applying patch ${PATCH_FILE} ..."
git -C "${SRC_DIR}" apply --check "${PATCH_FILE}"
git -C "${SRC_DIR}" apply "${PATCH_FILE}"

# Build helper for one architecture
build_one_arch() {
    local arch="$1"
    local make_plat libusb_pref
    if [[ "${arch}" == "arm64" ]]; then
        make_plat="Arm64"
        libusb_pref="${LIBUSB_ARM64}"
    else
        make_plat="x64"
        libusb_pref="${LIBUSB_X64}"
    fi

    log "Building OpenNI2 + PS1080 for PLATFORM=${make_plat} (CFG=${BUILD_CFG}, LIBUSB_PREFIX=${libusb_pref}, deployment target=${DEPLOYMENT_TARGET}) ..."
    # Build sequentially across dependent projects, parallel inside each project
    local make_args=(
        "PLATFORM=${make_plat}"
        "CFG=${BUILD_CFG}"
        "ALLOW_WARNINGS=1"
        "LIBUSB_PREFIX=${libusb_pref}"
        "MACOSX_DEPLOYMENT_TARGET=${DEPLOYMENT_TARGET}"
        "CXX=$(xcrun --find clang++)"
    )
    make -C "${SRC_DIR}/ThirdParty/PSCommon/XnLib/Source" -j"${JOBS}" "${make_args[@]}"
    make -C "${SRC_DIR}/Source/DepthUtils" -j"${JOBS}" "${make_args[@]}"
    make -C "${SRC_DIR}/Source/Core" -j"${JOBS}" "${make_args[@]}"
    make -C "${SRC_DIR}/Source/Drivers/PS1080" -j"${JOBS}" "${make_args[@]}"

    local bin_dir="${SRC_DIR}/Bin/${make_plat}-${BUILD_CFG}"
    [[ -f "${bin_dir}/libOpenNI2.dylib" ]] || die "Missing build output: ${bin_dir}/libOpenNI2.dylib"
    [[ -f "${bin_dir}/OpenNI2/Drivers/libPS1080.dylib" ]] || die "Missing build output: ${bin_dir}/OpenNI2/Drivers/libPS1080.dylib"
}

for arch in "${BUILD_ARCHS[@]}"; do
    build_one_arch "${arch}"
done

# Stage output bundle
STAGE_DIR="${WORK_DIR}/stage"
mkdir -p "${STAGE_DIR}/OpenNI2/Drivers" "${STAGE_DIR}/Include"

resolve_real_libusb() {
    local prefix="$1"
    local candidate
    for candidate in "${prefix}/lib/libusb-1.0.0.dylib" "${prefix}/lib/libusb-1.0.dylib"; do
        if [[ -f "${candidate}" ]]; then
            # Follow symlinks to real Mach-O file
            python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "${candidate}"
            return 0
        fi
    done
    die "Could not resolve libusb dylib under ${prefix}/lib"
}

if [[ "${TARGET_ARCH}" == "universal2" ]]; then
    log "Merging arm64 and x86_64 binaries with lipo ..."
    lipo -create \
        "${SRC_DIR}/Bin/Arm64-${BUILD_CFG}/libOpenNI2.dylib" \
        "${SRC_DIR}/Bin/x64-${BUILD_CFG}/libOpenNI2.dylib" \
        -output "${STAGE_DIR}/libOpenNI2.dylib"
    lipo -create \
        "${SRC_DIR}/Bin/Arm64-${BUILD_CFG}/OpenNI2/Drivers/libPS1080.dylib" \
        "${SRC_DIR}/Bin/x64-${BUILD_CFG}/OpenNI2/Drivers/libPS1080.dylib" \
        -output "${STAGE_DIR}/OpenNI2/Drivers/libPS1080.dylib"

    LIBUSB_ARM64_DYLIB="$(resolve_real_libusb "${LIBUSB_ARM64}")"
    LIBUSB_X64_DYLIB="$(resolve_real_libusb "${LIBUSB_X64}")"
    if [[ "${LIBUSB_ARM64_DYLIB}" == "${LIBUSB_X64_DYLIB}" ]]; then
        cp -f "${LIBUSB_ARM64_DYLIB}" "${STAGE_DIR}/libusb-1.0.0.dylib"
    else
        lipo -create "${LIBUSB_ARM64_DYLIB}" "${LIBUSB_X64_DYLIB}" -output "${STAGE_DIR}/libusb-1.0.0.dylib"
    fi
else
    if [[ "${TARGET_ARCH}" == "arm64" ]]; then
        BIN_DIR="${SRC_DIR}/Bin/Arm64-${BUILD_CFG}"
        LIBUSB_DYLIB="$(resolve_real_libusb "${LIBUSB_ARM64}")"
    else
        BIN_DIR="${SRC_DIR}/Bin/x64-${BUILD_CFG}"
        LIBUSB_DYLIB="$(resolve_real_libusb "${LIBUSB_X64}")"
    fi
    cp -f "${BIN_DIR}/libOpenNI2.dylib" "${STAGE_DIR}/libOpenNI2.dylib"
    cp -f "${BIN_DIR}/OpenNI2/Drivers/libPS1080.dylib" "${STAGE_DIR}/OpenNI2/Drivers/libPS1080.dylib"
    cp -f "${LIBUSB_DYLIB}" "${STAGE_DIR}/libusb-1.0.0.dylib"
fi

# Copy headers and default config files
cp -R "${SRC_DIR}/Include/"* "${STAGE_DIR}/Include/"
if [[ -f "${SRC_DIR}/Config/OpenNI2/Drivers/PS1080.ini" ]]; then
    cp -f "${SRC_DIR}/Config/OpenNI2/Drivers/PS1080.ini" "${STAGE_DIR}/OpenNI2/Drivers/PS1080.ini"
fi

if [[ -f "${SRC_DIR}/Config/OpenNI.ini" ]]; then
    cp -f "${SRC_DIR}/Config/OpenNI.ini" "${STAGE_DIR}/OpenNI.ini"
else
    cat > "${STAGE_DIR}/OpenNI.ini" <<'EOF'
[Log]
; 0 - Verbose; 1 - Info; 2 - Warning; 3 - Error. Default - None
;Verbosity=0
;LogToConsole=0

[Drivers]
; Relative to libOpenNI2.dylib location
Repository=OpenNI2/Drivers
EOF
fi

# Rewrite install names and @loader_path rpaths so the staged SDK is self-contained & relocatable
log "Rewriting Mach-O install names (@loader_path) ..."
chmod u+w "${STAGE_DIR}/libusb-1.0.0.dylib" "${STAGE_DIR}/libOpenNI2.dylib" "${STAGE_DIR}/OpenNI2/Drivers/libPS1080.dylib"

install_name_tool -id "@loader_path/libusb-1.0.0.dylib" "${STAGE_DIR}/libusb-1.0.0.dylib"
install_name_tool -id "@loader_path/libOpenNI2.dylib" "${STAGE_DIR}/libOpenNI2.dylib"
install_name_tool -id "@loader_path/libPS1080.dylib" "${STAGE_DIR}/OpenNI2/Drivers/libPS1080.dylib"

# Ensure libOpenNI2.dylib searches its own directory via @loader_path
if ! otool -l "${STAGE_DIR}/libOpenNI2.dylib" | grep -q "path @loader_path "; then
    install_name_tool -add_rpath "@loader_path" "${STAGE_DIR}/libOpenNI2.dylib" || true
fi

# Rewrite any libusb-1.0*.dylib reference in libPS1080.dylib (and libOpenNI2.dylib if present)
rewrite_libusb_dep() {
    local target="$1"
    local new_ref="$2"
    local dep
    while IFS= read -r dep; do
        [[ -n "${dep}" ]] || continue
        if [[ "${dep}" != "${new_ref}" ]]; then
            log "  ${target##*/}: ${dep} -> ${new_ref}"
            install_name_tool -change "${dep}" "${new_ref}" "${target}"
        fi
    done < <(otool -L "${target}" | awk 'NR>1 && $1 ~ /libusb-1\.0(\.0)?\.dylib$/ {print $1}')
}

rewrite_libusb_dep "${STAGE_DIR}/OpenNI2/Drivers/libPS1080.dylib" "@loader_path/../../libusb-1.0.0.dylib"
rewrite_libusb_dep "${STAGE_DIR}/libOpenNI2.dylib" "@loader_path/libusb-1.0.0.dylib"

# Ad-hoc code sign AFTER lipo & install_name_tool (mandatory for Apple Silicon arm64 execution)
log "Ad-hoc code signing dylibs ..."
codesign --force --sign - "${STAGE_DIR}/libusb-1.0.0.dylib"
codesign --force --sign - "${STAGE_DIR}/OpenNI2/Drivers/libPS1080.dylib"
codesign --force --sign - "${STAGE_DIR}/libOpenNI2.dylib"

# Verify signatures & architectures
codesign --verify --strict "${STAGE_DIR}/libusb-1.0.0.dylib"
codesign --verify --strict "${STAGE_DIR}/OpenNI2/Drivers/libPS1080.dylib"
codesign --verify --strict "${STAGE_DIR}/libOpenNI2.dylib"

# Install atomically into target OUT_DIR
mkdir -p "$(dirname "${OUT_DIR}")"
rm -rf "${OUT_DIR}"
mv "${STAGE_DIR}" "${OUT_DIR}"

log "Successfully installed OpenNI2 (${OUT_TAG}) to ${OUT_DIR}"
for bin in "${OUT_DIR}/libOpenNI2.dylib" "${OUT_DIR}/OpenNI2/Drivers/libPS1080.dylib" "${OUT_DIR}/libusb-1.0.0.dylib"; do
    log "  lipo: $(lipo -info "${bin}")"
    otool -L "${bin}" | sed 's/^/    /'
done
