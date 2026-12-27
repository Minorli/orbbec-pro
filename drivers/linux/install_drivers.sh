#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RULES_SRC="${SCRIPT_DIR}/99-orbbec-pro.rules"
RULES_DST="/etc/udev/rules.d/99-orbbec-pro.rules"
TARGET_USER="${SUDO_USER:-${USER:-$(id -un)}}"

if [[ ! -f "${RULES_SRC}" ]]; then
    echo "ERROR: Missing udev rules file: ${RULES_SRC}" >&2
    exit 1
fi

# Helper: run privileged commands directly if root, otherwise via sudo.
as_root() {
    if [[ "${EUID}" -eq 0 ]]; then
        "$@"
    else
        sudo "$@"
    fi
}

echo "[1/4] Installing udev rules to ${RULES_DST}..."
as_root install -m 0644 -o root -g root "${RULES_SRC}" "${RULES_DST}"

echo "[2/4] Ensuring user '${TARGET_USER}' is in groups: video, audio, plugdev..."
if [[ -n "${TARGET_USER}" && "${TARGET_USER}" != "root" ]]; then
    for grp in video audio plugdev; do
        if ! getent group "${grp}" >/dev/null; then
            as_root groupadd "${grp}"
        fi
    done
    as_root usermod -aG video,audio,plugdev "${TARGET_USER}"
    echo "  Groups for ${TARGET_USER} (effective on next login): $(id -nG "${TARGET_USER}")"
else
    echo "  Skipping usermod for user '${TARGET_USER}'."
fi

echo "[3/4] Reloading udev rules and triggering matching subsystems..."
as_root udevadm control --reload-rules
as_root udevadm trigger --subsystem-match=usb --subsystem-match=video4linux --subsystem-match=sound
as_root udevadm settle --timeout=10 || true

echo "[4/4] Verifying Orbbec device permissions..."
echo "--- USB devices (2bc5:*) ---"
found_usb=0
for devdir in /sys/bus/usb/devices/*; do
    [[ -f "${devdir}/idVendor" ]] || continue
    vid="$(cat "${devdir}/idVendor" 2>/dev/null || true)"
    if [[ "${vid}" == "2bc5" ]]; then
        found_usb=1
        pid="$(cat "${devdir}/idProduct" 2>/dev/null || echo "????")"
        bus="$(printf '%03d' "$(cat "${devdir}/busnum" 2>/dev/null || echo 0)")"
        dev="$(printf '%03d' "$(cat "${devdir}/devnum" 2>/dev/null || echo 0)")"
        pwr="$(cat "${devdir}/power/control" 2>/dev/null || echo "n/a")"
        node="/dev/bus/usb/${bus}/${dev}"
        echo "  $(basename "${devdir}") (${vid}:${pid}) power/control=${pwr}"
        if [[ -e "${node}" ]]; then
            ls -l "${node}"
        else
            echo "    WARNING: ${node} not found"
        fi
    fi
done
if [[ "${found_usb}" -eq 0 ]]; then
    echo "  WARNING: No Orbbec (2bc5:*) USB devices currently detected."
fi

echo "--- V4L2 devices (/dev/video*, /dev/orbbec-rgb-*) ---"
shopt -s nullglob
video_nodes=(/dev/video* /dev/orbbec-rgb-*)
shopt -u nullglob
if [[ ${#video_nodes[@]} -gt 0 ]]; then
    ls -l "${video_nodes[@]}"
else
    echo "  WARNING: No /dev/video* or /dev/orbbec-rgb-* nodes found."
fi

echo "--- ALSA sound devices (/dev/snd/*) ---"
if [[ -d /dev/snd ]]; then
    ls -l /dev/snd/
else
    echo "  WARNING: /dev/snd not found."
fi

echo "Done. Note: supplementary group changes take full effect after re-login, while MODE=0666 applies immediately."
