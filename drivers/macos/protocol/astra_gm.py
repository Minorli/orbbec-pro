#!/usr/bin/env python3
"""Orbbec Astra Pro vendor GM control-channel helpers (macOS/Linux, pure libusb).

VERIFIED ON THIS MACHINE (Astra Pro 2bc5:0403, FW 5.8.22) — see docs/MACOS_HANDOFF.md.
Only the commands below are known-safe. NEVER sweep/scan unknown GM opcodes:
several opcodes touch flash / firmware upload (0x0D..0x0F, 0x19, 0x1C ...) and
have been observed to knock the depth sensor off the USB bus.

Wire format (host -> device, control OUT bmRequestType=0x40, bRequest=0, wValue=0, wIndex=0):
    "GM" | size(u16 LE = total bytes/2) | opcode(u16 LE) | seq(u16 LE) | payload
Reply (control IN bmRequestType=0xC0, 64..512 bytes):
    "RB" | size(u16) | opcode(u16) | seq(u16) | err(u16, 0=ACK) | data...

Verified opcodes
    0x55  Laser enable : payload u16 [1,0]=ON / [0,0]=OFF. MX400 watchdog re-ignites
          after ~130 ms -> re-assert every <=100 ms while streaming for passive mode.
    0x0A  I2C write    : payload u16[bus, slave, addr, hi, lo]  (depth CMOS: bus 0, slave 0x5d)
    0x0B  I2C read2    : payload u16[bus, slave, nwords=2, addr] -> data = u16 be (hi, lo)
    0x00  GetVersion   : no payload -> XnVersions struct
    0x66/0x67 (IR gain/exposure ext regs) are NACKed (0xFFFF) on this FW via structureio-like
          access; use I2C registers 0x35 (IR gain, 7-bit) and 0x09 (IR exposure, 16-bit) instead.

I2C depth-CMOS registers verified:
    0x35 IR gain   : 0x01..0x7f (7-bit). >127 wraps -> black. 0x60 nominal.
    0x09 IR exposure: 16-bit, e.g. 100/400/1049/2000/3800 measured monotonic IR response.
"""
from __future__ import annotations

import ctypes
import os
import struct
import time

_LIBUSB_CANDIDATES = [
    os.environ.get("LIBUSB_DYLIB", ""),
    "/usr/local/opt/libusb/lib/libusb-1.0.dylib",
    "/opt/homebrew/opt/libusb/lib/libusb-1.0.dylib",
    "/usr/local/lib/libusb-1.0.dylib",
    "libusb-1.0.0.dylib",
]

ASTRA_VID = 0x2BC5
ASTRA_DEPTH_PID = 0x0403

# Depth CMOS I2C (from OpenNI2 FixedParams: dCmosI2CBus=0, dCmosI2CAddr=0x5d)
DEPTH_I2C_BUS = 0
DEPTH_I2C_SLAVE = 0x5D
REG_IR_GAIN = 0x35       # 7-bit
REG_IR_EXPOSURE = 0x09   # 16-bit


def _load_libusb() -> ctypes.CDLL:
    last = None
    for path in _LIBUSB_CANDIDATES:
        if not path:
            continue
        try:
            lib = ctypes.CDLL(path)
            break
        except OSError as exc:
            last = exc
    else:  # pragma: no cover
        raise OSError(f"libusb-1.0 not found ({last})")
    lib.libusb_init.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.libusb_open_device_with_vid_pid.restype = ctypes.c_void_p
    lib.libusb_open_device_with_vid_pid.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_uint16]
    lib.libusb_control_transfer.argtypes = [
        ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint16, ctypes.c_uint16,
        ctypes.c_void_p, ctypes.c_uint16, ctypes.c_uint32,
    ]
    lib.libusb_control_transfer.restype = ctypes.c_int
    lib.libusb_close.argtypes = [ctypes.c_void_p]
    return lib


class AstraGM:
    """Thin libusb wrapper for the Astra Pro vendor GM command/response channel."""

    def __init__(self, vid: int = ASTRA_VID, pid: int = ASTRA_DEPTH_PID) -> None:
        self._lib = _load_libusb()
        self._ctx = ctypes.c_void_p()
        self._lib.libusb_init(ctypes.byref(self._ctx))
        self._handle = self._lib.libusb_open_device_with_vid_pid(self._ctx, vid, pid)
        if not self._handle:
            raise RuntimeError(
                f"libusb: device {vid:04x}:{pid:04x} not found or busy (close OpenNI2 first)"
            )
        self._seq = 0
        self._last_laser_reassert = 0.0

    # -- low level -----------------------------------------------------------------
    def command(self, opcode: int, payload: bytes = b"", timeout_ms: int = 3000) -> tuple[int, bytes]:
        """Send one GM command; return (error_code, data). error_code 0 = ACK."""
        size_words = (8 + len(payload)) // 2
        hdr = b"GM" + struct.pack("<HHH", size_words, opcode, self._seq)
        self._seq = (self._seq + 1) & 0xFFFF
        packet = hdr + payload
        buf = ctypes.create_string_buffer(packet, len(packet))
        rc = self._lib.libusb_control_transfer(self._handle, 0x40, 0, 0, 0, buf, len(packet), timeout_ms)
        if rc < 0:
            raise OSError(f"libusb control OUT failed ({rc}) for opcode 0x{opcode:02x}")
        rbuf = ctypes.create_string_buffer(512)
        rr = self._lib.libusb_control_transfer(self._handle, 0xC0, 0, 0, 0, rbuf, 512, timeout_ms)
        if rr < 10:
            raise OSError(f"libusb control IN failed ({rr}) for opcode 0x{opcode:02x}")
        data = rbuf.raw[:rr]
        err = struct.unpack("<H", data[8:10])[0]
        return err, data[10:]

    # -- verified safe commands ----------------------------------------------------
    def get_version(self) -> bytes:
        err, data = self.command(0x00, b"\x00" * 8)
        if err != 0:
            raise OSError(f"GetVersion NACK err=0x{err:04x}")
        return data

    def set_laser(self, enabled: bool) -> None:
        """Turn the 850nm structured-light laser on/off (opcode 0x55)."""
        err, _ = self.command(0x55, struct.pack("<H", 1 if enabled else 0))
        if err != 0:
            raise OSError(f"laser toggle NACK err=0x{err:04x}")
        self._last_laser_reassert = time.monotonic()

    def keep_laser_off(self) -> None:
        """Re-assert laser OFF (MX400 FW watchdog re-ignites after ~130 ms)."""
        if time.monotonic() - self._last_laser_reassert >= 0.08:
            self.set_laser(False)

    def i2c_write(self, reg: int, value: int, bus: int = DEPTH_I2C_BUS, slave: int = DEPTH_I2C_SLAVE) -> None:
        payload = struct.pack("<HHHHH", bus, slave, reg & 0xFFFF, (value >> 8) & 0xFF, value & 0xFF)
        err, _ = self.command(0x0A, payload)
        if err != 0:
            raise OSError(f"I2C write reg 0x{reg:02x} NACK err=0x{err:04x}")

    def i2c_read(self, reg: int, bus: int = DEPTH_I2C_BUS, slave: int = DEPTH_I2C_SLAVE) -> int:
        payload = struct.pack("<HHHH", bus, slave, 2, reg & 0xFFFF)
        err, data = self.command(0x0B, payload)
        if err != 0 or len(data) < 4:
            raise OSError(f"I2C read reg 0x{reg:02x} NACK err=0x{err:04x}")
        hi, lo = struct.unpack("<HH", data[:4])
        return ((hi & 0xFF) << 8) | (lo & 0xFF)

    # -- verified IR controls via depth CMOS I2C ----------------------------------
    def get_ir_gain(self) -> int:
        return self.i2c_read(REG_IR_GAIN)

    def set_ir_gain(self, gain: int) -> int:
        """7-bit IR gain (1..127). Values >127 wrap and blind the sensor."""
        g = int(gain)
        if not (0 <= g <= 0x7F):
            raise ValueError(f"IR gain {g} outside 7-bit safe range 0..127")
        self.i2c_write(REG_IR_GAIN, g)
        return self.get_ir_gain()

    def get_ir_exposure(self) -> int:
        return self.i2c_read(REG_IR_EXPOSURE)

    def set_ir_exposure(self, exposure: int) -> int:
        e = int(exposure)
        if not (0 <= e <= 0xFFFF):
            raise ValueError(f"IR exposure {e} outside 0..65535")
        self.i2c_write(REG_IR_EXPOSURE, e)
        return self.get_ir_exposure()

    def close(self) -> None:
        if self._handle:
            self._lib.libusb_close(self._handle)
            self._handle = None


if __name__ == "__main__":  # pragma: no cover - manual smoke tool
    gm = AstraGM()
    try:
        ver = gm.get_version()
        print("version payload:", ver.hex())
        print("IR gain:", gm.get_ir_gain(), "IR exposure:", gm.get_ir_exposure())
    finally:
        gm.close()
