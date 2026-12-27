# Orbbec Astra Pro — Linux Hardware Probe & Driver Setup

> Probed on **2026-12-27** on `devhost` (Ubuntu **26.04.1 LTS** `resolute`, kernel `7.0.0-56-generic x86_64`).

## 1. Host & Installed Tooling

| Component | Version |
| --- | --- |
| OS | Ubuntu 26.04.1 LTS (`resolute`) |
| Kernel | `7.0.0-56-generic #56-Ubuntu SMP PREEMPT_DYNAMIC x86_64` |
| `v4l-utils` (`v4l2-ctl`) | `1.32.0` (`1.32.0-2ubuntu1`) |
| `libusb-1.0-0-dev` | `1.0.29` |
| `libudev-dev` | `259` |
| `alsa-utils` (`arecord`) | `1.2.15.2` |
| `acl` / `usbutils` | installed via `apt-get` |

Installed artifacts:
- Udev rules: [99-orbbec-pro.rules](file:///home/minorli/orbbec/drivers/linux/99-orbbec-pro.rules) → installed to `/etc/udev/rules.d/99-orbbec-pro.rules`
- Installer script: [install_drivers.sh](file:///home/minorli/orbbec/drivers/linux/install_drivers.sh) (idempotent; adds target user to `video,audio,plugdev`, reloads & triggers udev)

---

## 2. USB Topology

The Orbbec Astra Pro presents itself behind an internal **Genesys Logic USB 2.0 Hub (`05e3:0608`)** connected to root port `1-4` on the Intel xHCI controller (`0000:00:14.0`):

```text
Bus 001.Port 001: xhci_hcd/16p (480 Mbps)
└── Port 004 (1-4): Dev 014 — 05e3:0608 Genesys Logic USB2.0 Hub (bcdDevice 85.37, 4p, 480M, MaxPower 100mA, power/control=auto)
    ├── Port 001 (1-4.1): Dev 015 — 2bc5:0501 Astra Pro HD Camera (bcdDevice 27.02, 480M, MaxPower 500mA, power/control=on)
    │   ├── If 0: Class 14 (Video Control)     — driver: uvcvideo
    │   └── If 1: Class 14 (Video Streaming)   — driver: uvcvideo
    └── Port 002 (1-4.2): Dev 016 — 2bc5:0403 ORBBEC ASTRA Pro (bcdDevice 0.01, 480M, MaxPower 500mA, power/control=on)
        ├── If 0: Class 255 (Vendor Specific, "ORBBEC Depth Sensor") — driver: [none] (user-space libusb)
        ├── If 1: Class 1  (Audio Control,   "ORBBEC Audio Device") — driver: snd-usb-audio
        └── If 2: Class 1  (Audio Streaming)                        — driver: snd-usb-audio
```

- Sysfs paths:
  - Hub: `/sys/devices/pci0000:00/0000:00:14.0/usb1/1-4`
  - RGB: `/sys/devices/pci0000:00/0000:00:14.0/usb1/1-4/1-4.1`
  - Depth + Audio: `/sys/devices/pci0000:00/0000:00:14.0/usb1/1-4/1-4.2`
- Note: Both `2bc5:0501` and `2bc5:0403` have `iSerial = 0` (no USB serial number string descriptor).

---

## 3. Udev Rules & Device Node Permissions

After running `./install_drivers.sh` and verifying as non-root `minorli`:

| Device | Node / Symlink | Mode / Owner | `power/control` | Non-root RW |
| --- | --- | --- | --- | --- |
| RGB USB (`2bc5:0501`) | `/dev/bus/usb/001/015` | `0666 root:plugdev` | `on` | `OK` |
| Depth+Audio USB (`2bc5:0403`) | `/dev/bus/usb/001/016` | `0666 root:plugdev` | `on` | `OK` |
| V4L2 Capture | `/dev/orbbec-rgb-0 -> video0` | `0666 root:video` | — | `OK` |
| V4L2 Metadata | `/dev/orbbec-rgb-1 -> video1` | `0666 root:video` | — | `OK` |
| ALSA Control (`Pro`) | `/dev/snd/controlC1` | `0666 root:audio` | — | `OK` |
| ALSA Capture (`Pro`) | `/dev/snd/pcmC1D0c` | `0666 root:audio` | — | `OK` |

Unrelated audio devices (`controlC0`, `pcmC0*`, `hwC0*`) remain untouched (`0660 root:audio`).

> **Note on ACLs / `uaccess`**: Because `99-orbbec-pro.rules` sorts after `73-seat-late.rules` and this probe ran in a headless/SSH session without an active logind seat, `getfacl` shows standard `user::rw- group::rw- other::rw-` (`MODE="0666"`) rather than a per-user `uaccess` ACL entry. `MODE="0666"` guarantees immediate non-root access in headless/SSH sessions without re-login. User `minorli` has also been added to `video`, `audio`, and `plugdev` (effective on next login).

---

## 4. RGB Camera — `2bc5:0501` (UVC 1.00 / V4L2)

- **Driver**: `uvcvideo` (version `7.0.14`)
- **Card type**: `Astra Pro HD Camera: Astra Pro `
- **Bus info**: `usb-0000:00:14.0-4.1`
- **USB details**: `bcdUSB 2.00`, `bcdDevice 27.02`, High Speed (480 Mbps), Bus Powered, `MaxPower 500mA`
  - Interface 0 (Video Control): Interrupt IN `0x83` (`1x 16` bytes)
  - Interface 1 (Video Streaming): Isochronous IN `0x81` (altsets: `1x128`, `1x256`, `1x800`, `2x800`, `3x800`, `3x1024` bytes)
- **Device nodes**:
  - `/dev/video0` (`/dev/orbbec-rgb-0`): Video Capture (`0x04200001`), default `1280x720 MJPG @ 30.000 fps` (`sRGB`, `Rec. 709`, `ITU-R 601`, `Size Image: 1843789`)
  - `/dev/video1` (`/dev/orbbec-rgb-1`): Metadata Capture (`0x04a00000`), `UVCH` (UVC Payload Header Metadata), buffer size `10240`

### Supported Formats & Frame Rates (`v4l2-ctl --list-formats-ext`)

| Pixel Format | Resolution | Supported FPS |
| --- | --- | --- |
| `YUYV` (4:2:2) | `1280x720` | `10`, `5` |
| `YUYV` (4:2:2) | `640x480` | `30`, `15` |
| `YUYV` (4:2:2) | `352x288` | `30`, `15` |
| `YUYV` (4:2:2) | `320x240` | `30`, `15` |
| `YUYV` (4:2:2) | `176x144` | `30`, `15` |
| `YUYV` (4:2:2) | `160x120` | `30`, `15` |
| `MJPG` (compressed) | `1280x720` | `30`, `15` |
| `MJPG` (compressed) | `640x480` | `30`, `15` |
| `MJPG` (compressed) | `352x288` | `30`, `15` |
| `MJPG` (compressed) | `320x240` | `30`, `15` |
| `MJPG` (compressed) | `176x144` | `30`, `15` |
| `MJPG` (compressed) | `160x120` | `30`, `15` |

### V4L2 User Controls

| Control | ID | Type | Range / Menu | Default | Current |
| --- | --- | --- | --- | --- | --- |
| `brightness` | `0x00980900` | int | `-64..64` (step 1) | `0` | `0` |
| `contrast` | `0x00980901` | int | `0..95` (step 1) | `32` | `32` |
| `saturation` | `0x00980902` | int | `0..128` (step 1) | `110` | `110` |
| `hue` | `0x00980903` | int | `-2000..2000` (step 1) | `0` | `0` |
| `white_balance_automatic` | `0x0098090c` | bool | `0..1` | `1` | `1` |
| `gamma` | `0x00980910` | int | `100..300` (step 1) | `100` | `100` |
| `power_line_frequency` | `0x00980918` | menu | `0=Disabled, 1=50 Hz, 2=60 Hz` | `1` | `1` (`50 Hz`) |
| `white_balance_temperature` | `0x0098091a` | int | `2800..6500` (step 1) | `4600` | `4600` (`inactive`) |
| `sharpness` | `0x0098091b` | int | `1..7` (step 1) | `2` | `2` |
| `backlight_compensation` | `0x0098091c` | int | `0..3` (step 1) | `1` | `1` |

---

## 5. Depth / IR / Laser Engine — `2bc5:0403` USB Descriptors & Endpoints

- **USB details**: `bcdUSB 2.00`, `bcdDevice 0.01`, High Speed (480 Mbps), Bus Powered, `MaxPower 500mA`, `bMaxPacketSize0 64`
- **Strings**: `iManufacturer="ORBBEC"`, `iProduct="ASTRA Pro"`, `iSerial=0`
- **Configuration 1**: `wTotalLength 0x0088`, `bNumInterfaces 3`, `bmAttributes 0x80` (Bus Powered)

### Interface 0 — Vendor Specific (`ORBBEC Depth Sensor`)
- `bInterfaceClass = 255 (0xff)`, `bInterfaceSubClass = 0`, `bInterfaceProtocol = 0`
- Kernel driver: `[none]` (claimed by user-space `libusb`)
- Endpoints:

| Endpoint | Direction | Transfer Type | Sync / Usage | `wMaxPacketSize` | `bInterval` |
| --- | --- | --- | --- | --- | --- |
| `0x81` (EP 1 IN) | IN | Bulk | None / Data | `0x0200` (512 B) | `1` |
| `0x82` (EP 2 IN) | IN | Bulk | None / Data | `0x0200` (512 B) | `1` |

### Interface 1 — Audio Control (`ORBBEC Audio Device`)
- `bInterfaceClass = 1 (Audio)`, `bInterfaceSubClass = 1 (Control Device)`, `bcdADC 1.00`, `bNumEndpoints = 0`
- Associated streaming interface: `baInterfaceNr(0) = 2`
- Topology:
  - Terminal 1 (`INPUT_TERMINAL`): Microphone (`0x0201`), 2 channels (`L`, `R`)
  - Unit 3 (`FEATURE_UNIT`): Source `1`, Mute + Volume controls on master and channels 1 & 2 (`0x0003`)
  - Terminal 2 (`OUTPUT_TERMINAL`): USB Streaming (`0x0101`), Source `3`

### Interface 2 — Audio Streaming
- Altset `0`: 0 endpoints (idle)
- Altset `1`: PCM (`wFormatTag 0x0001`), `FORMAT_TYPE_I`, 2 channels, `bSubframeSize = 2`, `bBitResolution = 16` (`S16_LE`), discrete sample rate `16000 Hz`
- Endpoint:

| Endpoint | Direction | Transfer Type | Sync / Usage | `wMaxPacketSize` | `bInterval` |
| --- | --- | --- | --- | --- | --- |
| `0x83` (EP 3 IN) | IN | Isochronous | Synchronous / Data | `0x00c0` (192 B) | `4` (1000 us interval) |

---

## 6. ALSA Audio Card Specs & Live Capture Test

- **Card**: `card 1: Pro [ASTRA Pro]`, `device 0: USB Audio [USB Audio]` (`snd-usb-audio`)
- **By-id symlink**: `/dev/snd/by-id/usb-ORBBEC_ASTRA_Pro-01 -> ../controlC1`
- **By-path symlink**: `/dev/snd/by-path/pci-0000:00:14.0-usb-0:4.2:1.1 -> ../controlC1`
- **Stream capabilities** (`/proc/asound/Pro/stream0`):
  - Capture only, `Format: S16_LE`, `Channels: 2`, `Rates: 16000`, `Channel map: FL FR`, `Data packet interval: 1000 us`, `Endpoint: 0x83 (3 IN) (SYNC)`
- **Mixer controls** (`amixer -c Pro contents`):
  - `Mic Capture Switch` (stereo, `numid=2`): `on,on`
  - `Mic Capture Switch,index=1` (mono, `numid=3`): `on`
  - `Mic Capture Volume` (stereo, `numid=4`): range `0..120` (`0.00 dB .. 60.00 dB`), current `0,0` (`0.00 dB`)
  - `Mic Capture Volume,index=1` (mono, `numid=5`): range `0..120` (`0.00 dB .. 60.00 dB`), current `0` (`0.00 dB`)
  - Note: gain defaults to `0.00 dB`; raise via `amixer -c Pro set Mic ...` if quieter far-field signals need boosting.

### Non-root Capture Verification
Command executed strictly as `minorli` (no `sudo`):
```bash
arecord -D hw:Pro,0 -f S16_LE -c 2 -r 16000 -d 2 /tmp/orbbec_mic_test.wav
```
Results (`128044` bytes, `2 channels`, `16-bit`, `16000 Hz`, `32000 frames`, `2.000 s`):
- **CH0 (FL)**: `nonzero=31928/32000`, `mean=0.09`, `peak=946 (-30.79 dBFS)`, `rms=215.04 (-43.66 dBFS)`, `ac_rms=215.04`
- **CH1 (FR)**: `nonzero=31917/32000`, `mean=0.02`, `peak=683 (-33.62 dBFS)`, `rms=173.48 (-45.52 dBFS)`, `ac_rms=173.48`

Live stereo microphone audio capture works cleanly without root.

---

## 7. Root-Cause Analysis of Initial `1-5.2` Enumeration Errors (`-32` / `-71`)

Observed `dmesg` timeline before re-plugging:
1. `15:42:17` — Internal hub `05e3:0608` enumerated on port `1-5` (high-speed).
2. `15:42:18` — RGB camera `2bc5:0501` (`1-5.1`) enumerated at **high-speed** (480 Mbps) and bound to `uvcvideo`.
3. `15:42:18–15:42:19` — Depth/Audio chip `2bc5:0403` (`1-5.2`) came up as **`new full-speed USB device`** (12 Mbps instead of 480 Mbps!) and failed 4 consecutive retries with **`device descriptor read/64, error -32`** (`-EPIPE`, USB STALL / broken control pipe).
4. `15:42:19–15:42:20` — Kernel triggered `attempt power cycle` on `1-5-port2`, after which the device failed `SET_ADDRESS` twice with **`Device not responding to setup address`** and **`device not accepting address ..., error -71`** (`-EPROTO`, protocol error), plus xHCI `WARN: invalid context state for evaluate context command`, finally logging `unable to enumerate USB device`.
5. `15:43:01` — Hub `1-5` disconnected.
6. `15:43:09–15:43:10` — Re-plugged into port `1-4`: both `1-4.1` (`2bc5:0501`) and `1-4.2` (`2bc5:0403`) negotiated cleanly at **high-speed (480 Mbps)** with zero errors.

### Why this happened
1. **Power budget / voltage droop**: Both `2bc5:0501` and `2bc5:0403` declare `MaxPower = 500mA` each (**1000 mA combined**) behind a single bus-powered `05e3:0608` hub (`MaxPower = 100mA`). Root port `1-5` (or the cable/front-panel port path behind it) likely had higher resistance/current sag during simultaneous enumeration of both sub-devices, browning out the `2bc5:0403` controller.
2. **USB 2.0 High-Speed chirp / signal integrity**: Because `1-5.2` initially fell back to **full-speed (12 Mbps)** instead of **high-speed (480 Mbps)**, it failed the USB 2.0 HS chirp handshake (marginal D+/D- signal integrity or momentary contact glitch on the `1-5` port).
3. **Mitigation**: Keep the Astra Pro plugged directly into a rear motherboard USB 2.0/3.0 port (like `1-4`) capable of supplying full power (or use a powered USB hub), and keep `power/control="on"` enforced by `99-orbbec-pro.rules` so Linux USB runtime autosuspend never drops power to `2bc5:*` during idle periods.
