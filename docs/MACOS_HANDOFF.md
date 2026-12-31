# macOS App 交接单（Orbbec Astra Pro 原生 macOS 应用 · 硬件适配与协议摸底）

> 状态：**硬件/驱动层面的摸底已完成；但深度传感器 `2bc5:0403` 在摸底过程中被误操作打掉，目前不在 USB 总线上（详见 §8，接手第一步是恢复它）。**
> 本交接单面向接手的 macOS App 开发者（LLM 或人类）。
> 生成日期：2026-12-31（最后更新：2026-12-31 13:55，记录重插后的最终设备状态）。
> 机器：Intel i7-1165G7 / 24 GB / macOS 26.7.3 (x86_64, 黑苹果) / Xcode CLT + Swift 6.3。
> 仓库：`/Users/minorli/Documents/Projects/orbbec-pro`（GitHub `Minorli/orbbec-pro`，main 基于 v0.3.4）。

---

## 0. 一句话结论

在这台 Mac 上，Astra Pro 的 **Depth/IR（OpenNI2 补丁版）+ RGB（原生 AVFoundation 抓帧器）+ 双麦（CoreAudio）+ 激光开关 + IR 增益 + IR 曝光** 均已在真机上跑通并有可复现的协议/代码（**注意：这些结论是在深度传感器掉线前实测得到的，见 §8 附注**）；
唯一未解决的是 **LDP**（这版 FW 5.8.22 上只有 Linux `liborbbec.so` 的 Flash 方案，结构光运行时寄存器不存在），**详见 §7**。
App 本身（SwiftUI 界面 + 自动化）尚未编写——这是移交后的主要工作。

---

## 1. 架构决定（用户已拍板）

1. **纯 Swift 全重写**：不采用“SwiftUI + Python sidecar”。引擎逻辑从 Python（本仓库 `src/orbbec_pro/*.py`）移植到 Swift，或按需取用其算法公式；Python 代码作为算法参考与真机验证基准。
2. **自动解锁**：登录密码存 macOS 钥匙串；识别到“我”且活体通过后唤醒屏幕并注入输入解锁（需辅助功能/可访问性权限）。离开自动锁屏；陌生人抓拍告警。
3. **第一版范围**：全功能 App + 自动化闭环。4 大标签页（3D 工作室 / 具身机器人 / 光学物理 / 硅片极限）+ 人脸录入与识别 + 离席锁屏 + 陌生人抓拍通知。

**建议的 App 结构（供接手者参考）**
```
OrbbecStudio.app (SwiftUI, 菜单栏常驻 + 主窗口)
├── Sensors 层（Swift）
│   ├── OpenNIDepthIR      : dlopen libOpenNI2.dylib，Depth/IR 流（ctypes 等价桥）
│   ├── UvcRGB             : AVCaptureVideoDataOutput（本仓库 drivers/macos/uvc-capture 是参考实现）
│   ├── AudioDOA           : AVAudioEngine / CoreAudio 双麦 16k stereo + GCC-PHAT
│   ├── Laser/IrGain/IrExp : libusb 控制通道 GM 命令 0x55 / I2C 0x0A/0x0B（drivers/macos/protocol/astra_gm.py 是已验实现）
│   └── Telemetry          : 序列号/固件/VID/PID/激光/增益/曝光状态
├── Engines 层（从 src/orbbec_pro 移植）
│   ├── PointCloud / Registration（RGB-D 对齐，基线 -26.3 mm）
│   ├── FaceLiveness3D（5 维 3D 防伪）——需按本机重新标定（见 §6）
│   ├── BodyGesture3D（MediaPipe Pose，或 Vision 框架替代）
│   ├── Embodied：Grasp6DoF / NavBEV+LiDAR+VLA / SafetyFence3D / MetrologyQA
│   ├── Optics：MeshReconstruct / Vibrometer / SpectralMaterial / HDRDepth
│   └── SiliconLimits：加载 docs/assets/*.json 报告展示
└── Automation 层（Swift）
    ├── PresencePipeline：按深度分区检测人脸 → YuNet + SFace 比对底库
    ├── Lock/Unlock：CGSession / SACLockScreenImmediate、IOConsoleLocked 监测、钥匙串存密码
    └── IntruderCapture：陌生脸保存 RGB+Depth+IR+元数据 + UNUserNotification
```

---

## 2. 本机环境与已搭好的运行环境

| 项 | 位置/状态 |
|---|---|
| 补丁版 OpenNI2 (x86_64) | `.cache/openni2/macos-x86_64/`（`libOpenNI2.dylib`、`OpenNI2/Drivers/libPS1080.dylib`、`libusb-1.0.0.dylib`，`@loader_path` 重定位 + ad-hoc 签名） |
| Python venv（参考实现用） | `.venv/` (Python 3.12，已装 numpy/opencv-contrib 4.11/mediapipe 0.10.21/scipy/sounddevice/pyobjc) |
| 模型缓存 | `.cache/models/`：`pose_landmarker_lite.task`、`face_landmarker.task`、`face_detection_yunet_2023mar.onnx`、`face_recognition_sface_2021dec.onnx` |
| 编译工具 | Swift 6.3 / CLT SDK 26.5；Homebrew libusb 1.0.30 (`/usr/local/opt/libusb`) |
| 原生 RGB 抓帧器 | `drivers/macos/uvc-capture/main.swift` → `.cache/bin/orbbec-uvc-capture`（AVFoundation，1280×720@30，输出 4 字节大端长度 + JPEG 帧流到 stdout） |
| 相机列表工具 | `drivers/macos/camlist/main.swift` → `.cache/bin/orbbec-camlist` |
| 协议封装 | `drivers/macos/protocol/astra_gm.py`（GM 0x55 激光、I2C 增益/曝光，带安全护栏） |

**构建 OpenNI2 的坑（macOS 26 / CLT）**：`xcrun --find clang++` 指向的 CLT clang++ 不加 `-isysroot` 时找不到 `<unistd.h>`；且 `drivers/macos/build_openni2_macos.sh` 通过 `CXX=$(xcrun --find clang++)` 调用会导致编译失败。本次绕过方式：`CXX="/usr/bin/clang++ -isysroot $(xcrun --show-sdk-path)"`，按顺序 `make ThirdParty/PSCommon/XnLib/Source`、`Source/DepthUtils`、`Source/Core`、`Source/Drivers/PS1080`，然后按脚本后半段做 `install_name_tool` + `codesign`。**接手后应把脚本改成这个方式**（未改仓库脚本）。

**已修的真实 Bug**：`src/orbbec_pro/openni2_bindings.py` 原先无条件绑定 `oniDeviceSetImageRegistrationMode`，structureio 版 `libOpenNI2.dylib` 没有此符号会直接崩溃；已改为有则绑定、无则走 `ONI_DEVICE_PROPERTY_IMAGE_REGISTRATION`。未提交，留在工作区。

---

## 3. 硬件拓扑（真机实测）

```
XHCI@14000000
└── USB2.0 Hub (05e3:0608, Genesys Logic; 4 ports, bus-powered)
    ├── port1: 2bc5:0501  Astra Pro HD Camera (UVC, 1280×720@30 max)  → AVFoundation
    ├── port2: 2bc5:0403  ASTRA Pro (Vendor 0xFF: Depth/IR + UAC 双麦 16k stereo + GM 控制通道) → libusb/OpenNI2/CoreAudio
    └── port3/4: 空
```
- 设备序列号 `17122210243`，FW `5.8.22`，平台串 `RD108C-009`，`OBCameraParams` EEPROM 未烧录。
- 双麦设备名在 CoreAudio 里叫 **`ORBBEC Audio Device`**（不是 `astra pro`），`audio_array.py` 里按名字匹配 `astra pro` 会找不到——**Swift 移植时按 `manufacturer == "ORBBEC"` 或 `name == "ORBBEC Audio Device"` 匹配**。
- 固定参数（FixedParams 已读）：`LDDIS=7.5cm`, `DCRCDIS=2.63cm`, `ZPD=130.0`, `ZPPS=0.1139667 mm/px`, `depthCmosI2CBus=0`, `depthCmosI2CAddr=0x5D`, `imageCmosI2CBus=1`, `imageCmosI2CAddr=0x5D`。

---

## 4. 各子系统在 macOS 上的状态与接入方法

| 子系统 | 状态 | macOS 接入方式（已验证） | 备注 |
|---|---|---|---|
| **Depth** 640×480 100µm/1mm, 1280×1024@7fps | ✅ | `libOpenNI2.dylib`（structureio 补丁版），`AstraProCamera` 同 Linux 用法 | depth+IR 并发 29.6 FPS 稳定；三流（含 RGB）28.6 FPS |
| **IR** 640×480 / 1280×1024 (Gray16) | ✅ | 同上 | `get_intrinsics` 在 macOS 上 FOV 属性不可得 → 用默认内参 `fx=fy=570.342, cx=320, cy=240`（640×480） |
| **RGB** 1280×720@30 | ✅ | **必须 AVFoundation**（`AVCaptureVideoDataOutput`）；OpenCV 的 AVFoundation 后端对该机返回全黑帧，**不可用** | 参考实现 `drivers/macos/uvc-capture/main.swift`；注意 `activeFormat` 设置后偶发仍出 1280×720（相机固定输出最大档），按实际 buffer 尺寸处理 |
| **双麦 DOA** | ✅ | CoreAudio / AVAudioEngine 16 kHz 2ch S16；`gcc-phat` 算法照 `audio_array.py` | 设备名 `ORBBEC Audio Device` |
| **激光开关** | ✅ | GM 命令 `0x55`，payload u16 [1,0]=ON / [0,0]=OFF；看门狗 ~130 ms 会重亮，被动模式需每 ≤100 ms 重发 | 实测关激光散斑高频能量 70.3 → 5.2（13×），开回 70.3 |
| **IR 增益** | ✅ | 深度 CMOS I2C 写寄存器 **0x35**（bus 0, slave 0x5D），7-bit 值 1..127；`0x60` 标称；`>127` 回绕黑屏；`0x7f` 过曝 | 实测 0x10 偏暗、0x60 正常、0x7f 亮、0xc0 全黑。**`libPS1080` 无 `OBEXTENSION_ID_IR_GAIN` 属性**，OpenNI2 层的 gain 读写都返回 None（必须走这里） |
| **IR 曝光** | ✅ | 同 I2C 写寄存器 **0x09**（16-bit） | 实测 100/400/1049/2000/3800 → IR 均值 36.9/57.3/100.0/150.8/219.3 单调 |
| **LDP** | ❌/⚠️ | 见 §7 | structureio 驱动无 LDP opcode；固件 5.8.22 不认 0x67 扩展寄存器 |
| **HDR 三档深度** | ⚠️ | 增益/曝光可改，但 `AstraProCamera` 的 HDR 引擎依赖 Linux 的 `OBEXTENSION_ID_*` 属性，Swift 移植时直接改用 I2C 写即可 | `capture_live_hdr_burst` 的档位 (48,350)+(96,1049)+(96,3800) 可照搬 |
| **点云/RGB-D 配准** | ✅ | 公式同 `pointcloud.py`；外参基线 `t=(-26.3, 0, 0) mm` | |
| **FaceLiveness3D** | ⚠️ | 算法同 `perception_3d.py`；**本机实测对真人误判为 `CYLINDRICAL_BENT_PHOTO_SPOOF`**（其余引擎正常） | 需要按本机 100µm 深度特性重新标定阈值（`MAX_CONVEX_EIGVAL_INV_MM` 等），见 §6 |
| **BodyGesture3D** | ✅ | MediaPipe Pose 模型已在 `.cache/models/pose_landmarker_lite.task`；Swift 侧可用 Vision `VNDetectHumanBodyPoseRequest` 或 CoreML 转换 | Python 实测 17 关节、torso 656 mm |
| **抓取/导航/安全光幕/材质/计量** | ✅ | 算法照 `embodied_robotics.py` / `embodied_advanced_apps.py` / `advanced_optics.py` | 真机 30fps 输入下均能出结果（抓取 22 ms、导航 13 ms、安全光幕 13 ms、计量 41 ms） |
| **人脸检测/识别** | ✅ | YuNet (`cv2.FaceDetectorYN`) 检测 + SFace (`cv2.dnn` 读 ONNX) 128 维特征；同一人两张实拍余弦 0.975 | SFace 对齐：5 点相似变换到 112×112；预处理的 blob 参数用 `1/127.5, mean(127.8,127.5,127.5), swapRB=True` 得到相似度 0.975（三种常见预处理都可用，0.97+） |
| **锁定/解锁** | ✅ 机制可用 | 锁屏 `login.framework` 私有 API `SACLockScreenImmediate`（已 dlopen 确认存在）；`IOConsoleLocked`（IORegistry / CGSessionCopyCurrentDictionary）判定锁屏态；解锁需密码 + CGEvent 注入（辅助功能权限） | 未实现；`CGSession -suspend` 在本机不存在路径，用私有 API。唤醒屏幕可用 `caffeinate -u -t 2` 或 IOKit |
| **System TCC** | ✅ 已授权 | 本机终端/进程已有 Camera/Mic 权限（AVFoundation auth status = 3）；App 需在 Info.plist 声明 `NSCameraUsageDescription`/`NSMicrophoneUsageDescription` | |

---

## 5. 已验证协议细节（复制自实测）

### 5.1 GM 厂商控制通道
- 设备 `2bc5:0403`，libusb 控制传输：
  - OUT: `bmRequestType=0x40, bRequest=0, wValue=0, wIndex=0`，数据 8+payload 字节：`"GM"(0x47,0x4D) + size_words(u16 LE = 总字节/2) + opcode(u16 LE) + seq(u16 LE) + payload`
  - IN: `bmRequestType=0xC0`，最多 512 字节；回复 `"RB"(0x52,0x42) + size(u16) + opcode(u16) + seq(u16) + err(u16) + data`；`err==0` 为 ACK，`0xFFFF` 为 NACK。
- **只能在 OpenNI2 未打开设备时用 libusb 打开**；若 OpenNI2 正在用（`oniDeviceOpen` 后 interface 0 被独占），libusb `claim_interface` 返回 `LIBUSB_ERROR_ACCESS (-3)`。
- 实践：**激光 / 增益 / 曝光控制最好走 OpenNI2 设备属性里的 I2C 属性（`0x1080FF8E`）**，这样不用两个库抢设备；或者用 libusb 在 OpenNI2 打开前/关闭后操作。I2C 经 OpenNI2 属性的写法未完成真机验证（设备掉线打断了，见 §8），但结构体布局已核对：
  - `XnI2CWriteData`（26 字节）：`bus(u16) slave(u16) cpWriteBuffer[10](u16×10) nWriteSize(u16)`，`set` 时 `cpWriteBuffer[0]=reg, [1]=hi, [2]=lo, nWriteSize=3`
  - `XnI2CReadData`（48 字节）：`bus(u16) slave(u16) cpReadBuffer[10] cpWriteBuffer[10] nReadSize(u16) nWriteSize(u16)`，`nReadSize=2, nWriteSize=1, cpWriteBuffer[0]=reg`
  - 也可直接发 GM：I2C 写 `opcode 0x0A` payload `u16[bus,slave,reg,hi,lo]`；I2C 读 `opcode 0x0B` payload `u16[bus,slave,2,reg]` → 返回 4 字节 hi,lo。
- **安全红线**：**绝不扫描未知 opcode**。闪存/固件上传类 opcode（0x0D..0x0F、0x19、0x1C 等）会把深度传感器打掉（本次事故正是扫描 0x00–0xFF 导致，见 §8）。只允许用上面已验证的 0x00/0x0A/0x0B/0x55。

### 5.2 激光（0x55）
- `[1,0]` 开、`[0,0]` 关；看门狗约 130 ms 重亮，所以关激光要持续每 ~80-100 ms 重发一次（真机实测每 2-3 帧重发即可维持散斑低能态）。
- 开激光后前 1-2 帧 IR 可能滞后（首帧 hp 45 → 70），读 2-3 帧后稳定。

### 5.3 逆光/被动模式不可用原因
- 被动 850nm NIR 依赖关激光后 8-10 帧稳定；在 macOS 上因为只能靠 0x55 重发，若在帧循环里没有按节奏重发就会回弹到散斑态。Swift 实现请在读帧线程里每帧检查并重发。

---

## 6. 真机标定/差异（必须由接手者处理）

1. **3D 活体误判**：本机你本人脸部被 `FaceLivenessEngine3D` 判 `CYLINDRICAL_BENT_PHOTO_SPOOF`（其他 reject 项无），说明 quadratic 拟合在 100µm 深度下曲率阈值 `MAX_CONVEX_EIGVAL_INV_MM=-1.5e-4 1/mm` 过严或本机深度噪声尺度不同。需要：
   - 采集本机若干真人脸（不同角度/距离）与海绵/照片/手机屏 负样本；
   - 重新标定 5 个 cue 阈值，或改用更鲁棒的三维特征（鼻尖-脸颊多 ROI 中值、SVD 残差、覆盖率）。
2. **摄像头视角**：工位背景有其他同事和椅子（1280×720 可见 3-4 人）。陌生人抓拍需要设置“关注区”：按深度分区（近场 < 1.2 m = 自己工位；中距 1.2–2.5 m；远场 2.5–4 m 背景人群）结合人脸框在画面中的位置（中央/边缘）与距离判定，避免把背景同事误报成“几米内无关人员”（用户需求“检测到无关人员在我电脑屏幕几米内就捕获”本身意味着需要距离阈值配置）。
3. **RGB-D 对齐**：RGB 和 Depth 的视差基线 -26.3 mm，`pointcloud.py` 的迭代反演可直接移植。RGB 出帧 1280×720（16:9）而 Depth 640×480（4:3），注意缩放/裁剪时保持视场一致。
4. **麦克风**：设备名 `ORBBEC Audio Device`；16 kHz 2ch。
5. **Speed**：`AstraProCamera` 启动约 0.1–2.5 s；RGB `AVCaptureSession` 启动约 0.5–1 s；建议 App 启动后并行预热。

---

## 7. LDP 现状（唯一未完全解决项）

- **Linux 官方驱动**（`liborbbec.so` v2.3.0.86）的 `OBEXTENSION_ID_LDP_EN (13)` 实现是 `XnOniDevice::LdpSet`：**读 Flash 0x10000 区、改 offset+0x4c 处的 4 字节、擦除并回写 Flash**。不是运行时寄存器。
- **structureio `libPS1080.dylib`** 没有 LDP 属性/opcode（`XnFirmwareInfo.nOpcode*` 中无 LDP 项）。
- **FW 5.8.22 固件**：GM 通道下 LDP 扩展寄存器 `0xF4000008`（以及 `0xF4000000/F4000004`）全部 NACK 0xFFFF；老式 `0x62-0x65` 也不认。
- **结论**：在这台 Mac + FW 5.8.22 上，**LDP 只能通过写 Flash 实现（有变砖风险，不建议 App 内置）或标注为“不提供”**。建议 App 将该开关做成禁用态并显示原因；若用户坚持，可单独做一个显式的“高级：写 Flash 开启 LDP”工具（需先备份 Flash 0x10000 区 32 KB 并校验，务必只改 offset+0x4c 位 0x2000）。
- 已验证的 LDP 相关数据来自 Linux：Flash 0x10000 处结构首 16-bit 为偏移，`data[4 + u16]` 这个 32-bit 字的 bit 13 (0x2000) 即 LDP 标志。**未在 Astra Pro 真机实测过写 Flash。**

---

## 8. 当前设备状态（重要！接手第一步）

**深度传感器 `2bc5:0403` 目前不在 USB 总线上；只剩 RGB `2bc5:0501` 枚举成功，内置 hub port 2 无设备连接。** 该状态在两次物理拔插（含完全断电 ≥ 3 分钟）后仍未恢复。

### 8.1 事故原因（已定位）
2026-12-31 约 11:53（本地时间），为摸清 FW 5.8.22 的 IR 增益/曝光 vendor 协议，对 GM 控制通道（libusb control OUT 0x40 / IN 0xC0）**扫描了 opcode 0x00–0xFF**。该扫描包含**闪存/固件上传类危险命令**（0x0D `InitFileUpload`、0x0E `WriteFileUpload`、0x0F `FinishUpload`、0x19 `ReadFlash`、0x1C `ReadFlashChunk` 等）。扫描脚本在运行中被中断（kill），但已经发出的命令足以让深度传感器失去响应。
- 用户随后手动拔插一次：RGB 恢复，深度传感器未恢复。
- 之后尝试的所有软件复位方式均无效：
  - IOKit `IOUSBDeviceInterface::ResetDevice` / `USBDeviceReEnumerate`（对 `ASTRA Pro`、`Astra Pro HD Camera`、`USB2.0 Hub` 分别做，返回 0 成功但无效果）；
  - libusb `libusb_reset_device(hub)`（返回 not found）；
  - 通过 `libusb_control_transfer` 对 Genesys hub 发 class 请求 `CLEAR_FEATURE/SET_FEATURE PORT_POWER`（port 2 电源位可关闭/打开，但 `connected` 始终为 0）、`SET_FEATURE PORT_RESET`（成功但无效果）、`GET_STATUS`（port2 = `0x0100`：power=1, connected=0）。
- 用户把相机完全拔下 ≥ 3 分钟后重新插入：13:49:34 内置 hub 重新枚举（`05e3:0608`，地址 30），13:49:35 port 1 的 `2bc5:0501` 枚举成功；**port 2 只有内核日志 `cableChangeOccurred: powering on`，再无任何 `getDescriptor` 请求——深度传感器在电气层面未发起连接**。
- 扫描期间内核日志（12:03:30）：`AppleUSB20HubPort@14220000: AppleUSBHostPort::terminateDevice: destroying 0x2bc5/0403/0001 (ASTRA Pro): reset API call`；之后重枚举 `getDescriptorGated ... standard request timed out after 5000ms` → `enumerated failed` → `persistent enumeration failures`。

### 8.2 当前实况（2026-12-31 13:55 检查）
```
ioreg -p IOUSB -w 0 | grep -iE "astra|orbbec"
  +-o USB2.0 Hub@14200000              (05e3:0608, Genesys)
    +-o Astra Pro HD Camera@14210000   (2bc5:0501)  ← 仅此一个
```
- 内置 hub port 状态：port1 `0x0503`（connected/enabled/power），port2 `0x0100`（power=1, connected=0），port3/4 相同。
- 全部 USB 设备中**没有出现任何新的未知 VID/PID**，即没有 bootloader/DFU 模式枚举（目前没有“不同 PID 枚举”这一可抢救迹象）。
- 物理现象：重插后直流供电与 hub 本身正常（RGB 能工作），深度传感器没有任何 USB 连接信号。**最可能：PS1080 固件存储在扫描时被 flash 类命令破坏/半擦除，上电后无法运行固件、无法枚举。**（这是推断，并非官方诊断。）

### 8.3 已核查的官方/社区恢复渠道（均未找到对老款 Astra Pro 有效的 FW 恢复工具）
- `github.com/orbbec/OrbbecFirmware`（官方固件下载仓库）只列了 Femto/Astra 2/Astra mini Pro/Gemini 等新机型，**没有 Astra Pro（2bc5:0403 / PS1080 平台）的固件镜像或恢复工具**。
- `orbbec/OpenNI_SDK` 的 release 只有 Linux/Windows 运行时，无 FW 包。
- 本地下载的 Linux SDK、OrbbecSDK v1.10.16、社区驱动 `bugparty/openni2-astra-pro-driver` 均无固件恢复工具。
- 网络搜索工具本会话不可用，未获得官方关于“掉线后恢复步骤”的说明；此前交接单里“拔掉 1–2 分钟”是经验值，**不是官方说法**（重插实测也未恢复）。

### 8.4 交接后建议的排查/恢复顺序
1. **换一台主机 / 换一个 USB 口**（最好是另一台电脑，避免只在这台黑苹果上验证）：看 `2bc5:0403` 是否出现，或是否以一个未知 PID 出现（boot 模式）。如果换机后仍只有 `2bc5:0501`，可确认是相机侧固件问题。
2. **Windows 上装 Orbbec 官方 `OrbbecViewer`（OrbbecSDK v1 配套）**：看其“固件升级/恢复”页能否识别到 Astra Pro；老机型不一定有支持，值得一试。
3. **联系 Orbbec 售后/购买渠道**：说明“对 2bc5:0403 的 vendor 命令误操作后，PS1080 深度传感器不再枚举（仅 2bc5:0501 在）”，询问是否有 PS1080 平台 FW 重烧工具/维修/换新。
4. 若无法恢复：换一台同款 Astra Pro（二手）、或换一台新 Astra 系列（新机型 SDK 支持更好，但本交接单的 GM/I2C 协议只对 0x0403 这一代适用）。RGB 相机 `2bc5:0501`、补丁版 OpenNI2、RGB 抓帧器、双麦、其余引擎代码与本文档仍然有效。
5. 在设备恢复之前，可先用 RGB（AVFoundation）把 App 的 UVC/UI 骨架跑起来；OpenNI2 设备打开会报 `DeviceOpen using default: no devices found`（预期）。

### 8.5 永久红线（写死给任何后续接手者）
- **绝不对 `2bc5:0403` 的 GM 通道做未知 opcode 扫描或试探**。只允许用已验证的：`0x00` GetVersion（只读）、`0x0A` I2C 写、`0x0B` I2C 读、`0x55` 激光开关。
- 任何写入类操作（I2C 寄存器、激光）先读后写、有范围校验；`drivers/macos/protocol/astra_gm.py` 已按此实现并带头部警告。
- 恢复后用只读 `AstraGM().get_version()` 和 `get_ir_gain()/get_ir_exposure()` 首验，再跑 OpenNI2 开流。

---

## 9. 未完成事项清单（按优先级）

1. **恢复深度传感器 `2bc5:0403`**（见 §8.4：换机/换口 → Windows OrbbecViewer → 联系 Orbbec 售后 → 换新机）。恢复前所有依赖 Depth/IR 的功能无法真机验证。
2. 把 `drivers/macos/protocol/astra_gm.py` 的 I2C 控制接入 OpenNI2 属性方式验证（`0x1080FF8E`），避免 libusb 与 OpenNI2 抢设备；在 `hal.py` 的 macOS 分支实现 `set_laser/set_ir_gain/set_ir_exposure`（目前全返回 False/None，因为旧实现走的是 `libPS1080` 不支持的 `OBEXTENSION_ID_*` 属性）。
3. 修复 `build_openni2_macos.sh` 的 clang++ sysroot 问题，让脚本一键可复现（见 §2）。
4. 重新标定本机 `FaceLivenessEngine3D` 模型（§6.1）。
5. SwiftUI App 全量开发（4 tab + 自动化闭环）——用户计划交给 Google Gemini 审查/开发，本交接单即输入文档。
6. 自动化：锁屏（SACLockScreenImmediate）、解锁（钥匙串+CGEvent）、陌生人抓拍、通知、开机自启（`SMAppService`）。
7. 提交 `openni2_bindings.py` 修复 + `drivers/macos/{camlist,uvc-capture,protocol}/` + `docs/MACOS_HANDOFF.md` 到仓库。
8. 事故后复核：设备恢复后需重新做一遍 §10 的 Depth/IR 相关验证（此前数据是在事故前同一台设备上获得，协议结论不受影响，但新设备/恢复后设备可能 FW 版本不同，需比对 `get_version()` 输出）。

---

## 10. 参考：Python 侧真机验证记录（可复现的基线）

> 以下数据为 **2026-12-31 上午（事故前）** 在同一台 Astra Pro（SN 17122210243, FW 5.8.22）上实测所得；
> 事故后深度传感器离线，部分项目待设备恢复后复验（见 §9-8）。

| 测试 | 结果 |
|---|---|
| `AstraProCamera` depth+IR 流 60 帧 | 29.6 FPS，0 超时 |
| `AstraProCamera` depth+IR+RGB 流 | 28.6 FPS，0 超时 |
| OpenNI2 device open + depth 100µm/1mm 切换 | 正常，depth valid ~0.56 |
| IR 1280×1024 切换 | 正常（与 Depth 并发时降到 7.35 FPS 预期） |
| `set_laser(False)` 旧接口 | ❌ 不生效（EMITTER_STATE 固件 NACK，APC 写无效）；**必须用 GM 0x55** |
| GM 0x55 开关激光 | ✅ 散斑能量 70.3 ↔ 5.2 |
| I2C 0x35 增益 | ✅ 0x10→33 均值, 0x40→6, 0x60→113, 0x7f→198, 0xc0→0（黑） |
| I2C 0x09 曝光 | ✅ 100/400/1049/2000/3800 → mean 36.9/57.3/100/150.8/219.3 |
| `FaceLivenessEngine3D` 对本人脸 | ⚠️ 判 CYLINDRICAL_BENT_PHOTO_SPOOF |
| `BodyGestureTracker3D` | ✅ 17 关节, torso 656 mm |
| `TabletopGraspPlanner3D` | ✅ 22 ms |
| `MobileNavigationEngine3D` | ✅ 13 ms |
| `VolumetricSafetyFence3D` | ✅ 13 ms |
| `VolumetricMetrologyInspector3D` | ✅ 41 ms |
| `CrossSpectralMaterialScanner` | ✅ |
| YuNet + SFace 同一人两张实拍 | ✅ cos 0.975 |
| 双麦 `ORBBEC Audio Device` 16k 2ch 录音 + GCC-PHAT | ✅ |
| AVFoundation RGB 抓帧器 | ✅ 1280×720@30（49 fps 实测头），与 OpenNI2 depth+IR 并发 15s 0 超时 |
| OpenCV `cv2.VideoCapture(avf)` 对 2bc5:0501 | ❌ 全黑帧（0.0），不可用 |
| GM 扫描 opcode（事故） | ❌ 未知 opcode 0x00–0xFF 扫描导致深度传感器掉线（见 §8） |
