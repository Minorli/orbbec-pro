# Orbbec Astra Pro Linux 实战排障与多传感器开发手册

本手册基于 **Ubuntu 26.04.1 LTS (`resolute`) / kernel `7.0.0-56-generic x86_64`** 真机实测编写（完整原始探测数据见 [`drivers/linux/HARDWARE_PROBE.md`](../drivers/linux/HARDWARE_PROBE.md)），覆盖 Linux 环境下“识别不到相机”的底层排障、五大传感器模态实操配方以及 `AstraProCamera` Python SDK 集成范例。

---

## 1. Linux 下“找不到相机”：硬件枚举、权限与崩溃排查

当 `orbbec-pro doctor` 或程序报错时，建议按以下顺序从物理层到运行时逐层排查。

### 1.1 USB 供电预算与电压跌落（`error -32` / `error -71`）

Orbbec Astra Pro 内部通过一颗无外接电源的 **Genesys Logic USB 2.0 Hub (`05e3:0608`, `MaxPower 100mA`)** 同时挂载两颗高功耗设备：
- `2bc5:0501`（RGB UVC 相机）：`MaxPower = 500 mA`
- `2bc5:0403`（MX400 深度/IR + 双麦）：`MaxPower = 500 mA`

两者合计申请 **1000 mA**。如果插入供电能力较弱的前置机箱接口、细长延长线或无源 Hub，就会发生电压跌落与 USB 2.0 高速 Chirp 握手失败。

**真实 `dmesg` 故障现象（端口 `1-5.2`）**：
1. `05e3:0608` 与 `2bc5:0501` 成功协商为 high-speed (480 Mbps)；
2. `2bc5:0403` 异常跌落为 **`new full-speed USB device`** (12 Mbps)，连续 4 次报 **`device descriptor read/64, error -32`** (`-EPIPE` 控制管道 STALL)；
3. 内核触发 `attempt power cycle` 后报 **`device not accepting address ..., error -71`** (`-EPROTO` 协议错误)，最终日志输出 **`unable to enumerate USB device`**。

**解决办法**：
- 将相机直插**主板后置原生 USB 2.0/3.0 端口**（如实测正常的 `1-4` 口，两子设备均稳定运行在 `480M` high-speed），或使用**带独立电源的有源 USB Hub**。
- 确保 udev 规则强制设置了 `power/control="on"`，防止 Linux USB runtime autosuspend 在空闲时切断 `2bc5:*` 供电。

### 1.2 缺失 udev 规则与非 Seat / SSH 无头会话权限

在无图形界面、没有活跃 `systemd-logind` 本地 seat 的 **SSH / 无头服务器**上，仅靠 `TAG+="uaccess"` **不会**自动给当前用户分配 ACL 访问权限。

本项目提供的 [`drivers/linux/99-orbbec-pro.rules`](../drivers/linux/99-orbbec-pro.rules) 通过以下策略彻底解决：
- 排序位于 `73-seat-late.rules` 之后，为 `idVendor=="2bc5"` 的 USB、V4L2 与 ALSA 节点统一赋予 **`MODE="0666"`**（叠加 `GROUP="plugdev/video/audio"` 与 `TAG+="uaccess"`），SSH 普通用户无需重登即可立即读写；
- 设置 `ATTR{power/control}="on"` 禁用 USB 自动挂起；
- 创建稳定的 V4L2 符号链接 `/dev/orbbec-rgb-0 -> video0`（采集流）、`/dev/orbbec-rgb-1 -> video1`（元数据流），不受热插拔顺序变化影响；
- 不会触碰系统其他声卡（如 `controlC0`、`pcmC0*` 保持 `0660 root:audio`）。

一键安装（幂等）：
```bash
./drivers/linux/install_drivers.sh
```

验证关键节点：
```bash
lsusb -t
ls -l /dev/orbbec-rgb-* /dev/snd/pcmC*D0c
uv run orbbec-pro doctor
```

### 1.3 为什么 `2bc5:0403` Interface 0 显示 `Driver=[none]`？（正常且必需！）

执行 `lsusb -t` 时通常会看到：
```text
├── Port 002 (1-4.2): Dev 016 — 2bc5:0403 ORBBEC ASTRA Pro (480M)
    ├── If 0: Class 255 (Vendor Specific) — Driver=[none]   <-- 这是完全正常的！
    ├── If 1: Class 1   (Audio Control)   — Driver=snd-usb-audio
    └── If 2: Class 1   (Audio Streaming) — Driver=snd-usb-audio
```

`If 0` 是 Vendor Specific (`0xFF`) 类设备，包含 MX400/PS1080 3D 结构光 ASIC 的 **Bulk IN `0x81` / `0x82` (512 B)** 数据端点。Linux 内核**刻意不绑定任何内核驱动**，由用户态 `libusb`（通过 OpenNI2 的 `liborbbec.so`）直接接管 `/dev/bus/usb/BBB/DDD`。如果这里显示被其他驱动抢占，反而会导致 `LIBUSB_ERROR_BUSY` (`0x1016`) 或权限错误。

### 1.4 glibc 2.40+ 下 `oniShutdown()` 引发 `dlclose` 崩溃的规避

在 Ubuntu 24.10 / 26.04 等搭载 **glibc 2.40+** 的现代 Linux 发行版上，官方预编译的 `orbbec/OpenNI_SDK v2.3.0.86` 的 `libOpenNI2.so` 在调用 `oniShutdown()` 时会因 `dlclose` 线程局部存储/析构顺序问题触发段错误（Segfault）。

**本项目的缓解方案**：
- 在 [`src/orbbec_pro/openni2_bindings.py`](../src/orbbec_pro/openni2_bindings.py) 与 `AstraProCamera.stop()` 中，严格执行 `uvc.stop()` → `ir_stream.destroy()` → `depth_stream.destroy()` → 恢复激光/APC ON → `device.close()`，**绝不调用 `oniShutdown()`**；
- 这确保了重复启停相机、pytest 多用例回归与 FastAPI 服务优雅退出均稳定无崩溃。

> **注意**：如果你在自己的 C/C++ 或独立 ctypes 脚本中直接调用 `libOpenNI2.so`，同样请避免调用 `oniShutdown()`。

### 1.5 USB 2.0 共享带宽拥塞防范

`2bc5:0501`（RGB）和 `2bc5:0403`（Depth/IR + Audio）共享同一条 USB 2.0 High-Speed 总线（480 Mbps 理论值）。如果 RGB 以未压缩 `YUYV` 跑高帧率，会挤占深度流带宽造成丢帧或超时。
- `OrbbecUVCCamera` 在 Linux 上会**先设置 `FOURCC = MJPG` 与 `BUFFERSIZE = 1`**，再设置分辨率与帧率，使 `1280×720 @ 30fps` 与 `640×480 @ 30fps` 都能与 Depth 流稳定并发。

### 1.6 一分钟排障清单

```bash
# 1. 检查是否被系统枚举在 480M High-Speed（绝不能是 12M）
lsusb -t | grep -A 8 -E '0608|2bc5'

# 2. 检查内核是否有 -32 / -71 / power cycle 报错
sudo dmesg | grep -iE '2bc5|astra|orbbec|error -32|error -71' | tail -n 30

# 3. 检查 OpenNI2 动态库依赖是否齐全（libusb-1.0-0, libudev1）
ldd .cache/openni2/linux-$(uname -m)/libOpenNI2.so
ldd .cache/openni2/linux-$(uname -m)/OpenNI2/Drivers/liborbbec.so

# 4. 运行内置综合诊断
uv run orbbec-pro doctor --no-open   # 先不打开设备检查环境与权限
uv run orbbec-pro doctor             # 完整打开物理设备并输出遥测
```

---

## 2. 五大传感器模态详解与实操配方

### 2.1 720p UVC 彩色 RGB（`2bc5:0501`）与 V4L2 寄存器调优

**设备节点**：`/dev/orbbec-rgb-0`（视频采集），`/dev/orbbec-rgb-1`（UVC Payload Header 元数据 `UVCH`，不可用于取图）。

**实测支持格式与帧率（`v4l2-ctl --list-formats-ext`）**：

| 像素格式 | 分辨率 | 支持帧率 (FPS) | 建议场景 |
| --- | --- | --- | --- |
| **`MJPG`**（压缩，推荐） | `1280×720`, `640×480`, `352×288`, `320×240`, `176×144`, `160×120` | `30`, `15` | 所有 RGB-D 并发场景（节省 USB 带宽） |
| `YUYV` (4:2:2) | `1280×720` | `10`, `5` | 仅独立无深度需求的高色度采集 |
| `YUYV` (4:2:2) | `640×480` 及以下 | `30`, `15` | 低分辨率无损色度分析 |

**常用 V4L2 寄存器控制表与调优命令**：

| 控制名 (`v4l2-ctl`) | 范围 / 枚举 | 默认值 | 调优建议 |
| --- | --- | --- | --- |
| `power_line_frequency` | `0=Off, 1=50Hz, 2=60Hz` | `1` (`50 Hz`) | 中国/欧洲室内保持 `1`（消除工频闪烁），北美改为 `2` |
| `white_balance_automatic` | `0..1` | `1` | 多帧色彩一致性测量时置 `0` 并固定色温 |
| `white_balance_temperature` | `2800..6500` | `4600` | 仅当 `white_balance_automatic=0` 时生效 |
| `brightness` / `contrast` | `-64..64` / `0..95` | `0` / `32` | 逆光或弱光场景微调 |
| `saturation` / `hue` | `0..128` / `-2000..2000` | `110` / `0` | 肤色或色标检测校准 |
| `gamma` / `sharpness` | `100..300` / `1..7` | `100` / `2` | 提高特征点检测锐度可适当调高 `sharpness` |
| `backlight_compensation` | `0..3` | `1` | 强背光人脸防伪/姿态识别可调至 `2` 或 `3`（实测 `1280×720` 暗光遍历 `0..3` 帧率仍被 AE 锁在 `15.06–16.06 FPS`） |

> **Sonix `SN9C29x` 私有 XU 警告**：`/dev/orbbec-rgb-0` 底层桥片暴露了 `UnitID=3` 私有扩展单元（GUID `{28f03370-6311-4a2e-ba2c-6890eb334016}`, `Sel 1..5`），其中 **`Sel 3` 疑似 SPI Serial Flash**。严禁向该扩展单元盲写指令以免变砖（完整只读逆向表见 [`docs/HARDWARE_LIMITS_BENCHMARK.md §9`](HARDWARE_LIMITS_BENCHMARK.md#9-松翰-sonix-sn9c29x-uvc-私有扩展单元unitid3只读逆向图谱与-720p-ae-行为)）。

```bash
# 查看当前全部 V4L2 控件
v4l2-ctl -d /dev/orbbec-rgb-0 --list-ctrls

# 示例：关闭自动白平衡并锁定 5000K 色温、50Hz 抗频闪
v4l2-ctl -d /dev/orbbec-rgb-0 --set-ctrl=power_line_frequency=1,white_balance_automatic=0,white_balance_temperature=5000
```

### 2.2 `0.1 mm` (`100um`) vs `1 mm` (`1mm`) 度量深度（`2bc5:0403`）

| 深度模式 | OpenNI2 像素格式 | 原始值单位 | 有效量化上限 (`uint16`) | 适用场景 |
| --- | --- | --- | --- | --- |
| **`DepthPrecision.UM_100` (`"100um"`)** | `ONI_PIXEL_FORMAT_DEPTH_100_UM (101)` | `0.1 mm` | `~6.55 m` (`65535 × 0.1 mm`) | **3D 人脸活体防伪、鼻尖隆起微距测量、精密桌面点云建模** |
| **`DepthPrecision.MM_1` (`"1mm"`)** | `ONI_PIXEL_FORMAT_DEPTH_1_MM (100)` | `1.0 mm` | `~65.5 m`（受硬件光学量程约束） | **远距人体骨骼追踪、室内导航避障、通用 SLAM** |

> 注意：`S2D_TABLE (0x10801112)` 实测揭示 `100µm` 硬件硬量程为 **`321.7 – 6489.1 mm`**（超过 `6.49 m` 会发生 `uint16` 溢出，须切至 `1mm` 模式以覆盖 **`321.0 – 9851.0 mm`**）。且 `OBCameraParams` EEPROM 在 MX400 上未烧录，精确 D2C 配准请使用寄存器实测基线 **`DCRCDIS = 26.3 mm`** 叠加双目标定（完整数据见 [`docs/HARDWARE_LIMITS_BENCHMARK.md`](HARDWARE_LIMITS_BENCHMARK.md)）。真机还验证 **`1280×1024 @ 7.35 FPS` `100µm`** 为真高横向细节模式（较 `2×` 上采样 VGA 提升 **`3.074×`** 拉普拉斯能量），适合静态精密三维扫描。
>
> **芯片内建边缘飞点与闪烁滤波实测调优**：`SOFTWARE_FILTER (0x2080FF43)` 可写 `0..2`——保持默认 **`2`** 可较 `0` 档削减 **`-22.93%`（`-425.25 px/帧`）** 边缘飞点；`HOLE_FILTER (0x10801004)` 关至 **`0`** 可削减 **`-14.9%`** 空洞边缘时域闪烁（详见 [白皮书 §7](HARDWARE_LIMITS_BENCHMARK.md#7-芯片内建-software_filter-0x2080ff43-与-hole_filter-0x10801004-边缘飞点审计)）。

```bash
# 导出 0.1mm 亚毫米精度二进制 PLY 点云与等轴测预览
uv run orbbec-pro pointcloud --precision 100um --out output/detail.ply --preview output/detail_3d.png

# 导出 1mm 精度点云（隔像素降采样 stride=2，适合快速传输）
uv run orbbec-pro pointcloud --precision 1mm --stride 2 --out output/room.ply
```

### 2.3 主动 850nm 红外分辨率矩阵与散斑分析（如何让红外画面更细腻、消除颗粒感）

Astra Pro 的红外投射器通过衍射光学元件（DOE）向场景投射高密度 **850 nm** 伪随机散斑图案。OpenNI2 以 `ONI_PIXEL_FORMAT_GRAY16 (203)` 返回 16 位数组（Astra Pro 实际有效位宽为 **10-bit**，峰值约 `1022`）。

真机（`2bc5:0403`, FW `5.8.22`）实测共枚举并验证 **21 种硬件 IR 模式**；以下为核心常用档位：

| IR 硬件分辨率与帧率 | 像素量（相对 `640×480`） | 宽高比 | 与 `640×480@30` Depth + MJPG RGB 并发 | 推荐用途 |
| --- | ---: | :---: | :---: | --- |
| **`1280×1024 @ 30 FPS`** | **1.31 MP (`4.27×`)** | `5:4` (SXGA) | 🔒 **触发共享 CMOS 锁频至 `7.35 FPS`**（与 Depth 同开时共享 CMOS 7.35 FPS；单开 IR 或 640×480 为 30 FPS） | Web Studio 默认超清红外、主动散斑滤除精检（详见 [白皮书 §2.3](HARDWARE_LIMITS_BENCHMARK.md#23-三大关键底层架构发现)） |
| **`1280×960 @ 30 FPS`** | 1.23 MP (`4.00×`) | `4:3` | ⚠️ 共享单色 CMOS 读出模式 | 与 `640×480` 深度图 4:3 视野严格匹配 |
| `1280×720 @ 30 FPS` | 0.92 MP (`3.00×`) | `16:9` | ⚠️ 共享单色 CMOS 读出模式 | 与 `1280×720` RGB 宽屏视角构图对齐 |
| **`640×480 @ 30 FPS`** | 0.31 MP (`1.00×`) | `4:3` | ✅ **实测 `29.72 FPS` 满血零饱和**（`24.51 MB/s`） | **动态具身机器人 / 实时避障 / 玻璃防撞黄金配置** |
| `320×240 @ 60 FPS` | 0.08 MP (`0.25×`) | `4:3` | ✅ 并发 | 高速运动监测与极低算力占用 |

> **颗粒感来源诊断**：画面“颗粒粗”通常来自两层叠加——① `640×480` 像素合并/降采样带来的粗糙空间采样；② `8×8` 分块 CLAHE 过度放大暗部噪点及 2–4px DOE 主动散斑。

- **实测散斑特征**（[`docs/assets/ir_report.json`](assets/ir_report.json)）：`mean=145.409`, `std=139.694`, `speckle_contrast (std/mean) = 0.9607`, `laplacian_energy = 223803.917`。
- **三模式 16-bit 信号处理管线（`enhance_ir_frame()` & Web Studio `IR Filter`）**：
  - **`soft`（推荐日常观感）**：采用 16-bit 多帧时域 EMA 降噪 + 平滑 `gamma=0.72` 色调映射 + JPEG Q88，消除生硬的 `8×8` CLAHE 分块颗粒放大；
  - **`despeckle`（开激光平滑夜视）**：在 **`1280×1024`** 原生像素上依次执行**中值脉冲抑制 + 保边双边滤波 + 16-bit 时域 EMA**，**在保持 3D 激光器持续开启、深度流不断流的前提下**剥离 2–4px DOE 散斑点，输出干净平滑的 850nm 单色夜视画面；
  - **`speckle`（光学散斑检查）**：保留 `normalize_ir_u8(ir_frame, clahe=True)` 高对比度分块拉伸，专用于检查 DOE 散斑清晰度与镜头对焦。

### 2.4 被动 850nm NIR 夜视模式（关闭散斑 / MX400 看门狗抑制与双路径调优）

在 **FW `5.8.22` (MX400 / RD108C-009)** 上，如果仅调用 `OBEXTENSION_ID_LASER_EN (15) = 0`，固件内部的 **APC（Automatic Power Control）** 会在约 **`~130 ms`**（FW `5.8.22` 实测）内自动重新点亮激光器，导致你以为关了灯却依然拍到满屏散斑。

`AstraProCamera.set_laser(False)` 与 `capture_active_vs_passive_ir()` 的三重抑制机制：
1. **同步关闭 APC**：写入 `XN_MODULE_PROPERTY_APC_ENABLED (0x1080FF91) = 0`；
2. **关闭激光使能**：写入 `OBEXTENSION_ID_LASER_EN (15) = 0`；
3. **稳定期看门狗抑制**：在 `capture_active_vs_passive_ir()` 丢弃过渡帧期间（至少 `settle_frames` 帧且 `>= 150 ms`），每 2 帧重申一次 `OBEXTENSION_ID_LASER_EN = 0`，读取完成后在 `finally:` 块中**自动恢复 APC 与激光器**，防止后续深度流失效。

#### ⚠️ 关键硬件警告：`IR_GAIN <= 127` 7-Bit CMOS PGA 致盲悬崖与管线延迟（`v0.3.0`）

1. **严禁将 `OBEXTENSION_ID_IR_GAIN (11)` 设为 `> 127`（如 `192`）**：底层映射到 **7-bit CMOS 模拟 PGA 寄存器**。写入 `192` **不会报错**，反而发生寄存器回绕致盲红外画面（`ir_mean = 0.00–0.79`，深度有效率暴跌至 **`1.49%–6.86%`**）！所有 HDR 扫描与手动调优必须严格夹紧在 **`<= 127`**。
2. **VSYNC 双缓冲锁存与最优三档 HDR**：`IR_GAIN` / `IR_EXP` 在下一帧 VSYNC 边界才真正锁存，切换后务必丢弃 **`settle_frames >= 3..4`** 帧；安全三档 **`(48, 350) + (96, 1049) + (96, 3800)`** 可净增 **`+16,240` 个有效像素（`+5.29 pp`，`-12.20%` 空洞）**。
3. **指令→光子真实延迟与多机 TDM 上限**：USB 控制写仅 `0.42–0.64 ms`，但激光熄灭需 **`60.57–66.87 ms`**（正常周期；看门狗 **`~130 ms`** 自动复燃），散斑恢复严格需 **`66.26–68.69 ms`（均值 `67.434 ms` = `2.0` 帧）**。因此双机重叠视场软件 TDM 上限仅为 **`2.951 Hz/cam`**（`338.9 ms` 周期）；`30 Hz` 动态多机必须采用非重叠视场布局（详见 [白皮书 §5–§6](HARDWARE_LIMITS_BENCHMARK.md#5-指令光子端到端真实管线延迟glass-to-memory-latency与多机激光-tdm-频闪天花板)）。

#### 消除颗粒感双路径实战配方

| 场景目标 | 推荐硬件与管线组合 | 关键参数与取舍 |
| --- | --- | --- |
| **路径 A：Laser ON 平滑夜视（3D 深度不中断）** | `IR Res: 1280×1024@30` `(与 Depth 同开时共享 CMOS 7.35 FPS；单开 IR 或 640×480 为 30 FPS)` + **`IR Filter: despeckle`** | 依靠 `4.27×` 原生像素 + 中值/双边/16-bit 时域 EMA 滤除 2–4px 散斑；保持 `ir_gain` 默认 (`96`) 防噪点放大，3D 点云与夜视画面可同步运行 |
| **路径 B：Laser OFF 纯净被动 NIR（极限画质）** | `IR Res: 1280×1024@30` `(与 Depth 同开时共享 CMOS 7.35 FPS；单开 IR 或 640×480 为 30 FPS)` + `set_laser(False)`（APC 抑制）+ **`IR Filter: soft`** | 物理关闭散斑（拉普拉斯高频能量骤降 **`4655.5x`**）；**优先调高 `ir_exposure`（默认 `1049`）** 提亮暗室，尽量压低 `ir_gain` 以抑制底噪；此时深度测距暂停 |

实测一键对比命令：
```bash
uv run orbbec-pro laser-ir-compare --out-dir output
```
输出 `ir_active_speckle.png`、`ir_passive_nir.png`、`ir_laser_comparison.png` 与 `ir_report.json`（实测高频能量下降 **`4655.5x`**）。

### 2.5 双麦 16 kHz ALSA 采集与 GCC-PHAT 声源定位（DOA）

- **声卡标识**：`card 1: Pro [ASTRA Pro]` → ALSA 设备 **`hw:Pro,0`**
- **音频规格**：`S16_LE`（16-bit 有符号小端 PCM），`2 channels (FL, FR)`，`16000 Hz`，Isochronous IN `0x83` (`192 B` / `1000 us`)
- **⚠️ 默认增益提醒**：出厂/开机默认 `Mic Capture Volume` 为 **`0,0` (`0.00 dB`)**！远场语音或安静房间务必先提升增益（范围 `0..120`，每步 `0.5 dB`，最高 **`60.0 dB`**）。

```bash
# 查看声卡参数与当前增益
amixer -c Pro contents

# 提升双麦增益至 +24 dB（step=48）并解除静音
amixer -c Pro sset Mic 48 unmute

# 无 root 录制 2 秒原始双声道 PCM
arecord -D hw:Pro,0 -f S16_LE -c 2 -r 16000 -d 2 /tmp/orbbec_mic_test.wav

# 直接运行内置 GCC-PHAT 声源定位并保存录音
uv run orbbec-pro audio-doa --duration 2.0 --gain-db 24.0 --save-wav output/doa.wav
```

**实测参考数据**（无 root `minorli`）：
- `arecord`：`32000 frames (2.000 s)`，CH0(FL) `peak=-30.79 dBFS / rms=-43.66 dBFS`，CH1(FR) `peak=-33.62 dBFS / rms=-45.52 dBFS`；
- `GCC-PHAT` 符号约定：`CH0 = 左麦`, `CH1 = 右麦`，`tdoa_us = (t_left - t_right) × 1e6`。**正值角度 (`+deg`) 表示声音先到达右麦（声源位于右侧）**，负值表示左侧，双麦间距默认 `mic_spacing_m = 0.056 m`。
- **`37.04 MB/s` 满载 USB 并发实测（`v0.3.0`）**：在 `Depth 640×480@29.68 + IR 640×480@29.60 + RGB MJPG@15.04` 并发下，ALSA 保持 **`0` overrun、`0` 零值丢包**，`1 kHz` SOF 谐波峰值 `-71.94 dBFS`（无明显电源啸叫，判决 `PASS_ZERO_DROPOUTS_AND_NO_1KHZ_SOF_WHINE`，见 [白皮书 §10](HARDWARE_LIMITS_BENCHMARK.md#10-3704-mbs-满载-usb-20-下的双麦-alsa-串扰丢包与-1-khz-sof-电源谐波审计)）。

### 2.6 Web 4-Tab 工作台与 `systemd` 常驻守护进程部署（SSH 服务器）

在无头 Linux/SSH 服务器上长期运行 WebGL 3D Studio，建议通过 `systemd` 托管 `orbbec-pro studio`。`v0.3.3` 提供 **8 大生产引擎 + 18 个 CLI 子命令**，统一接入 **100% 本地离线 GPU WebGL 4-Tab 工业级工作台**：`3D Studio` | `Embodied Robotics` | `Optical Physics` | `Silicon Limits`（完整说明与 CLI 安全用法见 [`docs/EMBODIED_APPLICATIONS.md`](EMBODIED_APPLICATIONS.md)）。

#### Studio 界面关键功能与调优指南（`v0.3.3` 架构升级）
- **100% 本地离线 GPU WebGL Three.js 引擎**：内嵌 `three@0.165.0` 与修复裸模块导入的 `OrbitControls.js`（`src/orbbec_pro/static/vendor/`），零外网 CDN 依赖、局域网 `<5 ms` 加载并真正激活浏览器硬件 WebGL 点云渲染 + 预分配显存缓冲。
- **默认 `1280×1024` 超清红外 (`JPEG Q92`) + 高速采集自动 `30 FPS` 瞬时切频**：启动默认直开 **`1280×1024 SXGA (1.31MP, JPEG Q92)`** 呈现 `4.27×` 细腻红外画质（与 Depth 同开时共享 CMOS 时钟 `7.35 FPS`）；在微振仪、安全围栏、多帧网格与 HDR 采集期间**自动临时切至 `30 FPS` 满速采样，采完无感恢复 `1280×1024` 超清红外**；也可手动切至 `640×480@30` 跑满 **`29.72 FPS`** 同步流。`IR Filter` 提供 **`soft`**、**`despeckle`** 与 **`speckle`** 三模式实时切换。
- **后台零空转节能架构**：UVC 空闲 `grab-only` 免解码、单通道灰度红外直编、后台线程 JSON 序列化与页面隐藏自动休眠，CPU 占用降低 **`>60%`**。
- **出厂 `DCRCDIS = -26.3 mm` 硬件双目基线自动读取** 与 **`1280×1024` 5:4 中心裁剪跨分辨率像素对齐**。
- **`EN·中 / EN / 中文` 三态专业界面 + 悬停百科卡片（`#pro-tooltip`）+ 内置词典抽屉（`📖 词典`）**：默认 `EN·中` 保留标准英文术语并给出简明中文说明；鼠标悬停任意参数/按钮即可查看物理本质与本机调参范围，点击 `📖 词典` 支持即时搜索（完整离线版见 [`docs/TERMINOLOGY_GUIDE.md`](TERMINOLOGY_GUIDE.md)）。
- **`Density: 1x Full (~285k pts) / 2x / 3x` 点云密度热切换**：远程带宽受限或低配浏览器选 `2x` / `3x`；局域网桌面 GPU 选 `1x Full` 呈现最高约 285k–307k 个亚毫米级点。
- **`Denoise` 保边多帧时域降噪（Temporal EMA）**：三角测距的深度噪声随距离呈平方放大（$\sigma_z \propto Z^2$），叠加 850nm DOE 散斑量化起伏会使单帧远距墙面出现颗粒闪烁。开启 `Denoise` 对静止区域进行多帧指数滑动平均，遇到深度突变（边缘/运动目标）时自动断开历史混合，兼顾平滑度与锐利轮廓。
- **`Color: Auto (Dark Night-Vision)` 全黑自动夜视热力着色**：关灯或弱光环境下 RGB 画面不可见时，自动切换为 Turbo 深度热力着色维持 3D 视感。
- **OpenNI2 `MIRRORING=0` 对齐保障**：后端显式禁用深度流默认镜像，确保彩色贴图与深度几何 1:1 对齐。
- **双击全屏实时放大模态框（`#zoom-modal`）与声源雷达 `Auto` 追踪**：双击任意 4 路副视窗或实验快照卡片进入毛玻璃全屏放大视图（快捷键 `1-4` 直达、`← →` 切换、`ESC` 退出）；双麦 GCC-PHAT 罗盘可开启 `Auto` 连续追踪模式。

#### `systemd` 常驻服务配置（`/etc/systemd/system/orbbec-studio.service`）

请按实际用户名与仓库绝对路径调整 `User`、`WorkingDirectory` 及 `ExecStart`（以下以 `minorli` 与 `/home/minorli/orbbec` 为例）：

```ini
[Unit]
Description=Orbbec Astra Pro 3D WebGL Studio
After=network-online.target sound.target
Wants=network-online.target

[Service]
Type=simple
User=minorli
Group=video
SupplementaryGroups=audio plugdev
WorkingDirectory=/home/minorli/orbbec
Environment=PYTHONUNBUFFERED=1
ExecStart=/home/minorli/.local/bin/uv run orbbec-pro studio --host 0.0.0.0 --port 8765
Restart=on-failure
RestartSec=3
KillSignal=SIGINT
TimeoutStopSec=10

[Install]
WantedBy=multi-user.target
```

> **提示**：请使用 `which uv` 确认 `uv` 的真实路径（若为 `/usr/local/bin/uv` 或虚拟环境 `.venv/bin/orbbec-pro`，同步替换 `ExecStart`）。`KillSignal=SIGINT` 可让 uvicorn 优雅释放 USB 与 V4L2 句柄。

常用启停与日志命令：
```bash
# 重载配置、启用开机自启并立即启动
sudo systemctl daemon-reload
sudo systemctl enable --now orbbec-studio.service

# 查看运行状态与实时日志
sudo systemctl status orbbec-studio.service
journalctl -u orbbec-studio.service -f -n 50

# 重启 / 停止服务（例如释放相机给 CLI 脚本使用）
sudo systemctl restart orbbec-studio.service
sudo systemctl stop orbbec-studio.service
```

---

## 3. Python SDK (`AstraProCamera`) 集成范例

以下范例均使用 `orbbec_pro` 真实导出 API，可直接用于自定义机器人、门禁防伪或科研管线。

### 3.1 同步 RGB-D 采集、点云导出与设备遥测

```python
from orbbec_pro.hal import AstraProCamera
from orbbec_pro.pointcloud import (
    align_rgb_to_depth,
    colorize_depth,
    depth_to_pointcloud,
    export_ply,
)
from orbbec_pro.types import DepthPrecision

with AstraProCamera(
    width=640,
    height=480,
    fps=30,
    rgb_width=640,
    rgb_height=480,
    precision=DepthPrecision.UM_100,
    enable_depth=True,
    enable_rgb=True,
) as cam:
    tel = cam.get_telemetry()
    print(f"Device: {tel.vendor} {tel.name} | SN={tel.serial_number} | FW={tel.firmware_version}")
    print(f"RGB={tel.rgb_device_path} | Audio={tel.audio_alsa_device} | Laser={tel.laser_enabled}")

    # 丢弃少量预热帧以稳定曝光
    for _ in range(8):
        bundle = cam.read_synced(timeout_ms=1500)

    print(f"Center valid ratio={bundle.depth.valid_ratio:.2%}, skew={bundle.rgb_depth_skew_ms:.2f} ms")

    pc = depth_to_pointcloud(bundle.depth, rgb=bundle.rgb, stride=1)
    export_ply(pc, "output/robot_scene.ply", binary=True)
    aligned_bgr = align_rgb_to_depth(bundle.depth, bundle.rgb)
    depth_vis_bgr = colorize_depth(bundle.depth, min_mm=400.0, max_mm=4000.0)
```

### 3.2 动态切换 `100um` ↔ `1mm` 精度与 V4L2 寄存器调优

```python
from orbbec_pro.hal import AstraProCamera
from orbbec_pro.types import DepthPrecision

with AstraProCamera(precision=DepthPrecision.UM_100) as cam:
    # 动态调节 UVC RGB 的 V4L2 参数（Linux）
    if cam.uvc_camera is not None:
        ctrls = cam.uvc_camera.get_v4l2_controls()
        print("Current V4L2 controls:", ctrls)
        cam.uvc_camera.set_v4l2_control("power_line_frequency", 1)  # 50 Hz
        cam.uvc_camera.set_v4l2_control("sharpness", 4)

    # 运行中无缝切换到 1mm 模式（自动排空过渡帧）
    cam.set_precision(DepthPrecision.MM_1)
    far_bundle = cam.read_synced()
    print("Switched precision:", far_bundle.depth.precision.value)
```

### 3.3 主动激光散斑 vs 被动 850nm NIR 对比采集

```python
import cv2
import numpy as np
from orbbec_pro.hal import AstraProCamera
from orbbec_pro.pointcloud import normalize_ir_u8

with AstraProCamera(enable_depth=False, enable_rgb=False, enable_ir=True) as cam:
    active_ir, passive_ir = cam.capture_active_vs_passive_ir(settle_frames=8)

    for tag, frame in (("ACTIVE", active_ir), ("PASSIVE", passive_ir)):
        arr = frame.ir_u16.astype(np.float64)
        contrast = arr.std() / max(arr.mean(), 1e-6)
        lap_e = float(np.mean(cv2.Laplacian(arr, cv2.CV_64F) ** 2))
        print(f"{tag:7s} | laser={frame.laser_enabled} | contrast={contrast:.4f} | lapE={lap_e:.2f}")

    cv2.imwrite("output/ir_act.png", normalize_ir_u8(active_ir, clahe=True))
    cv2.imwrite("output/ir_pas.png", normalize_ir_u8(passive_ir, clahe=True))
```

> **提示（v0.1.4 / v0.3.3）**：在支持原生 SXGA 的设备上，可通过 `cam.set_ir_resolution()` 切换至 **`1280×1024 @ 30 FPS`** `(与 Depth 同开时共享 CMOS 7.35 FPS；单开 IR 或 640×480 为 30 FPS)`，并配合 `orbbec_pro.pointcloud.enhance_ir_frame()` 在 `"soft"`（`gamma=0.72` + 时域 EMA）、`"despeckle"`（开激光散斑滤除平滑夜视）与 `"speckle"`（CLAHE 高对比度散斑）三模式间切换。

### 3.4 双麦录音与 GCC-PHAT 声源定位（DOA）

```python
from orbbec_pro.audio_array import (
    capture_audio_chunk,
    discover_astra_audio_device,
    estimate_sound_doa,
    set_mic_gain_db,
)

dev = discover_astra_audio_device()  # Linux -> "hw:Pro,0"
print("Mic array:", dev)
set_mic_gain_db(gain_db=24.0, card="Pro")

chunk = capture_audio_chunk(duration_sec=1.5, device=dev, sample_rate=16000)
doa = estimate_sound_doa(chunk, mic_spacing_m=0.056, speed_of_sound=343.0)
print(
    f"Azimuth={doa.azimuth_deg:+.1f} deg | TDOA={doa.tdoa_us:+.1f} us | "
    f"conf={doa.confidence:.2f} | freq={doa.dominant_freq_hz:.1f} Hz"
)
```

### 3.5 5 维 3D 人脸活体防伪与 3D 人体骨骼手势追踪

```python
import cv2
from orbbec_pro.hal import AstraProCamera
from orbbec_pro.perception_3d import BodyGestureTracker3D, FaceLivenessEngine3D, OneEuroFilter3D
from orbbec_pro.types import DepthPrecision

# 1) 3D 人脸活体防伪（推荐使用 100um 亚毫米精度）
with AstraProCamera(precision=DepthPrecision.UM_100) as cam, FaceLivenessEngine3D() as liveness:
    bundle = cam.read_synced()
    verdict = liveness.evaluate(bundle)
    print(
        f"Live={verdict.is_live_3d_face} conf={verdict.confidence:.2f} "
        f"relief={verdict.nose_to_cheek_relief_mm}mm plane_rms={verdict.plane_fit_rms_residual_mm}mm "
        f"reasons={verdict.reject_reasons}"
    )
    cv2.imwrite("output/face_check.png", liveness.annotate(bundle, verdict))

# 2) 3D 人体骨骼、人体工学角度与手势追踪（推荐 1mm 精度 + OneEuroFilter3D 平滑）
wrist_filter = OneEuroFilter3D(min_cutoff=1.2, beta=0.015, d_cutoff=1.0)
with AstraProCamera(precision=DepthPrecision.MM_1) as cam, BodyGestureTracker3D() as tracker:
    for _ in range(10):
        bundle = cam.read_synced()
        pose = tracker.process(bundle)
        if "right_wrist" in pose.joints and pose.joints["right_wrist"].depth_valid:
            j = pose.joints["right_wrist"]
            sx, sy, sz = wrist_filter.filter_ns((j.x_mm, j.y_mm, j.z_mm), pose.timestamp_ns)
            print(f"Right wrist smoothed (mm): ({sx:.1f}, {sy:.1f}, {sz:.1f}) | gestures={pose.active_gestures}")
```

---

## 4. 相关参考文档

- 项目主页与架构概览：[`README.md`](../README.md)
- 芯片底层寄存器、物理极限与具身选型白皮书（v2 `v0.3.0`）：[`docs/HARDWARE_LIMITS_BENCHMARK.md`](HARDWARE_LIMITS_BENCHMARK.md)
- 具身智能、工业安全质检与八大高阶光学应用指南（`v0.3.3`）：[`docs/EMBODIED_APPLICATIONS.md`](EMBODIED_APPLICATIONS.md)
- 3D 结构光、红外光学、具身智能、硅片极限与工业安全质检术语全解词典（50 项）：[`docs/TERMINOLOGY_GUIDE.md`](TERMINOLOGY_GUIDE.md)
- 版本变更日志：[`CHANGELOG.md`](../CHANGELOG.md)
- Linux 完整探测记录与描述符清单：[`drivers/linux/HARDWARE_PROBE.md`](../drivers/linux/HARDWARE_PROBE.md)
- macOS 跨平台移植与补丁说明：[`drivers/macos/MACOS_ARCHITECTURE.md`](../drivers/macos/MACOS_ARCHITECTURE.md)
