# Changelog

本项目遵循“代码与文档同步演进”的工程约定（Documentation-First Engineering Policy）：每次功能迭代、Bug 修复或硬件调优均同步更新本文件、`README.md` 及对应 `docs/` 手册。

版本号采用 [Semantic Versioning](https://semver.org/)。

---

## [v0.3.4] — 2026-12-30

### Added
- **Intel Hackintosh (`x86_64` 黑苹果 OpenCore / Clover) 一站式部署与排障指南**：在 [`drivers/macos/MACOS_ARCHITECTURE.md`](drivers/macos/MACOS_ARCHITECTURE.md) 新增 **§6**，覆盖 5 步极速上手命令（含为何 Intel macOS 必须 `--python 3.12`）、`USBMap.kext` / `UTBMap.kext` 15 端口限制下的 `HSxx` 伴生端口硬件大坑与 `ioreg` 排查、TCC Camera/Microphone 授权指引以及 `libPS1080.dylib` 寄存器自动回退对照表。
- **macOS 原生 `orbbec-pro doctor` 硬件扫描与黑苹果提示**：原生递归解析 `SPUSBDataType`（识别 `05e3:0608` Hub 及 `2bc5:0403` / `2bc5:0501`）与 `SPCameraDataType`，当未检测到 USB 设备时主动提示检查 OpenCore `USBMap.kext` 的 `HSxx` 伴生端口映射与供电。

### Changed
- **Intel macOS / Hackintosh (`x86_64`) PyPI 二进制轮子兼容锁定**：在 [`pyproject.toml`](pyproject.toml) 中针对 macOS `x86_64` 锁定 `mediapipe<=0.10.21`（Google 停止发布后续 `macosx_x86_64` 轮子，支持 Python 3.9–3.12）与 `opencv-python-headless<=4.10.0.84`（兼容 macOS 11–15），并在 `sys_platform == "darwin"` 时启用 `sounddevice>=0.5.0`（内置 `universal2` PortAudio 驱动 2-ch 16 kHz 双麦阵列）。
- **`AstraProCamera` 双驱动属性自动回退（Linux `liborbbec.so` → macOS `libPS1080.dylib`）**：当 `OBEXTENSION_ID_*` 私有扩展属性在 macOS `structureio/OpenNI2` (`libPS1080.dylib`) 上不可用时，自动回退至标准 PrimeSense `PS1080` 属性——`XN_MODULE_PROPERTY_EMITTER_STATE`（850nm 激光控制）以及 `ONI_SENSOR_IR` 流上的 `ONI_STREAM_PROPERTY_GAIN` 与 `ONI_STREAM_PROPERTY_EXPOSURE`（IR 增益/曝光与 3-Bracket HDR）。
- **文档版本统一升级至 `v0.3.4`**：同步更新 [`README.md`](README.md)（在快速上手中增加 Intel Mac / 黑苹果指引卡片）、[`docs/EMBODIED_APPLICATIONS.md`](docs/EMBODIED_APPLICATIONS.md)、[`docs/LINUX_PLAYBOOK.md`](docs/LINUX_PLAYBOOK.md) 与 [`drivers/macos/MACOS_ARCHITECTURE.md`](drivers/macos/MACOS_ARCHITECTURE.md)。

---

## [v0.3.3] — 2026-12-28

### Fixed
- **修复 WebGL Three.js 3D 点云手性/左右镜像反转 Bug（`det = -1` → `SO(3)` `det = +1`）**：在 `src/orbbec_pro/web_studio.py` 的 `initPointCloudRenderer` / `updatePoints` 中，原实现将 OpenCV 相机坐标 `(+X 右, +Y 下, +Z 前)` 映射为 `(x, -y, +z)`（仅翻转 `Y` 轴，行列式 `det = -1`，构成非固有镜像反射），同时观察相机从 `(-450, 350, -350)` 朝 `+Z (0, 0, 1200)` 观测，导致右手系 Three.js 中屏幕右方变成 `(0,0,1) × (0,1,0) = -X`，使 3D 点云相对 2D RGB/Depth/IR 画面左右镜像翻转。现修正为绕 `+X` 轴旋转 `180°` 的刚体变换 `(x, -y, -z)`（`SO(3)` $R_x(180^\circ)$，`det = +1`），并将初始/复位观察视角更新为 `camera.position.set(-380, 300, 380)`、`controls.target.set(0, 0, -1200)` 与 `grid.position.set(0, -600, -1500)`，使屏幕右方与 2D 视窗严格 1:1 对齐。
- **优化 WebSocket 帧推流主循环 CPU 开销**：在 `src/orbbec_pro/cli.py` 启动参数中启用 `ws_per_message_deflate=False`，避免对已压缩 JPEG/二进制点云重复执行 deflate 压缩，将主 asyncio 事件循环 CPU 占用从 **`43%`** 降至 **`0.7%`**。

---

## [v0.3.2] — 2026-12-28

### Added
- **100% 本地离线 GPU WebGL Three.js 引擎**：内嵌 `three@0.165.0`（`src/orbbec_pro/static/vendor/three.module.min.js`）与修复裸模块导入路径的 `OrbitControls.js`（附 `THREE_LICENSE`），彻底移除外网 CDN 依赖，局域网加载耗时 `<5 ms`，激活浏览器硬件 WebGL 渲染与预分配显存缓冲。
- **出厂 `DCRCDIS = -26.3 mm` 硬件双目基线自动读取与 `1280×1024` 5:4 中心裁剪对齐**：自动从硬件寄存器读取双目基线并兼容跨分辨率 5:4 中心裁剪像素配准，消除近距视差与比例错位。
- **全仓库 8 个 Markdown 文档与 `systemd` 全链路一致性审计**：[`README.md`](README.md) §3.3 补齐全部 18 个 CLI 子命令真实参数示例；[`docs/EMBODIED_APPLICATIONS.md`](docs/EMBODIED_APPLICATIONS.md) 替换裸 `--help` 占位符为全部 8 大引擎可直接复制执行的真实 CLI 命令。

### Changed
- **默认 `1280×1024` 超清红外 (`JPEG Q92`) + 高速采集自动 `30 FPS` 瞬时切频**：微振仪、安全围栏、多帧网格与 HDR 采集期间自动临时切换至 `30 FPS` 满速采样，采集完成后无感恢复 `1280×1024` 超清红外。
- **后台零空转节能架构**：引入 UVC 空闲 `grab-only` 免解码、单通道灰度红外直编、后台线程 JSON 序列化与浏览器页面隐藏自动休眠，CPU 占用降低 **`>60%`**。
- **标准化 `drivers/linux/orbbec-studio.service`**：对齐 [`docs/LINUX_PLAYBOOK.md`](docs/LINUX_PLAYBOOK.md) 最佳实践，补齐 `After=network.target sound.target`、`SupplementaryGroups=video audio plugdev`、`Environment="PYTHONUNBUFFERED=1"`、`KillSignal=SIGINT` 与 `TimeoutStopSec=10`（保留 `User=minorli`、`Group=minorli` 与 `.venv/bin/orbbec-pro` 路径）。
- **同步文档版本与实测口径至 `v0.3.2`**：更新 [`README.md`](README.md)、[`docs/EMBODIED_APPLICATIONS.md`](docs/EMBODIED_APPLICATIONS.md)、[`docs/LINUX_PLAYBOOK.md`](docs/LINUX_PLAYBOOK.md)（标注 `1280×1024` 与 Depth 同开共享 CMOS `7.35 FPS`、单开 IR 或 `640×480` 为 `30 FPS`）与 [`docs/TERMINOLOGY_GUIDE.md`](docs/TERMINOLOGY_GUIDE.md)（修正 `SXGA 1280×1024` 并发帧率并统一 FW `5.8.22` MX400 APC 看门狗为 `~130 ms`）。

### Fixed
- **修复 [`drivers/linux/HARDWARE_PROBE.md`](drivers/linux/HARDWARE_PROBE.md) 中的本地绝对路径死链**：改为 GitHub 可正常跳转的同目录相对链接（指向 [`drivers/linux/99-orbbec-pro.rules`](drivers/linux/99-orbbec-pro.rules) 与 [`drivers/linux/install_drivers.sh`](drivers/linux/install_drivers.sh)）。
- **修复 [`docs/EMBODIED_APPLICATIONS.md`](docs/EMBODIED_APPLICATIONS.md) 中的错误 CLI 参数说明**：将 `metrology-qa` 的 `defect-thresh-mm` 修正为真实参数 `--defect-mm`；修正 `hdr-depth` 注释（自定义曝光档位须通过 Python SDK `HDRDepthFusionEngine.capture_live_hdr_burst`，CLI 暴露 `--out` 与 `--json`）。
- **清除过时的 `~60 ms` APC 看门狗与 `1280×1024@30` 并发深度旧表述**：在 `README.md`、`docs/TERMINOLOGY_GUIDE.md` 与 `docs/LINUX_PLAYBOOK.md` 中统一修正为 FW `5.8.22` 实测值（看门狗 **`~130 ms`**，同开 Depth 锁步 **`7.35 FPS`**）。

---

## [v0.3.1] — 2026-12-28

### Changed
- **Web 3D Studio 默认恢复 `1280×1024 SXGA (1.31MP)` 超清红外直出与 `JPEG Q92` 高清编码**：针对浏览器检视体验，启动默认即开启 `1280×1024` `4.27×` 满血像素红外靶面（共享 CMOS `7.35 FPS` 与 WebSocket 推流节拍匹配），并在右侧 `IR Res 红外分辨率` 下拉框保留 `640×480 VGA · 30 FPS Lockstep` 供高速动态跟踪按需切换。

---

## [v0.3.0] — 2026-12-28

### Added
- **Round 2 深水区裸金属拷机报告 [`docs/assets/deep_water_limits_report.json`](docs/assets/deep_water_limits_report.json) 与白皮书 v2 [`docs/HARDWARE_LIMITS_BENCHMARK.md`](docs/HARDWARE_LIMITS_BENCHMARK.md)（新增 §5–§10）**：
  - **§5 指令→光子管线延迟与双机 TDM 天花板**：USB 写均值 `0.418–0.637 ms`；Command→Dark 正常周期 `60.57–66.87 ms`（FW `5.8.22` 看门狗 `~130 ms` 自动复燃）；Command→Speckle-Recovery **`66.26–68.69 ms`（均值 `67.434 ms` = `2.0` 帧）**；双机零重叠 TDM 天花板 **`2.951 Hz/cam`**（`338.9 ms` 周期；最保守 `1.662 Hz/cam`）。
  - **§6 `IR_GAIN × IR_EXPOSURE` 二维包络与 7-Bit 增益致盲悬崖**：实证 `OBEXTENSION_ID_IR_GAIN (11)` 为 7-bit CMOS PGA（安全 `<= 127`），写入 `192` 回绕黑屏至 **`ir_mean=0.00–0.79`、`valid=1.49%–6.86%`**；确认 CMOS VSYNC 双缓冲锁存；最优三档 HDR `(48,350)+(96,1049)+(96,3800)` 净增 **`+16,240 px (+5.29 pp, -12.20% 空洞)`**。
  - **§7 芯片内建滤波审计**：`SOFTWARE_FILTER (0x2080FF43)=2`（可写 `0..2`）削减 **`-22.93%`（`-425.25 px/帧`）** 边缘飞点；`HOLE_FILTER (0x10801004)=0` 削减 **`-14.9%`** 时域边界闪烁。
  - **§8 未标定平面径向翘曲与 `82°` 掠射悬崖**：`859.94 mm` 连续平面全局 RMS `1.430 mm`、中心到边缘径向翘曲 **`-1.920 mm`**、二次翘曲 `+0.979 mm`；掠射角 `0°..82°` 维持 `87.5%–93.3%` 存活率，**`> 82°`** 完整面片存活从 **`70.9%` 断崖跌至 `18.8%`**。
  - **§9 松翰 Sonix `SN9C29x` UVC XU (`UnitID=3`) 只读逆向图谱与 720p AE 实测**：完整记录 `Sel 1..5`（长度 `4, 8, 11, 11, 11 B`, `GET_INFO=0x03`, 零写入审计）与 `backlight_compensation=0..3` 下 `15.06–16.06 FPS` 实测表。
  - **§10 `37.04 MB/s` 满载 USB 2.0 双麦 ALSA 审计**：`0` 丢包、`0` overrun、`1 kHz` SOF 峰值 `-71.94 dBFS`（`PASS_ZERO_DROPOUTS_AND_NO_1KHZ_SOF_WHINE`），并列出仅剩的 3 项人工物理协助验证项。
- **三大新增工业与具身生产引擎 [`src/orbbec_pro/embodied_advanced_apps.py`](src/orbbec_pro/embodied_advanced_apps.py)**（全项目共 **8 大引擎**）：
  - 应用 6：`HDRDepthFusionEngine`（三档 HDR 超感知 + 3×3 8 邻域与单侧 Minmod `78°` 掠射角飞点净化）。
  - 应用 7：`VolumetricSafetyFence3D`（`ISO/TS 15066` 协作机器人三维安全光幕、5 帧 OLS 速度估计与 TTC 预测性急停，`3.2 ms` 追踪）。
  - 应用 8：`VolumetricMetrologyInspector3D`（两阶段 MAD 抗缺陷平面拟合、倾角不变 2.5D 散度定理黎曼体积积分材积测量与平面度凹凸缺陷质检，`15°` 倾角台面方盒 `-0.03%` / 半球 `-2.54%`）。
- **4 个新增 CLI 子命令**（总计 **18 个**）：`deep-water-limits`、`hdr-depth`、`safety-fence`、`metrology-qa`。

### Changed
- 升级 [`docs/HARDWARE_LIMITS_BENCHMARK.md`](docs/HARDWARE_LIMITS_BENCHMARK.md) 为 v2 完全裸金属版、[`docs/EMBODIED_APPLICATIONS.md`](docs/EMBODIED_APPLICATIONS.md) 扩展至 8 大引擎、[`README.md`](README.md) 与 [`docs/LINUX_PLAYBOOK.md`](docs/LINUX_PLAYBOOK.md) 同步至 `v0.3.0`（加入 `IR_GAIN <= 127` 关键警告与深水区亮点），并将 [`docs/TERMINOLOGY_GUIDE.md`](docs/TERMINOLOGY_GUIDE.md) 扩充至 **50 项**核心术语（新增第 7 节 6 项深水区与工业安全质检词条）。

---

## [v0.2.0] — 2026-12-27

### Added
- **真机硅片极限拷机与权威白皮书 [`docs/HARDWARE_LIMITS_BENCHMARK.md`](docs/HARDWARE_LIMITS_BENCHMARK.md)**（原始数据 [`docs/assets/hardware_limits_report.json`](docs/assets/hardware_limits_report.json)）：
  - 直接读取 `PS1080` 内部光学常数：`LDDIS = 75.0 mm`、`DCRCDIS = 26.3 mm`、`ZPD = 130.0 mm`（8-byte IEEE-754 double）、`ZPPS = 0.11396667 mm/px`、`f_native = 1140.684 px` / `f_vga = 570.342 px`、`PARAM_COEFF = 4`、`CONST_SHIFT = 200`、`MAX_SHIFT = 2047`；确认 `OBCameraParams` EEPROM 未烧录及 FW `5.8.22 (RD108C-009)` 缺失温度/电流/LDP 遥测寄存器。
  - 提取完整 2048 项 `S2D_TABLE (0x10801112)` 物理量程墙：`100µm` 模式 **`321.7 – 6489.1 mm`**（1012 项） vs `1mm` 模式 **`321.0 – 9851.0 mm`**（1030 项），并实证 $\Delta Z(Z) = Z^2 / 342{,}205.2\text{ mm}$（`1–5 m` 误差 `< 1%`）。
  - 完成 6 模式 USB 2.0 (`05e3:0608`) 并发矩阵实测：发现 **`triple_vga_depth_rgb_ir640`** 以 **`24.511 MB/s`** 满血 `29.72 FPS` 锁步运行无饱和；揭示 **`triple_hd_depth_rgb_ir1280`** 的**共享单色 CMOS 时钟锁定定律**（Depth+IR 同步锁至 **`7.35 FPS`**）；用 MTF/FFT 证实 **`1280×1024@7.35` 静态深度**为 `true_higher_lateral_detail`（**`3.074×`** 拉普拉斯能量、**`1.688×`** 超 VGA 奈奎斯特能量）。
  - 完成 48 帧 6 分桶精度包络线 $\sigma_z(Z)$ 测试与三级跳量化：16 帧超融合砍噪 `3.48×–4.67×`（`0.74m: 0.1125mm`、`1.03m: 0.1191mm`、`4.50m: 4.1353mm`），`30×30` 平面 ROI 底噪 **`0.11458 mm`**。
- **具身智能与空间感知引擎 [`src/orbbec_pro/embodied_robotics.py`](src/orbbec_pro/embodied_robotics.py)**：
  - `TabletopGraspPlanner3D`：向量化 RANSAC + 2 轮协方差支撑面拟合、`15 mm`/`4 mm` 高度悬崖聚簇、等密度 2D PCA/`minAreaRect` OBB 计量、双侧 `18 mm` 指槽防碰撞检查与 6-DoF 顶抓规划。
  - `MobileNavigationEngine3D` + `build_vla_scene_graph()`：双模地面/通行带 `2.5D BEV` 占据地图（含悬空障碍 `BEV_OVERHANG_HAZARD`）、120 线虚拟 2D 激光雷达、车体宽度膨胀最优走廊、0-Lux 双麦声源射线 3D 锁定及 VLA/LLM 结构化世界状态 JSON 导出。
- **跨界高阶光学物理引擎 [`src/orbbec_pro/advanced_optics.py`](src/orbbec_pro/advanced_optics.py)**：
  - `MultiFrameMeshReconstructor3D`：在线 Welford 方差加权超融合（连续 `>= 3` 帧突变自动复位）、阶跃门控双边光度法线图与阶跃剔除 Wavefront `.OBJ` 导出。
  - `OpticalMicroMotionVibrometer`：$O(1)$ 积分图自动 ROI、`15%..85%` 截尾均值、8× 零填充 Hann FFT 与短窗 BIC-GLS 正弦精修，支持全黑隔空呼吸波与机械微振检测。
  - `CrossSpectralMaterialScanner`：`11×11` 椭圆核形态学开运算滤除细窄遮挡边影，检出透明玻璃/镜面防撞告警并融合 RGB + 850nm IR 区分黑衣染料/碳黑金属/生物绿植。
- **应用工程指南 [`docs/EMBODIED_APPLICATIONS.md`](docs/EMBODIED_APPLICATIONS.md)**、**4-Tab 工业级 Web Workbench**（`3D Studio | Embodied Robotics | Optical Physics | Silicon Limits`）以及 **6 个新增 CLI 子命令**（`benchmark-limits`, `grasp-6dof`, `nav-bev`, `reconstruct-mesh`, `vibrometer`, `spectral-material`，总计 **14 个**子命令）。

### Changed
- 同步更新 [`README.md`](README.md)、[`docs/LINUX_PLAYBOOK.md`](docs/LINUX_PLAYBOOK.md) 与 [`docs/TERMINOLOGY_GUIDE.md`](docs/TERMINOLOGY_GUIDE.md)（新增第 6 节具身智能/高阶光学/硅片极限 6 项核心术语，总计 **44 项**）；修正早期关于 `1280×1024` IR 与 Depth 并发帧率的乐观表述，统一以真机拷机发现的**共享 CMOS 时钟锁定 (`7.35 FPS`)** 为准。

---

## [v0.1.4] — 2026-12-27

### Added
- **原生 `1280×1024 @ 30 FPS` SXGA（1.31MP）高清红外并发流解锁**：在真机 Orbbec Astra Pro（`2bc5:0403`, FW `5.8.22`）上实测验证 **21 种硬件 IR 模式**与 **8 种硬件 Depth 模式**；其中 `ONI_SENSOR_IR` (`Gray16`) 原生支持 **`1280×1024 @ 30 FPS`（较 `640×480` 物理像素采样率提升 `4.27×`）** 与 **`1280×960 @ 30 FPS` (4:3)**，且可与 `640×480 @ 30 FPS` `100µm` 深度流及 UVC MJPG RGB 流**三路 30 FPS 全帧率并发**。
- **高分辨率静态深度能力实测确认**：验证 `1280×1024 @ 7 FPS` `100µm`（1.31M 点级）高分辨率静态深度模式可用，适合精密三维扫描与静态建模。
- **`AstraProCamera.set_ir_resolution()`**：支持在运行时动态切换硬件红外采样分辨率（如 `1280×1024`、`1280×960`、`1280×720`、`640×480`、`320×240`）。
- **三模式 16-bit 红外信号处理管线（`enhance_ir_frame()`）**：
  - `soft`（**Soft 16-bit Gamma + Temporal EMA**）：取代生硬放大颗粒的 `8×8` CLAHE 分块增强，采用 16-bit 多帧时域降噪 + 平滑 `gamma=0.72` 色调映射 + JPEG Q88 输出；
  - `despeckle`（**De-Speckle Night-Vision 散斑滤除平滑夜视**）：基于 `1280×1024` 原生像素执行中值脉冲抑制 + 保边双边滤波 + 16-bit 时域 EMA，**在保持 3D 结构光激光器持续开启的同时滤除 2–4px DOE 激光散斑点阵**，获得平滑 850nm 单色夜视画面且不中断深度扫描；
  - `speckle`（**Raw Speckle (CLAHE)**）：保留高对比度 DOE 散斑纹理，专用于散斑光学质量与对焦检查。
- **Web 3D Studio 实时红外控制**：新增 **`IR Res`**（分辨率热切换）与 **`IR Filter`**（`soft` / `despeckle` / `speckle` 三模式滤镜热切换）实时控件。

### Changed
- 同步更新 [`docs/TERMINOLOGY_GUIDE.md`](docs/TERMINOLOGY_GUIDE.md)（第 1 节新增 2 项核心光学与信号处理术语，全词典由 36 项扩充至 **38 项**）、[`README.md`](README.md) 及 [`docs/LINUX_PLAYBOOK.md`](docs/LINUX_PLAYBOOK.md)（补齐 5 档常用硬件 IR 模式表及“开激光散斑滤除夜视 vs 关激光高曝光被动 NIR”双路径调优配方）。

---

## [v0.1.3] — 2026-12-27

### Added
- **Web 3D Studio 三态专业界面（`EN·中 / EN / 中文`）**：右上角提供三态语言/术语模式热切换，默认保留行业标准英文术语并辅以简明中文标注，兼顾工程专业度与可读性。
- **悬停硬件物理百科提示卡（`#pro-tooltip`）**：为 Studio 界面各项专业指标与控制项提供悬停浮动说明，涵盖物理本质、单位与调参建议。
- **内置可搜索术语词典抽屉（`📖 词典`）**：无需离开 Studio 页面即可按中英文关键字即时检索核心术语解释。
- **GitHub 权威术语全解词典 [`docs/TERMINOLOGY_GUIDE.md`](docs/TERMINOLOGY_GUIDE.md)**：系统整理 5 大领域（结构光与近红外光学、三维测距与点云几何、彩色图像与系统级驱动、双麦克风阵列与声源定位、三维防伪活体与空间体感）共 36 项核心术语，统一采用“英文术语与全称 | 一句话物理本质 | 本机实测数值与调参指南”格式。
- **工程变更日志 `CHANGELOG.md`** 与 **README 顶部文档导航矩阵**，建立“每次更新同步完善文档”的长期规范。

### Changed
- 更新 [`README.md`](README.md) §3.2 与 [`docs/LINUX_PLAYBOOK.md`](docs/LINUX_PLAYBOOK.md)，完整补齐 Web 3D Studio 新特性（密度切换、保边时域降噪、暗光自动夜视着色、全屏缩放模态框、连续声源追踪、三态词典与 `systemd` 常驻部署）说明。

---

## [v0.1.2] — 2026-12-27

### Added
- **四路副视窗与快照双击全屏实时放大模态框（`#zoom-modal`）**：毛玻璃全屏实时放大视图，支持全部 4 路传感器画面与实验快照；提供快捷键 `1-4` 直达、`← →` 左右切换及 `ESC` 退出。
- **点云密度热切换（`Density: 1x Full (~285k pts) / 2x / 3x`）**：可在 WebGL Studio 内按终端性能与网络带宽实时切换原始全分辨率（`stride=1`）或降采样点云密度。
- **实时保边多帧时域深度降噪（`Denoise`）**：引入边缘保护指数滑动平均（Edge-Preserving Temporal EMA），在保持物体轮廓锋利的同时抑制三角测距 $\sigma_z \propto Z^2$ 导致的远距点云抖动与 850nm DOE 散斑微噪。
- **声源雷达 `Auto` 连续追踪模式**：双麦 GCC-PHAT 声源罗盘支持持续自动采样并平滑刷新方位角与置信度。

---

## [v0.1.1] — 2026-12-27

### Added
- **全黑关灯自动 3D 夜视热力着色（`Color: Auto (Dark Night-Vision)`）**：当环境光照不足导致 RGB 画面偏暗不可用时，3D 点云自动切换为 Turbo 深度热力伪彩着色，保障无光环境下的空间可读性。
- **SSH 无头服务器 `systemd` 常驻守护进程部署方案**：完善 `orbbec-studio.service` 服务配置、开机自启与启停排障指令，便于通过内网浏览器长期访问 Web 3D Studio。

### Fixed
- **OpenNI2 `MIRRORING=0` 几何 1:1 RGB-D 对齐修复**：显式关闭深度流默认镜像（`ONI_STREAM_PROPERTY_MIRRORING = 0`），彻底修复彩色画面与深度点云左右反相/错位问题。

---

## [v0.1.0] — 2026-12-27

### Added
- **跨平台 HAL 与底层绑定**：实现 `openni2_bindings.py`（纯用户态 ctypes 绑定、glibc 2.40+ 免 `oniShutdown()` 安全退出）、`rgb_uvc.py`（`MJPG` 优先 + `BUFFERSIZE=1` + V4L2 控件）、`hal.py`（`AstraProCamera` 统一门面与 `100µm / 1mm` 热切换）。
- **MX400 激光看门狗抑制**：联动关闭 `XN_MODULE_PROPERTY_APC_ENABLED (0x1080FF91)` 与 `OBEXTENSION_ID_LASER_EN (15)` 并在稳定期周期性重申抑制，成功在同一台物理相机上解锁干净的被动 850nm NIR 夜视模式（拉普拉斯高频散斑能量骤降 **`4636x`–`4655x`**）。
- **向量化点云与双麦声源定位**：实现 `pointcloud.py`（RGB-D 配准、Turbo 伪彩、CLAHE 红外增强、二进制/ASCII PLY 导出与四宫格仪表盘）和 `audio_array.py`（ALSA `hw:Pro,0` / CoreAudio 发现、`amixer` 增益控制、带通 16× 插值 `GCC-PHAT` DOA 估计）。
- **3D 感知与防伪引擎**：实现 `perception_3d.py`（`OneEuroFilter3D`、2 步迭代双目视差反投影、金融级 5 维 `FaceLivenessEngine3D` 含防弯曲圆柱照片的双轴二次曲面 Hessian 凸性门禁、以及 `BodyGestureTracker3D` 人体工学骨骼与 6 类空间手势识别）。
- **统一 CLI（8 个子命令）**：`doctor`、`capture-all`、`laser-ir-compare`、`pointcloud`、`audio-doa`、`face-liveness`、`body-3d`、`studio`。
- **FastAPI + Three.js WebGL 实时 3D 工作室**：提供 `GET /api/telemetry`、`POST /api/control`、`POST /api/ir-compare`、`POST /api/face-liveness`、`POST /api/body-3d`、`GET /api/audio-doa` 与 `WS /ws/stream` 实时流接口。
- **macOS 跨平台源码补丁集**：在 `drivers/macos/patches/structureio-openni2-astra-pro-macos.patch` 维护针对 `structureio/OpenNI2` 的 13 文件补丁，支持 Apple Silicon `arm64` / Intel `x86_64` / `universal2` 无 kext、免关 SIP、免 `sudo` 编译与签名。
- **Linux 驱动与实测文档**：提供 `drivers/linux/99-orbbec-pro.rules`（`MODE="0666"` + `power/control="on"`）、`install_drivers.sh`、[`drivers/linux/HARDWARE_PROBE.md`](drivers/linux/HARDWARE_PROBE.md)、[`drivers/macos/MACOS_ARCHITECTURE.md`](drivers/macos/MACOS_ARCHITECTURE.md) 与 [`docs/LINUX_PLAYBOOK.md`](docs/LINUX_PLAYBOOK.md)。
