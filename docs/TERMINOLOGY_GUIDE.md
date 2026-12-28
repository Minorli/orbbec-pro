# Orbbec Astra Pro 3D 结构光、红外光学与空间声学术语全解词典

> **定位与阅读指南**：在 3D 机器视觉、光学深度传感与空间声学工程中，直接把专业英文缩写硬翻成生硬中文（如把 `GCC-PHAT` 或 `LDP` 隐去原文）既不专业，也无法与论文、SDK、V4L2/OpenNI2 源码及 datasheet 对照。  
> 本词典采用 **“保留行业标准英文术语 + 一句话物理本质（人话解释）+ 本机实测数值与调参指南”** 的对照体例，同时与 Web 3D Studio 的 **`EN·中 / EN / 中文`** 三态界面、悬停物理百科气泡（`#pro-tooltip`）和右上角内置词典抽屉（`📖 词典`）一一对应。

---

## 目录

1. [结构光与近红外光学（Structured Light & 850nm NIR）](#1-结构光与近红外光学structured-light--850nm-nir)
2. [三维测距与点云几何（3D Ranging & Point Cloud Geometry）](#2-三维测距与点云几何3d-ranging--point-cloud-geometry)
3. [彩色图像与系统级驱动（UVC RGB & System Drivers）](#3-彩色图像与系统级驱动uvc-rgb--system-drivers)
4. [双麦克风阵列与声源定位（Dual-Mic Array & Acoustic DOA）](#4-双麦克风阵列与声源定位dual-mic-array--acoustic-doa)
5. [三维防伪活体与空间体感（3D Anti-Spoofing & Spatial Perception）](#5-三维防伪活体与空间体感3d-anti-spoofing--spatial-perception)
6. [具身智能、跨界高阶光学与硅片极限（Embodied AI, Optics & Silicon Limits, `v0.2.0`）](#6-具身智能跨界高阶光学与硅片极限embodied-ai-optics--silicon-limits-v020)
7. [深水区底层寄存器、光学物理与工业安全质检（Deep-Water Silicon, Safety & Metrology, `v0.3.0`）](#7-深水区底层寄存器光学物理与工业安全质检deep-water-silicon-safety--metrology-v030)

---

## 1. 结构光与近红外光学（Structured Light & 850nm NIR）

| 英文术语与全称 | 一句话物理本质（人话解释） | 在本机上的实测数值 / 调参指南 |
| --- | --- | --- |
| **`850nm NIR`**<br>Near-Infrared（850 nm 近红外） | 比人眼能看到的红光（~700 nm）波长更长的不可见光波段；暗室里几乎隐形（仅贴近看有微弱暗红点），但 CMOS 红外传感器对它依然非常敏感。 | Astra Pro 主动激光与被动夜视均工作在 **850 nm**；传感器输出原始 **10-bit 有效位宽（Gray16 容器，峰值 `1022`）**。强日光含大量 850 nm 成分，室外测距会显著退化。 |
| **`VCSEL + DOE` 衍射光学散斑**<br>Vertical-Cavity Surface-Emitting Laser + Diffractive Optical Element | 用微型激光器（VCSEL）照过一块刻有微纳纹理的玻璃片（DOE），把一束光“打散”成几万个随机又固定的亮暗小点（散斑），相当于给光秃秃的白墙贴上了一层隐形二维码。 | 深度引擎靠比对每个小点在画面中“歪了多少”来算距离；因此**开启深度流时散斑必须开启**，看到 IR 图里满屏颗粒点是正常且必需的。 |
| **`Active Speckle` vs `Passive NIR`**<br>主动散斑模式 vs 被动近红外夜视 | **Active Speckle** 是打开激光器拍“带点阵的红外图”（用于算 3D 深度）；**Passive NIR** 是关掉激光器、只靠环境红外光拍“干净的黑白夜视图”（用于看人脸细节、防伪反光检测）。 | 实测 [`docs/assets/ir_report.json`](assets/ir_report.json)：开启激光时 `mean=145.35`、`lapE=223214.12`；关闭激光后 `mean=31.10`、`lapE=48.15`（高频散斑能量骤降 **`4636.1x`**；另一组实测达 **`4655.5x`**）。 |
| **`LDP`**<br>Laser Distance Protection（激光近距人眼安全保护） | 防贴脸伤眼的硬件保险丝：当检测到有物体/人眼离镜头太近时，自动降低或切断 850 nm 激光器功率。 | 扩展属性 `OBEXTENSION_ID_LDP_EN (13)`，默认 **`true`（建议始终开启）**；仅在实验室标定近距反射板且做好眼部防护时才临时关闭。 |
| **`APC`**<br>Automatic Power Control（自动激光功率控制，`0x1080FF91`） | 激光器内置的“稳压管家”与固件看门狗：随时监控发光二极管光强并维持恒定输出；但也正因为它在后台巡检，单关激光开关约 **`~130 ms`**（FW `5.8.22` 实测）后会被它自动重新点亮。 | PrimeSense 私有属性 `XN_MODULE_PROPERTY_APC_ENABLED = 0x1080FF91`。本项目 `set_laser(False)` 会**联合关闭 APC + `OBEXTENSION_ID_LASER_EN (15)`** 并在过渡期每 2 帧重申抑制，实验结束后在 `finally:` 中自动恢复。 |
| **`IR Gain` / `IR Exposure`**<br>红外模拟增益 / 积分曝光时间 | `Exposure` 相当于“开多久快门收光”，`Gain` 相当于“把收到的微弱信号放大几倍”。增加曝光让画面更亮但运动易模糊，增加增益响应快但噪点也会被同步放大。 | 扩展属性 `OBEXTENSION_ID_IR_GAIN (11)` 与 `OBEXTENSION_ID_IR_EXP (12)`；本机默认实测值：**`ir_gain = 96`**，**`ir_exposure = 1049`**。暗室做 Passive NIR 可适度提高曝光，强反射目标则下调防过曝。 |
| **`Speckle Contrast` (`std/mean`)**<br>散斑对比度 | 把红外图像的亮度标准差除以亮度均值，用来量化“画面上的亮暗颗粒有多分明”。数值越高，说明激光点阵越锐利；接近 0 说明画面平坦干净、没有散斑。 | 实测 `LASER=ON` 时 **`0.9604`**，`LASER=OFF` 时 **`0.07711`**，对比倍比 **`12.455x`**（见 `ir_laser_comparison.png` 与 `ir_report.json`）。 |
| **`Laplacian Energy` (`lapE`)**<br>拉普拉斯高频能量 | 用二阶微分算子（Laplacian）测量整张图像有多少剧烈的像素跳变并取平方均值；满屏细密激光斑点会让这个数字暴涨，是检测“散斑到底关没关干净”的黄金指标。 | 实测 `LASER=ON` 时 **`223,214.122`**，`LASER=OFF` 时 **`48.147`**，抑制比 **`4636.096x`**（README 基准快照达 **`4655.501x`**）。 |
| **`CLAHE`**<br>Contrast Limited Adaptive Histogram Equalization（限制对比度自适应直方图均衡） | 把画面切成许多小格子（如 `8×8`）分别拉升暗部细节，但限制最大放大倍数防止背景噪点爆炸；高对比度突出纹理，但也会同步放大激光颗粒感。 | 本项目 `normalize_ir_u8(ir_frame, clahe=True)` 与 Web Studio **`IR Filter: speckle`** 模式用于高对比度 DOE 散斑检查；日常细腻观感推荐使用 **`soft`**（16-bit 时域 EMA + `gamma=0.72`）或 **`despeckle`** 模式，避免 `8×8` 分块噪点放大。 |
| **`SXGA 1280×1024 Native IR Readout` vs `VGA 640×480 Binning`**<br>原生全像素红外读出 vs 像素合并降采样读出 | `VGA 640×480` 是把 CMOS 感光芯片上相邻像素合并/抽样后输出，颗粒粗、边缘锯齿明显；**`SXGA 1280×1024` 直接读出原始 1.31 百万像素（`4.27×` 像素密度）**，把每个微小的散斑和人脸纹理采样得更细密，为后续降噪留出充裕空间。 | 本机（FW `5.8.22`）实测共支持 **21 种硬件 IR 模式**与 **8 种 Depth 模式**：`1280×1024` 与 Depth 同开时会**共享 CMOS 读出时钟并以 `7.35 FPS` 锁步运行**（Web Studio `v0.3.2` 默认开启以提供 `4.27×` 超清红外视觉体验，并在微振仪 / 安全围栏 / 多帧网格 / HDR 采集期间自动瞬时切换至 `30 FPS` 满速采样，采完无感恢复）；而 **`640×480` IR 与 Depth 保持 `29.72 FPS` 锁步并发**（单开 IR 时 `1280×1024` 可独立达 `30 FPS`）；另实测确认 **`1280×1024 @ 7.35 FPS` `100µm`** 静态高密深度可用。 |
| **`Active Laser De-Speckling`**<br>主动激光散斑实时滤除（`Median + Bilateral + 16-bit Temporal EMA`） | 传统做法要获得干净夜视图只能“关激光”（此时 3D 深度会中断）。主动散斑滤除利用 **`1280×1024` 高密度采样**先用**中值滤波**抹平 2–4px 的孤立激光亮暗点，再用**保边双边滤波**平滑平坦区同时保留五官/物体轮廓，最后用 **16-bit 多帧时域 EMA** 压掉随机传感器噪点——实现**开着 3D 激光也能看平滑黑白夜视**。 | 对应 `enhance_ir_frame()` 与 Web Studio **`IR Filter: despeckle`**（另提供 `soft`：`gamma=0.72` + 时域 EMA + JPEG Q88，与 `speckle`：CLAHE 原始散斑）。对比：`despeckle` 适合**3D 扫描与夜视同开**；若需极致纯净光学底噪且可暂停深度，改用 **`Passive NIR` 关激光 + 调高 `ir_exposure`**。 |

---

## 2. 三维测距与点云几何（3D Ranging & Point Cloud Geometry）

| 英文术语与全称 | 一句话物理本质（人话解释） | 在本机上的实测数值 / 调参指南 |
| --- | --- | --- |
| **`100µm` (`DEPTH_100_UM`) vs `1mm` (`DEPTH_1_MM`)**<br>OpenNI2 深度量化步长 | 深度图里每个 `uint16` 整数（0..65535）代表的物理长度：选 **`100µm`** 时“1 个数字 = 0.1 mm”（小数级细腻度），选 **`1mm`** 时“1 个数字 = 1 mm”（量程更大但有台阶感）。 | `ONI_PIXEL_FORMAT_DEPTH_100_UM (101)` 数值上限 `6.55 m`（`65535 × 0.1 mm`），**推荐人脸活体防伪与微距建模**；`DEPTH_1_MM (100)` 上限 `65.5 m`（受光学限制实际 ~4–6 m），**推荐人体骨骼与房间级场景**。 |
| **`Disparity & Baseline Triangulation` (`σ_z ∝ Z²`)**<br>视差与基线三角测距（及平方误差定律） | 跟人用两只眼睛判断远近完全一样：看近物两眼视角差（视差）很大，看远处几乎没差别。因此**距离越远，同样 1 像素的散斑识别误差会被放大成平方级的深度抖动**（$\sigma_z = \frac{Z^2}{f \cdot B}\sigma_d$）。 | Astra Pro 室内最佳精度区在 **`0.6 m – 2.5 m`**；3–4 m 处单帧深度出现几厘米的“呼吸抖动”是三角测距的物理宿命，而非驱动故障——请开启 Web Studio 的 **`Denoise`** 时域滤波平滑。 |
| **`Camera Intrinsics` (`fx, fy, cx, cy, HFOV/VFOV`)**<br>相机内参（焦距、主点、视场角） | 相机镜头的“个人体检参数”：`fx, fy` 决定焦距（像素单位），`cx, cy` 是光轴打在图像上的中心点，`HFOV/VFOV` 是水平/垂直能看多宽。有了它才能把二维像素 `(u, v)` 加上深度 `Z` 还原成真实毫米坐标 `(X, Y, Z)`。 | 实测 `640×480` 深度内参：**`fx = fy = 570.34`**，`cx = 320.0`, `cy = 240.0`，**`HFOV = 58.6°` / `VFOV = 45.6°`**；RGB 标称内参 `fx = fy = 554.256`（`HFOV ≈ 60.0°`）。 |
| **`Stereo Extrinsics` (`R, t, -25mm Baseline`) & `Parallax`**<br>双目外参与视差错位 | RGB 彩色镜头和 IR/深度镜头物理上并排隔着一段距离（基线 `Baseline`）。拍同一根竖起的手指，它们看到的像素位置会错开（视差 `Parallax`），且越近错得越厉害。 | Astra Pro 标称水平外参 **`t = [-25.0, 0.0, 0.0] mm`**，近似无旋转 `R = I₃`。本项目 OpenNI2 默认强制设置 **`MIRRORING=0`**，确保 RGB 与 Depth 左右方向 1:1 几何对齐，避免点云贴图反相。 |
| **`CTR` / `VALID%` / `SKEW (ms)`**<br>中心测距 / 有效像素覆盖率 / 音画深度时间偏斜 | **`CTR`** 是画面正中央一小块区域的鲁棒中值距离（mm）；**`VALID%`** 是画面里成功算出有效深度的像素占比（反光玻璃/纯黑吸光/太近盲区会变黑掉点）；**`SKEW`** 是 RGB 与 Depth 两帧抓拍的时间差。 | 实测快照（`capture_report.json`）：`CTR = 1227.7 mm`，`VALID = 92.34%`（`283,672 / 307,200` 点），`SKEW = -14.01 ms`（另一组实测 `-47.04 ms`，在 30 FPS ≈ `33.3 ms` 的单帧周期内属健康同步）。 |
| **`Stride` (`1x / 2x / 3x Downsampling`)**<br>点云隔像素降采样步长 | `1x` 是每个像素都生成一颗 3D 点（最细腻，最耗带宽/GPU）；`2x` 每隔 1 行 1 列取 1 点（点数变成 1/4）；`3x` 每隔 2 行 2 列取 1 点（点数变成 1/9，老电脑或远程 SSH 最流畅）。 | Web Studio 顶部 **`Density`** 可热切换：**`1x Full`（最高 ~285k–307k 点）** / **`2x`（~71k 点）** / **`3x`（~32k 点）**。静态截图导出 PLY 默认 `--stride 1`。 |
| **`Edge-Preserving Temporal Denoise (EMA)`**<br>保边多帧时域指数滑动平均降噪 | 盯着同一个静止物体看很多帧，把前后几帧的深度做加权平均（EMA），抖动立刻变光滑；一旦检测到某像素前后深度突变（例如人走过或到了物体边缘），立刻断开历史混合，避免出现“拖影残影”。 | Web Studio 内置 **`Denoise`** 开关，专门对付三角测距 $\sigma_z \propto Z^2$ 导致的远距点云沸腾闪烁与 850 nm 散斑微噪，同时保持人体轮廓锋利不糊边。 |
| **`Turbo Colormap`**<br>Turbo 伪彩色深度映射 | 人眼很难从灰蒙蒙的 16 位深度图里看出哪近哪远；Turbo 色带把距离涂成“**近暖（红/橙/黄）→ 中绿 → 远冷（青/蓝）**”，且比老式 Jet 色带更均匀、不易产生误导人的假边界。 | 本项目 `colorize_depth(depth, min_mm=400.0, max_mm=4000.0)` 与 Web Studio **`Color: Auto (Dark Night-Vision)`** 均采用 Turbo 映射；关灯全黑环境下 RGB 画面不可见，会自动切为深度热力着色维持清晰 3D 视感。 |
| **`PLY Point Cloud`**<br>Polygon File Format（多边形/点云标准文件） | 3D 视觉界最通用的“点云身份证”格式，记录每个点的 `(X, Y, Z)` 毫米坐标和 `(R, G, B)` 真彩色，可用 MeshLab、CloudCompare、Blender 直接拖进去测量尺寸。 | `orbbec-pro pointcloud --out scene.ply` 默认导出**紧凑二进制 PLY**（28 万点仅数 MB）；加 `--ascii` 可导出人类可读文本格式便于脚本调试。 |

---

## 3. 彩色图像与系统级驱动（UVC RGB & System Drivers）

| 英文术语与全称 | 一句话物理本质（人话解释） | 在本机上的实测数值 / 调参指南 |
| --- | --- | --- |
| **`UVC 1.00`**<br>USB Video Class 1.00（通用免驱摄像头协议） | 只要摄像头遵守 UVC 标准，插上 Linux/macOS/Windows 都能立刻出图，不用装厂家的神秘驱动光盘。Astra Pro 的彩色摄像头（`2bc5:0501`）就是一个标准 UVC 设备。 | 本机为 `2bc5:0501`（`Astra Pro HD Camera`），Linux 绑内核 `uvcvideo`（创建 `/dev/orbbec-rgb-0` 采集流与 `/dev/orbbec-rgb-1` 元数据流），macOS 必须走 `AVFoundation`。 |
| **`MJPG` vs `YUYV`**<br>Motion JPEG 压缩流 vs 未压缩 4:2:2 原始流 | RGB 和 Depth 挤在**同一根 USB 2.0 线（理论 480 Mbps）**上：传 `YUYV` 像运整桶原木，720p 只能跑 10 fps 且容易把深度流挤丢帧；传 `MJPG` 像压缩打包后运输，轻松跑满 **30 fps** 还不抢深度带宽。 | 本项目 Linux `OrbbecUVCCamera` 强制**优先协商 `MJPG` 且设 `BUFFERSIZE=1`**（降延迟），实测支持 `1280×720` 与 `640×480` 全帧率 **`30 fps`** 与 3D 深度并发。 |
| **`V4L2`**<br>Video for Linux 2（Linux 视频采集标准接口） | Linux 里控制摄像头的“遥控器与总开关”，可以读取支持哪些分辨率，也能直接改曝光、白平衡、锐度、抗闪烁等芯片寄存器。 | 通过 `v4l2-ctl -d /dev/orbbec-rgb-0 --list-ctrls` 查看；中国/欧洲室内务必保持 **`power_line_frequency=1`（50 Hz）**，消除日光灯频闪横纹；色彩标定时可置 `white_balance_automatic=0` 锁定色温。 |
| **`AVFoundation`**<br>Apple Audio/Video Capture Framework | macOS 上苹果官方的音视频通道。因为在 macOS 上系统守护进程 `UVCAssistant` 会独占 UVC 摄像头，`libuvc` 硬抢会直接报权限拒绝，走 `AVFoundation` 才能合法合规取流。 | 在 macOS 上使用 `cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)` 即可无缝接入系统 TCC 相机授权，后续还可对接 `CVPixelBuffer` → Metal 零拷贝渲染。 |
| **`Vendor Specific 0xFF` & `libusb`**<br>USB 厂商自定义类与用户态 USB 通信库 | 深度引擎芯片（`2bc5:0403` If 0）不按任何通用协议走，自己说了算（类代码 `0xFF`），所以内核刻意不绑驱动（显示 **`Driver=[none]`**），转由用户程序通过 `libusb` 直接和芯片通信。 | `lsusb -t` 中 `If 0` 显示 `Driver=[none]` **完全正常且必需**！端点为 Bulk IN `0x81` / `0x82`（512 B）。若被其他驱动强占反而会导致 `LIBUSB_ERROR_BUSY (0x1016)`。 |
| **`OpenNI2` / `PS1080`**<br>Open Natural Interaction 2 / PrimeSense 1080 驱动协议 | OpenNI2 是经典 3D 深度相机的开源“翻译官”中间件；`PS1080`（及其兼容芯片 Orbbec **MX400**）就是 Astra Pro 肚子里的核心结构光计算 ASIC 与对应的底层驱动模块。 | Linux 使用预编译 `orbbec/OpenNI_SDK v2.3.0.86`（`liborbbec.so`）；macOS 使用本项目 **13 文件补丁版 `structureio/OpenNI2`**（`libPS1080.dylib`），修复了 `0x0403` 注册与 Apple Silicon USB `bus=0` bug。 |
| **`udev` & `MODE=0666` / `power/control=on`**<br>Linux 设备节点热插拔规则 | 告诉 Linux：“只要插上 `2bc5:*` 这两兄弟，立刻把它们的读写权限全开（`0666`），并且**不许为了省电把它偷偷睡掉**（`power/control=on`）”。 | 规则位于 [`drivers/linux/99-orbbec-pro.rules`](../drivers/linux/99-orbbec-pro.rules)。在无桌面/SSH 无头服务器上，仅有 `uaccess` 不生效，必须叠加 `MODE="0666"` 才能免 root、免重登直接跑；同时生成稳定软链 `/dev/orbbec-rgb-0`。 |

---

## 4. 双麦克风阵列与声源定位（Dual-Mic Array & Acoustic DOA）

| 英文术语与全称 | 一句话物理本质（人话解释） | 在本机上的实测数值 / 调参指南 |
| --- | --- | --- |
| **`UAC 1.0`**<br>USB Audio Class 1.0（免驱 USB 声卡协议） | 与 UVC 类似，Astra Pro 的两个小麦克风直接伪装成一块标准免驱双声道声卡，挂在 `2bc5:0403` 的 Interface 1/2 上。 | Linux 自动绑定 `snd-usb-audio`（生成 ALSA 设备 **`hw:Pro,0`**），macOS 自动出现在 **CoreAudio** 输入列表中，无需任何额外驱动。 |
| **`PCM S16_LE @ 16kHz`**<br>16-bit 有符号小端脉冲编码调制 / 16 kHz 采样率 | 声音原汁原味数字化：每秒钟给左右两只麦克风各拍 16,000 张“音量快照”，每个快照用 16 位整数（`-32768..+32767`）存储。 | `16 kHz` 满足人声与宽带语音分析（奈奎斯特频率 `8 kHz`）。**⚠️ 注意**：出厂默认增益 `Mic Capture Volume = 0 (0.00 dB)`，安静房间建议设至 **`24.0 dB`**（`amixer -c Pro sset Mic 48 unmute`，最高 `60 dB`）。 |
| **`dBFS`**<br>Decibels Relative to Full Scale（相对满刻度分贝） | 数字音频的“音量尺”，**`0 dBFS` 是爆音天花板**，所有正常声音都是负数：越接近 0 越响（如 `-10 dBFS` 很响），`-60 dBFS` 几乎是安静底噪。 | 实测安静环境 `arecord`（0 dB 硬件增益）：CH0 左麦 **`-43.66 dBFS` RMS**（峰值 `-30.79 dBFS`），CH1 右麦 **`-45.52 dBFS` RMS**。超过 `-1 dBFS` 需下调增益防削波失真。 |
| **`TDOA`**<br>Time Difference of Arrival（到达时间差，`µs`） | 声波在空气里每秒只走约 343 米（比光慢近一百万倍）。如果你坐在相机右边说话，声音会先撞到右麦，隔几十到一百多微秒（µs）再撞到左麦；量出这个时间差就能反推角度。 | Astra Pro 双麦间距 **`56 mm`**，最大物理时延约 `±163.3 µs`（`0.056 / 343`）。约定：**`tdoa_us = (t_left - t_right) × 1e6`**，正值代表声源在右侧。实测快照 `TDOA = -75.2 µs`。 |
| **`GCC-PHAT`**<br>Generalized Cross-Correlation with Phase Transform（广义互相关相位变换） | 在嘈杂房间里有混响回声时，普通的音量比对很容易算错方向。GCC-PHAT 把每个频率的“音量高低”抹平，**只留最纯粹的到达相位差**，从而精准揪出直达声的微秒级时延。 | 本项目 `estimate_sound_doa()` 在 `[150, 7200] Hz` 带通内做 PHAT 加权 + **16× 频域零填充 IFFT 插值** + 抛物线亚采样峰值细化，显著提升 `16 kHz`（原采样间隔 `62.5 µs`）下的角分辨率。 |
| **`DOA Azimuth` & `Confidence`**<br>声源到达方位角（`-90° ~ +90°`）与置信度 | 水平方向角 **`0°`** 代表正对相机，`+90°` 代表正右方，`-90°` 代表正左方；`Confidence`（`0..1`）反映互相关主峰是否鹤立鸡群——人拍手/说话时峰很尖、置信度高，纯风扇白噪声时峰很平、置信度低。 | Web Studio 声源雷达支持 **`Auto` 连续追踪模式**。实测快照：`Azimuth = -27.4°`, `conf = 0.42`, 主频 `248.0 Hz`；实际交互中建议结合 **`conf >= 0.35`** 过滤静默误报。 |

---

## 5. 三维防伪活体与空间体感（3D Anti-Spoofing & Spatial Perception）

| 英文术语与全称 | 一句话物理本质（人话解释） | 在本机上的实测数值 / 调参指南 |
| --- | --- | --- |
| **`SVD 3D Plane-Fit RMS Residual`**<br>奇异值分解 3D 平面拟合均方根残差 | 用数学方法给整张人脸的点云找一块“最贴合的平板”，然后量所有点偏离这块平板的平均厚度（mm）。**打印照片或手机屏幕再怎么斜着拿（如 35°），所有点依然躺在一块平面上，残差接近 0**；真人脸有凹凸起伏，残差明显偏大。 | `FaceLivenessEngine3D` **Cue 2** 门禁区间：**`4.0 .. 35.0 mm`**（姿态无关，推荐搭配 **`100µm`** 亚毫米精度运行；有效深度覆盖率需 `>= 55%`，距离 `350..2200 mm`）。 |
| **`Nose-to-Cheek 3D Protrusion Relief`**<br>鼻尖-脸颊 3D 隆起度 | 沿着垂直于脸部平面的法线方向，算鼻尖比左右两颊凸出来多少毫米。真人鼻梁明显高出一截，平面照片或凹进去的空心面具过不了这一关。 | `FaceLivenessEngine3D` **Cue 3** 门禁区间：**`8.0 .. 50.0 mm`**（低于 `8 mm` 判扁平伪造/凹面面具，高于 `50 mm` 判异物或深度伪影）。 |
| **`Bi-Axial Quadratic Hessian Convexity`**<br>双轴二次曲面 Hessian 凸性检验 | **专门吊打“把照片卷成圆筒骗 3D 活体”的高级攻击**！在脸上拟合一座 3D 小山包 $h = ax_1^2 + bx_2^2 + cx_1x_2 + \dots$：圆柱形弯照片只有一个方向是弯的（另一个方向是直的），**真人脸在上下和左右两个方向都往外鼓（球面凸起）**。 | `FaceLivenessEngine3D` **Cue 4**：半 Hessian 矩阵 $\begin{bmatrix}a & c/2 \\ c/2 & b\end{bmatrix}$ 的**两个特征值必须同时 `< -1.5e-4 mm⁻¹`**，否则直接触发 `CYLINDRICAL_BENT_PHOTO_SPOOF` 拦截。 |
| **`Two-Step Iterative Parallax Lifting`**<br>两步迭代双目视差精配准反投影 | RGB 镜头和深度镜头相隔 `-25 mm`，用 RGB 上检测到的鼻尖/指尖像素直接按比例查深度，常常查到旁边的背景墙。两步迭代先猜一次距离修正视差偏移，再查一次精修位置，就像“先粗瞄再精瞄”。 | 实现于 `map_rgb_pixel_to_depth_3d()`：第 1 步在初始坐标取 `7×7` 中值深度 `z0` 反演 `(u_d1, v_d1)`，第 2 步重采 `7×7` 中值 `z1` 精定位至 `(u_d2, v_d2)` 并取 `5×5` 中值输出 `(x_mm, y_mm, z_mm)`。 |
| **`One-Euro Filter` (`1€`)**<br>速度自适应低通滤波器（Casiez et al., CHI 2012） | 解决“平滑与跟手不可兼得”的神器：**手停在空中不动时自动压低截止频率（稳如泰山不抖）**；**快速挥手时立刻拉高截止频率（跟手零拖影）**。 | `OneEuroFilter3D` 默认参数：**`min_cutoff = 1.2 Hz`**（越小越稳）、**`beta = 0.015`**（越大挥手越跟手）、**`d_cutoff = 1.0 Hz`**（速度估计滤波）。用于 `BodyGestureTracker3D` 关节 3D 坐标平滑。 |

---

## 6. 具身智能、跨界高阶光学与硅片极限（Embodied AI, Optics & Silicon Limits, `v0.2.0`）

| 英文术语与全称 | 一句话物理本质（人话解释） | 在本机上的实测数值 / 调参指南 |
| --- | --- | --- |
| **`S2D Lookup Table & ΔZ ∝ Z²`**<br>Shift-to-Depth LUT (`0x10801112`) | 芯片内部存着一张 2048 格的“视差→距离”死表，每一格跳的距离随目标距离的**平方**剧烈膨胀，物理上焊死了近距盲区和远距精度上限。 | 实测 [`hardware_limits_report.json`](assets/hardware_limits_report.json)：`100µm` 覆盖 **`321.7–6489.1 mm`**（1012 项），`1mm` 覆盖 **`321.0–9851.0 mm`**（1030 项）；步长遵循 $\Delta Z = Z^2 / 342{,}205.2\text{ mm}$（`1m: 2.95mm`, `3m: 26.45mm`）。 |
| **`6-DoF Antipodal Grasp & OBB`**<br>Six-Degree-of-Freedom Grasp & Oriented Bounding Box | 不仅框出物体在哪（3 个平移 XYZ），还算出它歪了多少度（3 个旋转 RPY）和紧贴轮廓的最小斜盒子，让平行夹爪从最稳的短轴方向夹下去且不撞旁边东西。 | 实现于 [`TabletopGraspPlanner3D`](../src/orbbec_pro/embodied_robotics.py)：`4 mm` 等密度 PCA/minAreaRect OBB + 高度悬崖聚簇 + `16 mm` 开口余量 + 双侧 `18 mm` 指槽防碰撞验证。 |
| **`2.5D BEV Costmap & Overhang Hazard`**<br>Bird's-Eye View Occupancy Grid & Overhang Hazard | 把 3D 点云拍扁成机器人视角的“上帝视角俯视停车地图”：标出能走的绿地、挡路的红障，以及**容易撞头的悬空桌面/门框（黄区）**。 | 实现于 [`MobileNavigationEngine3D`](../src/orbbec_pro/embodied_robotics.py)：默认 `160×160`（`25 mm`/格, `4 m` 量程）+ 120 线虚拟雷达 + `420 mm` 车体宽度膨胀走廊规划；并支持声源 DOA 射线 3D 锁定与 `build_vla_scene_graph()`。 |
| **`Welford Variance-Weighted Fusion & Photometric Normals`**<br>Online Welford Depth Super-Fusion & Step-Culled Normals | 不用存下全部历史帧就能边读边算每颗像素的“平均深度+抖动方差”，同时遇到飞点自动踢出；算表面朝向法线时遇到深度断层自动“刹车”，导出的 `.OBJ` 网格绝不拉丝。 | 实现于 [`MultiFrameMeshReconstructor3D`](../src/orbbec_pro/advanced_optics.py)：16 帧超融合实测砍噪 **`3.5×–4.7×`**（`0.74m: 0.113mm`, `1.03m: 0.119mm`）；`max_edge_step_mm = 35.0 mm` 剔除假面片。 |
| **`Spatial ROI √N Sub-mm Vibrometry`**<br>Patch-Averaged Non-Contact Optical Vibrometer | 单像素在 `1.2 m` 会跳几毫米，但把几百上千个像素（如胸腔/金属板）平均起来，随机抖动会按 $1/\sqrt{N}$ 坍缩成 `0.1 mm` 级，隔空在全黑里“看”出呼吸起伏和微振。 | 实现于 [`OpticalMicroMotionVibrometer`](../src/orbbec_pro/advanced_optics.py)：真机 `30×30` 平面 ROI 底噪实测 **`0.11458 mm`**；配合 `15%..85%` 截尾均值 + 8× 零填充 FFT + 短窗 BIC-GLS 精修输出 `RESPIRATION_BAND` / `MECHANICAL_VIBRATION`。 |
| **`850nm Cross-Spectral Glass/Fabric Signature`**<br>RGB + 850nm NIR + Speckle-Dropout Material ID | 透明玻璃会让深度全掉成 `0`（机器人会撞上去），黑衣服肉眼一样黑但有的在 850nm 红外下亮得像白衣。结合 RGB + 850nm IR + 二维空洞形状，既能揪出“隐形玻璃”又能分辩材质。 | 实现于 [`CrossSpectralMaterialScanner`](../src/orbbec_pro/advanced_optics.py)：`11×11` 椭圆核开运算滤除细窄遮挡影后报警 `SPECULAR_OR_GLASS_HAZARD`；同时区分 `NIR_TRANSPARENT_DARK_DYE`（`nir_rgb_ratio > 2.2`）、`CARBON_IR_ABSORPTIVE_DARK` 与 `HIGH_NIR_BIO_OR_FOLIAGE`。 |

---

## 7. 深水区底层寄存器、光学物理与工业安全质检（Deep-Water Silicon, Safety & Metrology, `v0.3.0`）

| 英文术语与全称 | 一句话物理本质（人话解释） | 在本机上的实测数值 / 调参指南 |
| --- | --- | --- |
| **`UVC Extension Unit (Sonix SN9C29x)`**<br>松翰桥片私有 UVC 扩展单元（`UnitID=3`） | 彩色摄像头内部松翰主控除了标准 UVC 亮度/白平衡外，还留了一个“工程后门”可以直读 ASIC、I2C CMOS、ISP 甚至 **SPI Flash** 寄存器。 | GUID `{28f03370-6311-4a2e-ba2c-6890eb334016}`，`ioctl 0xc0107521`；实测只读暴露 **`Sel 1..5`**（长度 `4, 8, 11, 11, 11 B`，`GET_INFO=0x03`）。**`Sel 3` 疑似 SPI Flash，严禁写入！** |
| **`Glass-to-Memory Pipeline Latency & Laser TDM`**<br>指令→光子端到端管线延迟与多机时分复用 | 给激光器发“关/开”命令只花半毫秒，但画面里散斑真正灭掉/亮回来要等传感器排空“上一帧卷帘曝光+完整曝光”（2 帧约 67 ms），而且 MX400 看门狗约 130 ms 后会自动重燃。 | 实测 [`deep_water_limits_report.json`](assets/deep_water_limits_report.json)：USB 写 `0.42–0.64 ms`，恢复延迟 **`66.26–68.69 ms`（均值 `67.434 ms` = `2.0` 帧）**，双机重叠 TDM 上限 **`2.951 Hz/cam`**（`338.9 ms` 周期）。动态 `30 Hz` 多机必须错开视场。 |
| **`7-Bit CMOS PGA Gain Cliff & Multi-Bracket HDR`**<br>7-Bit 模拟增益致盲悬崖与多档结构光 HDR | `IR_GAIN` 底层是个只有 7 位（`0..127`）的放大器旋钮；一旦硬拧到 `192` 不会报错，而是溢出回绕让红外画面瞬间全黑失明！正确做法是在 `<= 127` 内拍“低/中/高”三档合成高动态深度。 | **`gain=192` 致盲至 `ir_mean=0.00–0.79`、`valid=1.49%–6.86%`**！安全三档 **`(48,350)+(96,1049)+(96,3800)`** 可补回 **`+16,240 px (+5.29 pp, -12.20% 空洞)`**，且切换须等 **VSYNC** 双缓冲锁存。 |
| **`Edge Flying Pixels & 82° Grazing Incidence Cliff`**<br>边缘飞点与 `82°` 极端掠射角失效率悬崖 | 物体轮廓边上前后景像素容易“粘连拉丝”出悬空假点（飞点）；并且相机斜着擦边看光滑墙面超过 `82°` 时，散斑被拉成细线瞬间丢失大片深度。 | `SOFTWARE_FILTER=2` 削减 **`-22.93%`（`-425 px/帧`）** 边缘飞点，`HOLE_FILTER=0` 降低 **`-14.9%`** 边界闪烁；**`0°..82°`** 存活 `87.5%–93.3%`，**`> 82°`** 完整面片从 **`70.9%` 断崖跌至 `18.8%`**。 |
| **`ISO/TS 15066 Volumetric Safety Light-Curtain & TTC`**<br>协作机器人三维安全光幕与预计碰撞时间 | 在机械臂前方用不可见 3D 点云划出两层“虚拟隐形护罩”（黄区减速、红区急停），顺便算伸过来的手有多快、几秒后撞上（TTC），比传统单线光幕更防误闯且全黑有效。 | 实现于 [`VolumetricSafetyFence3D`](../src/orbbec_pro/embodied_advanced_apps.py)：`5` 帧滑动窗 OLS 估速 + `TTC < 0.60 s` 预测急停 + `0%–100%` 确定性 `speed_override_scale`，单帧追踪仅约 **`3.2 ms`**。 |
| **`2.5D Divergence-Theorem Riemann Volume Cubing & Planarity QA`**<br>散度定理黎曼体积积分材积测量与平面度质检 | 斜着拍纸箱容易把“遮挡阴影”也算进体积里；把表面每个小三角形严格垂直投影到拟合底面上积分，侧壁阴影面积自动为 0，顺便能把桌面的毫米级鼓包/凹坑涂成红蓝质检图。 | 实现于 [`VolumetricMetrologyInspector3D`](../src/orbbec_pro/embodied_advanced_apps.py)：`15°` 倾斜台面实测方盒误差 **`-0.03%`** / 半球 **`-2.54%`**；输出 OBB、泡重、平面度 RMS 与 `GRADE_A_PRECISION` / `DEFECT_WARPED` 评级。 |

---

## 附：Web Studio 里的三态术语与交互设计

为了让“专业感”和“看得懂”同时拉满，Web 4-Tab Workbench（`3D Studio | Embodied Robotics | Optical Physics | Silicon Limits`）内置了三件套（详见 [README.md §3.2](../README.md#32-启动-4-tab-工业级-webgl-3d-工作台推荐-ssh--无头服务器)）：
1. **右上角 `EN·中 / EN / 中文` 三态切换**：默认推荐 **`EN·中`（专业双语）**，保留行业英文缩写并附简明中文释义；可一键切纯 `EN`（论文/录屏模式）或纯 `中文`（演示模式）。
2. **悬停硬件物理百科气泡（`#pro-tooltip`）**：鼠标悬停在任意指标/按钮上即可弹出该参数的物理本质、单位与本机调参建议，不污染主界面视觉密度。
3. **内置可搜索词典抽屉（`📖 词典`）**：随时展开按中英文关键字即时检索，与本篇 [`TERMINOLOGY_GUIDE.md`](TERMINOLOGY_GUIDE.md) 保持内容一致。
