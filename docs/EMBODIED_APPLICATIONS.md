# orbbec-pro v0.2.0 具身智能与跨界高阶光学应用工程指南

> 在摸清 Orbbec Astra Pro 的硅片物理极限（见 [`docs/HARDWARE_LIMITS_BENCHMARK.md`](HARDWARE_LIMITS_BENCHMARK.md)）之后，`orbbec-pro v0.2.0` 将这台百元级经典结构光相机直接打造成了**五大生产级空间感知引擎**，全部采用向量化纯几何/信号处理实现（无重型深度学习依赖、CPU 实时运行），并统一接入 **4-Tab 工业级 Web Workbench** 与 **14 个 `orbbec-pro` CLI 子命令**。

---

## 总览：4-Tab Web 工作室与五大核心引擎映射

启动 Web 工作台：`uv run orbbec-pro studio --host 0.0.0.0 --port 8765`

| Web Workbench 标签页 | 对应核心引擎 / 数据源 | 核心模块与类名 | 关联 CLI 子命令 |
| --- | --- | --- | --- |
| **Tab 1: `3D Studio`** | 实时 RGB-D 点云、1280×1024 IR 三模式滤镜、活体防伪、骨骼手势、双麦雷达 | `hal.py`, `pointcloud.py`, `perception_3d.py`, `audio_array.py` | `studio`, `capture-all`, `pointcloud`, `laser-ir-compare`, `audio-doa`, `face-liveness`, `body-3d` |
| **Tab 2: `Embodied Robotics`** | 应用 1：桌面 6-DoF 抓取规划<br>应用 2：2.5D BEV 占据导航 + 声源三维锁定 + VLA 场景图 | [`embodied_robotics.py`](../src/orbbec_pro/embodied_robotics.py)：`TabletopGraspPlanner3D`, `MobileNavigationEngine3D`, `build_vla_scene_graph` | `grasp-6dof`, `nav-bev` |
| **Tab 3: `Optical Physics`** | 应用 3：多帧 Welford 超融合 `.OBJ` 网格重建<br>应用 4：非接触光学微振仪与全黑呼吸监测<br>应用 5：850nm 跨光谱材质与隐形玻璃防撞检测 | [`advanced_optics.py`](../src/orbbec_pro/advanced_optics.py)：`MultiFrameMeshReconstructor3D`, `OpticalMicroMotionVibrometer`, `CrossSpectralMaterialScanner` | `reconstruct-mesh`, `vibrometer`, `spectral-material` |
| **Tab 4: `Silicon Limits`** | 真机裸金属寄存器、S2D 查找表、USB 带宽矩阵与 $\sigma_z(Z)$ 精度包络线可视化 | [`hardware_limits_report.json`](assets/hardware_limits_report.json) | `benchmark-limits` |

---

## 应用 1：具身桌面三维分割、OBB 计量与 6-DoF 平行夹爪抓取规划

- **核心类**：`orbbec_pro.embodied_robotics.TabletopGraspPlanner3D`
- **坐标系约定**：右手系相机度量坐标系（毫米），`+X` 向右，`+Y` 向下，`+Z` 向前。
- **典型工作区间**：`0.45 m – 1.2 m`（依托 `100µm` 模式单帧 `0.39–0.48 mm` 精度）。

### 算法流水线与数学公式

1. **向量化确定性 RANSAC + 2 轮协方差精修支撑面拟合（`_fit_plane_ransac_svd`）**：
   - 采样 `stride=2` 点云（范围 `350..3200 mm`），单次 BLAS 矩阵乘法并行评估 `90` 组平面假设 $\mathbf{n}\cdot\mathbf{P} + d = 0$（内点阈值 `14.0 mm`）。
   - 对内点执行 2 轮精确协方差矩阵最小特征向量求解并定向法向量朝向相机（$d > 0$），输出 `SupportPlane3D`（法向量、倾角 `camera_tilt_deg`、RMS 残差与桌面距离）。
2. **2D 面内连通域 + 高度悬崖边断裂聚类（`_cluster_foreground_points`）**：
   - 将平面上方 `[min_obj_height_mm, max_obj_height_mm]`（默认 `18..550 mm`）前景点投影到正交基 $(\mathbf{e}_1, \mathbf{e}_2)$，先做 `15 mm` 网格粗连通域。
   - 再建立 `4 mm` 列最大高度图与图像 4 邻域图：若相邻像素存在明显高度悬崖（$\Delta h_{\text{col}} > 24\text{ mm}$ 且 $(\Delta u_{\text{plane}} > 5.5\text{ mm} \lor \Delta h > 12\text{ mm})$），主动切断边连接，**分离紧挨摆放的不同高度物体**。
3. **等密度 2D PCA / `minAreaRect` 定向包围盒（OBB）计量**：
   - 在 `4 mm` 网格去重后再做 2D 协方差特征分解（防止近端/大斜面点密度偏置歪斜主轴）；对近正方形底面（长宽比 `< 1.35`）额外比较 `cv2.minAreaRect`，取更紧凑面积者。
   - 严格保证 `length_mm >= width_mm`，计算体积 `volume_cm3` 与 8 个 3D OBB 角点。
4. **6-DoF 顶抓位姿、双侧指槽防碰撞检验与综合评分**：
   - 进近向量 $\mathbf{a} = -\mathbf{n}$，夹爪开合轴沿短轴 $\mathbf{j} = \mathbf{v}_{\min}$，预留 `16.0 mm` 安全余量：`jaw_opening_mm = width_mm + 16.0`。
   - **双侧 `18 mm` 指槽避障（`_check_bilateral_clearance`）**：沿短轴外侧 `[hw+2, hw+20] mm` 检查其他物体点云，任一侧撞点 `>= 5` 即判 `clearance_ok = False`。
   - 综合质量分：`0.35 * width_score + 0.25 * density_score + 0.25 * clearance_score + 0.15 * range_score`。

### CLI 与 Python SDK 调用

```bash
# 查看参数并运行桌面 6-DoF 抓取规划
uv run orbbec-pro grasp-6dof --help
uv run orbbec-pro grasp-6dof
```

```python
import cv2
from orbbec_pro.embodied_robotics import TabletopGraspPlanner3D
from orbbec_pro.hal import AstraProCamera
from orbbec_pro.types import DepthPrecision

planner = TabletopGraspPlanner3D(max_gripper_mm=95.0, min_obj_height_mm=18.0, max_obj_height_mm=550.0)
with AstraProCamera(precision=DepthPrecision.UM_100, enable_depth=True, enable_rgb=True) as cam:
    bundle = cam.read_synced()
    result = planner.analyze(bundle)
    if result.best_grasp_id is not None:
        best = next(o for o in result.objects if o.object_id == result.best_grasp_id)
        print(
            f"Best #{best.object_id}: XYZ={best.grasp_center_xyz_mm} mm | "
            f"LWH={best.dimensions_lwh_mm} mm | Open={best.jaw_opening_mm:.1f} mm | "
            f"RPY={best.rpy_deg} deg | Score={best.quality_score:.3f}"
        )
    hud = planner.render_grasp_hud(bundle, result)
    cv2.imwrite("output/grasp_6dof_hud.png", hud)
```

---

## 应用 2：移动机器人 2.5D 鸟瞰占据地图（BEV）、120 线虚拟激光雷达与全黑声源三维锁定

- **核心类与函数**：`MobileNavigationEngine3D`、`build_vla_scene_graph`（[`embodied_robotics.py`](../src/orbbec_pro/embodied_robotics.py)）
- **输出网格语义**：`BEV_UNKNOWN (0)` / `BEV_FREE_SPACE (1)` / `BEV_OBSTACLE (2)` / `BEV_OVERHANG_HAZARD (3)`（默认 `4000 mm` 量程、`25 mm` 栅格 = `160×160`）。

### 算法流水线与数学公式

1. **双模地面感知分类**：
   - 优先在画面下半幅做带法向约束（$|n_y| \ge 0.65$）的地面 RANSAC 拟合：离地 `±35 mm` 判自由地面，`(35, 1200] mm` 判实体障碍，`> 1200 mm` 判**悬空危险物（Overhang Hazard，如悬空桌板/门框）**。
   - 若地面不可见（平视相机模式），自动切换为相机坐标 $Y$ 轴通行带 `clearance_y_range_mm = (-500, 650) mm`。
   - 栅格覆写优先级：`OBSTACLE > OVERHANG_HAZARD > FREE_SPACE > UNKNOWN`。
2. **120 线虚拟 2D 激光雷达与向量化 Ray-Casting 自由区**：
   - 在水平视场 `[-29.3°, +29.3°]` 内划分 `120` 根角 bin，每线取障碍物水平距离 $r = \sqrt{x^2 + z^2}$ 的 **5 分位最近回波**（抑制孤立飞点噪声）。
   - 沿每条射线严格在“障碍前方 `45 mm`”范围内执行向量化射线投射填充 `BEV_FREE_SPACE`。
3. **车体宽度膨胀最优走廊规划（`_plan_best_corridor`）**：
   - 对每组候选航向 $\theta$ 计算所有障碍物的纵向距离 $d_{\text{fwd}} = r\cos(\Delta\theta)$ 与横向间距 $d_{\text{lat}} = r|\sin(\Delta\theta)|$；当 $d_{\text{lat}} \le W_{\text{robot}}/2$（默认半宽 `210 mm`）即判定该航向受阻。
   - 综合走廊净空、角余量与直行偏置得分：`scores = clear_dist + 18.0 * corridor_ang_margin - 2.0 * |θ|`；安全等级门限：`> 1000 mm` → `CLEAR`，`550..1000 mm` → `CAUTION`，`< 550 mm` → `EMERGENCY_STOP`。
4. **声源 DOA 射线与 3D 几何锁定（`_fuse_audio_target`）**：
   - 当双麦 GCC-PHAT 置信度 `>= 0.25` 时，在方位角 `±8°` 锥体内优先匹配 6-DoF 桌面物体质心，其次匹配最近障碍簇中位 3D 坐标 `(X, Y, Z)`，**实现 0-Lux 全黑环境下“听声锁三维坐标”**。

### CLI、Python SDK 与 VLA / LLM 场景图对接

```bash
uv run orbbec-pro nav-bev --help
uv run orbbec-pro nav-bev
```

```python
import json
import cv2
from orbbec_pro.audio_array import capture_audio_chunk, estimate_sound_doa
from orbbec_pro.embodied_robotics import (
    MobileNavigationEngine3D,
    TabletopGraspPlanner3D,
    build_vla_scene_graph,
)
from orbbec_pro.hal import AstraProCamera
from orbbec_pro.types import DepthPrecision

grasp_planner = TabletopGraspPlanner3D()
nav_engine = MobileNavigationEngine3D(robot_width_mm=420.0, max_range_mm=4000.0, cell_size_mm=25.0)

with AstraProCamera(precision=DepthPrecision.MM_1, enable_depth=True, enable_rgb=True) as cam:
    bundle = cam.read_synced()
    tel = cam.get_telemetry()

doa = estimate_sound_doa(capture_audio_chunk(0.8))
grasp_res = grasp_planner.analyze(bundle)
nav_res = nav_engine.analyze(bundle, doa=doa, grasp_objects=grasp_res.objects)

# 一键生成确定性、可直接喂给 VLA / LLM Planner 的结构化世界状态 JSON
scene_graph = build_vla_scene_graph(tel, grasp_res, nav_res)
print(json.dumps(scene_graph["action_recommendations"], indent=2))
cv2.imwrite("output/nav_bev_hud.png", nav_engine.render_bev_hud(nav_res))
```

`build_vla_scene_graph()` 顶层键：`coordinate_frame`、`sensor_telemetry`、`support_plane`、`manipulable_objects_6dof`、`best_grasp_id`、`navigation_corridor`、`acoustic_attention_3d`、`action_recommendations`、`timings_ms`。

---

## 应用 3：多帧 Welford 方差加权超融合 `.OBJ` 网格重建与三维光度法线图

- **核心类**：`orbbec_pro.advanced_optics.MultiFrameMeshReconstructor3D`
- **解决痛点**：单帧结构光在 `2–4 m` 存在明显量化台阶与散斑抖动，且普通三角化会在前后景跳变处拉出难看的“橡皮膜伪面（rubber-sheet artifacts）”。

### 算法流水线与数学公式

1. **在线 Welford 均值/方差超融合与连续突变复位（`push_frame`）**：
   - 仅当 $|z - \mu| \le \text{outlier\_jump\_mm}$（默认 `30.0 mm`）时执行向量化递推更新：
     $$\delta = z - \mu, \quad \mu \leftarrow \mu + \frac{\delta}{n}, \quad M_2 \leftarrow M_2 + \delta(z - \mu)$$
   - 若单样本首帧为飞点则直接替换；若已稳定像素（$n \ge 2$）连续 `>= 3` 帧出现超限跳变，自动判定为真实场景切换并复位累加器。同步在深度网格上累积配准 RGB 均值着色。
2. **阶跃门控双边平滑与无伪影光度法线图（`_estimate_normals`）**：
   - 在求梯度前做 `5×5` 阶跃门控双边预平滑（门限 $\min(18.0, 0.5\times\text{max\_edge\_step\_mm})$），绝不跨深度断层糊边。
   - 计算水平/垂直中心或单侧切向量 $\mathbf{T}_u, \mathbf{T}_v$，求 $\mathbf{N} = \mathbf{T}_v \times \mathbf{T}_u$ 并强制朝向相机（$n_z \le 0$），编码标准法线色图：`R=(nx+1)/2, G=(-ny+1)/2, B=(-nz+1)/2`。
3. **阶跃剔除（Step-Culled）`.OBJ` 网格导出（`export_obj`）**：
   - 对每个 `2×2` 网格面片检验四边与对角线最大深度差：超过 `max_edge_step_mm`（默认 `35.0 mm`）的面片直接丢弃，**彻底消除背景墙与前景物体间的拉丝假三角形**。导出标准 Wavefront `.OBJ`（含顶点 RGB 色彩与 `vn` 法向量），可直接导入 Blender / MeshLab。

### CLI 与 Python SDK 调用

```bash
uv run orbbec-pro reconstruct-mesh --help
uv run orbbec-pro reconstruct-mesh
```

```python
import cv2
from orbbec_pro.advanced_optics import MultiFrameMeshReconstructor3D
from orbbec_pro.hal import AstraProCamera
from orbbec_pro.types import DepthPrecision

recon = MultiFrameMeshReconstructor3D(outlier_jump_mm=30.0, min_valid_count=3, max_edge_step_mm=35.0)
with AstraProCamera(precision=DepthPrecision.UM_100, enable_depth=True, enable_rgb=True) as cam:
    for _ in range(16):
        b = cam.read_synced()
        recon.push_frame(b.depth, rgb=b.rgb)

res = recon.finalize(mesh_stride=2)
obj_path, n_verts, n_tris = recon.export_obj("output/fused_scene.obj", mesh_stride=2)
print(f"Fused {res.frames_integrated} frames | median_sigma={res.median_sigma_mm:.3f} mm | {n_verts}v / {n_tris}f -> {obj_path}")
cv2.imwrite("output/normals.png", res.normal_map_bgr)
```

---

## 应用 4：跨界高阶应用 1 — 非接触式亚毫米光学微振仪与全黑隔空呼吸监测

- **核心类**：`orbbec_pro.advanced_optics.OpticalMicroMotionVibrometer`
- **物理原理**：单像素在 `1.2 m` 处的硬件量化步长约 `3–4 mm`，但对一个平坦的 $N$ 像素 ROI（如胸腔或机械面板 `64×64 = 4096 px` 或 `30×30 = 900 px`）做非相关噪声空间平均后，方差按 $1/N$ 坍缩（标准差按 $1/\sqrt{N}$ 下降）。真机实测 `30×30` ROI 均值底噪已低至 **`0.11458 mm`**，可提取 **`20–80 µm` 级轴向微动**，且 **850nm 主动激光在 0-Lux 全黑环境下照常工作**。

### 算法流水线与数学公式

1. **积分图 $O(1)$ 自动 ROI 选择（`auto_select_roi`）**：在 `[350..2500 mm]` 前景中结合有效率、居中权重、近距权重与表面平滑度自动锁定最佳 `64×64` 测振贴片。
2. **抗飞点截尾均值提取**：相对基准中值深度 ±`60.0 mm` 滤除边缘飞点，每帧计算 **`15%..85%` 截尾均值（trimmed mean）**，定义正向位移为靠近相机（$\Delta Z = -(z - \bar{z})$）。
3. **重采样去趋势 + 8× 零填充 Hann 窗 FFT**：存在帧间抖动时先均匀时间重采样并线性去趋势；对短窗口（周期数 `< 3`）额外引入 **BIC 选择广义最小二乘（GLS）正弦精修**（对比纯振荡 vs 线性漂移+振荡模型），显著抑制瑞利泄漏误差。
4. **物理状态自动判决（`motion_regime`）**：
   - `RESPIRATION_BAND`：`0.10 – 0.75 Hz`（`6–45 BPM`）且 `peak_to_peak_mm >= 0.35 mm`；
   - `MECHANICAL_VIBRATION`：`> 0.75 Hz` 且 `peak_to_peak_mm >= 0.15 mm`；
   - `STATIC_NOISE_FLOOR`：低于上述门限。

### CLI 与 Python SDK 调用

```bash
uv run orbbec-pro vibrometer --help
uv run orbbec-pro vibrometer
```

```python
import cv2
from orbbec_pro.advanced_optics import OpticalMicroMotionVibrometer
from orbbec_pro.hal import AstraProCamera
from orbbec_pro.types import DepthPrecision

vib = OpticalMicroMotionVibrometer(band_tolerance_mm=60.0, trim_fraction=0.15)
frames = []
with AstraProCamera(precision=DepthPrecision.UM_100, enable_depth=True, enable_rgb=False) as cam:
    for _ in range(180):  # ~6 秒 @ 30 FPS
        frames.append(cam.read_synced().depth)

res = vib.analyze_sequence(frames)
print(
    f"Regime={res.motion_regime} | Freq={res.dominant_freq_hz:.2f} Hz ({res.rate_bpm:.1f} BPM) | "
    f"P2P={res.peak_to_peak_mm:.3f} mm | SNR={res.spectral_snr_db:.1f} dB"
)
cv2.imwrite("output/vibrometer_hud.png", vib.render_vibrometer_hud(res, ref_depth=frames[0]))
```

---

## 应用 5：跨界高阶应用 2 — RGB + 850nm 近红外跨光谱材质鉴别与“隐形透明玻璃/镜面”防撞检测

- **核心类**：`orbbec_pro.advanced_optics.CrossSpectralMaterialScanner`
- **解决痛点**：传统激光雷达与深度相机面对透明玻璃门、落地窗或镜面时，深度图直接返回 `0` 空洞（机器人会直接撞上去！），且普通算法极易把物体边缘细窄的双目遮挡阴影误报为玻璃。

### 跨光谱五分类物理判据（`class_map` 值 `0..5`）

1. **玻璃 / 镜面防撞检测（`CLASS_SPECULAR_OR_GLASS_HAZARD = 1`）**：
   - 先对 `depth == 0` 掩膜用 **`11×11` 椭圆核执行形态学开运算（`MORPH_OPEN`）**，**彻底抹除 `< 10 px` 的细窄双目遮挡边影**，仅保留真实的二维块状空洞岛（面积 `>= 150 px`）。
   - 在空洞岛内满足 **可见光可见纹理/亮度（`mean_luma >= 22` 且存在梯度或较高亮度）** 或 **850nm IR 强眩光反射（`>= 15%` 像素 `ir_norm >= 0.92`）**，立即拉响红色 **`GLASS / SPECULAR HAZARD!`** 告警框！
2. **有效深度表面 850nm/RGB 跨光谱材质分类**：
   - **`CLASS_HIGH_NIR_BIO_OR_FOLIAGE (4)`**：生物组织 / 皮肤 / 绿植（`52 <= luma <= 220`, `ir_norm > 0.45`, `nir_bg_ratio > 1.45`, `ir_norm > 1.25 * rgb_norm`）— 利用“红边/近红外高反射”特征；
   - **`CLASS_NIR_TRANSPARENT_DARK_DYE (2)`**：黑衣/功能性暗色染料织物（肉眼极黑 `luma < 52`，但在 **850nm 下反而强反射** `ir_norm > 0.48` 且 `nir_rgb_ratio > 2.2`）；
   - **`CLASS_CARBON_IR_ABSORPTIVE_DARK (3)`**：碳黑 / 阳极氧化黑金属 / 橡胶（可见光与 850nm **双黑吸光** `luma < 52` 且 `ir_norm <= 0.35`）；
   - **`CLASS_STANDARD_DIFFUSE_MATTE (5)`**：普通漫反射哑光表面；
   - **`CLASS_UNCLASSIFIED (0)`**：细窄遮挡阴影或无效区。

### CLI 与 Python SDK 调用

```bash
uv run orbbec-pro spectral-material --help
uv run orbbec-pro spectral-material
```

```python
import cv2
from orbbec_pro.advanced_optics import CrossSpectralMaterialScanner
from orbbec_pro.hal import AstraProCamera
from orbbec_pro.types import DepthPrecision

scanner = CrossSpectralMaterialScanner(occlusion_kernel_px=11, min_glass_area_px=150)
with AstraProCamera(precision=DepthPrecision.UM_100, enable_depth=True, enable_rgb=True, enable_ir=True) as cam:
    bundle = cam.read_synced()

res = scanner.analyze(bundle)
print(f"Glass hazard={res.glass_hazard_detected} ({len(res.glass_hazard_bboxes)} boxes) | NIR/RGB={res.nir_rgb_ratio_mean:.2f}")
print("Class ratios:", {k: round(v, 4) for k, v in res.class_ratios.items()})
cv2.imwrite("output/spectral_material_hud.png", scanner.render_material_hud(bundle, res))
```

> **提示**：若希望同时获得 `30 FPS` 满帧率深度与红外进行实时玻璃/材质检测，请保持 IR 为 `640×480`（`triple_vga_depth_rgb_ir640`, `29.72 FPS`）；仅在静态精细材质识别时切换 `1280×1024` IR（会触发共享 CMOS 时钟锁定至 `7.35 FPS`，详见 [`HARDWARE_LIMITS_BENCHMARK.md §2.3`](HARDWARE_LIMITS_BENCHMARK.md#23-三大关键底层架构发现)）。

---

*延伸阅读*：
- **底层寄存器与物理极限白皮书**：[`docs/HARDWARE_LIMITS_BENCHMARK.md`](HARDWARE_LIMITS_BENCHMARK.md)
- **核心术语物理词典**：[`docs/TERMINOLOGY_GUIDE.md`](TERMINOLOGY_GUIDE.md)
- **Linux 实战排障与开发手册**：[`docs/LINUX_PLAYBOOK.md`](LINUX_PLAYBOOK.md)
