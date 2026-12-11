# ReBot DM / RS 机械臂动力学参数辨识与轨迹控制

本项目面向 **ReBot B601-DM**（`dm`）与 **ReBot B601-RS**（`rs`）两款 6 轴机械臂，提供从**激励轨迹生成 → 实机数据采集 → 物理可行性动力学参数辨识 → 重力补偿测试 → 测地线 / 直线轨迹规划与 MIT 前馈控制**的完整工程闭环。

---

## 核心功能

1. **多段平滑激励轨迹生成（`src/dynamic_joint_generator.py`）**
   - 生成 $C^2$ 连续的多段周期傅里叶激励轨迹（含 0 位五次多项式平稳起步/回零、自碰撞检测、桌面高度限制、臂展与静重力矩约束）。
   - 同时导出实机采集用轨迹（`result/generate_traj/`）与 MuJoCo 1:1 仿真验证数据（`result/sim_<model>/`）。
2. **实机轨迹流式采集（`src/collect_hardware_dynamic.py`）**
   - **DM**：支持串口（`serial`，默认 `COM16`）与 PCAN（`pcan`），采用 `POS_VEL` 模式采集；
   - **RS**：通过 PCAN（`can0`），采用 `MIT` 模式流式采集，遇大跳变自动五次多项式平滑插值。
3. **两阶段无 CAD 先验物理可行性动力学辨识（`src/identify_dynamics.py`）**
   - **两阶段架构**：锁定 `result/static_id/` 中的实测静力学重力模型 $g_{\text{static}}(q)$，动力学阶段扣除重力后仅辨识 **惯量 + 科氏力/离心力 + 摩擦**；
   - **无 CAD 先验物理可行性凸优化（SDP / FISTA）**：对 6 个连杆的 $4 \times 4$ 伪惯量矩阵施加半正定锥约束 $J_i \succeq 10^{-4} I_4$ 与摩擦非负约束 $f_v, f_c \ge 0$，**不依赖 CAD 惯量先验**，数学上严格保证任意位形下惯量矩阵 $M_{\text{id}}(q)$ 100% 正定（SPD）。
4. **实机重力补偿 / 零力拖动测试（`src/gravity_compensation_test.py`）**
   - 读取两阶段 `.npz` 中的静力学重力与动力学库仑摩擦，支持启动力矩软斜坡拉升、关节力矩硬限幅与可选比例库仑摩擦补偿（`--fc-scale`）。
5. **100 Hz 交互式测地线与直线轨迹控制（`src/geodesic_planner.py` / `src/interactive_geodesic_control.py`）**
   - **黎曼测地线规划**：基于辨识质量矩阵 $M_{\text{id}}(q)$ 最小化路径动能并自动避开奇异点；
   - **笛卡尔直线模式（MoveL）**：$C^2$ 平滑梯形匀速曲线（中间 80% 严格匀速）+ 热启动自适应阻尼 IK（直线精度 `< 0.1 mm`）；
   - **实机安全保护**：Windows 亚毫秒精准 100 Hz 定时、超速/不可达/穿奇异区自动安全拦截、实时打印跟踪 RMSE 与实测 Z 范围。
6. **辨识结果导出物理可实现的 URDF（`src/export_identified_urdf.py`）**
   - 联合匹配静力学重力与动力学惯量/科氏力辨识结果，在伪惯量正定锥 $J_i \succeq 10^{-4} I_4$ 上重构物理合法的连杆 `<inertial>`，并写入关节 `<dynamics damping friction/>`；
   - 不可观测/未辨识参数（如 `base_link`、`link1` 质量与全部视觉/碰撞网格、关节限位）自动保留原 URDF 数值，导出后自动通过 Pinocchio 重新加载完成闭环校验。

---

## 目录结构

```text
Dynamic Parameter Identification/
├── config/
│   ├── rebotDM.yaml                # DM 采集用电机配置（POS_VEL）
│   ├── rebotDM_gravity.yaml        # DM 重力补偿配置（MIT, kp=0, kd=0）
│   ├── rebotDM_traj.yaml           # DM 轨迹控制配置（MIT 闭环增益与限位）
│   ├── rebotRS.yaml                # RS 采集用电机配置（MIT）
│   ├── rebotRS_gravity.yaml        # RS 重力补偿配置（MIT, kp=0, kd=0）
│   └── rebotRS_traj.yaml           # RS 轨迹控制配置（MIT 闭环增益与限位）
├── reBot-B601_DM_fixend/           # DM URDF 与 MuJoCo XML / Mesh
├── reBot-B601-RS_fixend/           # RS URDF 与 MuJoCo XML / Mesh
├── result/
│   ├── generate_traj/              # 生成的训练/验证激励轨迹（.csv / .npz）
│   ├── sim_<model>/                # MuJoCo 仿真基准数据
│   ├── hardware_<model>/           # 实机采集的训练/验证原始记录（.csv）
│   ├── static_id/                  # 静力学辨识结果（两阶段默认读取）
│   └── ident_<model>_<mode>/       # 辨识参数（.npz/.csv）、报告（.json）与拟合图（.png）
└── src/
    ├── dynamic_joint_generator.py  # 步骤 1：激励轨迹生成与仿真数据采集
    ├── collect_hardware_dynamic.py # 步骤 2：DM / RS 实机轨迹采集
    ├── identify_dynamics.py        # 步骤 3：动力学参数辨识与验证分析
    ├── gravity_compensation_test.py# 步骤 4：实机重力补偿 / 零力拖动测试
    ├── geodesic_planner.py         # 测地线 & MoveL 直线规划核心模块
    ├── interactive_geodesic_control.py # 步骤 5：100 Hz 交互式键盘轨迹控制
    ├── export_identified_urdf.py   # 步骤 6：根据辨识结果导出物理可实现的 URDF
    └── rebotArm_handle.py          # DM / RS 底层电机通信封装
```

---

## 环境依赖

请先激活包含 Pinocchio、MuJoCo 与 `motorbridge` 的 Python 环境（例如 `conda activate pyqt_bullet`），确保 `python` 可直接调用。

核心依赖：`numpy`、`scipy`、`pinocchio`、`mujoco`、`pyyaml`、`matplotlib`、`motorbridge`。

---

## 完整使用流程（DM / RS 示例）

> 以下示例均在项目根目录下运行。

### 步骤 1：生成激励轨迹与仿真数据

#### RS 示例
```powershell
# 带 MuJoCo 可视化预览（默认 6 段训练 + 2 段验证，50Hz）
python src\dynamic_joint_generator.py --model rs

# 无头高速生成（不弹窗）
python src\dynamic_joint_generator.py --model rs --headless
```

#### DM 示例
```powershell
# 带 MuJoCo 可视化预览
python src\dynamic_joint_generator.py --model dm

# 无头高速生成
python src\dynamic_joint_generator.py --model dm --headless
```

输出文件：
- 实机轨迹：`result/generate_traj/<model>_{train,val}_traj.{csv,npz}`
- 仿真数据：`result/sim_<model>/<model>_{train,val}_sim_records.{npz,csv}`

---

### 步骤 2：实机数据采集

初次上机建议先 `--dry-run` 检查连续性，再用 `--speed 0.5` 慢速试跑确认无碰撞，确认安全后再用 `--speed 1.0` 正式采集。

#### RS 示例（PCAN `can0`，MIT 模式）
```powershell
# 1. 离线检查轨迹连续性
python src\collect_hardware_dynamic.py --model rs --split train --dry-run

# 2. 0.5 倍速安全试跑
python src\collect_hardware_dynamic.py --model rs --split train --channel can0 --speed 0.5

# 3. 1.0 倍速正式采集训练集与验证集
python src\collect_hardware_dynamic.py --model rs --split train --channel can0 --speed 1.0
python src\collect_hardware_dynamic.py --model rs --split val --channel can0 --speed 1.0
```

#### DM 示例（串口 `COM16` 或 PCAN `can0`，POS_VEL 模式）
```powershell
# 1. 离线检查轨迹连续性
python src\collect_hardware_dynamic.py --model dm --split train --dry-run

# 2. 串口 COM16 正式采集训练集与验证集（若走 PCAN 则传 --transport pcan --channel can0）
python src\collect_hardware_dynamic.py --model dm --split train --transport serial --channel COM16 --speed 1.0
python src\collect_hardware_dynamic.py --model dm --split val --transport serial --channel COM16 --speed 1.0
```

输出文件：`result/hardware_<model>/<model>_{train,val}_real_records.csv`

---

### 步骤 3：动力学参数辨识与验证

> **前置准备（复制静力学辨识结果）**：
> 运行实机辨识（`--mode real`）前，需先将**静力学参数辨识项目** `result/` 目录下的 `id_dm` 和 `id_rs` 文件夹复制到本项目的 **`result/static_id/`** 目录下，目录结构如下：
> ```text
> result/static_id/
> ├── id_dm/real/dm_static_robust_wls.npz
> └── id_rs/real/rs_static_robust_wls.npz
> ```

`--mode real` 下会自动加载 `result/static_id/id_<model>/real/<model>_static_robust_wls.npz` 执行**两阶段无 CAD 物理可行性 SDP**（锁定静力学重力，仅辨识惯量 + 科氏力 + 非负摩擦，保证 $M_{\text{id}}(q)$ 100% 正定；也可通过 `--static-params` 指定自定义静力学文件）。

#### RS 示例
```powershell
# 仿真数据基准验证（验证回归矩阵与代码精度，RMSE ~ 1e-5 Nm）
python -u src\identify_dynamics.py --model rs --mode sim --no-plot

# 实机两阶段辨识（自动加载 result/static_id/id_rs/real/rs_static_robust_wls.npz）
python -u src\identify_dynamics.py --model rs --mode real --vel-mode diff --trim-edges 100 --filter-cutoff 2.5
```

#### DM 示例
```powershell
# 仿真数据基准验证
python -u src\identify_dynamics.py --model dm --mode sim --no-plot

# 实机两阶段辨识（自动加载 result/static_id/id_dm/real/dm_static_robust_wls.npz）
python -u src\identify_dynamics.py --model dm --mode real --vel-mode diff --trim-edges 80 --filter-cutoff 2.5
```

输出文件（位于 `result/ident_<model>_<mode>/`）：
- `<model>_<mode>_identified_params.npz`：辨识参数包（含两阶段静力学重力字段、`beta_inertial`、`pi_phys`、`fv`、`fc` 等）
- `<model>_<mode>_identified_params.csv`：参数明细表
- `<model>_<mode>_report.json`：数据充分性、$M(q)$ 正定性检查与训练/验证集精度报告
- `<model>_<mode>_val_torque_fit.png`：验证集 6 关节实测 vs 预测力矩对比图

---

### 步骤 4：实机重力补偿 / 零力拖动测试

**重力参数来源与原因说明**：
- 本测试默认加载步骤 3 生成的两阶段参数包 `result/ident_<model>_real/<model>_real_identified_params.npz`，其中的**重力补偿项直接使用内嵌的静力学参数辨识结果**（`static_idx_g`、`static_pi_g`、`static_offset`，源自 `result/static_id/id_<model>/real/<model>_static_robust_wls.npz`），而可选的库仑摩擦补偿项（`--fc-scale`）使用动力学阶段辨识的非负摩擦 `fc`。
- **为什么重力补偿采用静力学辨识结果？**
  1. **姿态覆盖更完整，无外推偏移**：动态激励轨迹受安全和力矩限制，往往难以完整覆盖深折叠、高举或夹爪竖直向上等边界姿态；若直接用动态轨迹联合辨识重力，外推到未覆盖姿态时易出现 `0.2~0.3 Nm` 偏差（导致机械臂向后仰）。静力学辨识在静止多姿态下采集，覆盖范围更全，重力模型全局更准确。
  2. **无动态摩擦与惯性耦合干扰**：静力学采集几乎没有速度与加速度项，不会把动态摩擦、滤波相位误差或传感器零偏误吸收进重力项；锁定静力学重力后，动力学辨识阶段只需专注拟合“惯量 + 科氏力 + 摩擦”，两阶段解耦后重力悬停和动态前馈都更稳定。

> 使用前请确认 `config/rebotRS_gravity.yaml` / `config/rebotDM_gravity.yaml` 中各关节均为 `MIT` 模式且 `kp: 0.0, kd: 0.0`（脚本会自动校验并在退出时平缓卸力，**按 `Ctrl+C` 前请先扶稳机械臂**）。

#### RS 示例
```powershell
# 1. 离线核对补偿力矩数值
python src\gravity_compensation_test.py --model rs --dry-run

# 2. 真机纯重力悬停测试（默认加载两阶段 .npz）
python src\gravity_compensation_test.py --model rs --channel can0

```

#### DM 示例
```powershell
# 1. 离线核对补偿力矩数值
python src\gravity_compensation_test.py --model dm --dry-run

# 2. 真机纯重力悬停测试（串口 COM16）
python src\gravity_compensation_test.py --model dm --transport serial --channel COM16

# 3. 叠加 30% 库仑摩擦补偿（DM 摩擦较大，建议从 0.3 起调）
python src\gravity_compensation_test.py --model dm --transport serial --channel COM16 --fc-scale 0.3
```

---

### 步骤 5：100 Hz 交互式轨迹规划与前馈控制

> 运行前请确保 `config/rebotRS_traj.yaml` / `config/rebotDM_traj.yaml` 中各关节的 `MIT` 增益 `kp / kd` **为合理的非零闭环值**（切勿设为 `0.0`，否则会变成纯开环）。

#### 启动命令

```powershell
# RS 实机交互控制（默认 100 Hz，--fric-scale 0.0 纯重力+惯量/科氏力前馈）
python src\interactive_geodesic_control.py --model rs --channel can0

# DM 实机交互控制（串口 COM16；若走 PCAN 传 --transport pcan --channel can0）
python src\interactive_geodesic_control.py --model dm --transport serial --channel COM16

# 离线交互模拟（默认弹出 MuJoCo 3D 实时动画预览，不连真机；加 --no-viewer 可关闭窗口）
python src\interactive_geodesic_control.py --model rs --dry-run
```

#### 交互终端命令格式与单位

| 命令格式 | 说明 | 单位 |
| :--- | :--- | :--- |
| `q1,q2,q3,q4,q5,q6 [时长]` | 关节空间测地线运动（自动避奇异点） | 弧度（rad），秒（s） |
| `xyz x,y,z [时长]` | 末端空间位置测地线运动（姿态自由） | 米（m），秒（s） |
| `pose x,y,z,r,p,y [时长]` | 末端 6D 位姿测地线运动 | 米（m）+ 弧度（rad），秒（s） |
| `movel x,y,z [时长]` | **严格直线平移（保持当前姿态不变）** | 米（m），秒（s） |
| `movel x,y,z,r,p,y [时长]` | **严格直线平移 + 姿态 SLERP 插值** | 米（m）+ 弧度（rad），秒（s） |
| `home` 或 `0` | 平滑回零位 | — |
| `pos` | 查看当前关节角、末端坐标与最小奇异值 $\sigma_{\min}$ | — |
| `ff on` / `ff off` | 实时开/关动力学前馈（便于 A/B 对比） | — |
| `q` | 退出 | — |

#### RS 实机常用测试序列（注意 RS 的 `J2 / J3` 限位为正 `[0, 3.14]`）
```text
# 1. 轻度抬头测试
0.0,0.5,0.5,0.0,0.0,0.0 3.0

# 2. 末端竖直向下预备姿（RS 满足 q4 = q2 - q3 - 1.57 即竖直向下）
0.0,1.2,1.2,-1.57,0.0,0.0 3.0

# 3. 保持末端竖直向下（0,1.57,0）沿直线左右匀速平移
movel 0.22,-0.22,0.16,0,1.57,0 3.0
movel 0.22,0.22,0.16,0,1.57,0 3.5

# 4. 平滑回零位
home
```

#### DM 实机常用测试序列（注意 DM 的 `J2 / J3` 限位为负 `[-3.8, 0]`）
```text
# 1. 轻度抬臂测试
0.0,-0.5,-0.5,0.0,0.0,0.0 3.0

# 2. 中位偏转测试
0.3,-1.0,-1.0,0.3,-0.2,0.2 3.0

# 3. 直线平移（先用 pos 查看当前坐标后在附近微调）
pos
movel 0.25,0.10,0.30 3.0

# 4. 平滑回零位
home
```

#### 单次离线规划脚本（`src/geodesic_planner.py`）
```powershell
# RS 离线测地线规划
python src\geodesic_planner.py --model rs --target "0.5,1.0,1.0,0.3,0.3,0.5" --duration 3.0

# DM 离线测地线规划
python src\geodesic_planner.py --model dm --target "0.5,-1.0,-1.0,0.3,-0.3,0.5" --duration 3.0
```

---

### 步骤 6：根据辨识结果导出 URDF 文件

将两阶段辨识结果（静力学重力 + 动力学惯量/科氏力 + 关节摩擦）回写为标准 URDF 文件，可直接导入 Pinocchio、MuJoCo、ROS/Gazebo 等仿真与控制框架。
- **未辨识/不可观测参数自动保留原 URDF 值**（如 `base_link`、全部 `<visual>` / `<collision>` 网格、关节限位及不可观测惯性子空间）；
- 固定末端连杆 `end_link` 的等效惯性已合并进 `link6`，脚本会自动移除 `end_link` 的重复 `<inertial>`（保留其外观与坐标系）防止质量重复计入；
- 导出完成后自动使用 Pinocchio 重新加载新 URDF，核验重力误差、动态力矩误差及 $M(q)$ 正定性。

#### RS 示例
```powershell
# 默认读取 result/ident_rs_real/rs_real_identified_params.npz，输出到原 URDF 同目录
python src\export_identified_urdf.py --model rs

# 可选：自定义输入参数包与输出路径（加 --no-friction-tag 可保留原关节 <dynamics> 标签）
python src\export_identified_urdf.py --model rs --params result\ident_rs_real\rs_real_identified_params.npz --out result\ident_rs_real\ReBot_Arm_RS_identified.urdf
```

#### DM 示例
```powershell
# 默认读取 result/ident_dm_real/dm_real_identified_params.npz，输出到原 URDF 同目录
python src\export_identified_urdf.py --model dm
```

默认输出路径：
- RS：`reBot-B601-RS_fixend/urdf/ReBot_Arm_RS_identified.urdf`
- DM：`reBot-B601_DM_fixend/urdf/reBot-DevArm_identified.urdf`

---

## 注意事项与排障速查

1. **DM 与 RS 关节方向差异**：
   - **RS**：`joint2`、`joint3` 工作范围为正值 `[0, 3.14]`；
   - **DM**：`joint2`、`joint3` 工作范围为负值 `[-3.8, 0]`；输入关节目标时切勿混用正负号。
2. **配置文件区分**：
   - `*_gravity.yaml` 专用于重力补偿（`kp=0, kd=0`）；
   - `*_traj.yaml` 专用于轨迹跟踪（必须配置非零 `kp / kd`；小关节 `J4~J6` 惯量极小，`kd` 宜取 `0.3 ~ 1.0`，避免过阻尼放大编码器速度噪声）。
3. **极低速运动抖动**：
   - 行星减速器在极低速（如 `10 s` 走 40 cm）下易进入粘滑爬行区，MIT 模式建议将运动时长控制在 `2.5 ~ 5.0 s`。
4. **安全拦截**：
   - `interactive_geodesic_control.py` 内置硬安全拦截：当 `|qd|max > 3.5 rad/s`、`MoveL` 直线偏差 `> 15 mm` 或 $\sigma_{\min} < 0.01$ 时会自动拒绝下发真机，防止超出臂展或穿过奇异区导致震荡。
