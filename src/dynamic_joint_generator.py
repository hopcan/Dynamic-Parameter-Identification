"""ReBot DM / RS 动力学参数辨识多段平滑拼接轨迹生成与 MuJoCo 可视化脚本。

参考 src/robot_arm_joint_generator.py，面向动力学参数辨识（Dynamic Parameter
Identification），一次运行自动生成【训练集 (train)】与【验证集 (val)】两套独立
的多段平滑拼接激励轨迹：
- 每套轨迹在满足臂展范围、末端离地高度范围、桌面净空、底座禁区、关节限位与自碰撞
  的工作空间内，自动挑选多个分散的中心位形（覆盖近伸/远伸、低位/高位、不同姿态）；
- 每个中心位形周围生成满足 q(0)=c, qd(0)=0, qdd(0)=0 的有限傅里叶级数激励段；
- 相邻中心位形之间用五次多项式（Quintic）平滑过渡，整条拼接轨迹处处 C² 连续
  （位置、速度、加速度均无突变）且全程通过安全/碰撞校验。

输出两类文件：
1. 实机采样轨迹（仅含时间戳与 6 个目标关节角度，适配位置/角度控制机械臂）：
   - result/generate_traj/<model>_train_traj.{csv,npz}
   - result/generate_traj/<model>_val_traj.{csv,npz}
2. 仿真采集数据（用同一条轨迹在 MuJoCo 仿真采集，含 q/qd/qdd/tau_act/tau_rb）：
   - result/sim_<model>/<model>_train_sim_records.{csv,npz}
   - result/sim_<model>/<model>_val_sim_records.{csv,npz}

示例：
    # ReBot RS 带 MuJoCo 可视化
    python src/dynamic_joint_generator.py --model rs --hw-config config/rebotRS.yaml

    # ReBot DM 无头模式 + 4 段训练集 + 2 段验证集 + 自定义臂展和末端高度范围
    python src/dynamic_joint_generator.py --model dm --headless ^
        --hw-config config/rebotDM.yaml ^
        --min-reach 0.20 --max-reach 0.50 --min-z 0.15 --max-z 0.55
"""

import argparse
import csv
import re
import time
from contextlib import nullcontext
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np


ROOT = Path(__file__).resolve().parent.parent

NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]

MODELS = {
    "rs": {
        "xml": ROOT / "reBot-B601-RS_fixend" / "urdf" / "ReBot_Arm_RS_sim.xml",
        "default_hw_config": ROOT / "config" / "rebotRS.yaml",
        "out_dir": ROOT / "result" / "sim_rs",
        "dyn_center": [0.0, 1.15, 1.40, 0.0, 0.0, 0.0],
        "dyn_amp": [0.85, 0.45, 0.45, 0.65, 0.65, 1.00],
        "default_qmin": [-1.4, 0.0, 0.0, -1.5, -1.5, -1.5],
        "default_qmax": [1.4, 3.0, 3.0, 1.5, 1.5, 1.5],
        "tool_bodies": ["end_link"],
    },
    "dm": {
        "xml": ROOT / "reBot-B601_DM_fixend" / "urdf" / "reBot-DevArm_fixend.xml",
        "default_hw_config": ROOT / "config" / "rebotDM.yaml",
        "out_dir": ROOT / "result" / "sim_dm",
        "dyn_center": [0.0, -1.15, -1.40, 0.0, 0.0, 0.0],
        "dyn_amp": [0.85, 0.45, 0.45, 0.65, 0.65, 1.00],
        "default_qmin": [-1.4, -3.08, -3.08, -1.51, -1.51, -2.0],
        "default_qmax": [1.4, -0.06, -0.06, 1.51, 1.51, 2.0],
        "tool_bodies": ["end_link"],
    },
}

JOINTS = {
    "joint1": (150.0, 10.0),
    "joint2": (50.0, 5.0),
    "joint3": (50.0, 5.0),
    "joint4": (50.0, 5.0),
    "joint5": (50.0, 5.0),
    "joint6": (15.0, 1.0),
}

CONSTRAINT_TOL = 1e-3
SYNC_EVERY = 8

TABLE_CHECK_BODIES = ("link3", "link4", "link5", "link6", "end_link")
BASE_GUARD_BODIES = ("link4", "link5", "link6", "end_link")
BASE_GUARD_Z = 0.16
BASE_GUARD_R = 0.14


def object_id(model, object_type, name):
    result = mujoco.mj_name2id(model, object_type, name)
    if result < 0:
        raise ValueError(f"Object not found in MJCF: {name}")
    return result


def load_motor_limits(path):
    """读取电机配置 yaml 的 posmin/posmax → (lo[6], hi[6])；忽略夹爪(第7个)。"""
    text = Path(path).read_text(encoding="utf-8")
    lo = np.full(len(NAMES), -np.inf, dtype=np.float64)
    hi = np.full(len(NAMES), np.inf, dtype=np.float64)

    try:
        import yaml

        cfg = yaml.safe_load(text)
        for joint in cfg["joints"]:
            k = int(joint["motor_can_id"]) - 1
            if 0 <= k < len(NAMES):
                lo[k] = float(joint["posmin"])
                hi[k] = float(joint["posmax"])
        return lo, hi
    except ImportError:
        cur_id = None
        for line in text.splitlines():
            m_id = re.search(r"motor_can_id\s*:\s*(\d+)", line)
            if m_id:
                cur_id = int(m_id.group(1)) - 1
                continue
            if cur_id is not None and 0 <= cur_id < len(NAMES):
                m_min = re.search(r"posmin\s*:\s*([-+]?\d*\.?\d+)", line)
                if m_min:
                    lo[cur_id] = float(m_min.group(1))
                m_max = re.search(r"posmax\s*:\s*([-+]?\d*\.?\d+)", line)
                if m_max:
                    hi[cur_id] = float(m_max.group(1))
        return lo, hi


def parse_joint_vector(text, flag_name):
    if text is None:
        return None
    values = [float(x) for x in text.replace(" ", "").split(",") if x != ""]
    if len(values) != len(NAMES):
        raise SystemExit(
            f"{flag_name} 需要 {len(NAMES)} 个逗号分隔的数值，收到 {len(values)} 个"
        )
    return np.asarray(values, dtype=np.float64)


def setup_controls(model):
    """解析关节/执行器索引，并把 kd 写进 dof_damping（隐式阻尼）。"""
    controls = []
    for joint_name, (kp, kd) in JOINTS.items():
        joint_id = object_id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        actuator_id = object_id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"motor_{joint_name}"
        )
        qpos_id = int(model.jnt_qposadr[joint_id])
        dof_id = int(model.jnt_dofadr[joint_id])
        model.dof_damping[dof_id] = kd
        controls.append((joint_name, qpos_id, dof_id, actuator_id, kp, kd))
    return controls


def compute_joint_ranges(model, joint_margin, hw_config=None, qmin=None, qmax=None):
    """计算安全关节范围 = (模型限位 ∩ 电机yaml 内缩 margin) ∩ --qmin/--qmax。"""
    lo = np.empty(len(NAMES), dtype=np.float64)
    hi = np.empty(len(NAMES), dtype=np.float64)
    for i, name in enumerate(NAMES):
        jid = object_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        lo[i], hi[i] = model.jnt_range[jid]

    if hw_config:
        hw_lo, hw_hi = load_motor_limits(hw_config)
        lo = np.maximum(lo, hw_lo)
        hi = np.minimum(hi, hw_hi)

    lo = lo + joint_margin
    hi = hi - joint_margin

    if qmin is not None:
        lo = np.maximum(lo, qmin)
    if qmax is not None:
        hi = np.minimum(hi, qmax)

    bad = np.where(lo >= hi)[0]
    if bad.size:
        detail = ", ".join(f"{NAMES[i]}[{lo[i]:.3f}, {hi[i]:.3f}]" for i in bad)
        raise SystemExit(f"指定范围与安全关节限位无交集：{detail}")
    return lo, hi


def _precompute_body_corners(model, body_names):
    """为指定连杆预计算碰撞网格在各自 body 坐标系下的 AABB 8 顶点。"""
    corners = {}
    for name in body_names:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            continue
        pts = []
        for g in range(model.ngeom):
            if model.geom_bodyid[g] != bid or model.geom_dataid[g] < 0:
                continue
            if model.geom_contype[g] == 0 and model.geom_group[g] != 3:
                continue
            mid = int(model.geom_dataid[g])
            vadr = int(model.mesh_vertadr[mid])
            vnum = int(model.mesh_vertnum[mid])
            verts = model.mesh_vert[vadr:vadr + vnum]
            gmat = np.zeros(9)
            mujoco.mju_quat2Mat(gmat, model.geom_quat[g])
            wverts = np.einsum("ij,kj->ik", verts, gmat.reshape(3, 3)) + model.geom_pos[g]
            b_lo, b_hi = wverts.min(axis=0), wverts.max(axis=0)
            for x in (b_lo[0], b_hi[0]):
                for y in (b_lo[1], b_hi[1]):
                    for z in (b_lo[2], b_hi[2]):
                        pts.append((x, y, z))
        if pts:
            corners[bid] = (name, np.asarray(pts, dtype=np.float64))
    return corners


class SafetyChecker:
    """封装笛卡尔工作空间约束（臂展、末端高度、桌面净空、底座禁区）与自碰撞检测。"""

    def __init__(self, xml_path, tool_bodies, min_reach, max_reach,
                 min_z, max_z, table_z, collision_tol, max_gravity_tau=None):
        self.min_reach = min_reach
        self.max_reach = max_reach
        self.min_z = min_z
        self.max_z = max_z
        self.table_z = table_z
        self.collision_tol = collision_tol
        self.max_gravity_tau = max_gravity_tau

        self.col_model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.col_data = mujoco.MjData(self.col_model)
        self._rne_buf = np.zeros(self.col_model.nv, dtype=np.float64)

        self.arm_qpos = np.asarray([
            self.col_model.jnt_qposadr[
                object_id(self.col_model, mujoco.mjtObj.mjOBJ_JOINT, n)
            ]
            for n in NAMES
        ], dtype=int)
        self.arm_dof = np.asarray([
            self.col_model.jnt_dofadr[
                object_id(self.col_model, mujoco.mjtObj.mjOBJ_JOINT, n)
            ]
            for n in NAMES
        ], dtype=int)
        self.tool_ids = np.asarray([
            object_id(self.col_model, mujoco.mjtObj.mjOBJ_BODY, n)
            for n in tool_bodies
        ], dtype=int)
        self.table_corners = _precompute_body_corners(
            self.col_model, TABLE_CHECK_BODIES
        )
        self.base_guard = []
        for name in BASE_GUARD_BODIES:
            bid = mujoco.mj_name2id(
                self.col_model, mujoco.mjtObj.mjOBJ_BODY, name
            )
            if bid >= 0:
                self.base_guard.append((bid, name))

        self.body_names = [
            mujoco.mj_id2name(self.col_model, mujoco.mjtObj.mjOBJ_BODY, i)
            for i in range(self.col_model.nbody)
        ]
        self.adjacent = {
            frozenset((i, int(self.col_model.body_parentid[i])))
            for i in range(self.col_model.nbody)
        }

    def tool_pose(self, q6):
        """正运动学计算末端原点 (x, y, z) 及水平臂展 r_xy。"""
        self.col_data.qpos[:] = self.col_model.qpos0
        self.col_data.qpos[self.arm_qpos] = q6
        mujoco.mj_kinematics(self.col_model, self.col_data)
        pos = self.col_data.xpos[self.tool_ids].mean(axis=0).copy()
        reach = float(np.hypot(pos[0], pos[1]))
        return pos, reach

    def violation(self, q6):
        """返回触发的安全/工作空间约束描述；安全时返回 None。"""
        self.col_data.qpos[:] = self.col_model.qpos0
        self.col_data.qpos[self.arm_qpos] = q6
        mujoco.mj_kinematics(self.col_model, self.col_data)

        tool = self.col_data.xpos[self.tool_ids].mean(axis=0)
        tool_r = float(np.hypot(tool[0], tool[1]))
        tool_z = float(tool[2])

        bad = []
        if tool_z < self.min_z:
            bad.append(f"末端低于下限 {tool_z:.3f}m<{self.min_z:.2f}m")
        if self.max_z is not None and tool_z > self.max_z:
            bad.append(f"末端高于上限 {tool_z:.3f}m>{self.max_z:.2f}m")

        if self.min_reach is not None and tool_r < self.min_reach:
            bad.append(f"臂展低于下限 {tool_r:.3f}m<{self.min_reach:.2f}m")
        if self.max_reach is not None and tool_r > self.max_reach:
            bad.append(f"末端臂展超出上限 {tool_r:.3f}m>{self.max_reach:.2f}m")

        table_bad = None
        reach_bad = None
        for bid, (bname, pts) in self.table_corners.items():
            rot = self.col_data.xmat[bid].reshape(3, 3)
            wpts = np.einsum("ij,kj->ik", pts, rot) + self.col_data.xpos[bid]
            if table_bad is None:
                min_mesh_z = float(wpts[:, 2].min())
                if min_mesh_z < self.table_z:
                    table_bad = (
                        f"{bname}低于桌面净空 {min_mesh_z:.3f}m<{self.table_z:.2f}m"
                    )
            if reach_bad is None and self.max_reach is not None:
                max_mesh_r = float(np.hypot(wpts[:, 0], wpts[:, 1]).max())
                if max_mesh_r > self.max_reach:
                    reach_bad = (
                        f"{bname}超出最大臂展 {max_mesh_r:.3f}m>{self.max_reach:.2f}m"
                    )
        if table_bad:
            bad.append(table_bad)
        if reach_bad and not any("臂展超出上限" in item for item in bad):
            bad.append(reach_bad)

        for bid, bname in self.base_guard:
            p = self.col_data.xpos[bid]
            r_xy = float(np.hypot(p[0], p[1]))
            if p[2] < BASE_GUARD_Z and r_xy < BASE_GUARD_R:
                bad.append(f"{bname}侵入底座禁区(r={r_xy:.3f}m,z={p[2]:.3f}m)")
                break

        if not bad and self.max_gravity_tau is not None:
            self.col_data.qvel[:] = 0.0
            self.col_data.qacc[:] = 0.0
            mujoco.mj_comPos(self.col_model, self.col_data)
            mujoco.mj_rne(self.col_model, self.col_data, 0, self._rne_buf)
            tau_g_max = float(np.abs(self._rne_buf[self.arm_dof]).max())
            if tau_g_max > self.max_gravity_tau:
                bad.append(f"静重力矩超限 {tau_g_max:.2f}Nm>{self.max_gravity_tau:.1f}Nm")

        if not bad and self.collision_tol is not None:
            mujoco.mj_collision(self.col_model, self.col_data)
            worst = None
            for c in self.col_data.contact[:self.col_data.ncon]:
                b1 = int(self.col_model.geom_bodyid[c.geom1])
                b2 = int(self.col_model.geom_bodyid[c.geom2])
                if frozenset((b1, b2)) in self.adjacent:
                    continue
                if c.dist < -self.collision_tol:
                    if worst is None or c.dist < worst[0]:
                        worst = (
                            float(c.dist),
                            self.body_names[b1],
                            self.body_names[b2],
                        )
            if worst is not None:
                bad.append(
                    f"自碰撞 {worst[1]}↔{worst[2]} {worst[0] * 1000:.0f}mm"
                )

        return "、".join(bad) if bad else None


def eval_quintic_transition(t, q_start, q_end, duration):
    """五次多项式平滑过渡：起止位置精确匹配且速度、加速度均为 0（C² 连续）。"""
    if duration <= 1e-12:
        z = np.zeros_like(q_start)
        return q_end.copy(), z, z
    tau = float(np.clip(t / duration, 0.0, 1.0))
    tau2 = tau * tau
    tau3 = tau2 * tau
    tau4 = tau3 * tau
    tau5 = tau4 * tau

    s = 10.0 * tau3 - 15.0 * tau4 + 6.0 * tau5
    ds = (30.0 * tau2 - 60.0 * tau3 + 30.0 * tau4) / duration
    dds = (60.0 * tau - 180.0 * tau2 + 120.0 * tau3) / (duration * duration)

    dq = q_end - q_start
    return q_start + s * dq, ds * dq, dds * dq


def is_transition_safe(checker, lo, hi, q_start, q_end, n_check=40):
    """检查相邻中心位形之间的五次多项式过渡路径是否全程安全。"""
    for alpha in np.linspace(0.0, 1.0, n_check):
        q = q_start + alpha * (q_end - q_start)
        if np.any(q < lo) or np.any(q > hi):
            return False
        if checker.violation(q) is not None:
            return False
    return True


def required_transition_duration(q_start, q_end, base_duration, max_vel, max_acc):
    """根据最大关节位移和速度/加速度限制自动确定安全的过渡时长。

    五次多项式的速度峰值为 1.875 * |dq| / T，加速度峰值为 5.7735 * |dq| / T^2。
    """
    dq_max = float(np.max(np.abs(q_end - q_start)))
    t_req = float(base_duration)
    if dq_max > 1e-9:
        if max_vel is not None and max_vel > 0:
            t_req = max(t_req, 1.875 * dq_max / max_vel)
        if max_acc is not None and max_acc > 0:
            t_req = max(t_req, float(np.sqrt(5.7735 * dq_max / max_acc)))
    return t_req


def find_diverse_safe_centers(checker, default_center, lo, hi, n_centers,
                              seed=0, n_samples=2000):
    """使用最远点采样在安全工作空间内挑选 n_centers 个分散且相互可安全过渡的中心位形。"""
    rng = np.random.default_rng(seed + 9973)
    span = np.maximum(hi - lo, 1e-6)

    r_lo = checker.min_reach if checker.min_reach is not None else 0.10
    r_hi = checker.max_reach if checker.max_reach is not None else 0.70
    z_lo = checker.min_z
    z_hi = checker.max_z if checker.max_z is not None else 0.80
    r_span = max(r_hi - r_lo, 1e-3)
    z_span = max(z_hi - z_lo, 1e-3)

    # 候选位形：在安全关节限位内轻微内缩（3%）采样，保留大 q2 / 大 q3（高举/深折叠）象限
    inner_lo = lo + 0.03 * span
    inner_hi = hi - 0.03 * span
    raw_candidates = [np.clip(default_center, lo, hi)]
    raw_candidates.extend(rng.uniform(inner_lo, inner_hi, size=(n_samples, len(NAMES))))

    pool = []
    reject_stats = {}
    # 给肩/肘/腕仰角关节 (j2, j3, j4) 更高特征权重，确保 FPS 充分覆盖重力相关的各姿态象限
    joint_weights = np.array([1.0, 1.8, 1.8, 1.5, 1.0, 1.0], dtype=np.float64)
    for q in raw_candidates:
        reason = checker.violation(q)
        if reason is not None:
            tag = reason.split(" ")[0].split("(")[0]
            reject_stats[tag] = reject_stats.get(tag, 0) + 1
            continue
        pos, reach = checker.tool_pose(q)
        z = float(pos[2])
        j_margin = float(np.min(np.minimum(q - lo, hi - q) / span))
        r_margin = min(reach - r_lo, r_hi - reach) / r_span
        z_margin = min(z - z_lo, z_hi - z) / z_span
        margin_score = min(j_margin, r_margin, z_margin) + 0.15 * (
            j_margin + r_margin + z_margin
        )
        feat = np.concatenate([
            joint_weights * ((q - lo) / span),
            np.array([1.2 * (reach - r_lo) / r_span, 1.2 * (z - z_lo) / z_span]),
        ])
        pool.append((q.copy(), margin_score, feat, reach, z))

    if not pool:
        raise RuntimeError(
            "在当前臂展/高度/关节限位约束下找不到任何安全中心位形，请放宽参数"
            f"（剔除统计：{reject_stats}）"
        )

    # 按余量排序，第 1 个中心选内部最充裕点；其余保留 90% 合法安全点以覆盖高举/深折叠边缘象限
    pool.sort(key=lambda item: item[1], reverse=True)
    keep_n = max(min(len(pool), n_centers * 30), int(0.90 * len(pool)))
    pool = pool[:keep_n]

    # 第 1 个中心选余量最充裕的位形
    selected = [pool[0]]
    used = {0}

    while len(selected) < n_centers:
        last_q = selected[-1][0]
        # 计算每个未选候选点到已选集合的最小特征距离，按从远到近尝试，确保过渡安全
        scored = []
        for idx, item in enumerate(pool):
            if idx in used:
                continue
            min_dist = min(
                float(np.linalg.norm(item[2] - sel[2])) for sel in selected
            )
            scored.append((min_dist, idx))
        scored.sort(reverse=True)

        picked = None
        for _, idx in scored[:120]:
            cand_q = pool[idx][0]
            if is_transition_safe(checker, lo, hi, last_q, cand_q):
                picked = idx
                break
        if picked is None:
            # 若前 120 个最远点都无法直线安全过渡，放宽到所有未选点找最远的安全过渡点
            for _, idx in scored[120:]:
                cand_q = pool[idx][0]
                if is_transition_safe(checker, lo, hi, last_q, cand_q):
                    picked = idx
                    break
        if picked is None:
            break
        used.add(picked)
        selected.append(pool[picked])

    if len(selected) < n_centers:
        print(
            f"[warn] 仅找到 {len(selected)}/{n_centers} 个可安全平滑过渡的中心位形，"
            "将按实际找到的段数拼接"
        )
    return [item[0] for item in selected]


def fourier_coefficients(center, amp, period, n_harm, max_vel, max_acc,
                         rng, n_check=1500):
    """生成有限傅里叶级数系数，满足 q(0)=center、qd(0)=0、qdd(0)=0（C² 边界）。

    q(t) = center + Σ_k [A_k sin(kωt) + B_k cos(kωt)] - Σ_k B_k
    - 投影 Σ_k (k * A_k) = 0  => qd(0) = qd(T) = 0
    - 投影 Σ_k (k² * B_k) = 0 => qdd(0) = qdd(T) = 0
    从而与段间五次多项式过渡无缝衔接，位置/速度/加速度全连续。
    """
    n_dof = len(center)
    k = np.arange(1, n_harm + 1, dtype=np.float64)
    k2 = k * k
    w = k * (2.0 * np.pi / period)

    A = rng.uniform(-1.0, 1.0, (n_dof, n_harm)) / k
    B = rng.uniform(-1.0, 1.0, (n_dof, n_harm)) / k

    if n_harm >= 2:
        A = A - np.outer(np.einsum("jk,k->j", A, k) / float(np.sum(k * k)), k)
        B = B - np.outer(np.einsum("jk,k->j", B, k2) / float(np.sum(k2 * k2)), k2)

    t = np.linspace(0.0, period, n_check, endpoint=False)
    S = np.sin(np.outer(t, w))
    C = np.cos(np.outer(t, w))
    shift = B.sum(axis=1)

    q_rel = np.einsum("nk,jk->nj", S, A) + np.einsum("nk,jk->nj", C, B) - shift[None, :]
    qd = np.einsum("nk,jk->nj", C * w[None, :], A) - np.einsum("nk,jk->nj", S * w[None, :], B)
    qdd = (
        -np.einsum("nk,jk->nj", S * (w * w)[None, :], A)
        - np.einsum("nk,jk->nj", C * (w * w)[None, :], B)
    )

    peak_q = np.abs(q_rel).max(axis=0)
    peak_qd = np.abs(qd).max(axis=0)
    peak_qdd = np.abs(qdd).max(axis=0)

    scale = np.ones(n_dof, dtype=np.float64)
    scale = np.minimum(scale, np.where(peak_q > 1e-12, amp / peak_q, 1.0))
    if max_vel is not None and max_vel > 0:
        scale = np.minimum(scale, np.where(peak_qd > 1e-12, max_vel / peak_qd, 1.0))
    if max_acc is not None and max_acc > 0:
        scale = np.minimum(scale, np.where(peak_qdd > 1e-12, max_acc / peak_qdd, 1.0))

    A = A * scale[:, None]
    B = B * scale[:, None]
    shift = B.sum(axis=1)
    return A, B, shift, w


def eval_fourier(t, center, A, B, shift, w):
    """计算 t 时刻的期望关节位置 q、速度 qd、加速度 qdd。"""
    s = np.sin(w * t)
    c = np.cos(w * t)
    q = center + np.einsum("k,jk->j", s, A) + np.einsum("k,jk->j", c, B) - shift
    qd = np.einsum("k,jk->j", w * c, A) - np.einsum("k,jk->j", w * s, B)
    qdd = (
        -np.einsum("k,jk->j", (w * w) * s, A)
        - np.einsum("k,jk->j", (w * w) * c, B)
    )
    return q, qd, qdd


def validate_trajectory(checker, lo, hi, period, center, A, B, shift, w,
                        n_check=300):
    """在整个周期上抽查轨迹是否全部满足关节限位与笛卡尔/自碰撞约束。"""
    for t in np.linspace(0.0, period, n_check, endpoint=False):
        q, _, _ = eval_fourier(t, center, A, B, shift, w)
        if np.any(q < lo) or np.any(q > hi):
            idx = int(np.where((q < lo) | (q > hi))[0][0])
            return (
                f"t={t:.2f}s {NAMES[idx]}={q[idx]:.3f} 超出范围 "
                f"[{lo[idx]:.3f}, {hi[idx]:.3f}]"
            )
        bad = checker.violation(q)
        if bad:
            return f"t={t:.2f}s {bad}"
    return None


def synthesize_excitation_segment(checker, center, base_amp, lo, hi,
                                  period, harmonics, max_vel, max_acc,
                                  seed=0, n_candidates=5):
    """为单个中心位形搜索满足所有安全约束且激励最充分的有限傅里叶激励段。"""
    amp_max = np.minimum(base_amp, np.minimum(center - lo, hi - center))
    best = None
    best_energy = -1.0
    last_err = None

    for trial in range(n_candidates):
        rng = np.random.default_rng(seed + trial * 101)
        A0, B0, shift0, w = fourier_coefficients(
            center, amp_max, period, harmonics, max_vel, max_acc, rng
        )

        if validate_trajectory(checker, lo, hi, period, center, A0, B0, shift0, w) is None:
            best_scale = 1.0
        else:
            s_lo, s_hi = 0.0, 1.0
            best_scale = 0.0
            for _ in range(9):
                mid = 0.5 * (s_lo + s_hi)
                err = validate_trajectory(
                    checker, lo, hi, period, center,
                    A0 * mid, B0 * mid, shift0 * mid, w,
                )
                if err is None:
                    best_scale = mid
                    s_lo = mid
                else:
                    last_err = err
                    s_hi = mid

        if best_scale > 0.04:
            A = A0 * best_scale
            B = B0 * best_scale
            shift = shift0 * best_scale
            energy = float(np.sum((A * w[None, :]) ** 2 + (B * w[None, :]) ** 2))
            if energy > best_energy:
                best_energy = energy
                best = (A, B, shift, w, best_scale)

    if best is None:
        raise RuntimeError(
            f"无法生成满足约束的动力学激励段（最后一次失败原因：{last_err}），"
            "请适当放宽 --min-reach/--max-reach 或 --min-z/--max-z"
        )
    return best


class MultiSegmentTrajectory:
    """多段不同中心位形傅里叶激励 + 五次多项式过渡的 C² 平滑拼接轨迹。"""

    def __init__(self, pieces):
        self.pieces = pieces
        self.t_ends = np.cumsum([p["duration"] for p in pieces])
        self.total_duration = float(self.t_ends[-1])

    def eval(self, t):
        t_clamped = float(np.clip(t, 0.0, self.total_duration))
        idx = int(np.searchsorted(self.t_ends, t_clamped, side="right"))
        if idx >= len(self.pieces):
            idx = len(self.pieces) - 1
        t_start = 0.0 if idx == 0 else float(self.t_ends[idx - 1])
        t_local = t_clamped - t_start
        p = self.pieces[idx]
        if p["kind"] == "fourier":
            return eval_fourier(
                t_local, p["center"], p["A"], p["B"], p["shift"], p["w"]
            )
        return eval_quintic_transition(
            t_local, p["q_start"], p["q_end"], p["duration"]
        )


def build_multisegment_trajectory(checker, default_center, base_amp, lo, hi,
                                  n_segments, seg_cycles, period, harmonics,
                                  transition_duration, home_transition,
                                  max_vel, max_acc, seed, dt_quant):
    """构建从 0 位平稳起步、多段不同中心位形平滑拼接并平稳回 0 位的 C² 连续轨迹。"""
    centers = find_diverse_safe_centers(
        checker, default_center, lo, hi, n_centers=n_segments, seed=seed
    )

    def quantize_dur(d):
        return max(1, int(round(d / dt_quant))) * dt_quant

    seg_dur = quantize_dur(seg_cycles * period)
    pieces = []
    seg_infos = []
    q_home = np.zeros(len(NAMES), dtype=np.float64)
    home_vel = min(max_vel, 1.0) if (max_vel is not None and max_vel > 0) else 1.0
    home_acc = min(max_acc, 2.5) if (max_acc is not None and max_acc > 0) else 2.5

    # 起步段：从 0 位缓慢平滑过渡到第 1 段中心位形（避免实机/仿真从 0 位瞬跳）
    if home_transition > 0.0:
        t_start_tr = quantize_dur(
            required_transition_duration(
                q_home, centers[0], home_transition, home_vel, home_acc
            )
        )
        pieces.append({
            "kind": "transition",
            "duration": t_start_tr,
            "q_start": q_home,
            "q_end": centers[0],
        })

    for i, c in enumerate(centers):
        A, B, shift, w, amp_scale = synthesize_excitation_segment(
            checker=checker,
            center=c,
            base_amp=base_amp,
            lo=lo,
            hi=hi,
            period=period,
            harmonics=harmonics,
            max_vel=max_vel,
            max_acc=max_acc,
            seed=seed + i * 7919,
        )
        pieces.append({
            "kind": "fourier",
            "duration": seg_dur,
            "center": c,
            "A": A,
            "B": B,
            "shift": shift,
            "w": w,
        })
        c_pos, c_reach = checker.tool_pose(c)
        t_seg_start = float(sum(p["duration"] for p in pieces[:-1]))
        seg_infos.append({
            "index": i + 1,
            "center": c,
            "reach": c_reach,
            "z": float(c_pos[2]),
            "amp_scale": amp_scale,
            "duration": seg_dur,
            "t_start": t_seg_start,
            "t_end": t_seg_start + seg_dur,
        })

        # 与下一段中心位形之间加入五次多项式 C² 平滑过渡
        if i + 1 < len(centers):
            c_next = centers[i + 1]
            t_tr = quantize_dur(
                required_transition_duration(
                    c, c_next, transition_duration, max_vel, max_acc
                )
            )
            pieces.append({
                "kind": "transition",
                "duration": t_tr,
                "q_start": c,
                "q_end": c_next,
            })

    # 结束段：从最后一段中心位形缓慢平滑回 0 位
    if home_transition > 0.0:
        t_end_tr = quantize_dur(
            required_transition_duration(
                centers[-1], q_home, home_transition, home_vel, home_acc
            )
        )
        pieces.append({
            "kind": "transition",
            "duration": t_end_tr,
            "q_start": centers[-1],
            "q_end": q_home,
        })

    return MultiSegmentTrajectory(pieces), seg_infos


def constrained_joints(data, controls, tol=CONSTRAINT_TOL):
    return [
        name for name, _, dof_id, _, _, _ in controls
        if abs(data.qfrc_constraint[dof_id]) > tol
    ]


def save_joint_angle_trajectory(traj_dir, model_name, split_name, times,
                                q_des, qd_des, qdd_des, sample_dt,
                                period, harmonics, seg_infos,
                                min_reach, max_reach, min_z, max_z):
    """导出供实机位置控制使用的关节角度轨迹（CSV 仅含 time + 6 关节角度）。"""
    traj_dir = Path(traj_dir)
    traj_dir.mkdir(parents=True, exist_ok=True)
    traj_csv = traj_dir / f"{model_name}_{split_name}_traj.csv"
    traj_npz = traj_dir / f"{model_name}_{split_name}_traj.npz"

    header = ["time"] + NAMES
    with open(traj_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for idx, t in enumerate(times):
            writer.writerow([f"{float(t):.6f}", *[f"{v:.8f}" for v in q_des[idx]]])

    np.savez(
        traj_npz,
        time=times,
        qpos=q_des,
        q_des=q_des,
        qd_des=qd_des,
        qdd_des=qdd_des,
        names=np.array(NAMES),
        model=np.array(model_name),
        split=np.array(split_name),
        dt=np.array(sample_dt),
        period=np.array(period),
        harmonics=np.array(harmonics),
        duration=np.array(float(times[-1])),
        n_segments=np.array(len(seg_infos)),
        centers=np.stack([s["center"] for s in seg_infos]),
        fourier_segments=np.array([[s["t_start"], s["t_end"]] for s in seg_infos], dtype=np.float64),
        min_reach=np.array(-1.0 if min_reach is None else min_reach),
        max_reach=np.array(-1.0 if max_reach is None else max_reach),
        min_z=np.array(min_z),
        max_z=np.array(-1.0 if max_z is None else max_z),
    )
    return traj_csv, traj_npz


def prepare_split(split_name, n_segments, seg_cycles, seed,
                  model, checker, default_center, base_amp, lo, hi,
                  args, traj_dir, min_reach, max_reach, max_z):
    """离线规划单个数据集分片的多段拼接轨迹并导出实机轨迹文件（先于可视化窗口打开）。"""
    dt = float(model.opt.timestep)
    sample_every = max(1, int(round(args.sample_dt / dt)))
    effective_sample_dt = sample_every * dt

    traj, seg_infos = build_multisegment_trajectory(
        checker=checker,
        default_center=default_center,
        base_amp=base_amp,
        lo=lo,
        hi=hi,
        n_segments=n_segments,
        seg_cycles=seg_cycles,
        period=args.period,
        harmonics=args.harmonics,
        transition_duration=args.transition_duration,
        home_transition=args.home_transition,
        max_vel=args.max_vel,
        max_acc=args.max_acc,
        seed=seed,
        dt_quant=effective_sample_dt,
    )

    n_samples_intervals = max(1, int(round(traj.total_duration / effective_sample_dt)))
    total_sim_steps = n_samples_intervals * sample_every
    times = np.arange(n_samples_intervals + 1, dtype=np.float64) * effective_sample_dt

    q_des_all = np.empty((len(times), len(NAMES)), dtype=np.float64)
    qd_des_all = np.empty((len(times), len(NAMES)), dtype=np.float64)
    qdd_des_all = np.empty((len(times), len(NAMES)), dtype=np.float64)
    for idx, t in enumerate(times):
        q_des_all[idx], qd_des_all[idx], qdd_des_all[idx] = traj.eval(t)

    traj_csv, traj_npz = save_joint_angle_trajectory(
        traj_dir=traj_dir,
        model_name=args.model,
        split_name=split_name,
        times=times,
        q_des=q_des_all,
        qd_des=qd_des_all,
        qdd_des=qdd_des_all,
        sample_dt=effective_sample_dt,
        period=args.period,
        harmonics=args.harmonics,
        seg_infos=seg_infos,
        min_reach=min_reach,
        max_reach=max_reach,
        min_z=args.min_z,
        max_z=max_z,
    )

    print("=" * 68)
    home_note = (
        f"0位平稳起步/回零 (≥{args.home_transition:.1f}s)"
        if args.home_transition > 0 else "直接从段1中心起步"
    )
    print(
        f"[{split_name.upper()}] seed={seed}, {len(seg_infos)} 段拼接, {home_note}, "
        f"总时长 {times[-1]:.2f}s, 步长 {effective_sample_dt:.3f}s "
        f"({1.0 / effective_sample_dt:.1f} Hz), 点数 {len(times)}"
    )
    for info in seg_infos:
        print(
            f"  段 {info['index']}: 中心 r={info['reach']:.3f}m, z={info['z']:.3f}m, "
            f"振幅缩放={info['amp_scale']:.2f}x, q={np.round(info['center'], 2).tolist()}"
        )
    print(f"  实机关节角度轨迹: {traj_csv}")
    print(f"                    {traj_npz}")

    return {
        "split_name": split_name,
        "traj": traj,
        "seg_infos": seg_infos,
        "times": times,
        "sample_every": sample_every,
        "effective_sample_dt": effective_sample_dt,
        "total_sim_steps": total_sim_steps,
    }


def simulate_split(plan, model, data, controls, tool_ids, args, out_dir, viewer):
    """在 MuJoCo 中执行预规划好的轨迹并保存仿真辨识数据。"""
    split_name = plan["split_name"]
    traj = plan["traj"]
    seg_infos = plan["seg_infos"]
    times = plan["times"]
    sample_every = plan["sample_every"]
    effective_sample_dt = plan["effective_sample_dt"]
    total_sim_steps = plan["total_sim_steps"]
    dt = float(model.opt.timestep)

    # 初始化仿真到轨迹起点（默认 0 位静止起步）
    mujoco.mj_resetData(model, data)
    qpos_adr = [c[1] for c in controls]
    dof_adr = [c[2] for c in controls]
    kd_vec = np.asarray([c[5] for c in controls], dtype=np.float64)
    q0, _, _ = traj.eval(0.0)
    for i, qid in enumerate(qpos_adr):
        data.qpos[qid] = q0[i]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    if viewer is not None:
        viewer.sync()

    sim_csv = out_dir / f"{args.model}_{split_name}_sim_records.csv"
    sim_npz = out_dir / f"{args.model}_{split_name}_sim_records.npz"
    header = (
        ["time"]
        + [f"q_{n}" for n in NAMES]
        + [f"qd_{n}" for n in NAMES]
        + [f"qdd_{n}" for n in NAMES]
        + [f"tau_act_{n}" for n in NAMES]
        + [f"tau_rb_{n}" for n in NAMES]
        + ["tool_x", "tool_y", "tool_z", "tool_reach"]
    )

    records = []
    rne = np.zeros(model.nv, dtype=np.float64)
    n_constr_warn = 0
    wall_start = time.perf_counter()
    aborted = False

    def apply_control(t_cur):
        q_d, qd_d, qdd_d = traj.eval(t_cur)
        qacc_save = data.qacc.copy()
        data.qacc[:] = 0.0
        data.qacc[dof_adr] = qdd_d
        mujoco.mj_rne(model, data, 1, rne)
        data.qacc[:] = qacc_save
        for i, (_, qpos_id, dof_id, actuator_id, kp, kd) in enumerate(controls):
            data.ctrl[actuator_id] = (
                kp * (q_d[i] - data.qpos[qpos_id])
                + kd * qd_d[i]
                + rne[dof_id]
            )
        return q_d, qd_d, qdd_d

    with open(sim_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for step in range(total_sim_steps + 1):
            if viewer is not None and not viewer.is_running():
                print("可视化窗口已关闭，提前结束仿真采集。")
                aborted = True
                break

            t_cur = step * dt
            q_d, qd_d, qdd_d = apply_control(t_cur)

            if step % sample_every == 0:
                mujoco.mj_forward(model, data)
                if constrained_joints(data, controls):
                    n_constr_warn += 1

                qpos = data.qpos[qpos_adr].copy()
                qvel = data.qvel[dof_adr].copy()
                qacc = data.qacc[dof_adr].copy()
                tau_act = data.qfrc_actuator[dof_adr].copy()
                tau_rb = tau_act - kd_vec * qvel
                t_pos = data.xpos[tool_ids].mean(axis=0).copy()
                t_reach = float(np.hypot(t_pos[0], t_pos[1]))

                rec = {
                    "time": float(t_cur),
                    "qpos": qpos,
                    "qvel": qvel,
                    "qacc": qacc,
                    "tau_act": tau_act,
                    "tau_rb": tau_rb,
                    "q_des": q_d.copy(),
                    "qd_des": qd_d.copy(),
                    "qdd_des": qdd_d.copy(),
                    "tool_pos": t_pos,
                    "tool_reach": t_reach,
                }
                records.append(rec)
                writer.writerow([
                    f"{t_cur:.6f}",
                    *qpos, *qvel, *qacc,
                    *tau_act, *tau_rb,
                    t_pos[0], t_pos[1], t_pos[2], t_reach,
                ])

                if len(records) % 600 == 0:
                    f.flush()
                    print(
                        f"  [{len(records):4d}/{len(times)}] t={t_cur:6.2f}s "
                        f"r={t_reach:.3f}m z={t_pos[2]:.3f}m "
                        f"|qd|max={np.abs(qvel).max():.2f} "
                        f"|qdd|max={np.abs(qacc).max():.1f} "
                        f"|tau_rb|max={np.abs(tau_rb).max():.2f}"
                    )

            if step < total_sim_steps:
                mujoco.mj_step(model, data)
                if viewer is not None and (step + 1) % SYNC_EVERY == 0:
                    viewer.sync()
                    if args.speed > 0.0:
                        target_wall = (step + 1) * dt / args.speed
                        sleep_dt = target_wall - (time.perf_counter() - wall_start)
                        if sleep_dt > 0.0:
                            time.sleep(sleep_dt)

    if records:
        qpos_arr = np.stack([r["qpos"] for r in records])
        qvel_arr = np.stack([r["qvel"] for r in records])
        qacc_arr = np.stack([r["qacc"] for r in records])
        tau_act_arr = np.stack([r["tau_act"] for r in records])
        tau_rb_arr = np.stack([r["tau_rb"] for r in records])
        q_des_arr = np.stack([r["q_des"] for r in records])
        qd_des_arr = np.stack([r["qd_des"] for r in records])
        qdd_des_arr = np.stack([r["qdd_des"] for r in records])
        tool_pos_arr = np.stack([r["tool_pos"] for r in records])
        tool_reach_arr = np.array([r["tool_reach"] for r in records])

        np.savez(
            sim_npz,
            time=np.array([r["time"] for r in records]),
            qpos=qpos_arr,
            qvel=qvel_arr,
            qacc=qacc_arr,
            tau_act=tau_act_arr,
            tau_rb=tau_rb_arr,
            q_des=q_des_arr,
            qd_des=qd_des_arr,
            qdd_des=qdd_des_arr,
            tool_pos=tool_pos_arr,
            tool_reach=tool_reach_arr,
            names=np.array(NAMES),
            model=np.array(args.model),
            split=np.array(split_name),
            dt=np.array(effective_sample_dt),
            n_segments=np.array(len(seg_infos)),
            centers=np.stack([s["center"] for s in seg_infos]),
            period=np.array(args.period),
            harmonics=np.array(args.harmonics),
        )

        track_rmse = float(np.sqrt(np.mean((qpos_arr - q_des_arr) ** 2)))
        q_span = qpos_arr.max(axis=0) - qpos_arr.min(axis=0)
        print(
            f"  [{split_name.upper()} 完成] 实机轨迹 {len(times)} 点 == "
            f"仿真样本 {len(records)} 点 | 约束告警 {n_constr_warn} | "
            f"跟踪 RMSE={track_rmse:.4e} rad"
        )
        print(
            f"  总覆盖: 臂展 [{tool_reach_arr.min():.3f}, {tool_reach_arr.max():.3f}]m, "
            f"末端高 [{tool_pos_arr[:, 2].min():.3f}, {tool_pos_arr[:, 2].max():.3f}]m"
        )
        print(
            "  各关节覆盖跨度 (rad): "
            + ", ".join(f"{n}:{q_span[i]:.2f}" for i, n in enumerate(NAMES))
        )
        print(
            f"  动力学峰值: |qd|max={np.abs(qvel_arr).max():.2f} rad/s, "
            f"|qdd|max={np.abs(qacc_arr).max():.2f} rad/s², "
            f"|tau_rb|max={np.abs(tau_rb_arr).max():.2f} Nm"
        )
        print(f"  仿真辨识数据: {sim_csv}")
        print(f"                {sim_npz}")

    return not aborted


def run_dynamic_generation(args):
    cfg = MODELS[args.model]
    xml_path = cfg["xml"]
    if not xml_path.exists():
        raise SystemExit(f"找不到模型文件：{xml_path}")

    max_reach = None if args.max_reach is not None and args.max_reach <= 0 else args.max_reach
    min_reach = None if args.min_reach is not None and args.min_reach <= 0 else args.min_reach
    max_z = None if args.max_z is not None and args.max_z <= 0 else args.max_z
    max_g_tau = (
        None if args.max_gravity_tau is not None and args.max_gravity_tau <= 0
        else args.max_gravity_tau
    )
    collision_tol = None if args.no_collision else args.collision_dist

    if min_reach is not None and max_reach is not None and min_reach >= max_reach:
        raise SystemExit(f"臂展范围无效：min-reach ({min_reach}) >= max-reach ({max_reach})")
    if max_z is not None and args.min_z >= max_z:
        raise SystemExit(f"末端高度范围无效：min-z ({args.min_z}) >= max-z ({max_z})")

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    model.geom_contype[:] = 0
    model.geom_conaffinity[:] = 0
    data = mujoco.MjData(model)
    controls = setup_controls(model)

    qmin_vec = (
        parse_joint_vector(args.qmin, "--qmin")
        if args.qmin is not None
        else np.asarray(cfg["default_qmin"], dtype=np.float64)
    )
    qmax_vec = (
        parse_joint_vector(args.qmax, "--qmax")
        if args.qmax is not None
        else np.asarray(cfg["default_qmax"], dtype=np.float64)
    )
    hw_cfg = args.hw_config
    if hw_cfg is None and not args.no_hw_config and cfg["default_hw_config"].exists():
        hw_cfg = str(cfg["default_hw_config"])
    lo, hi = compute_joint_ranges(
        model, args.joint_margin,
        hw_config=hw_cfg, qmin=qmin_vec, qmax=qmax_vec,
    )

    checker = SafetyChecker(
        xml_path=xml_path,
        tool_bodies=cfg["tool_bodies"],
        min_reach=min_reach,
        max_reach=max_reach,
        min_z=args.min_z,
        max_z=max_z,
        table_z=args.table_z,
        collision_tol=collision_tol,
        max_gravity_tau=max_g_tau,
    )

    default_center = np.asarray(cfg["dyn_center"], dtype=np.float64)
    base_amp = np.asarray(cfg["dyn_amp"], dtype=np.float64) * args.amp_scale

    print(f"模型: {args.model.upper()} -> {xml_path}")
    print(
        f"工作空间约束: 臂展=[{min_reach or 0.0:.2f}, "
        f"{f'{max_reach:.2f}' if max_reach is not None else '∞'}]m, "
        f"末端离地高度=[{args.min_z:.2f}, "
        f"{f'{max_z:.2f}' if max_z is not None else '∞'}]m, "
        f"桌面净空={args.table_z:.2f}m, "
        f"静重力矩上限={f'{max_g_tau:.1f}Nm' if max_g_tau is not None else '不限'}, "
        f"自碰撞阈值={f'{collision_tol * 1000:.0f}mm' if collision_tol is not None else '关'}"
    )
    print(
        "关节安全范围 (rad): "
        + ", ".join(f"{n}[{lo[i]:.2f},{hi[i]:.2f}]" for i, n in enumerate(NAMES))
    )
    print(
        f"可视化: {'关 (headless)' if args.headless else f'开 ({args.speed:.1f}x)'}"
    )

    traj_dir = Path(args.traj_dir) if args.traj_dir else (ROOT / "result" / "generate_traj")
    out_dir = Path(args.output_dir) if args.output_dir else cfg["out_dir"]
    traj_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    tool_ids = np.asarray([
        object_id(model, mujoco.mjtObj.mjOBJ_BODY, n)
        for n in cfg["tool_bodies"]
    ], dtype=int)

    val_seed = args.val_seed if args.val_seed is not None else (args.seed + 1000)
    splits = []
    if args.train_segments > 0:
        splits.append(("train", args.train_segments, args.train_cycles, args.seed))
    if args.val_segments > 0:
        splits.append(("val", args.val_segments, args.val_cycles, val_seed))
    if not splits:
        raise SystemExit("--train-segments 与 --val-segments 不能同时 <= 0")

    # 先离线规划所有轨迹并导出实机轨迹，再打开 MuJoCo 可视化窗口（避免窗口长时间停在 0 位）
    print("正在规划安全多段激励轨迹...")
    plans = [
        prepare_split(
            split_name=split_name,
            n_segments=n_seg,
            seg_cycles=cycles,
            seed=s,
            model=model,
            checker=checker,
            default_center=default_center,
            base_amp=base_amp,
            lo=lo,
            hi=hi,
            args=args,
            traj_dir=traj_dir,
            min_reach=min_reach,
            max_reach=max_reach,
            max_z=max_z,
        )
        for split_name, n_seg, cycles, s in splits
    ]

    # 打开可视化前将模型先置到第一段起点（0 位）
    q0, _, _ = plans[0]["traj"].eval(0.0)
    for i, (_, qpos_id, _, _, _, _) in enumerate(controls):
        data.qpos[qpos_id] = q0[i]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    viewer_ctx = (
        nullcontext(None)
        if args.headless
        else mujoco.viewer.launch_passive(model, data)
    )
    with viewer_ctx as viewer:
        for plan in plans:
            ok = simulate_split(
                plan=plan,
                model=model,
                data=data,
                controls=controls,
                tool_ids=tool_ids,
                args=args,
                out_dir=out_dir,
                viewer=viewer,
            )
            if not ok:
                break


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="ReBot DM / RS 动力学参数辨识（多段平滑拼接：训练集 + 验证集）数据生成"
    )
    parser.add_argument(
        "--model", choices=sorted(MODELS.keys()), default="rs",
        help="选择机械臂型号：rs 或 dm（默认: rs）",
    )
    parser.add_argument(
        "--headless", action="store_true",
        help="关闭 MuJoCo 可视化窗口（无头高速采集）",
    )
    parser.add_argument(
        "--min-reach", type=float, default=0.15,
        help="机械臂臂展下限 / 末端最小水平距离 (m)，<=0 表示不限（默认: 0.15）",
    )
    parser.add_argument(
        "--max-reach", type=float, default=0.50,
        help="机械臂臂展上限 / 最大水平伸出距离 (m)，<=0 表示不限（默认: 0.50）",
    )
    parser.add_argument(
        "--max-gravity-tau", type=float, default=10.0,
        help="单关节静重力矩上限 (Nm)，防止前伸/后仰力矩过大，<=0 表示不限（默认: 10.0）",
    )
    parser.add_argument(
        "--min-z", type=float, default=0.12,
        help="末端离地高度下限 (m)（默认: 0.12）",
    )
    parser.add_argument(
        "--max-z", type=float, default=0.5,
        help="末端离地高度上限 (m)，<=0 表示不限（默认: 0.5，覆盖高举/深折叠区）",
    )
    parser.add_argument(
        "--table-z", type=float, default=0.04,
        help="非底座连杆碰撞网格最低安全高度 (m)（默认: 0.04）",
    )
    parser.add_argument(
        "--joint-margin", type=float, default=0.06,
        help="关节限位安全内缩余量 (rad)（默认: 0.06）",
    )
    parser.add_argument(
        "--qmin", type=str, default=None,
        help=(
            "覆盖 6 关节角度下限，逗号分隔 (rad)。"
            "默认: dm='-1.4,-3.08,-3.08,-1.51,-1.51,-2', "
            "rs='-1.4,0,0,-1.5,-1.5,-1.5'"
        ),
    )
    parser.add_argument(
        "--qmax", type=str, default=None,
        help=(
            "覆盖 6 关节角度上限，逗号分隔 (rad)。"
            "默认: dm='1.4,-0.06,-0.06,1.51,1.51,2', "
            "rs='1.4,3,3,1.5,1.5,1.5'"
        ),
    )
    parser.add_argument(
        "--hw-config", type=str, default=None,
        help="电机配置 yaml 路径（默认自动加载 config/rebotDM.yaml 或 rebotRS.yaml）",
    )
    parser.add_argument(
        "--no-hw-config", action="store_true",
        help="不自动加载默认电机配置 yaml，仅使用模型限位与 --qmin/--qmax",
    )
    parser.add_argument(
        "--collision-dist", type=float, default=0.005,
        help="非相邻连杆自碰撞允许最大穿透阈值 (m)（默认: 0.005）",
    )
    parser.add_argument(
        "--no-collision", action="store_true",
        help="关闭非相邻连杆自碰撞检测",
    )
    parser.add_argument(
        "--period", type=float, default=8.0,
        help="每段傅里叶激励轨迹的基频周期 (s)（默认: 8.0）",
    )
    parser.add_argument(
        "--harmonics", type=int, default=5,
        help="每段傅里叶谐波阶数（默认: 5）",
    )
    parser.add_argument(
        "--train-segments", type=int, default=6,
        help="训练集拼接的不同中心位形段数（默认: 6，充分覆盖高举/深折叠/前伸象限；<=0 表示跳过）",
    )
    parser.add_argument(
        "--train-cycles", type=int, default=1,
        help="训练集每段重复的傅里叶周期数（默认: 1，6 段拼接总时长约 70s）",
    )
    parser.add_argument(
        "--val-segments", type=int, default=2,
        help="验证集拼接的不同中心位形段数（默认: 2；<=0 表示跳过）",
    )
    parser.add_argument(
        "--val-cycles", type=int, default=1,
        help="验证集每段重复的傅里叶周期数（默认: 1，即每段 8s）",
    )
    parser.add_argument(
        "--transition-duration", type=float, default=2.5,
        help="相邻中心位形之间的五次多项式最小过渡时长 (s)（默认: 2.5）",
    )
    parser.add_argument(
        "--home-transition", type=float, default=4.0,
        help="从 0 位平稳起步到首段中心以及末段回 0 位的最小过渡时长 (s)，<=0 关闭（默认: 4.0）",
    )
    parser.add_argument(
        "--sample-dt", type=float, default=0.02,
        help="离散轨迹与仿真采样的统一时间步长 (s)（默认: 0.02 即 50Hz；100Hz 请传 0.01）",
    )
    parser.add_argument(
        "--amp-scale", type=float, default=1.0,
        help="基准振幅缩放倍率（默认: 1.0）",
    )
    parser.add_argument(
        "--max-vel", type=float, default=2.5,
        help="轨迹最大关节速度上限 (rad/s)（默认: 2.5）",
    )
    parser.add_argument(
        "--max-acc", type=float, default=8.0,
        help="轨迹最大关节加速度上限 (rad/s²)（默认: 8.0）",
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="训练集随机种子（默认: 0）",
    )
    parser.add_argument(
        "--val-seed", type=int, default=None,
        help="验证集随机种子（默认: seed + 1000，保证与训练集独立）",
    )
    parser.add_argument(
        "--speed", type=float, default=1.0,
        help="可视化播放倍速（默认: 1.0 实时；0 表示不限速；--headless 时忽略）",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="仿真动力学数据输出目录（默认: result/sim_<model>）",
    )
    parser.add_argument(
        "--traj-dir", type=str, default=None,
        help="实机关节角度轨迹输出目录（默认: result/generate_traj）",
    )
    return parser


def _normalize_negative_list_args(argv):
    """兼容 `--qmin "-1.4,..."` 写法（避免 argparse 把负号开头的列表当成未知选项）。"""
    out = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok in ("--qmin", "--qmax") and i + 1 < len(argv):
            out.append(f"{tok}={argv[i + 1]}")
            i += 2
        else:
            out.append(tok)
            i += 1
    return out


if __name__ == "__main__":
    import sys

    parser = build_arg_parser()
    run_dynamic_generation(
        parser.parse_args(_normalize_negative_list_args(sys.argv[1:]))
    )
