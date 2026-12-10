"""ReBot DM / RS 基于辨识动力学结果的测地线轨迹规划模块。

原理：
    机械臂关节空间的动能 T(q, q̇) = 1/2 * q̇^T M(q) q̇ 定义了一个黎曼度量，其中质量矩阵
    M(q) 由辨识得到的最小惯性参数 β_base 实时计算得到：
        M_id(q)[:, j] = Y(q, 0, e_j)[:, base_cols] @ β_base - g_id(q)
    （若实机无约束辨识的 M_id(q) 存在非正定特征值，自动投影到最近的对称正定矩阵 M_spd(q)）。

    在起止位形 q_start -> q_target 之间，通过变分法（L-BFGS-B）最小化黎曼路径能量泛函：
        E(γ) = 1/2 * ∫_0^1 γ'(s)^T M(γ(s)) γ'(s) ds
    求得关节空间测地线路径 γ(s)，再叠加五次多项式时间律 s(t)（t ∈ [0, T]），得到起止速度、
    加速度均为 0 的 C² 连续测地线轨迹点 (time, q, qd, qdd) 以及对应的辨识前馈力矩 tau_ff，
    可直接用于 DM / RS 的 MIT 模式前馈跟踪控制。

对外核心封装函数：
    plan_geodesic_trajectory(target_pose, duration, ...) -> dict
    返回字典包含：
        - "time":   (N,)    时间戳 (s)
        - "q":      (N, 6)  规划关节角度 (rad)
        - "qd":     (N, 6)  规划关节速度 (rad/s)
        - "qdd":    (N, 6)  规划关节加速度 (rad/s²)
        - "tau_ff": (N, 6)  辨识动力学前馈力矩 (Nm)，可直接喂给 MIT 模式

调用示例：
    from src.geodesic_planner import plan_geodesic_trajectory

    # 1. 目标位姿为 6 个关节角度 (rad)，运动时长 3.0s
    traj = plan_geodesic_trajectory(
        target_pose=[0.5, -1.2, -1.0, 0.3, -0.4, 0.6],
        duration=3.0,
        model="dm",
    )
    q_points = traj["q"]       # (N, 6)
    tau_ff   = traj["tau_ff"]  # (N, 6)

    # 2. 目标位姿为末端笛卡尔坐标 [x, y, z] 或 [x, y, z, roll, pitch, yaw]
    traj = plan_geodesic_trajectory(
        target_pose=[0.35, 0.10, 0.35],
        duration=3.0,
        model="dm",
        pose_type="cartesian",
    )

命令行测试示例（pyqt_bullet 环境）：
    D:\Miniforge3\envs\pyqt_bullet\python.exe src\geodesic_planner.py --model dm --target "0.5,-1.2,-1.0,0.3,-0.4,0.6" --duration 3.0
"""

import argparse
import csv
from pathlib import Path
import time

import numpy as np
import pinocchio as pin


ROOT = Path(__file__).resolve().parent.parent
NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]

MODELS = {
    "dm": {
        "arm_version": "rebotDM",
        "urdf": ROOT / "reBot-B601_DM_fixend" / "urdf" / "reBot-DevArm_fixend.urdf",
        "traj_cfg": ROOT / "config" / "rebotDM_traj.yaml",
        "params_real": ROOT / "result" / "ident_dm_real" / "dm_real_identified_params.npz",
        "params_sim": ROOT / "result" / "ident_dm_sim" / "dm_sim_identified_params.npz",
        "end_frame": "end_link",
        "transports": ("serial", "pcan"),
        "default_transport": "serial",
        "tau_limit": np.array([15.0, 15.0, 15.0, 5.0, 5.0, 5.0], dtype=np.float64),
    },
    "rs": {
        "arm_version": "rebotRS",
        "urdf": ROOT / "reBot-B601-RS_fixend" / "urdf" / "ReBot_Arm_RS_sim.urdf",
        "traj_cfg": ROOT / "config" / "rebotRS_traj.yaml",
        "params_real": ROOT / "result" / "ident_rs_real" / "rs_real_identified_params.npz",
        "params_sim": ROOT / "result" / "ident_rs_sim" / "rs_sim_identified_params.npz",
        "end_frame": "end_link",
        "transports": ("pcan",),
        "default_transport": "pcan",
        "tau_limit": np.array([20.0, 20.0, 20.0, 8.0, 8.0, 8.0], dtype=np.float64),
    },
}

DEFAULT_CHANNELS = {
    "serial": "COM16",
    "pcan": "can0",
}
DEFAULT_BAUDRATE = 921600


def _load_yaml_limits(path):
    """从 rebotDM_traj.yaml / rebotRS_traj.yaml 读取 6 个关节的 posmin / posmax。"""
    import yaml

    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    lo = np.full(len(NAMES), -np.inf, dtype=np.float64)
    hi = np.full(len(NAMES), np.inf, dtype=np.float64)
    for joint in cfg["joints"]:
        k = int(joint["motor_can_id"]) - 1
        if 0 <= k < len(NAMES):
            lo[k] = float(joint["posmin"])
            hi[k] = float(joint["posmax"])
    return lo, hi


class IdentifiedDynamicsModel:
    """基于辨识参数 .npz 的动力学模型：提供质量矩阵 M(q)、前馈力矩 τ_ff 与逆运动学。"""

    def __init__(self, model_name="dm", params_path=None, config_path=None, min_eig=5e-3):
        if model_name not in MODELS:
            raise ValueError(f"未知模型 {model_name!r}，可选：{list(MODELS)}")
        self.model_name = model_name
        self.cfg = MODELS[model_name]
        self.config_path = Path(config_path) if config_path else self.cfg["traj_cfg"]
        self.min_eig = float(min_eig)
        self.projected_spd_count = 0

        self.pin_model = pin.buildModelFromUrdf(str(self.cfg["urdf"]))
        self.pin_data = self.pin_model.createData()
        self.nv = self.pin_model.nv
        self.zeros = np.zeros(self.nv, dtype=np.float64)
        self.eye = np.eye(self.nv, dtype=np.float64)

        self.q_lo = np.where(
            np.isfinite(self.pin_model.lowerPositionLimit),
            self.pin_model.lowerPositionLimit,
            -np.pi,
        )
        self.q_hi = np.where(
            np.isfinite(self.pin_model.upperPositionLimit),
            self.pin_model.upperPositionLimit,
            np.pi,
        )
        if self.config_path.exists():
            hw_lo, hw_hi = _load_yaml_limits(self.config_path)
            self.q_lo = np.maximum(self.q_lo, hw_lo)
            self.q_hi = np.minimum(self.q_hi, hw_hi)

        # 自动选择辨识参数文件（优先实机辨识结果，其次仿真辨识结果）
        if params_path is None:
            if self.cfg["params_real"].exists():
                params_path = self.cfg["params_real"]
            elif self.cfg["params_sim"].exists():
                params_path = self.cfg["params_sim"]
            else:
                raise FileNotFoundError(
                    f"未找到 {model_name} 的辨识参数文件，请先运行 identify_dynamics.py "
                    "或通过 params_path 指定 .npz 路径"
                )
        self.params_path = Path(params_path)
        if not self.params_path.exists():
            raise FileNotFoundError(f"找不到辨识参数文件：{self.params_path}")

        d = np.load(self.params_path, allow_pickle=True)
        self.two_stage = bool(d["two_stage"]) if "two_stage" in d else False
        self.static_cols = [10 * i + j for i in range(self.nv) for j in range(4)]
        self.base_cols = np.asarray(d["base_cols"], dtype=int)
        self.beta_inertial = np.asarray(d["beta_inertial"], dtype=np.float64)
        self.fv = np.asarray(d["fv"], dtype=np.float64) if "fv" in d else np.zeros(self.nv)
        self.fc = np.asarray(d["fc"], dtype=np.float64) if "fc" in d else np.zeros(self.nv)
        self.bias = np.asarray(d["bias"], dtype=np.float64) if "bias" in d else np.zeros(self.nv)
        self.has_bias = bool(d["include_bias"]) if "include_bias" in d else False
        self.coulomb_v0 = float(d["coulomb_v0"]) if "coulomb_v0" in d else 0.05

        if self.two_stage:
            self.static_idx_g = np.asarray(d["static_idx_g"], dtype=int).reshape(-1)
            self.static_pi_g = np.asarray(d["static_pi_g"], dtype=np.float64).reshape(-1)
            self.static_has_offset = bool(d["static_has_offset"]) if "static_has_offset" in d else False
            self.static_offset = (
                np.asarray(d["static_offset"], dtype=np.float64).reshape(-1)
                if "static_offset" in d else np.zeros(self.nv, dtype=np.float64)
            )
            self.has_bias = self.has_bias or self.static_has_offset

        self.end_fid = self.pin_model.getFrameId(self.cfg["end_frame"])

    def forward_pos(self, q):
        """正运动学返回末端位置 [x, y, z] (m)。"""
        pin.forwardKinematics(self.pin_model, self.pin_data, q)
        pin.updateFramePlacement(self.pin_model, self.pin_data, self.end_fid)
        return self.pin_data.oMf[self.end_fid].translation.copy()

    def jacobian_min_sv(self, q):
        """计算末端 6×6 雅可比矩阵的最小奇异值 σ_min(J(q))，越小说明越接近奇异点。"""
        pin.computeJointJacobians(self.pin_model, self.pin_data, q)
        pin.updateFramePlacement(self.pin_model, self.pin_data, self.end_fid)
        J = pin.getFrameJacobian(
            self.pin_model, self.pin_data, self.end_fid,
            pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
        )
        sv = np.linalg.svd(J, compute_uv=False)
        return float(sv[-1])

    def singularity_escape_grad(self, q, eps=1e-3):
        """数值梯度 ∇_q σ_min(J(q))，沿该方向移动可远离奇异流形。"""
        sv0 = self.jacobian_min_sv(q)
        grad = np.zeros(self.nv, dtype=np.float64)
        for j in range(self.nv):
            qp = q.copy()
            qp[j] = min(qp[j] + eps, self.q_hi[j])
            dq = qp[j] - q[j]
            if dq > 1e-6:
                grad[j] = (self.jacobian_min_sv(qp) - sv0) / dq
            else:
                qm = q.copy()
                qm[j] = max(qm[j] - eps, self.q_lo[j])
                grad[j] = (sv0 - self.jacobian_min_sv(qm)) / max(q[j] - qm[j], 1e-6)
        return sv0, grad

    def mass_matrix(self, q):
        """由辨识最小惯性参数计算质量矩阵 M_id(q)，并在需要时投影到对称正定阵。"""
        g = (
            pin.computeJointTorqueRegressor(
                self.pin_model, self.pin_data, q, self.zeros, self.zeros
            )[:, self.base_cols]
            @ self.beta_inertial
        )
        M = np.empty((self.nv, self.nv), dtype=np.float64)
        for j in range(self.nv):
            M[:, j] = (
                pin.computeJointTorqueRegressor(
                    self.pin_model, self.pin_data, q, self.zeros, self.eye[j]
                )[:, self.base_cols]
                @ self.beta_inertial
                - g
            )
        M = 0.5 * (M + M.T)

        eigvals, eigvecs = np.linalg.eigh(M)
        if eigvals[0] < self.min_eig:
            self.projected_spd_count += 1
            eigvals_clamped = np.maximum(eigvals, self.min_eig)
            M = (eigvecs * eigvals_clamped[None, :]) @ eigvecs.T
            M = 0.5 * (M + M.T)
        return M

    def coriolis_centrifugal(self, q, qd):
        """由辨识最小惯性参数计算科氏力与离心力项 C_id(q, qd) qd。"""
        g = (
            pin.computeJointTorqueRegressor(
                self.pin_model, self.pin_data, q, self.zeros, self.zeros
            )[:, self.base_cols]
            @ self.beta_inertial
        )
        c_plus_g = (
            pin.computeJointTorqueRegressor(
                self.pin_model, self.pin_data, q, qd, self.zeros
            )[:, self.base_cols]
            @ self.beta_inertial
        )
        return c_plus_g - g

    def feedforward_torque(self, q, qd, qdd, fric_scale=0.6, use_bias=None, fric_v0=None):
        """基于辨识结果计算 MIT 模式前馈力矩 τ_ff(q, qd, qdd)。

        兼容两阶段 .npz（静力学重力 + 纯动力学 Y_dyn*β + 摩擦）与单阶段 .npz；
        fric_scale 支持标量或 6 维逐关节数组（大关节高补偿、小关节低补偿防抖）；
        fric_v0 可覆盖默认平滑过渡速度（如 0.015 rad/s 以优化极低速静摩擦突破）。
        """
        Y_full = pin.computeJointTorqueRegressor(
            self.pin_model, self.pin_data, q, qd, qdd
        )
        if use_bias is None:
            use_bias = self.has_bias
        if self.two_stage:
            Y_grav = pin.computeJointTorqueRegressor(
                self.pin_model, self.pin_data, q, self.zeros, self.zeros
            )
            Y_dyn = Y_full - Y_grav
            tau = (
                Y_grav[:, self.static_cols][:, self.static_idx_g] @ self.static_pi_g
                + Y_dyn[:, self.base_cols] @ self.beta_inertial
            )
            if use_bias and self.static_has_offset:
                tau = tau + self.static_offset
        else:
            tau = Y_full[:, self.base_cols] @ self.beta_inertial
        f_scale = np.asarray(fric_scale, dtype=np.float64)
        if np.any(f_scale > 0.0):
            v0 = float(self.coulomb_v0 if fric_v0 is None else fric_v0)
            fv_pos = np.maximum(self.fv, 0.0)
            fc_pos = np.maximum(self.fc, 0.0)
            tau = tau + f_scale * (
                fv_pos * qd + fc_pos * np.tanh(qd / max(v0, 1e-3))
            )
        if use_bias:
            tau = tau + self.bias
        return tau

    def solve_ik(self, target_pose, q_init, max_iter=200, eps=1e-4, damp=1e-3):
        """阻尼最小二乘逆运动学：支持 [x, y, z]（仅位置）或 [x, y, z, roll, pitch, yaw]（6D位姿）。"""
        target = np.asarray(target_pose, dtype=np.float64).reshape(-1)
        pos_only = (target.size == 3)
        if target.size not in (3, 6):
            raise ValueError(f"笛卡尔目标位姿应为 3 维 [x,y,z] 或 6 维 [x,y,z,r,p,y]，收到 {target.size} 维")

        p_des = target[:3]
        if not pos_only:
            R_des = pin.rpy.rpyToMatrix(float(target[3]), float(target[4]), float(target[5]))
            oMdes = pin.SE3(R_des, p_des)

        q = np.clip(np.asarray(q_init, dtype=np.float64).copy(), self.q_lo, self.q_hi)
        for _ in range(max_iter):
            pin.forwardKinematics(self.pin_model, self.pin_data, q)
            pin.updateFramePlacement(self.pin_model, self.pin_data, self.end_fid)
            oMf = self.pin_data.oMf[self.end_fid]

            if pos_only:
                err = p_des - oMf.translation
                if np.linalg.norm(err) < eps:
                    return q
                J = pin.computeFrameJacobian(
                    self.pin_model, self.pin_data, q, self.end_fid,
                    pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
                )[:3, :]
                sv_min = float(np.linalg.svd(J, compute_uv=False)[-1])
                lam = damp + (0.05 * ((0.04 - sv_min) / 0.04) ** 2 if sv_min < 0.04 else 0.0)
                J_pinv = J.T @ np.linalg.inv(J @ J.T + lam * np.eye(3))
                dq = J_pinv @ err
                # 零空间避奇异：利用 3 个冗余自由度将关节推向更大可操作度
                sv_full = self.jacobian_min_sv(q)
                if sv_full < 0.05:
                    _, g_sv = self.singularity_escape_grad(q)
                    N = np.eye(self.nv) - J_pinv @ J
                    dq = dq + 0.15 * (N @ g_sv)
            else:
                iMd = oMf.actInv(oMdes)
                err = pin.log6(iMd).vector
                if np.linalg.norm(err) < eps:
                    return q
                J = pin.computeFrameJacobian(
                    self.pin_model, self.pin_data, q, self.end_fid,
                    pin.ReferenceFrame.LOCAL,
                )
                sv_min = float(np.linalg.svd(J, compute_uv=False)[-1])
                lam = damp + (0.05 * ((0.04 - sv_min) / 0.04) ** 2 if sv_min < 0.04 else 0.0)
                dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), err)

            q = np.clip(q + 0.5 * dq, self.q_lo, self.q_hi)

        return q


class _NaturalCubicSpline:
    """纯 NumPy 等间距自然三次样条（C² 连续，无 scipy LAPACK 依赖）。"""

    def __init__(self, s_grid, values):
        self.s = np.asarray(s_grid, dtype=np.float64)
        self.y = np.asarray(values, dtype=np.float64)
        n = len(self.s) - 1
        self.h = float(self.s[1] - self.s[0])
        h = self.h

        # 求解自然边界三次样条二阶导数 M_i（三对角线性方程组，Thomas 算法）
        m = np.zeros_like(self.y)
        if n > 1:
            rhs = (6.0 / (h * h)) * (self.y[2:] - 2.0 * self.y[1:-1] + self.y[:-2])
            size = n - 1
            c_prime = np.zeros(size, dtype=np.float64)
            d_prime = np.zeros((size, self.y.shape[1]), dtype=np.float64)

            c_prime[0] = 1.0 / 4.0
            d_prime[0] = rhs[0] / 4.0
            for i in range(1, size):
                denom = 4.0 - c_prime[i - 1]
                c_prime[i] = (1.0 / denom) if i < size - 1 else 0.0
                d_prime[i] = (rhs[i] - d_prime[i - 1]) / denom

            m[n - 1] = d_prime[size - 1]
            for i in range(size - 2, -1, -1):
                m[i + 1] = d_prime[i] - c_prime[i] * m[i + 2]
        self.m = m

    def eval(self, s_query):
        """批量计算 (γ(s), γ'(s), γ''(s))，shape 均为 (len(s_query), dof)。"""
        sq = np.clip(np.asarray(s_query, dtype=np.float64), self.s[0], self.s[-1])
        n = len(self.s) - 1
        h = self.h
        idx = np.clip(np.floor((sq - self.s[0]) / h).astype(int), 0, n - 1)
        a = (self.s[idx + 1] - sq) / h
        b = (sq - self.s[idx]) / h

        y0, y1 = self.y[idx], self.y[idx + 1]
        m0, m1 = self.m[idx], self.m[idx + 1]

        val = (
            a[:, None] * y0
            + b[:, None] * y1
            + ((a ** 3 - a)[:, None] * m0 + (b ** 3 - b)[:, None] * m1) * (h * h / 6.0)
        )
        dval = (
            (y1 - y0) / h
            + (-(3.0 * a ** 2 - 1.0)[:, None] * m0 + (3.0 * b ** 2 - 1.0)[:, None] * m1) * (h / 6.0)
        )
        ddval = a[:, None] * m0 + b[:, None] * m1
        return val, dval, ddval


def _path_energy(dyn_model, pts, ds, sv_thresh=0.04, sing_weight=0.5):
    total_e = 0.0
    for k in range(len(pts) - 1):
        dq = pts[k + 1] - pts[k]
        q_mid = 0.5 * (pts[k] + pts[k + 1])
        M = dyn_model.mass_matrix(q_mid)
        total_e += 0.5 * float(dq @ (M @ dq)) / ds
    if sing_weight > 0.0 and sv_thresh > 0.0:
        for k in range(1, len(pts) - 1):
            sv = dyn_model.jacobian_min_sv(pts[k])
            if sv < sv_thresh:
                ratio = (sv_thresh - sv) / sv_thresh
                total_e += sing_weight * (ratio * ratio)
    return total_e


def _solve_geodesic_knots(dyn_model, q_start, q_target, n_knots=10,
                          max_iter=40, joint_margin=0.02,
                          sv_thresh=0.04, sing_weight=0.5):
    """用离散欧拉-拉格朗日测地线松弛法 + 奇异点排斥势场求解测地线内部节点。

    离散测地线方程：
        M(q_k) (q_{k+1} - 2 q_k + q_{k-1}) + 1/4 * C(q_k, q_{k+1} - q_{k-1})(q_{k+1} - q_{k-1}) = 0
    当内部节点的雅可比最小奇异值 σ_min(J(q_k)) < sv_thresh 时，自动叠加远离奇异点的
    梯度推力，引导测地线绕开肘部/腕部/肩部奇异区。
    """
    q0 = np.asarray(q_start, dtype=np.float64)
    q1 = np.asarray(q_target, dtype=np.float64)
    s_grid = np.linspace(0.0, 1.0, n_knots + 2)
    ds = 1.0 / (n_knots + 1)
    pts = q0[None, :] + s_grid[:, None] * (q1 - q0)[None, :]

    if float(np.linalg.norm(q1 - q0)) < 1e-6:
        return s_grid, pts, 0.0, 0.0

    lo = np.minimum(dyn_model.q_lo + joint_margin, np.minimum(q0, q1))
    hi = np.maximum(dyn_model.q_hi - joint_margin, np.maximum(q0, q1))

    e_straight = _path_energy(dyn_model, pts, ds, sv_thresh=0.0, sing_weight=0.0)
    e_cur = _path_energy(dyn_model, pts, ds, sv_thresh=sv_thresh, sing_weight=sing_weight)

    for _ in range(max_iter):
        target_pts = pts.copy()
        for k in range(1, n_knots + 1):
            qk = pts[k]
            dq_central = pts[k + 1] - pts[k - 1]
            M = dyn_model.mass_matrix(qk)
            c_vec = dyn_model.coriolis_centrifugal(qk, dq_central)
            corr = 0.125 * np.linalg.solve(M, c_vec)
            corr_norm = float(np.linalg.norm(corr))
            if corr_norm > 0.15:
                corr = corr * (0.15 / corr_norm)

            # 奇异点避让推力：σ_min < sv_thresh 时沿 ∇σ_min 方向推离奇异流形
            sing_push = np.zeros_like(qk)
            if sing_weight > 0.0 and sv_thresh > 0.0:
                sv_k = dyn_model.jacobian_min_sv(qk)
                if sv_k < sv_thresh:
                    _, g_sv = dyn_model.singularity_escape_grad(qk)
                    g_norm = float(np.linalg.norm(g_sv))
                    if g_norm > 1e-6:
                        push_mag = min(0.15, 0.12 * (sv_thresh - sv_k) / sv_thresh)
                        sing_push = push_mag * (g_sv / g_norm)

            q_new = 0.5 * (pts[k - 1] + pts[k + 1]) + corr + sing_push
            target_pts[k] = np.clip(q_new, lo, hi)

        step_vec = target_pts - pts
        if float(np.abs(step_vec).max()) < 1e-4:
            break

        accepted = False
        for alpha in (0.6, 0.3, 0.15, 0.05):
            cand = pts + alpha * step_vec
            cand[1:-1] = np.clip(cand[1:-1], lo[None, :], hi[None, :])
            e_cand = _path_energy(
                dyn_model, cand, ds, sv_thresh=sv_thresh, sing_weight=sing_weight
            )
            if e_cand < e_cur - 1e-9:
                pts = cand
                e_cur = e_cand
                accepted = True
                break
        if not accepted:
            break

    e_geodesic_kin = _path_energy(dyn_model, pts, ds, sv_thresh=0.0, sing_weight=0.0)
    return s_grid, pts, e_straight, e_geodesic_kin


def plan_geodesic_trajectory(
    target_pose,
    duration,
    model="dm",
    start_q=None,
    dt=0.02,
    params_path=None,
    pose_type="auto",
    n_knots=10,
    max_iter=60,
    fric_scale=0.6,
    fric_v0=None,
    use_bias=None,
    dyn_model=None,
):
    """基于辨识动力学质量矩阵 M(q) 的测地线轨迹规划核心函数。

    参数：
        target_pose: 目标位姿：
            - 当 pose_type="joint"（或默认 6 维）时：6 个目标关节角度 [q1..q6] (rad)；
            - 当 pose_type="cartesian"（或 3 维）时：末端目标 [x, y, z] 或 [x, y, z, roll, pitch, yaw]。
        duration: 轨迹总运动时长 T (s)，必须 > 0。
        model: 机械臂型号，"dm" 或 "rs"（默认 "dm"）。
        start_q: 起始 6 关节角度 (rad)，None 表示从 0 位 [0,0,0,0,0,0] 出发。
        dt: 输出轨迹采样步长 (s，默认 0.02 即 50 Hz)。
        params_path: 辨识结果 .npz 路径（None 自动查找 result/ident_<model>_real/）。
        pose_type: "auto" | "joint" | "cartesian"（默认 "auto"：3 维按笛卡尔，6 维按关节角）。
        n_knots: 测地线优化的内部节点数（默认 10，越大路径越精细、耗时略增）。
        max_iter: L-BFGS-B 最大迭代次数（默认 60）。
        fric_scale: MIT 前馈力矩中正向摩擦补偿比例（默认 0.6）。
        use_bias: 是否叠加辨识力矩零偏（None 表示自动与 .npz 配置一致）。
        dyn_model: 可选复用的 IdentifiedDynamicsModel 实例（连续多次调用时避免重复加载）。

    返回：
        dict，包含规划好的离散轨迹点与诊断信息：
            - "time":   (N,)    时间戳 (s)
            - "q":      (N, 6)  规划关节角度 (rad)
            - "qd":     (N, 6)  规划关节速度 (rad/s)
            - "qdd":    (N, 6)  规划关节加速度 (rad/s²)
            - "tau_ff": (N, 6)  辨识动力学前馈力矩 (Nm)，可直接用于 MIT 模式
            - "start_q": (6,)   实际起始关节角 (rad)
            - "target_q": (6,)  实际目标关节角 (rad)
            - "energy_straight": float  直线路径黎曼动能
            - "energy_geodesic": float  测地线路径黎曼动能
            - "energy_reduction_pct": float  动能降低百分比 (%)
            - "max_deviation_rad": float  测地线相对关节直线的最大弯曲偏移 (rad)
            - "spd_projected": bool  是否触发了质量矩阵正定投影
    """
    if duration <= 0.0:
        raise ValueError(f"运动时长 duration 必须 > 0，收到 {duration}")
    if dt <= 0.0:
        raise ValueError(f"采样步长 dt 必须 > 0，收到 {dt}")

    if dyn_model is None:
        dyn_model = IdentifiedDynamicsModel(model_name=model, params_path=params_path)
    dyn_model.projected_spd_count = 0

    q_start = (
        np.zeros(dyn_model.nv, dtype=np.float64)
        if start_q is None
        else np.asarray(start_q, dtype=np.float64).reshape(dyn_model.nv)
    )

    target_arr = np.asarray(target_pose, dtype=np.float64).reshape(-1)
    if pose_type == "auto":
        resolved_type = "cartesian" if target_arr.size == 3 else "joint"
    else:
        resolved_type = pose_type

    target_pos_err_mm = 0.0
    target_rot_err_deg = 0.0
    if resolved_type == "cartesian":
        q_target = dyn_model.solve_ik(target_arr, q_init=q_start)
        pin.forwardKinematics(dyn_model.pin_model, dyn_model.pin_data, q_target)
        pin.updateFramePlacement(dyn_model.pin_model, dyn_model.pin_data, dyn_model.end_fid)
        M_ik = dyn_model.pin_data.oMf[dyn_model.end_fid]
        target_pos_err_mm = float(np.linalg.norm(M_ik.translation - target_arr[:3]) * 1000.0)
        if target_arr.size == 6:
            R_des = pin.rpy.rpyToMatrix(float(target_arr[3]), float(target_arr[4]), float(target_arr[5]))
            target_rot_err_deg = float(np.degrees(np.linalg.norm(pin.log3(R_des.T @ M_ik.rotation))))
    elif resolved_type == "joint":
        if target_arr.size != dyn_model.nv:
            raise ValueError(f"关节目标应为 {dyn_model.nv} 维，收到 {target_arr.size} 维")
        q_target = np.clip(target_arr, dyn_model.q_lo, dyn_model.q_hi)
    else:
        raise ValueError(f"未知 pose_type={pose_type!r}，可选 auto / joint / cartesian")

    # 1. 求解黎曼测地线几何路径 γ(s), s ∈ [0, 1]（含奇异点避让）
    s_grid, opt_knots, e_straight, e_geodesic = _solve_geodesic_knots(
        dyn_model, q_start, q_target, n_knots=n_knots, max_iter=max_iter
    )

    # 用自然三次样条拟合测地线节点，保证几何路径 C² 连续
    spline = _NaturalCubicSpline(s_grid, opt_knots)

    # 2. 五次多项式时间律 s(t)（起止速度、加速度均为 0）
    n_steps = max(1, int(round(duration / dt)))
    times = np.linspace(0.0, float(duration), n_steps + 1, dtype=np.float64)
    tau_norm = times / float(duration)
    s_t = 10.0 * tau_norm ** 3 - 15.0 * tau_norm ** 4 + 6.0 * tau_norm ** 5
    sd_t = (30.0 * tau_norm ** 2 - 60.0 * tau_norm ** 3 + 30.0 * tau_norm ** 4) / float(duration)
    sdd_t = (60.0 * tau_norm - 180.0 * tau_norm ** 2 + 120.0 * tau_norm ** 3) / (float(duration) ** 2)

    gamma, dgamma, ddgamma = spline.eval(s_t)

    q_arr = gamma
    qd_arr = dgamma * sd_t[:, None]
    qdd_arr = ddgamma * (sd_t ** 2)[:, None] + dgamma * sdd_t[:, None]

    # 3. 计算各轨迹点对应的辨识动力学前馈力矩（直接供 MIT 模式使用）
    tau_limit = dyn_model.cfg["tau_limit"]
    tau_ff_arr = np.empty_like(q_arr)
    for k in range(len(times)):
        tau_raw = dyn_model.feedforward_torque(
            q_arr[k], qd_arr[k], qdd_arr[k],
            fric_scale=fric_scale, use_bias=use_bias, fric_v0=fric_v0,
        )
        tau_ff_arr[k] = np.clip(tau_raw, -tau_limit, tau_limit)

    # 测地线相对直线路径的最大弯曲偏移
    q_line = q_start[None, :] + s_t[:, None] * (q_target - q_start)[None, :]
    max_dev = float(np.abs(q_arr - q_line).max())
    reduction_pct = (
        100.0 * (e_straight - e_geodesic) / e_straight
        if e_straight > 1e-12 else 0.0
    )

    # 统计整条轨迹的最小奇异值（评估奇异点安全裕度）
    min_sv = float(min(dyn_model.jacobian_min_sv(q_arr[k]) for k in range(0, len(times), max(1, len(times) // 30))))

    return {
        "time": times,
        "q": q_arr,
        "qd": qd_arr,
        "qdd": qdd_arr,
        "tau_ff": tau_ff_arr,
        "start_q": q_start,
        "target_q": q_target,
        "energy_straight": float(e_straight),
        "energy_geodesic": float(e_geodesic),
        "energy_reduction_pct": float(reduction_pct),
        "max_deviation_rad": max_dev,
        "max_pos_err_mm": target_pos_err_mm,
        "target_rot_err_deg": target_rot_err_deg,
        "min_jacobian_sv": min_sv,
        "spd_projected": dyn_model.projected_spd_count > 0,
        "params_path": str(dyn_model.params_path),
    }


def plan_cartesian_linear_trajectory(
    target_pose,
    duration,
    model="dm",
    start_q=None,
    dt=0.01,
    fric_scale=0.0,
    fric_v0=0.05,
    use_bias=None,
    params_path=None,
    dyn_model=None,
):
    """笛卡尔空间严格直线轨迹规划（MoveL）：末端沿直线平移 + 平滑姿态插值 + 两阶段动力学前馈。

    参数：
        target_pose: 3 维 [x,y,z]（保持当前末端姿态不变，沿直线平移）或
                     6 维 [x,y,z,r,p,y]（位置直线插值 + 姿态 SLERP 平滑插值）。
    """
    if duration <= 0.0:
        raise ValueError(f"duration 必须 > 0，收到 {duration}")
    if dyn_model is None:
        dyn_model = IdentifiedDynamicsModel(model_name=model, params_path=params_path)

    q_start = (
        np.zeros(dyn_model.nv, dtype=np.float64)
        if start_q is None
        else np.asarray(start_q, dtype=np.float64).reshape(dyn_model.nv)
    )
    target = np.asarray(target_pose, dtype=np.float64).reshape(-1)
    if target.size not in (3, 6):
        raise ValueError(f"MoveL 目标应为 3 维 [x,y,z] 或 6 维 [x,y,z,r,p,y]，收到 {target.size} 维")

    # 1. 获取起点末端位姿 (p_start, R_start) 与终点位姿 (p_end, R_end)
    pin.forwardKinematics(dyn_model.pin_model, dyn_model.pin_data, q_start)
    pin.updateFramePlacement(dyn_model.pin_model, dyn_model.pin_data, dyn_model.end_fid)
    M_start = dyn_model.pin_data.oMf[dyn_model.end_fid]
    p_start = M_start.translation.copy()
    R_start = M_start.rotation.copy()

    p_end = target[:3].copy()
    if target.size == 6:
        R_end = pin.rpy.rpyToMatrix(float(target[3]), float(target[4]), float(target[5]))
    else:
        R_end = R_start.copy()
    rot_vec = pin.log3(R_start.T @ R_end)

    # 2. C² 平滑梯形匀速时间律 s(t)（首尾各 10% 余弦平滑加减速，中间 80% 严格匀速）
    n_steps = max(1, int(round(duration / dt)))
    times = np.linspace(0.0, float(duration), n_steps + 1, dtype=np.float64)
    dt_actual = float(times[1] - times[0]) if len(times) > 1 else float(dt)
    tau_norm = times / float(duration)
    blend = 0.10
    vc = 1.0 / (1.0 - blend)
    s_t = np.empty_like(tau_norm)
    m_acc = tau_norm < blend
    m_dec = tau_norm > (1.0 - blend)
    m_mid = ~(m_acc | m_dec)
    s_t[m_acc] = 0.5 * vc * (tau_norm[m_acc] - (blend / np.pi) * np.sin(np.pi * tau_norm[m_acc] / blend))
    s_t[m_mid] = 0.5 * vc * blend + vc * (tau_norm[m_mid] - blend)
    u_dec = tau_norm[m_dec] - (1.0 - blend)
    s_t[m_dec] = 1.0 - 0.5 * vc * blend + 0.5 * vc * (u_dec + (blend / np.pi) * np.sin(np.pi * u_dec / blend))
    s_t[0] = 0.0
    s_t[-1] = 1.0

    # 3. 逐点热启动阻尼最小二乘 IK（保证关节轨迹连续无跳变）
    q_arr = np.empty((len(times), dyn_model.nv), dtype=np.float64)
    q_arr[0] = q_start
    q_cur = q_start.copy()
    max_pos_err = 0.0
    I6 = np.eye(6, dtype=np.float64)

    for k in range(1, len(times)):
        sk = float(s_t[k])
        p_des = p_start + sk * (p_end - p_start)
        R_des = R_start @ pin.exp3(sk * rot_vec)

        for _ in range(40):
            pin.forwardKinematics(dyn_model.pin_model, dyn_model.pin_data, q_cur)
            pin.updateFramePlacement(dyn_model.pin_model, dyn_model.pin_data, dyn_model.end_fid)
            M_cur = dyn_model.pin_data.oMf[dyn_model.end_fid]
            err_p = p_des - M_cur.translation
            err_r = M_cur.rotation @ pin.log3(M_cur.rotation.T @ R_des)
            err6 = np.concatenate([err_p, err_r])
            if float(np.linalg.norm(err6)) < 1e-8:
                break
            pin.computeJointJacobians(dyn_model.pin_model, dyn_model.pin_data, q_cur)
            J = pin.getFrameJacobian(
                dyn_model.pin_model, dyn_model.pin_data, dyn_model.end_fid,
                pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
            )
            sv_min = float(np.linalg.svd(J, compute_uv=False)[-1])
            damp = 1e-6 if sv_min > 0.03 else (1e-4 if sv_min > 0.01 else 2e-3)
            dq = J.T @ np.linalg.solve(J @ J.T + damp * I6, err6)
            step_norm = float(np.linalg.norm(dq))
            if step_norm > 0.2:
                dq *= 0.2 / step_norm
            q_cur = np.clip(q_cur + dq, dyn_model.q_lo, dyn_model.q_hi)

        pin.forwardKinematics(dyn_model.pin_model, dyn_model.pin_data, q_cur)
        pin.updateFramePlacement(dyn_model.pin_model, dyn_model.pin_data, dyn_model.end_fid)
        pos_err_k = float(np.linalg.norm(p_des - dyn_model.pin_data.oMf[dyn_model.end_fid].translation))
        if pos_err_k > max_pos_err:
            max_pos_err = pos_err_k
        q_arr[k] = q_cur

    # 4. 数值微分求平滑速度与加速度（首尾钳零）
    if len(times) >= 3:
        qd_arr = np.gradient(q_arr, dt_actual, axis=0, edge_order=2)
        qd_arr[0] = 0.0
        qd_arr[-1] = 0.0
        qdd_arr = np.gradient(qd_arr, dt_actual, axis=0, edge_order=2)
        qdd_arr[0] = 0.0
        qdd_arr[-1] = 0.0
    else:
        qd_arr = np.zeros_like(q_arr)
        qdd_arr = np.zeros_like(q_arr)

    # 5. 计算全套辨识动力学前馈力矩
    tau_limit = dyn_model.cfg["tau_limit"]
    tau_ff_arr = np.empty_like(q_arr)
    for k in range(len(times)):
        tau_raw = dyn_model.feedforward_torque(
            q_arr[k], qd_arr[k], qdd_arr[k],
            fric_scale=fric_scale, use_bias=use_bias, fric_v0=fric_v0,
        )
        tau_ff_arr[k] = np.clip(tau_raw, -tau_limit, tau_limit)

    min_sv = float(min(
        dyn_model.jacobian_min_sv(q_arr[k])
        for k in range(0, len(times), max(1, len(times) // 30))
    ))

    return {
        "time": times,
        "q": q_arr,
        "qd": qd_arr,
        "qdd": qdd_arr,
        "tau_ff": tau_ff_arr,
        "start_q": q_start,
        "target_q": q_arr[-1].copy(),
        "energy_straight": 0.0,
        "energy_geodesic": 0.0,
        "energy_reduction_pct": 0.0,
        "max_deviation_rad": 0.0,
        "max_pos_err_mm": max_pos_err * 1000.0,
        "min_jacobian_sv": min_sv,
        "spd_projected": False,
        "params_path": str(dyn_model.params_path),
    }


def save_planned_trajectory(traj, out_csv):
    """将规划好的测地线轨迹点保存为 CSV（time, q, qd, qdd, tau_ff）。"""
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    header = (
        ["time"]
        + [f"q_{n}" for n in NAMES]
        + [f"qd_{n}" for n in NAMES]
        + [f"qdd_{n}" for n in NAMES]
        + [f"tau_ff_{n}" for n in NAMES]
    )
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for k in range(len(traj["time"])):
            writer.writerow([
                f"{traj['time'][k]:.6f}",
                *traj["q"][k], *traj["qd"][k], *traj["qdd"][k], *traj["tau_ff"][k],
            ])
    return out_csv


def execute_mit_trajectory(traj, model="dm", transport=None, channel=None,
                           baudrate=DEFAULT_BAUDRATE, config_path=None,
                           use_ff=True, hold_time=1.0):
    """在实机 MIT 模式下执行规划好的测地线轨迹（默认读取 rebotDM_traj.yaml / rebotRS_traj.yaml）。"""
    from motorbridge import Controller
    from rebotArm_handle import reBotArm_handle

    cfg = MODELS[model]
    cfg_path = str(config_path) if config_path else str(cfg["traj_cfg"])
    transport = transport or cfg["default_transport"]
    if transport not in cfg["transports"]:
        raise ValueError(f"{model} 不支持通信方式 {transport}")
    channel = channel or DEFAULT_CHANNELS[transport]

    ctrl = (
        Controller.from_dm_serial(channel, baudrate)
        if transport == "serial"
        else Controller(channel)
    )
    with reBotArm_handle(
        interface=ctrl, arm_version=cfg["arm_version"], config_path=cfg_path
    ) as handle:
        if not handle.is_connected:
            raise RuntimeError("Controller failed to connect.")

        times = traj["time"]
        q_arr = traj["q"]
        qd_arr = traj["qd"]
        tau_arr = traj["tau_ff"] if use_ff else np.zeros_like(q_arr)

        t0 = time.perf_counter()
        meas_q = []
        for k in range(len(times)):
            remain = (t0 + float(times[k])) - time.perf_counter()
            if remain > 0.0:
                time.sleep(remain)
            handle.move_to_joint_positions(
                positions=[*q_arr[k], 0.0],
                velocity=[*qd_arr[k], 0.0],
                torque=[*tau_arr[k], 0.0],
            )
            meas_q.append([handle.motors[i + 1].state.pos for i in range(6)])

        # 到达终点后短暂保持
        if hold_time > 0.0:
            t_hold_end = time.perf_counter() + float(hold_time)
            while time.perf_counter() < t_hold_end:
                handle.move_to_joint_positions(
                    positions=[*q_arr[-1], 0.0],
                    velocity=[0.0] * 7,
                    torque=[*tau_arr[-1], 0.0],
                )
                time.sleep(0.02)

        meas_q = np.asarray(meas_q, dtype=np.float64)
        err = meas_q - q_arr
        rmse = float(np.sqrt(np.mean(err ** 2)))
        per_j_rmse = np.sqrt(np.mean(err ** 2, axis=0))
        print(
            f"[MIT 执行完成] 点数={len(times)}, 前馈={'开' if use_ff else '关'}, "
            f"总跟踪 RMSE={rmse:.4f} rad, "
            f"各轴RMSE={np.round(per_j_rmse, 4).tolist()}"
        )
        return meas_q, rmse


def _parse_vec(text):
    return [float(x) for x in text.replace(" ", "").split(",") if x != ""]


def _normalize_negative_args(argv):
    out = []
    i = 0
    while i < len(argv):
        if argv[i] in ("--target", "--start") and i + 1 < len(argv):
            out.append(f"{argv[i]}={argv[i + 1]}")
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


def main():
    import sys

    p = argparse.ArgumentParser(
        description="基于辨识动力学结果的 ReBot DM / RS 测地线轨迹规划"
    )
    p.add_argument("--model", choices=list(MODELS), default="dm", help="机械臂型号：dm 或 rs")
    p.add_argument("--target", type=str, required=True,
                   help="目标位姿（逗号分隔：6 关节角 rad，或 3/6 维笛卡尔位姿）")
    p.add_argument("--duration", type=float, default=3.0, help="运动总时长 (s，默认 3.0)")
    p.add_argument("--start", type=str, default=None, help="起始 6 关节角 (rad，默认全 0)")
    p.add_argument("--pose-type", choices=["auto", "joint", "cartesian"], default="auto",
                   help="目标位姿类型（默认 auto：3 维按笛卡尔，6 维按关节角）")
    p.add_argument("--dt", type=float, default=0.02, help="采样步长 (s，默认 0.02 即 50Hz)")
    p.add_argument("--params", type=str, default=None, help="自定义辨识参数 .npz 路径")
    p.add_argument("--knots", type=int, default=10, help="测地线内部优化节点数（默认 10）")
    p.add_argument("--fric-scale", type=float, default=0.6, help="前馈摩擦补偿比例（默认 0.6）")
    p.add_argument("--out", type=str, default=None, help="可选：保存规划轨迹点到 CSV")
    p.add_argument("--run", action="store_true", help="规划完成后立即在实机 MIT 模式下执行该轨迹")
    p.add_argument("--transport", choices=["serial", "pcan"], default=None,
                   help="实机通信方式（默认 dm->serial, rs->pcan）")
    p.add_argument("--channel", type=str, default=None,
                   help="实机通道名（默认 serial->COM16, pcan->can0）")
    p.add_argument("--baudrate", "--baud", dest="baudrate", type=int, default=DEFAULT_BAUDRATE,
                   help=f"serial 波特率（默认 {DEFAULT_BAUDRATE}）")
    p.add_argument("--no-ff", action="store_true",
                   help="--run 时关闭动力学前馈（仅跑纯 PD，便于做 A/B 跟踪误差对比）")
    p.add_argument("--hold", type=float, default=1.0,
                   help="--run 到达终点后的保持时长 (s，默认 1.0)")
    args = p.parse_args(_normalize_negative_args(sys.argv[1:]))

    target_vec = _parse_vec(args.target)
    start_vec = _parse_vec(args.start) if args.start else None

    t0 = time.perf_counter()
    traj = plan_geodesic_trajectory(
        target_pose=target_vec,
        duration=args.duration,
        model=args.model,
        start_q=start_vec,
        dt=args.dt,
        params_path=args.params,
        pose_type=args.pose_type,
        n_knots=args.knots,
        fric_scale=args.fric_scale,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(f"[测地线规划完成] model={args.model.upper()}, 耗时={elapsed_ms:.1f}ms, 参数={traj['params_path']}")
    print(f"  起点 q_start  = {np.round(traj['start_q'], 3).tolist()}")
    print(f"  终点 q_target = {np.round(traj['target_q'], 3).tolist()}")
    print(
        f"  点数={len(traj['time'])}, 时长={traj['time'][-1]:.2f}s, "
        f"相对直线最大弯曲={traj['max_deviation_rad']:.4f} rad"
    )
    print(
        f"  黎曼动能: 直线={traj['energy_straight']:.5f} -> 测地线={traj['energy_geodesic']:.5f} "
        f"(降低 {traj['energy_reduction_pct']:.2f}%)"
    )
    if traj["spd_projected"]:
        print("  [提示] 辨识质量矩阵存在非正定特征值，已自动做最近正定矩阵投影")
    print(
        f"  运动峰值: |qd|max={np.abs(traj['qd']).max():.2f} rad/s, "
        f"|qdd|max={np.abs(traj['qdd']).max():.2f} rad/s², "
        f"|tau_ff|max={np.abs(traj['tau_ff']).max():.2f} Nm"
    )

    if args.out:
        saved = save_planned_trajectory(traj, args.out)
        print(f"  已保存轨迹点: {saved}")

    if args.run:
        execute_mit_trajectory(
            traj,
            model=args.model,
            transport=args.transport,
            channel=args.channel,
            baudrate=args.baudrate,
            use_ff=not args.no_ff,
            hold_time=args.hold,
        )


if __name__ == "__main__":
    main()
