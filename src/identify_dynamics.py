"""ReBot DM / RS 动力学参数辨识与验证分析脚本（支持仿真数据与实机采集数据）。

功能流程：
1. 数据加载与预处理：
   - 仿真模式（--mode sim）：直接读取 result/sim_<model>/<model>_{train,val}_sim_records.{npz,csv}；
   - 实机模式（--mode real）：读取自定义 CSV/NPZ，支持零相位巴特沃斯低通滤波、中心差分求
     速度/加速度、边缘裁切，并默认联合辨识关节粘性摩擦 fv 与库仑摩擦 fc。
2. 数据充分性与可辨识性诊断（先判断数据是否足够辨识准确）：
   - 基于 URDF 通过 Pinocchio 计算理论最小惯性参数集（Base Parameters）维度与映射矩阵；
   - 检查采集数据回归矩阵的实际数值秩（是否秩亏）、条件数 cond(W)、过采样倍数、
     各关节位置/速度/加速度激励范围，并给出明确结论与改进建议。
3. 动力学参数辨识：
   - 支持加权最小二乘（WLS，按各关节残差标准差平衡肩/腕力矩量级）与普通最小二乘（OLS），
     可选带 CAD 先验的岭回归正则化（--reg）。
4. 训练集与验证集评估及结果导出：
   - 逐关节统计 RMSE、MAE、MaxErr、NRMSE(%)、R²，并与名义 CAD URDF 动力学预测对比；
   - 导出辨识参数（.npz + .json）与验证集力矩对比图（.png）到 result/ident_<model>_<mode>/。
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.signal import butter, filtfilt


def qr_column_pivoted(A):
    """纯 NumPy 列主元修正 Gram-Schmidt QR 分解（避免部分 Windows scipy LAPACK dgeqp3 兼容问题）。"""
    A = np.asarray(A, dtype=np.float64)
    m, n = A.shape
    k_max = min(m, n)
    V = A.copy()
    Q = np.zeros((m, k_max), dtype=np.float64)
    R = np.zeros((k_max, n), dtype=np.float64)
    piv = np.arange(n, dtype=int)

    for k in range(k_max):
        # 选剩余列中 2-范数最大的列作为主元
        norms2 = np.sum(V[:, k:] * V[:, k:], axis=0)
        j_rel = int(np.argmax(norms2))
        j = k + j_rel
        if j != k:
            V[:, [k, j]] = V[:, [j, k]]
            R[:k, [k, j]] = R[:k, [j, k]]
            piv[[k, j]] = piv[[j, k]]

        r_kk = float(np.linalg.norm(V[:, k]))
        R[k, k] = r_kk
        if r_kk > 1e-15:
            q_k = V[:, k] / r_kk
            Q[:, k] = q_k
            if k + 1 < n:
                # 两次正交化（Re-orthogonalized MGS）保证机器精度正交性
                r_row = np.einsum("i,ij->j", q_k, V[:, k + 1:])
                V[:, k + 1:] -= np.outer(q_k, r_row)
                r_corr = np.einsum("i,ij->j", q_k, V[:, k + 1:])
                V[:, k + 1:] -= np.outer(q_k, r_corr)
                R[k, k + 1:] = r_row + r_corr
    return Q, R, piv


ROOT = Path(__file__).resolve().parent.parent
NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
INERTIAL_FIELD_NAMES = [
    "m", "mx", "my", "mz", "Ixx", "Ixy", "Iyy", "Ixz", "Iyz", "Izz"
]

MODELS = {
    "rs": {
        "urdf": ROOT / "reBot-B601-RS_fixend" / "urdf" / "ReBot_Arm_RS_sim.urdf",
        "sim_train": ROOT / "result" / "sim_rs" / "rs_train_sim_records.npz",
        "sim_val": ROOT / "result" / "sim_rs" / "rs_val_sim_records.npz",
        "real_train": ROOT / "result" / "hardware_rs" / "rs_train_real_records.csv",
        "real_val": ROOT / "result" / "hardware_rs" / "rs_val_real_records.csv",
        "static_params": ROOT / "result" / "static_id" / "id_rs" / "real" / "rs_static_robust_wls.npz",
    },
    "dm": {
        "urdf": ROOT / "reBot-B601_DM_fixend" / "urdf" / "reBot-DevArm_fixend.urdf",
        "sim_train": ROOT / "result" / "sim_dm" / "dm_train_sim_records.npz",
        "sim_val": ROOT / "result" / "sim_dm" / "dm_val_sim_records.npz",
        "real_train": ROOT / "result" / "hardware_dm" / "dm_train_real_records.csv",
        "real_val": ROOT / "result" / "hardware_dm" / "dm_val_real_records.csv",
        "static_params": ROOT / "result" / "static_id" / "id_dm" / "real" / "dm_static_robust_wls.npz",
    },
}


# ── 数据加载与实机信号预处理 ───────────────────────────────────────────────

def _find_columns(header, candidates_per_joint):
    """按候选前缀列表匹配 6 个关节的列索引；未全部匹配返回 None。"""
    col_map = {h.strip(): i for i, h in enumerate(header)}
    for prefixes in candidates_per_joint:
        idxs = [col_map.get(name) for name in prefixes]
        if all(i is not None for i in idxs):
            return idxs
    return None


def load_raw_dataset(path, torque_key="auto"):
    """读取 .npz 或 .csv 数据，返回 dict(time, qpos, qvel, qacc, tau)。"""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"找不到数据文件：{path}")

    if path.suffix.lower() == ".npz":
        d = np.load(path)
        time_arr = np.asarray(d["time"], dtype=np.float64).reshape(-1)
        qpos = np.asarray(d["qpos"], dtype=np.float64)
        qvel = np.asarray(d["qvel"], dtype=np.float64) if "qvel" in d else None
        qacc = np.asarray(d["qacc"], dtype=np.float64) if "qacc" in d else None

        if torque_key == "auto":
            for k in ("tau_rb", "tau_act", "tau", "effort"):
                if k in d:
                    tau = np.asarray(d[k], dtype=np.float64)
                    used_key = k
                    break
            else:
                raise SystemExit(f"{path} 中未找到力矩字段（tau_rb/tau_act/tau）")
        else:
            if torque_key not in d:
                raise SystemExit(f"{path} 中不存在指定力矩字段 {torque_key!r}")
            tau = np.asarray(d[torque_key], dtype=np.float64)
            used_key = torque_key

        return {
            "path": str(path),
            "time": time_arr,
            "qpos": qpos,
            "qvel": qvel,
            "qacc": qacc,
            "tau": tau,
            "torque_source": used_key,
        }

    # CSV 解析（兼容仿真输出与常见实机采集列名）
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [[float(x) for x in r] for r in reader if r]

    arr = np.asarray(rows, dtype=np.float64)
    col_map = {h: i for i, h in enumerate(header)}
    t_idx = col_map.get("time", col_map.get("t", col_map.get("timestamp")))
    if t_idx is None:
        raise SystemExit(f"{path} 缺少时间列（time / t / timestamp）")

    q_idxs = _find_columns(header, [
        [f"q_{n}" for n in NAMES],
        NAMES,
        [f"q{i}" for i in range(1, 7)],
        [f"pos_{i}" for i in range(1, 7)],
    ])
    if q_idxs is None:
        raise SystemExit(f"{path} 中未找到 6 个关节角度列（如 q_joint1..6 或 joint1..6）")

    qd_idxs = _find_columns(header, [
        [f"qd_{n}" for n in NAMES],
        [f"dq_{n}" for n in NAMES],
        [f"qd{i}" for i in range(1, 7)],
        [f"dq{i}" for i in range(1, 7)],
        [f"vel_{i}" for i in range(1, 7)],
    ])
    qdd_idxs = _find_columns(header, [
        [f"qdd_{n}" for n in NAMES],
        [f"ddq_{n}" for n in NAMES],
        [f"qdd{i}" for i in range(1, 7)],
        [f"ddq{i}" for i in range(1, 7)],
        [f"acc_{i}" for i in range(1, 7)],
    ])

    tau_candidates = []
    if torque_key != "auto":
        tau_candidates.append([f"{torque_key}_{n}" for n in NAMES])
        tau_candidates.append([f"{torque_key}{i}" for i in range(1, 7)])
    else:
        tau_candidates.extend([
            [f"tau_rb_{n}" for n in NAMES],
            [f"tau_act_{n}" for n in NAMES],
            [f"tau_{n}" for n in NAMES],
            [f"tau{i}" for i in range(1, 7)],
            [f"effort_{n}" for n in NAMES],
            [f"effort{i}" for i in range(1, 7)],
        ])
    tau_idxs = _find_columns(header, tau_candidates)
    if tau_idxs is None:
        raise SystemExit(f"{path} 中未找到 6 个关节力矩列（如 tau_rb_joint1..6 / tau_act_joint1..6 / tau1..6）")

    used_key = header[tau_idxs[0]].rsplit("_", 1)[0]
    return {
        "path": str(path),
        "time": arr[:, t_idx],
        "qpos": arr[:, q_idxs],
        "qvel": arr[:, qd_idxs] if qd_idxs is not None else None,
        "qacc": arr[:, qdd_idxs] if qdd_idxs is not None else None,
        "tau": arr[:, tau_idxs],
        "torque_source": used_key,
    }


def _parse_segments_arg(text):
    if not text:
        return None
    segs = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 2:
            raise SystemExit(f"--fourier-segments 格式应为 t0:t1,t2:t3，收到 {item!r}")
        segs.append((float(parts[0]), float(parts[1])))
    return segs


def _detect_fourier_segments(t, traj_meta_path=None, explicit_segments=None,
                             period_override=None):
    """自动获取纯傅里叶周期段的 [t_start, t_end] 列表与周期 T。

    优先级：
    1. 命令行显式 --fourier-segments；
    2. 伴随 *_traj.npz 中记录的 fourier_segments；
    3. 伴随 *_traj.npz 中的 centers + q_des 自动匹配各段精确起止时刻；
    4. 兜底：将整段数据视为单一周期激励段。
    """
    period = float(period_override) if period_override is not None else 8.0

    if explicit_segments:
        if traj_meta_path and Path(traj_meta_path).exists() and period_override is None:
            meta = np.load(traj_meta_path)
            if "period" in meta:
                period = float(meta["period"])
        return explicit_segments, period

    if traj_meta_path and Path(traj_meta_path).exists():
        meta = np.load(traj_meta_path)
        if period_override is None and "period" in meta:
            period = float(meta["period"])
        if "fourier_segments" in meta:
            segs = [(float(s[0]), float(s[1])) for s in meta["fourier_segments"]]
            return segs, period
        if "centers" in meta and ("q_des" in meta or "qpos" in meta) and "time" in meta:
            t_meta = np.asarray(meta["time"], dtype=np.float64)
            q_meta = np.asarray(
                meta["q_des"] if "q_des" in meta else meta["qpos"], dtype=np.float64
            )
            centers = np.asarray(meta["centers"], dtype=np.float64)
            segs = []
            search_from = 0
            for c in centers:
                hits = np.where(np.abs(q_meta[search_from:] - c[None, :]).max(axis=1) < 1e-6)[0]
                if hits.size >= 2:
                    i0 = search_from + int(hits[0])
                    i1 = search_from + int(hits[-1])
                    if t_meta[i1] - t_meta[i0] >= 0.5 * period:
                        segs.append((float(t_meta[i0]), float(t_meta[i1])))
                        search_from = i1 + 1
            if segs:
                return segs, period

    return [(float(t[0]), float(t[-1]))], period


def _fit_periodic_fourier(t_seg, q_seg, period, order):
    """对单段实测 (t, q) 做周期傅里叶最小二乘拟合，并解析求导得 (q_fit, qd_fit, qdd_fit)。"""
    tau_local = t_seg - t_seg[0]
    w0 = 2.0 * np.pi / float(period)
    ks = np.arange(1, order + 1, dtype=np.float64)
    ws = ks * w0  # (K,)

    phases = np.outer(tau_local, ws)  # (M, K)
    S = np.sin(phases)
    C = np.cos(phases)

    M = len(t_seg)
    Phi = np.empty((M, 1 + 2 * order), dtype=np.float64)
    Phi[:, 0] = 1.0
    Phi[:, 1::2] = S
    Phi[:, 2::2] = C

    coeffs, _, _, _ = np.linalg.lstsq(Phi, q_seg, rcond=None)
    q_fit = Phi @ coeffs

    dPhi = np.zeros_like(Phi)
    dPhi[:, 1::2] = C * ws[None, :]
    dPhi[:, 2::2] = -S * ws[None, :]
    qd_fit = dPhi @ coeffs

    ddPhi = np.zeros_like(Phi)
    w2 = ws * ws
    ddPhi[:, 1::2] = -S * w2[None, :]
    ddPhi[:, 2::2] = -C * w2[None, :]
    qdd_fit = ddPhi @ coeffs

    fit_rmse = float(np.sqrt(np.mean((q_fit - q_seg) ** 2)))
    return q_fit, qd_fit, qdd_fit, fit_rmse


def preprocess_dataset(raw, vel_mode="diff", filter_cutoff=0.0, filter_order=4,
                       trim_edges=0, resample_uniform=False,
                       fourier_order=8, fourier_period=None,
                       fourier_segments=None, traj_meta_path=None):
    """根据 vel_mode 对数据进行预处理，返回对齐后的 (time, qpos, qvel, qacc, tau)。

    vel_mode:
        - "diff":    （可选等间隔重采样）+ 零相位低通滤波 + 中心差分求 qd / qdd + 边缘裁切
        - "raw":     直接使用采集的实测 q / qd（缺 qdd 时仅对 qd 做一次中心差分）
        - "fourier": 按纯周期段切分，对实测 q(t) 做周期傅里叶最小二乘拟合再解析求导
    """
    t = raw["time"].copy()
    q = raw["qpos"].copy()
    qd = raw["qvel"].copy() if raw["qvel"] is not None else None
    qdd = raw["qacc"].copy() if raw["qacc"] is not None else None
    tau = raw["tau"].copy()

    keep = np.concatenate(([True], np.diff(t) > 1e-6))
    if not np.all(keep):
        t, q, tau = t[keep], q[keep], tau[keep]
        if qd is not None:
            qd = qd[keep]
        if qdd is not None:
            qdd = qdd[keep]

    dt_arr = np.diff(t)
    dt_med = float(np.median(dt_arr))
    if dt_med <= 0:
        raise SystemExit(f"时间戳非严格递增：{raw['path']}")

    # ── 分支 A：周期傅里叶拟合 + 解析求导 ──
    if vel_mode == "fourier":
        segs, period = _detect_fourier_segments(
            t,
            traj_meta_path=traj_meta_path,
            explicit_segments=fourier_segments,
            period_override=fourier_period,
        )
        tau_proc = tau.copy()
        if filter_cutoff > 0.0:
            n_uni = int(round((t[-1] - t[0]) / dt_med)) + 1
            t_uni = np.linspace(t[0], t[-1], n_uni, dtype=np.float64)
            fs_uni = 1.0 / float(t_uni[1] - t_uni[0])
            nyq = 0.5 * fs_uni
            if filter_cutoff >= nyq:
                raise SystemExit(
                    f"滤波截止频率 {filter_cutoff} Hz 必须小于奈奎斯特频率 {nyq:.2f} Hz"
                )
            b, a = butter(filter_order, filter_cutoff / nyq, btype="low")
            tau_uni = np.column_stack([
                np.interp(t_uni, t, tau[:, j]) for j in range(tau.shape[1])
            ])
            tau_uni = filtfilt(b, a, tau_uni, axis=0)
            tau_proc = np.column_stack([
                np.interp(t, t_uni, tau_uni[:, j]) for j in range(tau.shape[1])
            ])

        t_out, q_out, qd_out, qdd_out, tau_out = [], [], [], [], []
        seg_rmses = []
        for seg_idx, (t0_s, t1_s) in enumerate(segs, start=1):
            mask = (t >= t0_s - 1e-6) & (t <= t1_s + 1e-6)
            if int(np.sum(mask)) < max(2 * fourier_order + 5, 20):
                continue
            q_f, qd_f, qdd_f, f_rmse = _fit_periodic_fourier(
                t[mask], q[mask], period=period, order=fourier_order
            )
            t_out.append(t[mask])
            q_out.append(q_f)
            qd_out.append(qd_f)
            qdd_out.append(qdd_f)
            tau_out.append(tau_proc[mask])
            seg_rmses.append((seg_idx, t0_s, t1_s, int(np.sum(mask)), f_rmse))

        if not t_out:
            raise SystemExit(
                f"在 {raw['path']} 中未找到有效的傅里叶拟合时间段（检测到段：{segs}）"
            )

        print(
            f"  [傅里叶解析求导] 周期 T={period:.2f}s, 拟合阶数 K={fourier_order}, "
            f"提取 {len(seg_rmses)} 段纯周期激励:"
        )
        for seg_idx, t0_s, t1_s, cnt, f_rmse in seg_rmses:
            print(
                f"    段 {seg_idx}: [{t0_s:5.2f}s, {t1_s:5.2f}s] ({cnt} 帧), "
                f"角度拟合 RMSE={f_rmse:.5f} rad"
            )

        t_cat = np.concatenate(t_out)
        return {
            "path": raw["path"],
            "time": t_cat,
            "qpos": np.vstack(q_out),
            "qvel": np.vstack(qd_out),
            "qacc": np.vstack(qdd_out),
            "tau": np.vstack(tau_out),
            "fs": 1.0 / dt_med,
            "torque_source": raw["torque_source"],
            "vel_mode": vel_mode,
        }

    # ── 分支 B / C：中心差分（diff）或实测数据（raw） ──
    if resample_uniform and (dt_arr.max() - dt_arr.min()) > 1e-4 * dt_med:
        n_uni = int(round((t[-1] - t[0]) / dt_med)) + 1
        t_uni = np.linspace(t[0], t[-1], n_uni, dtype=np.float64)
        q = np.column_stack([np.interp(t_uni, t, q[:, j]) for j in range(q.shape[1])])
        tau = np.column_stack([np.interp(t_uni, t, tau[:, j]) for j in range(tau.shape[1])])
        if qd is not None:
            qd = np.column_stack([np.interp(t_uni, t, qd[:, j]) for j in range(qd.shape[1])])
        if qdd is not None:
            qdd = np.column_stack([np.interp(t_uni, t, qdd[:, j]) for j in range(qdd.shape[1])])
        t = t_uni
        dt_med = float(t[1] - t[0])

    fs = 1.0 / dt_med
    use_diff_vel = (vel_mode == "diff")

    if filter_cutoff > 0.0:
        nyq = 0.5 * fs
        if filter_cutoff >= nyq:
            raise SystemExit(
                f"滤波截止频率 {filter_cutoff} Hz 必须小于奈奎斯特频率 {nyq:.2f} Hz"
            )
        b, a = butter(filter_order, filter_cutoff / nyq, btype="low")
        q = filtfilt(b, a, q, axis=0)
        tau = filtfilt(b, a, tau, axis=0)
        if qd is not None and not use_diff_vel:
            qd = filtfilt(b, a, qd, axis=0)
        if qdd is not None and not use_diff_vel:
            qdd = filtfilt(b, a, qdd, axis=0)

    if qd is None or use_diff_vel:
        qd = np.gradient(q, t, axis=0, edge_order=2)
    if qdd is None or use_diff_vel:
        qdd = np.gradient(qd, t, axis=0, edge_order=2)

    if trim_edges > 0:
        if len(t) <= 2 * trim_edges + 10:
            raise SystemExit(f"样本数 {len(t)} 太少，无法两端各裁切 {trim_edges} 帧")
        sl = slice(trim_edges, -trim_edges)
        t, q, qd, qdd, tau = t[sl], q[sl], qd[sl], qdd[sl], tau[sl]

    return {
        "path": raw["path"],
        "time": t,
        "qpos": q,
        "qvel": qd,
        "qacc": qdd,
        "tau": tau,
        "fs": fs,
        "torque_source": raw["torque_source"],
        "vel_mode": vel_mode,
    }


# ── 静力学重力模型加载（两阶段动力学辨识用） ──────────────────────────────

def load_static_gravity_model(path):
    """加载静力学辨识结果 (.npz)，用于两阶段辨识中锁定并扣除重力项。"""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"找不到静力学辨识文件：{path}")
    d = np.load(path, allow_pickle=True)
    if "idx_g" not in d or "pi_hat" not in d:
        raise SystemExit(f"静力学辨识文件缺少 idx_g 或 pi_hat 字段：{path}")
    idx_g = np.asarray(d["idx_g"], dtype=int).reshape(-1)
    pi_hat = np.asarray(d["pi_hat"], dtype=np.float64).reshape(-1)
    pi_g = pi_hat[:len(idx_g)].copy()
    has_offset = bool(d["has_offset"]) if "has_offset" in d else (len(pi_hat) > len(idx_g))
    if "offset" in d:
        offset = np.asarray(d["offset"], dtype=np.float64).reshape(-1)
    elif has_offset:
        offset = pi_hat[len(idx_g):].copy()
    else:
        offset = np.zeros(len(NAMES), dtype=np.float64)
    static_rmse = float(d["rmse"]) if "rmse" in d else None
    return {
        "path": str(path),
        "idx_g": idx_g,
        "pi_g": pi_g,
        "has_offset": has_offset,
        "offset": offset,
        "rmse": static_rmse,
    }


# ── Pinocchio 动力学回归与最小惯性参数集（Base Parameters） ────────────────

def build_structural_base_model(urdf_path, n_random=250, seed=42, tol=1e-9,
                                dynamic_only=False):
    """通过随机激励位形的 QR 分解求 URDF 的理论最小惯性参数集映射。

    对于标准参数 π ∈ R^60，重排并分块为 [π_1; π_2] 后，最小惯性参数为：
        β_base = π_1 + (R_1^-1 R_2) π_2
    当 dynamic_only=False 时，基于完整回归矩阵 Y(q, qd, qdd)（含重力）；
    当 dynamic_only=True 时，基于纯动力学回归矩阵 Y_dyn(q, qd, qdd) = Y(q, qd, qdd) - Y(q, 0, 0)
    （仅含惯量项 M(q)qdd 与科氏/离心力项 C(q,qd)qd，不含重力）。
    """
    model = pin.buildModelFromUrdf(str(urdf_path))
    data = model.createData()
    nv = model.nv
    n_std = 10 * nv
    zeros_nv = np.zeros(nv, dtype=np.float64)

    rng = np.random.default_rng(seed)
    lo = np.where(np.isfinite(model.lowerPositionLimit), model.lowerPositionLimit, -np.pi)
    hi = np.where(np.isfinite(model.upperPositionLimit), model.upperPositionLimit, np.pi)

    Y_rand = np.empty((n_random * nv, n_std), dtype=np.float64)
    for k in range(n_random):
        q = rng.uniform(lo, hi)
        qd = rng.uniform(-2.0, 2.0, size=nv)
        qdd = rng.uniform(-5.0, 5.0, size=nv)
        Y_full = pin.computeJointTorqueRegressor(model, data, q, qd, qdd)
        if dynamic_only:
            Y_grav = pin.computeJointTorqueRegressor(model, data, q, zeros_nv, zeros_nv)
            Y_rand[k * nv:(k + 1) * nv, :] = Y_full - Y_grav
        else:
            Y_rand[k * nv:(k + 1) * nv, :] = Y_full

    # 列主元 QR 分解求结构独立列与线性组合系数
    _, R, piv = qr_column_pivoted(Y_rand)
    diag = np.abs(np.diag(R))
    r_struct = int(np.sum(diag > tol * diag[0]))

    base_cols = piv[:r_struct]
    dep_cols = piv[r_struct:]
    R1 = R[:r_struct, :r_struct]
    R2 = R[:r_struct, r_struct:]
    Kd = np.linalg.solve(R1, R2) if dep_cols.size > 0 else np.zeros((r_struct, 0))

    # 提取 URDF 名义 CAD 惯性参数及其对应的理论最小惯性参数 β_cad
    pi_cad = np.concatenate(
        [iner.toDynamicParameters() for iner in model.inertias[1:]]
    )
    beta_cad = pi_cad[base_cols] + (Kd @ pi_cad[dep_cols] if dep_cols.size > 0 else 0.0)

    std_names = [
        f"link{j + 1}_{field}"
        for j in range(nv)
        for field in INERTIAL_FIELD_NAMES
    ]
    base_names = [std_names[c] for c in base_cols]

    return {
        "model": model,
        "data": data,
        "nv": nv,
        "n_std": n_std,
        "r_struct": r_struct,
        "base_cols": base_cols,
        "dep_cols": dep_cols,
        "Kd": Kd,
        "pi_cad": pi_cad,
        "beta_cad": beta_cad,
        "std_names": std_names,
        "base_names": base_names,
        "dynamic_only": dynamic_only,
    }


def build_regressor_matrix(pin_ctx, ds, include_friction=False,
                           include_bias=False, coulomb_v0=0.05,
                           static_ctx=None):
    """对整个数据集构建堆叠回归矩阵 W ∈ R^(6N × n_params) 与目标力矩向量 τ_target ∈ R^(6N)。

    当 static_ctx 不为 None（两阶段模式）时：
    - 回归矩阵惯性块使用纯动力学回归子 Y_dyn = Y(q, qd, qdd) - Y(q, 0, 0)（仅含惯量+科氏力）；
    - 使用静力学模型计算每帧重力矩 τ_static(q)（含静态偏置，若存在）；
    - 最小二乘目标力矩为扣除静力学重力后的纯动力学残差 τ_target = τ_meas - τ_static(q)。
    """
    model = pin_ctx["model"]
    data = pin_ctx["data"]
    nv = pin_ctx["nv"]
    base_cols = pin_ctx["base_cols"]
    r_struct = pin_ctx["r_struct"]
    zeros_nv = np.zeros(nv, dtype=np.float64)
    static_cols = [10 * i + j for i in range(nv) for j in range(4)]

    qpos = ds["qpos"]
    qvel = ds["qvel"]
    qacc = ds["qacc"]
    tau = ds["tau"]
    n_samples = len(qpos)

    n_fric = 2 * nv if include_friction else 0
    n_bias = nv if include_bias else 0
    n_params = r_struct + n_fric + n_bias

    W = np.zeros((n_samples * nv, n_params), dtype=np.float64)
    tau_cad = np.empty((n_samples, nv), dtype=np.float64)
    tau_static = np.zeros((n_samples, nv), dtype=np.float64)

    for k in range(n_samples):
        row = slice(k * nv, (k + 1) * nv)
        Y_full = pin.computeJointTorqueRegressor(
            model, data, qpos[k], qvel[k], qacc[k]
        )
        tau_cad[k] = Y_full @ pin_ctx["pi_cad"]

        if static_ctx is not None:
            Y_grav = pin.computeJointTorqueRegressor(
                model, data, qpos[k], zeros_nv, zeros_nv
            )
            Y_dyn = Y_full - Y_grav
            W[row, :r_struct] = Y_dyn[:, base_cols]
            Yg = Y_grav[:, static_cols]
            tau_g = Yg[:, static_ctx["idx_g"]] @ static_ctx["pi_g"]
            if static_ctx["has_offset"]:
                tau_g = tau_g + static_ctx["offset"]
            tau_static[k] = tau_g
        else:
            W[row, :r_struct] = Y_full[:, base_cols]

        col_off = r_struct
        if include_friction:
            # 粘性摩擦 fv * qd + 库仑摩擦 fc * tanh(qd / v0)
            W[row, col_off:col_off + nv] = np.diag(qvel[k])
            col_off += nv
            W[row, col_off:col_off + nv] = np.diag(np.tanh(qvel[k] / coulomb_v0))
            col_off += nv
        if include_bias:
            W[row, col_off:col_off + nv] = np.eye(nv)

    param_names = list(pin_ctx["base_names"])
    if include_friction:
        param_names += [f"fv_{n}" for n in NAMES]
        param_names += [f"fc_{n}" for n in NAMES]
    if include_bias:
        param_names += [f"bias_{n}" for n in NAMES]

    tau_target = (tau - tau_static).reshape(-1) if static_ctx is not None else tau.reshape(-1)
    return W, tau_target, tau_cad, tau_static, param_names


# ── 步骤 1：数据充分性与激励质量诊断 ──────────────────────────────────────

def assess_data_sufficiency(W, ds, pin_ctx, param_names, include_friction):
    """在辨识前定量评估采集数据是否足够辨识准确。"""
    n_samples = len(ds["time"])
    nv = pin_ctx["nv"]
    n_rows, n_params = W.shape

    # 1. 奇异值、数值秩与条件数（原始 + 列归一化）
    s_raw = np.linalg.svd(W, compute_uv=False)
    rank_tol = max(n_rows, n_params) * np.finfo(np.float64).eps * s_raw[0]
    rank_actual = int(np.sum(s_raw > max(rank_tol, 1e-8 * s_raw[0])))
    cond_raw = float(s_raw[0] / s_raw[-1]) if s_raw[-1] > 1e-15 else float("inf")

    col_norms = np.linalg.norm(W, axis=0)
    zero_cols = [param_names[i] for i, cn in enumerate(col_norms) if cn < 1e-10]
    W_norm = W / np.where(col_norms > 1e-12, col_norms, 1.0)
    s_norm = np.linalg.svd(W_norm, compute_uv=False)
    cond_norm = float(s_norm[0] / s_norm[-1]) if s_norm[-1] > 1e-15 else float("inf")

    # 仅惯性子块的条件数（便于与不含摩擦时的指标对比）
    r_struct = pin_ctx["r_struct"]
    s_iner = np.linalg.svd(W[:, :r_struct], compute_uv=False)
    cond_iner = float(s_iner[0] / s_iner[-1]) if s_iner[-1] > 1e-15 else float("inf")
    W_iner_norm = W_norm[:, :r_struct]
    s_iner_norm = np.linalg.svd(W_iner_norm, compute_uv=False)
    cond_iner_norm = (
        float(s_iner_norm[0] / s_iner_norm[-1])
        if s_iner_norm[-1] > 1e-15 else float("inf")
    )

    # 2. 各关节激励统计
    q_span = ds["qpos"].max(axis=0) - ds["qpos"].min(axis=0)
    qd_max = np.abs(ds["qvel"]).max(axis=0)
    qdd_max = np.abs(ds["qacc"]).max(axis=0)
    oversample_ratio = n_rows / float(n_params)

    # 3. 综合分级判定与建议
    issues = []
    if rank_actual < n_params:
        issues.append(f"回归矩阵秩亏：{rank_actual}/{n_params}（存在未充分激励的参数）")
    if zero_cols:
        issues.append(f"存在全零/近零激励列：{zero_cols[:5]}")
    if oversample_ratio < 10.0:
        issues.append(f"过采样倍数偏低（{oversample_ratio:.1f}x < 10x），建议增加采集时长")
    if np.any(q_span < 0.3):
        weak_j = [NAMES[i] for i in range(nv) if q_span[i] < 0.3]
        issues.append(f"部分关节角度覆盖过窄 (<0.3 rad)：{weak_j}")
    if np.any(qd_max < 0.3):
        weak_v = [NAMES[i] for i in range(nv) if qd_max[i] < 0.3]
        issues.append(f"部分关节速度激励偏小 (<0.3 rad/s)：{weak_v}")
    if np.any(qdd_max < 1.0):
        weak_a = [NAMES[i] for i in range(nv) if qdd_max[i] < 1.0]
        issues.append(f"部分关节加速度激励偏小 (<1.0 rad/s²)：{weak_a}")

    if rank_actual < n_params or cond_norm > 500:
        grade = "不足 (POOR)"
        sufficient = False
    elif cond_norm > 150 or issues:
        grade = "一般 (FAIR - 建议增强激励或加正则)"
        sufficient = True
    elif cond_norm > 60:
        grade = "良好 (GOOD - 足够辨识)"
        sufficient = True
    else:
        grade = "优秀 (EXCELLENT - 非常充分)"
        sufficient = True

    print("=" * 72)
    print("【步骤 1】采集数据充分性与可辨识性诊断")
    print("=" * 72)
    print(f"  数据来源: {ds['path']} (力矩列: {ds['torque_source']})")
    print(
        f"  样本规模: {n_samples} 帧 ({n_rows} 行方程), "
        f"采样率≈{ds['fs']:.1f} Hz, 时长={ds['time'][-1] - ds['time'][0]:.2f}s"
    )
    print(
        f"  待辨识参数: 共 {n_params} 个"
        f"（最小惯性参数 {r_struct} 个"
        + (f" + 摩擦 {2 * nv} 个" if include_friction else "")
        + f"），过采样倍数 = {oversample_ratio:.1f}x"
    )
    print(f"  回归矩阵数值秩: {rank_actual} / {n_params}")
    print(
        f"  条件数 cond(W): 原始={cond_raw:.2f}, 列归一化={cond_norm:.2f} | "
        f"纯惯性子块: 原始={cond_iner:.2f}, 列归一化={cond_iner_norm:.2f}"
    )
    print(
        f"  奇异值范围 (归一化): σ_max={s_norm[0]:.3f}, σ_min={s_norm[-1]:.4f}"
    )
    print("  各关节激励幅度:")
    for i, name in enumerate(NAMES):
        print(
            f"    {name}: 角度跨度={q_span[i]:.2f} rad, "
            f"|qd|max={qd_max[i]:.2f} rad/s, |qdd|max={qdd_max[i]:.2f} rad/s²"
        )
    print(f"  >>> 数据充分性结论: {grade}")
    if issues:
        for msg in issues:
            print(f"      [提示] {msg}")

    return {
        "sufficient": sufficient,
        "grade": grade,
        "n_samples": n_samples,
        "n_equations": n_rows,
        "n_params": n_params,
        "r_struct": r_struct,
        "rank": rank_actual,
        "oversample_ratio": oversample_ratio,
        "cond_raw": cond_raw,
        "cond_norm": cond_norm,
        "cond_inertial_raw": cond_iner,
        "cond_inertial_norm": cond_iner_norm,
        "issues": issues,
    }


# ── 步骤 2：动力学参数辨识（OLS / WLS + 物理约束：非负摩擦 & M(q) 正定） ───

def _solve_bounded_qp(H, g, lower_bound_indices):
    """纯 NumPy 精确求解带非负约束的严格凸 QP：
        min  0.5 * θ^T H θ - g^T θ   s.t. θ[i] >= 0 (i in lower_bound_indices)
    采用精确 Primal-Dual Active Set 方法，48 维问题约 2~5 步收敛到机器精度。
    """
    n = H.shape[0]
    constrained = set(int(i) for i in lower_bound_indices)
    if not constrained:
        return np.linalg.solve(H, g)

    active = set()
    theta = np.zeros(n, dtype=np.float64)
    visited = set()

    for _ in range(max(4 * len(constrained) + 10, 60)):
        state = frozenset(active)
        visited.add(state)
        free = [i for i in range(n) if i not in active]
        theta = np.zeros(n, dtype=np.float64)
        if free:
            H_ff = H[np.ix_(free, free)]
            g_f = g[free]
            try:
                theta[free] = np.linalg.solve(H_ff, g_f)
            except np.linalg.LinAlgError:
                theta[free] = np.linalg.lstsq(H_ff, g_f, rcond=None)[0]

        # 1. 检查原始可行性：是否有受约束变量 < 0
        viol = [i for i in free if i in constrained and theta[i] < -1e-12]
        if viol:
            # 逐个加入违约最严重的变量，保证严格单调收敛
            worst = min(viol, key=lambda idx: theta[idx])
            active.add(worst)
            continue

        # 2. 原始可行后检查对偶可行性（KKT 梯度 mu_i = (H θ - g)_i >= 0）
        grad = H @ theta - g
        dual_viol = [i for i in active if grad[i] < -1e-12]
        if not dual_viol:
            break
        best_release = min(dual_viol, key=lambda idx: grad[idx])
        candidate = frozenset(active - {best_release})
        if candidate in visited:
            break
        active.remove(best_release)

    for i in constrained:
        if theta[i] < 0.0:
            theta[i] = 0.0
    return theta


def check_inertia_matrix_spd(pin_ctx, beta_hat, n_poses=60, seed=0):
    """在随机工作空间位形上检查辨识惯量矩阵 M_id(q) 的对称正定性（SPD）与 CAD 偏差。"""
    model = pin_ctx["model"]
    data = pin_ctx["data"]
    nv = pin_ctx["nv"]
    base_cols = pin_ctx["base_cols"]
    beta_cad = pin_ctx["beta_cad"]
    zeros = np.zeros(nv, dtype=np.float64)

    lo = np.where(np.isfinite(model.lowerPositionLimit), model.lowerPositionLimit, -2.0)
    hi = np.where(np.isfinite(model.upperPositionLimit), model.upperPositionLimit, 2.0)
    lo = np.maximum(lo, -2.0)
    hi = np.minimum(hi, 2.0)

    rng = np.random.default_rng(seed)
    min_eigs_id = []
    max_eigs_id = []
    min_eigs_cad = []
    rel_diffs = []

    for _ in range(n_poses):
        q = rng.uniform(lo, hi)
        Yg = pin.computeJointTorqueRegressor(model, data, q, zeros, zeros)
        M_id = np.zeros((nv, nv), dtype=np.float64)
        M_cad = np.zeros((nv, nv), dtype=np.float64)
        for j in range(nv):
            e_j = np.zeros(nv, dtype=np.float64)
            e_j[j] = 1.0
            Y_dyn = pin.computeJointTorqueRegressor(model, data, q, zeros, e_j) - Yg
            M_id[:, j] = Y_dyn[:, base_cols] @ beta_hat
            M_cad[:, j] = Y_dyn[:, base_cols] @ beta_cad
        M_id = 0.5 * (M_id + M_id.T)
        M_cad = 0.5 * (M_cad + M_cad.T)
        eig_id = np.linalg.eigvalsh(M_id)
        eig_cad = np.linalg.eigvalsh(M_cad)
        min_eigs_id.append(float(eig_id[0]))
        max_eigs_id.append(float(eig_id[-1]))
        min_eigs_cad.append(float(eig_cad[0]))
        rel_diffs.append(float(np.linalg.norm(M_id - M_cad) / max(np.linalg.norm(M_cad), 1e-12)))

    n_spd = int(sum(e > 0.0 for e in min_eigs_id))
    return {
        "n_poses": int(n_poses),
        "n_spd": n_spd,
        "all_spd": n_spd == int(n_poses),
        "min_eig_id": float(min(min_eigs_id)),
        "max_eig_id": float(max(max_eigs_id)),
        "min_eig_cad": float(min(min_eigs_cad)),
        "mean_rel_diff_pct": float(100.0 * np.mean(rel_diffs)),
    }


def _pseudo_inertia_basis_matrix():
    """返回 10×10 常数线性映射 M_J：将 4×4 对称伪惯量矩阵 J 的正交坐标 u ∈ R^10
    （满足 ||u||_2 == ||J||_F）映射为 Pinocchio 标准惯性参数 π = [m,mx,my,mz,Ixx,Ixy,Iyy,Ixz,Iyz,Izz]。

    u 的分量顺序：
        [J00, J11, J22, J33, √2*J01, √2*J02, √2*J12, √2*J03, √2*J13, √2*J23]
    """
    s2 = 1.0 / np.sqrt(2.0)
    M = np.zeros((10, 10), dtype=np.float64)
    # m = J33
    M[0, 3] = 1.0
    # hx, hy, hz = J03, J13, J23
    M[1, 7] = s2
    M[2, 8] = s2
    M[3, 9] = s2
    # Ixx = J11 + J22, Iyy = J00 + J22, Izz = J00 + J11
    M[4, 1] = 1.0
    M[4, 2] = 1.0
    M[6, 0] = 1.0
    M[6, 2] = 1.0
    M[9, 0] = 1.0
    M[9, 1] = 1.0
    # Ixy = -J01, Ixz = -J02, Iyz = -J12
    M[5, 4] = -s2
    M[7, 5] = -s2
    M[8, 6] = -s2
    return M


def _pi_to_u(pi_10):
    """将单个连杆的 Pinocchio 10 维惯性参数转换为伪惯量正交坐标 u ∈ R^10。"""
    m, hx, hy, hz, Ixx, Ixy, Iyy, Ixz, Iyz, Izz = pi_10
    s2 = np.sqrt(2.0)
    half_tr = 0.5 * (Ixx + Iyy + Izz)
    J00 = half_tr - Ixx
    J11 = half_tr - Iyy
    J22 = half_tr - Izz
    return np.array([
        J00, J11, J22, m,
        -s2 * Ixy, -s2 * Ixz, -s2 * Iyz,
        s2 * hx, s2 * hy, s2 * hz,
    ], dtype=np.float64)


def _project_u_psd(u_10, eps=1e-4):
    """将伪惯量正交坐标 u ∈ R^10 精确欧氏投影到半正定锥 {J >= eps * I_4}。"""
    s2 = 1.0 / np.sqrt(2.0)
    J = np.array([
        [u_10[0],      u_10[4] * s2, u_10[5] * s2, u_10[7] * s2],
        [u_10[4] * s2, u_10[1],      u_10[6] * s2, u_10[8] * s2],
        [u_10[5] * s2, u_10[6] * s2, u_10[2],      u_10[9] * s2],
        [u_10[7] * s2, u_10[8] * s2, u_10[9] * s2, u_10[3]],
    ], dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(J)
    if eigvals[0] >= eps:
        return u_10
    eigvals = np.maximum(eigvals, eps)
    Jp = (eigvecs * eigvals[None, :]) @ eigvecs.T
    r2 = np.sqrt(2.0)
    return np.array([
        Jp[0, 0], Jp[1, 1], Jp[2, 2], Jp[3, 3],
        r2 * Jp[0, 1], r2 * Jp[0, 2], r2 * Jp[1, 2],
        r2 * Jp[0, 3], r2 * Jp[1, 3], r2 * Jp[2, 3],
    ], dtype=np.float64)


def _solve_physically_feasible_sdp(Ww, yw, pin_ctx, nv, r_struct,
                                   nonneg_friction=True, include_friction=False,
                                   reg=0.0, eps_psd=1e-4, max_iter=3000, tol=1e-7):
    """无 CAD 先验的物理可行性凸优化（FISTA + 自适应重启）：
        min  0.5 * ||Ww θ - yw||^2  (+ 可选 0.5 * reg * ||β - β_cad||^2)
        s.t. θ = [B π; f; b],   J_i(π_i) >= eps_psd * I_4 (i=1..nv),
             fv >= 0, fc >= 0 (若开启 nonneg_friction)

    注意：当 reg == 0 时完全不依赖 CAD 参数作为先验，仅由实机数据与物理定律决定最优惯量，
    且数学上严格保证任意位形下惯量矩阵 M(q) 正定。
    """
    n_params = Ww.shape[1]
    n_extra = n_params - r_struct
    n_std = 10 * nv

    # 1. 构建 B: R^60 -> R^r_struct，使 β = B π
    B = np.zeros((r_struct, n_std), dtype=np.float64)
    B[np.arange(r_struct), pin_ctx["base_cols"]] = 1.0
    if pin_ctx["dep_cols"].size > 0:
        B[:, pin_ctx["dep_cols"]] = pin_ctx["Kd"]

    # 2. 复合映射 P_u: u_full ∈ R^(60 + n_extra) -> θ ∈ R^n_params
    M_J = _pseudo_inertia_basis_matrix()
    M_all = np.zeros((n_std, n_std), dtype=np.float64)
    for i in range(nv):
        M_all[10 * i:10 * (i + 1), 10 * i:10 * (i + 1)] = M_J

    P_u = np.zeros((n_params, n_std + n_extra), dtype=np.float64)
    P_u[:r_struct, :n_std] = B @ M_all
    if n_extra > 0:
        P_u[r_struct:, n_std:] = np.eye(n_extra)

    # 3. 预计算小规模正规矩阵 H_u (72×72) 与 g_u (72,)
    H_th = Ww.T @ Ww
    g_th = Ww.T @ yw
    if reg > 0.0:
        H_th = H_th.copy()
        g_th = g_th.copy()
        H_th[:r_struct, :r_struct] += reg * np.eye(r_struct)
        g_th[:r_struct] += reg * pin_ctx["beta_cad"]

    H_u = P_u.T @ H_th @ P_u
    H_u = 0.5 * (H_u + H_u.T)
    g_u = P_u.T @ g_th

    # 极小各向同性稳定项（1e-9，不偏置向 CAD，仅防零空间无限漂移）
    H_u_reg = H_u + 1e-9 * np.eye(H_u.shape[0])
    L = float(np.linalg.eigvalsh(H_u_reg)[-1])
    step = 1.0 / max(L, 1e-9)

    fric_start = n_std
    fric_end = n_std + (2 * nv if (nonneg_friction and include_friction) else 0)

    def _project(u):
        u_out = u.copy()
        for i in range(nv):
            u_out[10 * i:10 * (i + 1)] = _project_u_psd(u_out[10 * i:10 * (i + 1)], eps=eps_psd)
        if fric_end > fric_start:
            u_out[fric_start:fric_end] = np.maximum(u_out[fric_start:fric_end], 0.0)
        return u_out

    # 从可行初始点出发（因问题全局凸，任何可行初值收敛到同一全局最优解）
    u = np.zeros(n_std + n_extra, dtype=np.float64)
    for i in range(nv):
        u[10 * i:10 * (i + 1)] = _pi_to_u(pin_ctx["pi_cad"][10 * i:10 * (i + 1)])
    u = _project(u)
    y = u.copy()
    t = 1.0

    for _ in range(max_iter):
        grad = H_u_reg @ y - g_u
        u_next = _project(y - step * grad)
        diff = u_next - u
        # 自适应梯度重启（O'Donoghue & Candès 2015）：大幅加速 FISTA 收敛
        if float(np.dot(y - u_next, diff)) > 0.0:
            t = 1.0
            y = u_next.copy()
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            y = u_next + ((t - 1.0) / t_next) * diff
            t = t_next
        u = u_next
        if float(np.linalg.norm(diff)) <= tol * (1.0 + float(np.linalg.norm(u))):
            break

    pi_phys = M_all @ u[:n_std]
    theta = P_u @ u
    return theta, pi_phys


def solve_identification(W, tau_vec, nv, r_struct, beta_cad,
                         method="wls", reg=0.0,
                         nonneg_friction=False, include_friction=False,
                         ensure_spd=False, pin_ctx=None):
    """求解动力学参数辨识问题（支持无 CAD 先验的物理可行性凸优化：J_i >= eps*I 与非负摩擦）。"""
    n_rows, n_params = W.shape
    n_samples = n_rows // nv

    # 先验向量：仅当显式传入 reg > 0 时使用
    theta_prior = np.zeros(n_params, dtype=np.float64)
    theta_prior[:r_struct] = beta_cad

    fric_indices = (
        list(range(r_struct, r_struct + 2 * nv))
        if (nonneg_friction and include_friction)
        else []
    )

    def _fit_unconstrained_or_qp(row_weights):
        Ww = W * row_weights[:, None]
        yw = tau_vec * row_weights
        if not fric_indices and reg <= 0.0:
            theta, _, _, _ = np.linalg.lstsq(Ww, yw, rcond=None)
            return theta
        H = Ww.T @ Ww
        g = Ww.T @ yw
        if reg > 0.0:
            H = H.copy()
            g = g.copy()
            H[:r_struct, :r_struct] += reg * np.eye(r_struct)
            g[:r_struct] += reg * beta_cad
        else:
            H = H + 1e-12 * np.eye(n_params)
        return _solve_bounded_qp(H, g, fric_indices)

    # Stage 1: OLS（用于估计各关节残差尺度）
    ones = np.ones(n_rows, dtype=np.float64)
    theta_ols = _fit_unconstrained_or_qp(ones)

    if method == "ols":
        row_weights = ones
    else:
        # Stage 2: WLS（按各关节残差标准差倒数加权，避免肩部大关节淹没腕部小关节）
        res_ols = (tau_vec - W @ theta_ols).reshape(n_samples, nv)
        sigma_j = np.sqrt(np.mean(res_ols ** 2, axis=0))
        sigma_safe = np.maximum(sigma_j, 1e-6)
        inv_sigma = 1.0 / sigma_safe
        inv_sigma /= np.mean(inv_sigma)
        row_weights = np.tile(inv_sigma, n_samples)

    Ww = W * row_weights[:, None]
    yw = tau_vec * row_weights

    pi_phys = None
    if ensure_spd and pin_ctx is not None:
        theta, pi_phys = _solve_physically_feasible_sdp(
            Ww, yw, pin_ctx, nv, r_struct,
            nonneg_friction=nonneg_friction,
            include_friction=include_friction,
            reg=reg,
            eps_psd=1e-4,
        )
    else:
        theta = _fit_unconstrained_or_qp(row_weights)

    spd_info = (
        check_inertia_matrix_spd(pin_ctx, theta[:r_struct])
        if pin_ctx is not None else None
    )

    res_w = (tau_vec - W @ theta) * row_weights
    s2 = float(np.sum(res_w ** 2) / max(1, n_rows - n_params))
    H_cov = Ww.T @ Ww
    if reg > 0.0:
        H_cov = H_cov.copy()
        H_cov[:r_struct, :r_struct] += reg * np.eye(r_struct)
    cov = s2 * np.linalg.pinv(H_cov)
    param_std = np.sqrt(np.maximum(np.diag(cov), 0.0))

    res_final = (tau_vec - W @ theta).reshape(n_samples, nv)
    sigma_final = np.sqrt(np.mean(res_final ** 2, axis=0))
    return theta, param_std, sigma_final, pi_phys, spd_info


# ── 步骤 3：训练集 / 验证集评估与可视化 ───────────────────────────────────

def evaluate_predictions(tau_true, tau_pred):
    """计算逐关节与整体力矩预测精度指标：RMSE、MAE、MaxErr、NRMSE(%)、R²。"""
    err = tau_pred - tau_true
    rmse = np.sqrt(np.mean(err ** 2, axis=0))
    mae = np.mean(np.abs(err), axis=0)
    max_err = np.max(np.abs(err), axis=0)
    rms_true = np.sqrt(np.mean(tau_true ** 2, axis=0))
    nrmse_pct = 100.0 * rmse / np.maximum(rms_true, 1e-6)

    ss_res = np.sum(err ** 2, axis=0)
    ss_tot = np.sum((tau_true - np.mean(tau_true, axis=0, keepdims=True)) ** 2, axis=0)
    r2 = 1.0 - ss_res / np.maximum(ss_tot, 1e-12)

    overall_rmse = float(np.sqrt(np.mean(err ** 2)))
    overall_mae = float(np.mean(np.abs(err)))
    overall_max = float(np.max(np.abs(err)))
    overall_rms = float(np.sqrt(np.mean(tau_true ** 2)))
    overall_nrmse = 100.0 * overall_rmse / max(overall_rms, 1e-6)
    overall_r2 = float(
        1.0 - np.sum(err ** 2) / max(float(np.sum((tau_true - tau_true.mean()) ** 2)), 1e-12)
    )

    return {
        "per_joint": {
            NAMES[i]: {
                "rmse_nm": float(rmse[i]),
                "mae_nm": float(mae[i]),
                "max_err_nm": float(max_err[i]),
                "nrmse_pct": float(nrmse_pct[i]),
                "r2": float(r2[i]),
            }
            for i in range(len(NAMES))
        },
        "overall": {
            "rmse_nm": overall_rmse,
            "mae_nm": overall_mae,
            "max_err_nm": overall_max,
            "nrmse_pct": overall_nrmse,
            "r2": overall_r2,
        },
    }


def print_metrics_table(title, metrics_id, metrics_cad=None):
    print("-" * 72)
    print(f"【{title}】力矩预测误差分析")
    if metrics_cad is not None:
        print(
            f"  {'关节':<8} {'辨识RMSE(Nm)':>13} {'CAD RMSE(Nm)':>13} "
            f"{'MaxErr(Nm)':>11} {'NRMSE(%)':>9} {'R²':>9}"
        )
        for name in NAMES:
            m = metrics_id["per_joint"][name]
            mc = metrics_cad["per_joint"][name]
            print(
                f"  {name:<8} {m['rmse_nm']:13.4e} {mc['rmse_nm']:13.4e} "
                f"{m['max_err_nm']:11.4e} {m['nrmse_pct']:9.3f} {m['r2']:9.6f}"
            )
        ov = metrics_id["overall"]
        ovc = metrics_cad["overall"]
        print(
            f"  {'OVERALL':<8} {ov['rmse_nm']:13.4e} {ovc['rmse_nm']:13.4e} "
            f"{ov['max_err_nm']:11.4e} {ov['nrmse_pct']:9.3f} {ov['r2']:9.6f}"
        )
    else:
        print(
            f"  {'关节':<8} {'RMSE(Nm)':>13} {'MAE(Nm)':>13} "
            f"{'MaxErr(Nm)':>11} {'NRMSE(%)':>9} {'R²':>9}"
        )
        for name in NAMES:
            m = metrics_id["per_joint"][name]
            print(
                f"  {name:<8} {m['rmse_nm']:13.4e} {m['mae_nm']:13.4e} "
                f"{m['max_err_nm']:11.4e} {m['nrmse_pct']:9.3f} {m['r2']:9.6f}"
            )
        ov = metrics_id["overall"]
        print(
            f"  {'OVERALL':<8} {ov['rmse_nm']:13.4e} {ov['mae_nm']:13.4e} "
            f"{ov['max_err_nm']:11.4e} {ov['nrmse_pct']:9.3f} {ov['r2']:9.6f}"
        )


def save_validation_plot(out_png, ds, tau_pred, tau_cad, title, tau_static=None):
    """绘制 6 关节验证集力矩对比图（实测 vs 辨识预测 vs 名义 CAD + 残差）。"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[info] 未安装 matplotlib，跳过绘图")
        return None

    t = ds["time"] - ds["time"][0]
    tau_true = ds["tau"]
    err = tau_pred - tau_true

    fig, axes = plt.subplots(3, 2, figsize=(13, 9), sharex=True)
    axes = axes.ravel()
    for i, ax in enumerate(axes):
        ax.plot(t, tau_true[:, i], label="Measured", color="#1f77b4", lw=1.4)
        pred_lbl = "Identified (Static+Dyn)" if tau_static is not None else "Identified"
        ax.plot(t, tau_pred[:, i], "--", label=pred_lbl, color="#d62728", lw=1.2)
        if tau_static is not None:
            ax.plot(t, tau_static[:, i], "-.", label="Static Gravity", color="#ff7f0e", lw=1.0, alpha=0.8)
        ax.plot(t, tau_cad[:, i], ":", label="CAD Nominal", color="#2ca02c", lw=1.0, alpha=0.8)
        ax.plot(t, err[:, i], label="Residual", color="#7f7f7f", lw=0.9, alpha=0.8)
        rmse_i = float(np.sqrt(np.mean(err[:, i] ** 2)))
        ax.set_title(f"{NAMES[i]}  (RMSE = {rmse_i:.4f} Nm)")
        ax.set_ylabel("Torque (Nm)")
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(loc="upper right", fontsize=8)
    axes[-2].set_xlabel("Time (s)")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def run_identification(args):
    cfg = MODELS[args.model]
    urdf_path = Path(args.urdf) if args.urdf else cfg["urdf"]
    if not urdf_path.exists():
        raise SystemExit(f"找不到 URDF 文件：{urdf_path}")

    # 确定训练/验证集路径与求导模式（--vel-mode: diff / raw / fourier）
    if args.mode == "sim":
        train_path = Path(args.train) if args.train else cfg["sim_train"]
        val_path = Path(args.val) if args.val else (cfg["sim_val"] if cfg["sim_val"].exists() else None)
        include_friction = args.include_friction
        filter_cutoff = args.filter_cutoff if args.filter_cutoff is not None else 0.0
        trim_edges = args.trim_edges if args.trim_edges is not None else 0
        default_vel_mode = "raw"
        static_path = Path(args.static_params) if args.static_params else None
        nonneg_friction = False if args.allow_neg_friction else include_friction
        ensure_spd = args.ensure_spd
    else:
        train_path = Path(args.train) if args.train else cfg["real_train"]
        val_path = Path(args.val) if args.val else (cfg["real_val"] if cfg["real_val"].exists() else None)
        include_friction = not args.no_friction
        filter_cutoff = args.filter_cutoff if args.filter_cutoff is not None else 5.0
        trim_edges = args.trim_edges if args.trim_edges is not None else 15
        default_vel_mode = "diff"
        nonneg_friction = (not args.allow_neg_friction) and include_friction
        ensure_spd = not args.no_ensure_spd
        static_path = Path(args.static_params) if args.static_params else cfg["static_params"]

    static_ctx = load_static_gravity_model(static_path) if static_path is not None else None
    two_stage = static_ctx is not None

    vel_mode = args.vel_mode if args.vel_mode is not None else default_vel_mode
    explicit_train_segs = _parse_segments_arg(args.fourier_segments)
    train_meta_path = (
        Path(args.traj_meta)
        if args.traj_meta
        else (ROOT / "result" / "generate_traj" / f"{args.model}_train_traj.npz")
    )
    val_meta_path = (
        Path(args.val_traj_meta)
        if args.val_traj_meta
        else (ROOT / "result" / "generate_traj" / f"{args.model}_val_traj.npz")
    )

    vel_mode_labels = {
        "diff": "中心差分 (diff)",
        "raw": "实测数据 (raw)",
        "fourier": f"周期傅里叶拟合解析求导 (fourier, K={args.fourier_order})",
    }
    print(f"模型: {args.model.upper()} | 模式: {args.mode.upper()} | URDF: {urdf_path}")
    print(
        f"辨识架构: {'两阶段（锁定静力学重力 + 仅辨识惯量/科氏力/摩擦）' if two_stage else '单阶段（重力 + 惯量 + 科氏力 + 摩擦联合辨识）'}"
    )
    if two_stage:
        rmse_note = f", 静力学RMSE={static_ctx['rmse']:.4f} Nm" if static_ctx["rmse"] is not None else ""
        print(
            f"静力学重力文件: {static_ctx['path']} "
            f"(重力参数={len(static_ctx['idx_g'])}个, "
            f"含静态偏置={'是' if static_ctx['has_offset'] else '否'}{rmse_note})"
        )
    print(
        f"配置: 方法={args.method.upper()}, 速度/加速度={vel_mode_labels[vel_mode]}, "
        f"摩擦辨识={'开' if include_friction else '关'}"
        + ("(非负约束)" if nonneg_friction else "")
        + f", 偏置辨识={'开' if args.include_bias else '关'}, "
        f"低通滤波={f'{filter_cutoff}Hz' if filter_cutoff > 0 else '关'}, "
        f"边缘裁切={trim_edges}帧, 正则化={args.reg:g}, "
        f"M(q)正定保证={'开' if ensure_spd else '关'}"
    )

    # 1. 构建 URDF 结构最小惯性参数集（两阶段模式下使用纯动力学回归矩阵 Y_dyn = Y - Y_grav）
    pin_ctx = build_structural_base_model(urdf_path, dynamic_only=two_stage)
    r_struct = pin_ctx["r_struct"]
    nv = pin_ctx["nv"]

    # 2. 加载并预处理训练集（以及可选验证集）
    raw_train = load_raw_dataset(train_path, torque_key=args.torque_key)
    resample_uniform = (args.mode == "real")
    ds_train = preprocess_dataset(
        raw_train,
        vel_mode=vel_mode,
        filter_cutoff=filter_cutoff,
        filter_order=args.filter_order,
        trim_edges=trim_edges,
        resample_uniform=resample_uniform,
        fourier_order=args.fourier_order,
        fourier_period=args.fourier_period,
        fourier_segments=explicit_train_segs,
        traj_meta_path=train_meta_path,
    )

    W_train, tau_train_vec, tau_cad_train, tau_static_train, param_names = build_regressor_matrix(
        pin_ctx, ds_train,
        include_friction=include_friction,
        include_bias=args.include_bias,
        coulomb_v0=args.coulomb_v0,
        static_ctx=static_ctx,
    )

    # 3. 步骤 1：数据充分性诊断
    diag = assess_data_sufficiency(
        W_train, ds_train, pin_ctx, param_names, include_friction
    )
    if args.check_only:
        return

    # 4. 步骤 2：求解动力学参数辨识
    print("=" * 72)
    stage_title = "两阶段纯动力学参数辨识（惯量+科氏力+摩擦）" if two_stage else "动力学参数辨识"
    print(f"【步骤 2】{stage_title}（{args.method.upper()}）")
    print("=" * 72)
    theta_hat, param_std, _, pi_phys, spd_info = solve_identification(
        W_train, tau_train_vec, nv, r_struct, pin_ctx["beta_cad"],
        method=args.method, reg=args.reg,
        nonneg_friction=nonneg_friction,
        include_friction=include_friction,
        ensure_spd=ensure_spd,
        pin_ctx=pin_ctx,
    )

    beta_hat = theta_hat[:r_struct]
    beta_cad = pin_ctx["beta_cad"]
    beta_diff = beta_hat - beta_cad

    col_off = r_struct
    fv_hat = np.zeros(nv, dtype=np.float64)
    fc_hat = np.zeros(nv, dtype=np.float64)
    bias_hat = np.zeros(nv, dtype=np.float64)
    if include_friction:
        fv_hat = theta_hat[col_off:col_off + nv]
        col_off += nv
        fc_hat = theta_hat[col_off:col_off + nv]
        col_off += nv
    if args.include_bias:
        bias_hat = theta_hat[col_off:col_off + nv]

    rel_std_pct = 100.0 * param_std / np.maximum(np.abs(theta_hat), 1e-6)
    n_tight = int(np.sum(rel_std_pct < 10.0))
    print(
        f"  最小惯性参数 ({r_struct} 个) 与 CAD 理论值差异: "
        f"RMSE={np.sqrt(np.mean(beta_diff ** 2)):.4e}, "
        f"MaxAbs={np.abs(beta_diff).max():.4e}"
    )
    if pi_phys is not None:
        link_masses = [float(pi_phys[10 * i]) for i in range(nv)]
        print(
            "  [物理可行性SDP] 无 CAD 先验伪惯量约束 (J_i >= 1e-4*I) 求解完成 | "
            "辨识连杆等效质量 (kg): " + ", ".join(f"L{i+1}={m:.3f}" for i, m in enumerate(link_masses))
        )
    if spd_info is not None:
        spd_tag = "通过 (100% 严格正定)" if spd_info["all_spd"] else "未通过 (存在负特征值)"
        print(
            f"  [物理一致性] 惯量矩阵 M_id(q) 正定性检查: {spd_info['n_spd']}/{spd_info['n_poses']} 位形正定 -> {spd_tag} | "
            f"λ_min={spd_info['min_eig_id']:.5f} (CAD λ_min={spd_info['min_eig_cad']:.5f}), "
            f"与 CAD 惯量矩阵平均偏差={spd_info['mean_rel_diff_pct']:.1f}%"
        )
    print(f"  参数估计不确定度: {n_tight}/{len(theta_hat)} 个参数相对标准差 < 10%")

    # 终端完整打印全部辨识参数表（便于直接查看，不必打开 npz）
    print("-" * 72)
    print("  辨识参数明细表:")
    print(
        f"  {'#':>3}  {'参数名':<16} {'辨识值':>13} {'CAD理论值':>13} "
        f"{'差值':>12} {'标准差':>11} {'RSD(%)':>8}"
    )
    for i, pname in enumerate(param_names):
        val = float(theta_hat[i])
        cad_v = float(beta_cad[i]) if i < r_struct else 0.0
        diff_v = val - cad_v
        std_v = float(param_std[i])
        rsd_v = float(rel_std_pct[i])
        cad_str = f"{cad_v:13.6f}" if i < r_struct else f"{'-':>13}"
        diff_str = f"{diff_v:+12.3e}" if i < r_struct else f"{'-':>12}"
        print(
            f"  {i + 1:3d}  {pname:<16} {val:13.6f} {cad_str} "
            f"{diff_str} {std_v:11.3e} {rsd_v:8.2f}"
        )

    if include_friction:
        print("  辨识关节粘性摩擦 fv (Nm·s/rad): " + ", ".join(
            f"{NAMES[i]}={fv_hat[i]:.4f}" for i in range(nv)
        ))
        print("  辨识关节库仑摩擦 fc (Nm):       " + ", ".join(
            f"{NAMES[i]}={fc_hat[i]:.4f}" for i in range(nv)
        ))
    if args.include_bias:
        print("  辨识关节力矩偏置 bias (Nm):     " + ", ".join(
            f"{NAMES[i]}={bias_hat[i]:.4f}" for i in range(nv)
        ))

    # 5. 步骤 3：训练集与验证集评估
    tau_dyn_pred_train = (W_train @ theta_hat).reshape(-1, nv)
    tau_pred_train = tau_static_train + tau_dyn_pred_train if two_stage else tau_dyn_pred_train
    train_metrics = evaluate_predictions(ds_train["tau"], tau_pred_train)
    train_cad_metrics = evaluate_predictions(ds_train["tau"], tau_cad_train)
    train_static_metrics = (
        evaluate_predictions(ds_train["tau"], tau_static_train) if two_stage else None
    )
    train_dyn_metrics = (
        evaluate_predictions(ds_train["tau"] - tau_static_train, tau_dyn_pred_train)
        if two_stage else None
    )
    print_metrics_table(
        "训练集 Train（总力矩：静力学重力 + 动力学辨识）" if two_stage else "训练集 Train",
        train_metrics,
        train_cad_metrics,
    )
    if two_stage:
        print(
            f"  [参考] 仅静力学重力预测 Train OVERALL RMSE = "
            f"{train_static_metrics['overall']['rmse_nm']:.4f} Nm "
            f"(R²={train_static_metrics['overall']['r2']:.4f}) -> "
            f"叠加动力学辨识后降至 {train_metrics['overall']['rmse_nm']:.4f} Nm "
            f"(纯动力学残差 R²={train_dyn_metrics['overall']['r2']:.4f})"
        )

    val_metrics = None
    val_cad_metrics = None
    val_static_metrics = None
    val_dyn_metrics = None
    ds_val = None
    tau_pred_val = None
    tau_cad_val = None
    tau_static_val = None
    if val_path is not None:
        raw_val = load_raw_dataset(val_path, torque_key=args.torque_key)
        ds_val = preprocess_dataset(
            raw_val,
            vel_mode=vel_mode,
            filter_cutoff=filter_cutoff,
            filter_order=args.filter_order,
            trim_edges=trim_edges,
            resample_uniform=resample_uniform,
            fourier_order=args.fourier_order,
            fourier_period=args.fourier_period,
            fourier_segments=None,
            traj_meta_path=val_meta_path,
        )
        W_val, _, tau_cad_val, tau_static_val, _ = build_regressor_matrix(
            pin_ctx, ds_val,
            include_friction=include_friction,
            include_bias=args.include_bias,
            coulomb_v0=args.coulomb_v0,
            static_ctx=static_ctx,
        )
        tau_dyn_pred_val = (W_val @ theta_hat).reshape(-1, nv)
        tau_pred_val = tau_static_val + tau_dyn_pred_val if two_stage else tau_dyn_pred_val
        val_metrics = evaluate_predictions(ds_val["tau"], tau_pred_val)
        val_cad_metrics = evaluate_predictions(ds_val["tau"], tau_cad_val)
        val_static_metrics = (
            evaluate_predictions(ds_val["tau"], tau_static_val) if two_stage else None
        )
        val_dyn_metrics = (
            evaluate_predictions(ds_val["tau"] - tau_static_val, tau_dyn_pred_val)
            if two_stage else None
        )
        print_metrics_table(
            "验证集 Val（总力矩：静力学重力 + 动力学辨识）" if two_stage else "验证集 Val",
            val_metrics,
            val_cad_metrics,
        )
        if two_stage:
            print(
                f"  [参考] 仅静力学重力预测 Val OVERALL RMSE = "
                f"{val_static_metrics['overall']['rmse_nm']:.4f} Nm "
                f"(R²={val_static_metrics['overall']['r2']:.4f}) -> "
                f"叠加动力学辨识后降至 {val_metrics['overall']['rmse_nm']:.4f} Nm "
                f"(纯动力学残差 R²={val_dyn_metrics['overall']['r2']:.4f})"
            )
    else:
        print("[提示] 未提供验证集，跳过验证集分析。")

    # 6. 保存辨识参数与分析报告
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else (ROOT / "result" / f"ident_{args.model}_{args.mode}")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.model}_{args.mode}"
    npz_out = out_dir / f"{prefix}_identified_params.npz"
    csv_out = out_dir / f"{prefix}_identified_params.csv"
    json_out = out_dir / f"{prefix}_report.json"

    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "name", "identified", "cad_value", "diff", "std", "rsd_pct"])
        for i, pname in enumerate(param_names):
            cad_v = float(beta_cad[i]) if i < r_struct else 0.0
            val = float(theta_hat[i])
            writer.writerow([
                i + 1, pname, f"{val:.8f}", f"{cad_v:.8f}",
                f"{val - cad_v:.8e}", f"{float(param_std[i]):.8e}",
                f"{float(rel_std_pct[i]):.4f}",
            ])

    npz_payload = {
        "model": np.array(args.model),
        "mode": np.array(args.mode),
        "urdf": np.array(str(urdf_path)),
        "two_stage": np.array(two_stage),
        "dynamic_only_regressor": np.array(two_stage),
        "param_names": np.array(param_names),
        "theta_hat": theta_hat,
        "param_std": param_std,
        "beta_inertial": beta_hat,
        "beta_cad": beta_cad,
        "base_cols": pin_ctx["base_cols"],
        "dep_cols": pin_ctx["dep_cols"],
        "Kd": pin_ctx["Kd"],
        "include_friction": np.array(include_friction),
        "include_bias": np.array(args.include_bias),
        "coulomb_v0": np.array(args.coulomb_v0),
        "fv": fv_hat,
        "fc": fc_hat,
        "bias": bias_hat,
    }
    if pi_phys is not None:
        npz_payload["pi_phys"] = pi_phys
    if two_stage:
        npz_payload.update({
            "static_params_path": np.array(static_ctx["path"]),
            "static_idx_g": static_ctx["idx_g"],
            "static_pi_g": static_ctx["pi_g"],
            "static_has_offset": np.array(static_ctx["has_offset"]),
            "static_offset": static_ctx["offset"],
        })
    np.savez(npz_out, **npz_payload)

    report = {
        "model": args.model,
        "mode": args.mode,
        "urdf": str(urdf_path),
        "two_stage": two_stage,
        "static_gravity": (
            {
                "path": static_ctx["path"],
                "n_gravity_params": int(len(static_ctx["idx_g"])),
                "has_offset": static_ctx["has_offset"],
                "offset_nm": {NAMES[i]: float(static_ctx["offset"][i]) for i in range(nv)},
                "static_fit_rmse_nm": static_ctx["rmse"],
            }
            if two_stage else None
        ),
        "train_path": str(train_path),
        "val_path": str(val_path) if val_path else None,
        "method": args.method,
        "vel_mode": vel_mode,
        "fourier_order": args.fourier_order if vel_mode == "fourier" else None,
        "include_friction": include_friction,
        "nonneg_friction": nonneg_friction,
        "ensure_spd": ensure_spd,
        "physical_feasibility_sdp": pi_phys is not None,
        "reg": args.reg,
        "inertia_spd_check": spd_info,
        "include_bias": args.include_bias,
        "filter_cutoff_hz": filter_cutoff,
        "trim_edges": trim_edges,
        "data_sufficiency": diag,
        "base_inertial_vs_cad": {
            "rmse": float(np.sqrt(np.mean(beta_diff ** 2))),
            "max_abs": float(np.abs(beta_diff).max()),
        },
        "friction": {
            "fv_nm_s_per_rad": {NAMES[i]: float(fv_hat[i]) for i in range(nv)},
            "fc_nm": {NAMES[i]: float(fc_hat[i]) for i in range(nv)},
            "bias_nm": {NAMES[i]: float(bias_hat[i]) for i in range(nv)},
        },
        "parameters": [
            {
                "name": param_names[i],
                "value": float(theta_hat[i]),
                "std": float(param_std[i]),
                "cad_value": float(beta_cad[i]) if i < r_struct else 0.0,
            }
            for i in range(len(theta_hat))
        ],
        "train_metrics": train_metrics,
        "train_cad_metrics": train_cad_metrics,
        "train_static_only_metrics": train_static_metrics,
        "train_dyn_residual_metrics": train_dyn_metrics,
        "val_metrics": val_metrics,
        "val_cad_metrics": val_cad_metrics,
        "val_static_only_metrics": val_static_metrics,
        "val_dyn_residual_metrics": val_dyn_metrics,
    }
    json_out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    plot_out = None
    if not args.no_plot:
        target_ds = ds_val if ds_val is not None else ds_train
        target_pred = tau_pred_val if tau_pred_val is not None else tau_pred_train
        target_cad = tau_cad_val if tau_cad_val is not None else tau_cad_train
        target_static = (
            (tau_static_val if ds_val is not None else tau_static_train)
            if two_stage else None
        )
        tag = "val" if ds_val is not None else "train"
        plot_title = (
            f"ReBot {args.model.upper()} ({args.mode}, 2-Stage) - {tag.upper()} Torque Identification"
            if two_stage
            else f"ReBot {args.model.upper()} ({args.mode}) - {tag.upper()} Torque Identification"
        )
        plot_out = save_validation_plot(
            out_dir / f"{prefix}_{tag}_torque_fit.png",
            target_ds,
            target_pred,
            target_cad,
            title=plot_title,
            tau_static=target_static,
        )

    print("=" * 72)
    print(f"辨识参数 (NPZ):   {npz_out}")
    print(f"辨识参数 (CSV):   {csv_out}")
    print(f"分析报告 (JSON):  {json_out}")
    if plot_out is not None:
        print(f"力矩对比图 (PNG): {plot_out}")


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="ReBot DM / RS 动力学参数辨识、数据充分性评估与验证集分析"
    )
    parser.add_argument(
        "--model", choices=sorted(MODELS.keys()), default="rs",
        help="选择机械臂型号：rs 或 dm（默认: rs）",
    )
    parser.add_argument(
        "--mode", choices=["sim", "real"], default="sim",
        help="数据源模式：sim（仿真数据）或 real（实机采集数据，默认开启滤波与摩擦辨识）",
    )
    parser.add_argument(
        "--train", type=str, default=None,
        help="训练集文件路径（默认: sim->result/sim_<model>/, real->result/hardware_<model>/）",
    )
    parser.add_argument(
        "--val", type=str, default=None,
        help="验证集文件路径（默认: sim->result/sim_<model>/, real->result/hardware_<model>/）",
    )
    parser.add_argument(
        "--urdf", type=str, default=None,
        help="自定义 URDF 路径（默认自动匹配 --model）",
    )
    parser.add_argument(
        "--static-params", type=str, default=None,
        help=(
            "静力学辨识结果 .npz 路径（两阶段辨识锁定静力学重力，"
            "动力学仅辨识惯量+科氏力+摩擦；real 模式下默认自动加载 result/static_id/ 对应文件）"
        ),
    )
    parser.add_argument(
        "--torque-key", type=str, default="auto",
        help="指定力矩字段/前缀（默认 auto，优先 tau_rb -> tau_act -> tau）",
    )
    parser.add_argument(
        "--method", choices=["wls", "ols"], default="wls",
        help="最小二乘求解方式：wls（加权最小二乘，默认）或 ols（普通最小二乘）",
    )
    parser.add_argument(
        "--reg", type=float, default=0.0,
        help="以 CAD 为先验的尺度感知岭回归正则系数（默认: 0.0；开启 M(q) 正定保证时会自动按需提升）",
    )
    parser.add_argument(
        "--allow-neg-friction", action="store_true",
        help="关闭摩擦非负约束 fv >= 0, fc >= 0（real 模式默认开启非负约束防止负阻尼）",
    )
    parser.add_argument(
        "--ensure-spd", action="store_true",
        help="sim 模式下也启用 M(q) 严格正定保证（real 模式默认开启）",
    )
    parser.add_argument(
        "--no-ensure-spd", action="store_true",
        help="real 模式下关闭 M(q) 严格正定自动正则保证",
    )
    parser.add_argument(
        "--include-friction", action="store_true",
        help="sim 模式下也联合辨识关节粘性摩擦 fv 与库仑摩擦 fc（real 模式默认开启）",
    )
    parser.add_argument(
        "--no-friction", action="store_true",
        help="real 模式下关闭摩擦项辨识",
    )
    parser.add_argument(
        "--include-bias", action="store_true",
        help="额外辨识 6 个关节的常值力矩偏置（传感器零偏）",
    )
    parser.add_argument(
        "--coulomb-v0", type=float, default=0.05,
        help="库仑摩擦平滑函数 tanh(qd / v0) 的过渡速度阈值 (rad/s)（默认: 0.05）",
    )
    parser.add_argument(
        "--filter-cutoff", type=float, default=None,
        help="零相位巴特沃斯低通滤波截止频率 (Hz)（sim 默认 0 关闭，real 默认 5.0）",
    )
    parser.add_argument(
        "--filter-order", type=int, default=4,
        help="巴特沃斯滤波器阶数（默认: 4）",
    )
    parser.add_argument(
        "--trim-edges", type=int, default=None,
        help="滤波/微分后首尾裁切帧数（sim 默认 0，real 默认 15）",
    )
    parser.add_argument(
        "--vel-mode", choices=["diff", "raw", "fourier"], default=None,
        help=(
            "速度/加速度获取方式："
            "diff=中心差分（real 默认）, "
            "raw=实测数据（sim 默认）, "
            "fourier=对实测 q 按周期傅里叶拟合再解析求导"
        ),
    )
    parser.add_argument(
        "--fourier-order", type=int, default=8,
        help="--vel-mode fourier 时的傅里叶拟合谐波阶数（默认: 8）",
    )
    parser.add_argument(
        "--fourier-period", type=float, default=None,
        help="--vel-mode fourier 时的基频周期 (s)（默认自动读取轨迹 .npz，否则 8.0）",
    )
    parser.add_argument(
        "--fourier-segments", type=str, default=None,
        help="手动指定训练集纯周期时间段（格式 t0:t1,t2:t3；默认自动从轨迹 .npz 检测）",
    )
    parser.add_argument(
        "--traj-meta", type=str, default=None,
        help="训练集伴随轨迹 .npz 路径（默认 result/generate_traj/<model>_train_traj.npz）",
    )
    parser.add_argument(
        "--val-traj-meta", type=str, default=None,
        help="验证集伴随轨迹 .npz 路径（默认 result/generate_traj/<model>_val_traj.npz）",
    )
    parser.add_argument(
        "--check-only", action="store_true",
        help="仅做数据充分性与条件数诊断，不执行辨识求解",
    )
    parser.add_argument(
        "--no-plot", action="store_true",
        help="不生成验证集力矩对比图",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="辨识结果输出目录（默认: result/ident_<model>_<mode>）",
    )
    return parser


if __name__ == "__main__":
    parser = build_arg_parser()
    run_identification(parser.parse_args())
