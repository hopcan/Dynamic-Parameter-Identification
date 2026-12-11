"""根据动力学辨识结果 (.npz) 导出物理可实现的 URDF 文件。

核心特性：
1. 保留原始 URDF 的全部运动学结构、网格路径、视觉/碰撞几何、关节限位与未辨识连杆（如 base_link）；
2. 联合匹配辨识结果中的静力学重力（若为两阶段 .npz）与动力学惯量/科氏力参数，在伪惯量正定锥
   J_i >= 1e-4 * I_4 上求解物理可实现的 60 维连杆惯性参数 π_urdf，同时以原始 URDF 参数作为
   不可观测零空间的锚定先验（即“未辨识/不可观测参数自动保留原 URDF 数值”）；
3. 正确处理通过 fixed 关节挂在 link6 下的末端连杆（如 end_link），避免 Pinocchio/MuJoCo 加载时
   重复计入末端质量；
4. 将辨识得到的关节粘性摩擦 fv 与库仑摩擦 fc 写入对应关节的 <dynamics damping="..." friction="..."/>；
5. 导出后自动使用 Pinocchio 重新加载新 URDF，完成重力、动态力矩与惯量矩阵正定性的闭环校验。

使用示例：
    python src/export_identified_urdf.py --model rs
    python src/export_identified_urdf.py --model dm
"""

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pinocchio as pin

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from identify_dynamics import (  # noqa: E402
    _pi_to_u,
    _project_u_psd,
    _pseudo_inertia_basis_matrix,
)

ROOT = SRC_DIR.parent
NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]

MODELS = {
    "rs": {
        "urdf": ROOT / "reBot-B601-RS_fixend" / "urdf" / "ReBot_Arm_RS_sim.urdf",
        "params": ROOT / "result" / "ident_rs_real" / "rs_real_identified_params.npz",
        "out": ROOT / "reBot-B601-RS_fixend" / "urdf" / "ReBot_Arm_RS_identified.urdf",
    },
    "dm": {
        "urdf": ROOT / "reBot-B601_DM_fixend" / "urdf" / "reBot-DevArm_fixend.urdf",
        "params": ROOT / "result" / "ident_dm_real" / "dm_real_identified_params.npz",
        "out": ROOT / "reBot-B601_DM_fixend" / "urdf" / "reBot-DevArm_identified.urdf",
    },
}


def _reconstruct_physical_urdf_params(
    pin_model,
    pin_data,
    npz_data,
    n_samples=200,
    grav_weight=4.0,
    orig_null_weight=1e-3,
    eps_psd=1e-4,
    seed=42,
):
    """将辨识参数包映射为物理可实现的 60 维连杆惯性参数 π_urdf（供写入 URDF）。

    - 辨识可观测子空间：拟合静力学重力（两阶段）+ 动力学惯量/科氏力；
    - 不可观测/未辨识子空间（如 link1 质量与质心等）：以极小权重锚定到原 URDF 参数 π_orig；
    - 严格投影到每个连杆的伪惯量正定锥 J_i >= eps_psd * I_4，保证质量>0、质心惯量张量正定。
    """
    nv = pin_model.nv
    n_std = 10 * nv
    zeros = np.zeros(nv, dtype=np.float64)
    static_cols = [10 * i + j for i in range(nv) for j in range(4)]

    pi_orig = np.concatenate([iner.toDynamicParameters() for iner in pin_model.inertias[1:]])
    two_stage = bool(npz_data["two_stage"]) if "two_stage" in npz_data else False
    base_cols = np.asarray(npz_data["base_cols"], dtype=int)
    beta_inertial = np.asarray(npz_data["beta_inertial"], dtype=np.float64)

    if two_stage:
        static_idx_g = np.asarray(npz_data["static_idx_g"], dtype=int).reshape(-1)
        static_pi_g = np.asarray(npz_data["static_pi_g"], dtype=np.float64).reshape(-1)

    lo = np.where(np.isfinite(pin_model.lowerPositionLimit), pin_model.lowerPositionLimit, -2.0)
    hi = np.where(np.isfinite(pin_model.upperPositionLimit), pin_model.upperPositionLimit, 2.0)
    rng = np.random.default_rng(seed)

    # 在随机工作空间位形上采样构造正规方程 H_pi, g_pi
    H_pi = np.zeros((n_std, n_std), dtype=np.float64)
    g_pi = np.zeros(n_std, dtype=np.float64)

    for _ in range(n_samples):
        q = rng.uniform(lo, hi)
        qd = rng.uniform(-1.5, 1.5, size=nv)
        qdd = rng.uniform(-3.0, 3.0, size=nv)

        Y_full = pin.computeJointTorqueRegressor(pin_model, pin_data, q, qd, qdd)
        Y_grav = pin.computeJointTorqueRegressor(pin_model, pin_data, q, zeros, zeros)
        Y_dyn = Y_full - Y_grav

        if two_stage:
            tau_g_target = Y_grav[:, static_cols][:, static_idx_g] @ static_pi_g
            tau_dyn_target = Y_dyn[:, base_cols] @ beta_inertial
            H_pi += grav_weight * (Y_grav.T @ Y_grav) + (Y_dyn.T @ Y_dyn)
            g_pi += grav_weight * (Y_grav.T @ tau_g_target) + (Y_dyn.T @ tau_dyn_target)
        else:
            tau_target = Y_full[:, base_cols] @ beta_inertial
            H_pi += Y_full.T @ Y_full
            g_pi += Y_full.T @ tau_target

    H_pi /= float(n_samples)
    g_pi /= float(n_samples)

    # 不可观测方向锚定到原 URDF 参数（未辨识参数保持原 URDF 值）
    H_pi += orig_null_weight * np.eye(n_std)
    g_pi += orig_null_weight * pi_orig

    # 转换到伪惯量正交坐标 u ∈ R^60 上用自适应重启 FISTA 求全局最优解
    M_J = _pseudo_inertia_basis_matrix()
    M_all = np.zeros((n_std, n_std), dtype=np.float64)
    for i in range(nv):
        M_all[10 * i:10 * (i + 1), 10 * i:10 * (i + 1)] = M_J

    H_u = M_all.T @ H_pi @ M_all
    H_u = 0.5 * (H_u + H_u.T)
    g_u = M_all.T @ g_pi

    L = float(np.linalg.eigvalsh(H_u)[-1])
    step = 1.0 / max(L, 1e-9)

    def _project(u_vec):
        u_out = u_vec.copy()
        for i in range(nv):
            u_out[10 * i:10 * (i + 1)] = _project_u_psd(
                u_out[10 * i:10 * (i + 1)], eps=eps_psd
            )
        return u_out

    u = np.zeros(n_std, dtype=np.float64)
    for i in range(nv):
        u[10 * i:10 * (i + 1)] = _pi_to_u(pi_orig[10 * i:10 * (i + 1)])
    u = _project(u)
    y = u.copy()
    t = 1.0

    for _ in range(4000):
        grad = H_u @ y - g_u
        u_next = _project(y - step * grad)
        diff = u_next - u
        if float(np.dot(y - u_next, diff)) > 0.0:
            t = 1.0
            y = u_next.copy()
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            y = u_next + ((t - 1.0) / t_next) * diff
            t = t_next
        u = u_next
        if float(np.linalg.norm(diff)) <= 1e-8 * (1.0 + float(np.linalg.norm(u))):
            break

    pi_urdf = M_all @ u
    return pi_urdf, pi_orig


def _pin_params_to_urdf_inertial(pi_10):
    """将 Pinocchio 单连杆 10 维参数转换为 URDF <inertial> 所需的 (mass, com_xyz, I_com_3x3)。"""
    iner = pin.Inertia.FromDynamicParameters(np.asarray(pi_10, dtype=np.float64))
    mass = float(iner.mass)
    com = np.asarray(iner.lever, dtype=np.float64)
    I_com = np.asarray(iner.inertia, dtype=np.float64)
    I_com = 0.5 * (I_com + I_com.T)
    return mass, com, I_com


def _set_link_inertial(link_el, mass, com, I_com):
    """更新（或创建）URDF <link> 节点的 <inertial> 子节点。"""
    iner_el = link_el.find("inertial")
    if iner_el is None:
        iner_el = ET.Element("inertial")
        link_el.insert(0, iner_el)

    origin_el = iner_el.find("origin")
    if origin_el is None:
        origin_el = ET.SubElement(iner_el, "origin")
    origin_el.set("xyz", f"{com[0]:.8f} {com[1]:.8f} {com[2]:.8f}")
    origin_el.set("rpy", "0 0 0")

    mass_el = iner_el.find("mass")
    if mass_el is None:
        mass_el = ET.SubElement(iner_el, "mass")
    mass_el.set("value", f"{mass:.8f}")

    inertia_el = iner_el.find("inertia")
    if inertia_el is None:
        inertia_el = ET.SubElement(iner_el, "inertia")
    inertia_el.set("ixx", f"{I_com[0, 0]:.8f}")
    inertia_el.set("ixy", f"{I_com[0, 1]:.8f}")
    inertia_el.set("ixz", f"{I_com[0, 2]:.8f}")
    inertia_el.set("iyy", f"{I_com[1, 1]:.8f}")
    inertia_el.set("iyz", f"{I_com[1, 2]:.8f}")
    inertia_el.set("izz", f"{I_com[2, 2]:.8f}")


def _set_joint_dynamics(joint_el, damping, friction):
    """更新（或创建）URDF <joint> 的 <dynamics damping="..." friction="..."/>。"""
    dyn_el = joint_el.find("dynamics")
    if dyn_el is None:
        dyn_el = ET.SubElement(joint_el, "dynamics")
    dyn_el.set("damping", f"{max(0.0, float(damping)):.6f}")
    dyn_el.set("friction", f"{max(0.0, float(friction)):.6f}")


def _verify_exported_urdf(urdf_out_path, npz_data, n_poses=60, seed=123):
    """用 Pinocchio 重新加载导出的 URDF，验证重力、动态力矩与惯量矩阵正定性。"""
    m_new = pin.buildModelFromUrdf(str(urdf_out_path))
    d_new = m_new.createData()
    nv = m_new.nv
    zeros = np.zeros(nv, dtype=np.float64)
    static_cols = [10 * i + j for i in range(nv) for j in range(4)]

    two_stage = bool(npz_data["two_stage"]) if "two_stage" in npz_data else False
    base_cols = np.asarray(npz_data["base_cols"], dtype=int)
    beta_inertial = np.asarray(npz_data["beta_inertial"], dtype=np.float64)
    if two_stage:
        static_idx_g = np.asarray(npz_data["static_idx_g"], dtype=int).reshape(-1)
        static_pi_g = np.asarray(npz_data["static_pi_g"], dtype=np.float64).reshape(-1)

    lo = np.where(np.isfinite(m_new.lowerPositionLimit), m_new.lowerPositionLimit, -2.0)
    hi = np.where(np.isfinite(m_new.upperPositionLimit), m_new.upperPositionLimit, 2.0)
    rng = np.random.default_rng(seed)

    g_errs = []
    dyn_errs = []
    min_eigs = []
    for _ in range(n_poses):
        q = rng.uniform(lo, hi)
        qd = rng.uniform(-1.5, 1.5, size=nv)
        qdd = rng.uniform(-3.0, 3.0, size=nv)

        g_new = pin.computeGeneralizedGravity(m_new, d_new, q)
        tau_new_full = pin.rnea(m_new, d_new, q, qd, qdd)
        tau_new_dyn = tau_new_full - g_new
        M_new = pin.crba(m_new, d_new, q)
        M_new = 0.5 * (M_new + M_new.T)
        min_eigs.append(float(np.linalg.eigvalsh(M_new)[0]))

        Y_full = pin.computeJointTorqueRegressor(m_new, d_new, q, qd, qdd)
        Y_grav = pin.computeJointTorqueRegressor(m_new, d_new, q, zeros, zeros)
        Y_dyn = Y_full - Y_grav

        if two_stage:
            g_ref = Y_grav[:, static_cols][:, static_idx_g] @ static_pi_g
            dyn_ref = Y_dyn[:, base_cols] @ beta_inertial
        else:
            g_ref = Y_grav[:, base_cols] @ beta_inertial
            dyn_ref = Y_dyn[:, base_cols] @ beta_inertial

        g_errs.append(g_new - g_ref)
        dyn_errs.append(tau_new_dyn - dyn_ref)

    g_rmse = float(np.sqrt(np.mean(np.asarray(g_errs) ** 2)))
    dyn_rmse = float(np.sqrt(np.mean(np.asarray(dyn_errs) ** 2)))
    n_spd = int(sum(e > 0.0 for e in min_eigs))
    return g_rmse, dyn_rmse, n_spd, n_poses, float(min(min_eigs))


def main():
    p = argparse.ArgumentParser(
        description="根据辨识参数 (.npz) 导出物理可实现的 URDF（未辨识参数保留原 URDF 值）"
    )
    p.add_argument(
        "--model", choices=sorted(MODELS.keys()), default="rs",
        help="机械臂型号：rs 或 dm（默认: rs）",
    )
    p.add_argument(
        "--params", type=str, default=None,
        help="辨识参数 .npz 路径（默认: result/ident_<model>_real/<model>_real_identified_params.npz）",
    )
    p.add_argument(
        "--urdf", type=str, default=None,
        help="原始参考 URDF 路径（默认自动匹配 --model）",
    )
    p.add_argument(
        "--out", type=str, default=None,
        help="导出 URDF 路径（默认写到原 URDF 同目录下 *_identified.urdf）",
    )
    p.add_argument(
        "--grav-weight", type=float, default=4.0,
        help="两阶段融合重构时静力学重力拟合权重（默认: 4.0）",
    )
    p.add_argument(
        "--no-friction-tag", action="store_true",
        help="不改写关节 <dynamics damping friction/>，保留原 URDF 关节动力学标签",
    )
    args = p.parse_args()

    cfg = MODELS[args.model]
    urdf_in = Path(args.urdf) if args.urdf else cfg["urdf"]
    params_path = Path(args.params) if args.params else cfg["params"]
    urdf_out = Path(args.out) if args.out else cfg["out"]

    if not urdf_in.exists():
        raise SystemExit(f"找不到原始 URDF 文件：{urdf_in}")
    if not params_path.exists():
        raise SystemExit(f"找不到辨识参数文件：{params_path}")

    npz_data = np.load(params_path, allow_pickle=True)
    pin_model = pin.buildModelFromUrdf(str(urdf_in))
    pin_data = pin_model.createData()

    print(f"[导出辨识 URDF] model={args.model.upper()}")
    print(f"  原始 URDF: {urdf_in}")
    print(f"  辨识参数:  {params_path}")

    # 1. 重构物理可实现的 60 维连杆惯性参数（未辨识子空间保留原 URDF 参数）
    pi_urdf, pi_orig = _reconstruct_physical_urdf_params(
        pin_model,
        pin_data,
        npz_data,
        grav_weight=args.grav_weight,
    )

    # 2. 读取原 URDF XML，仅更新 6 个活动连杆的 <inertial> 及活动关节的 <dynamics>
    tree = ET.parse(urdf_in)
    root = tree.getroot()

    # 建立 joint_name -> child_link 映射，以及识别挂在活动连杆上的 fixed 子连杆（如 end_link）
    joint_map = {el.attrib["name"]: el for el in root.findall("joint")}
    link_map = {el.attrib["name"]: el for el in root.findall("link")}
    active_links = []
    for jname in NAMES:
        if jname not in joint_map:
            raise SystemExit(f"原 URDF 中缺少关节 {jname}")
        child_name = joint_map[jname].find("child").attrib["link"]
        active_links.append(child_name)

    fixed_children = []
    for j_el in root.findall("joint"):
        if j_el.attrib.get("type") == "fixed":
            parent_name = j_el.find("parent").attrib["link"]
            child_name = j_el.find("child").attrib["link"]
            if parent_name in active_links and child_name in link_map:
                fixed_children.append((parent_name, child_name))

    print("-" * 72)
    print(f"  {'连杆':<10} {'原质量(kg)':>11} {'辨识质量(kg)':>13} {'质心 xyz (m)':>28}")
    for i, lname in enumerate(active_links):
        pi_i = pi_urdf[10 * i:10 * (i + 1)]
        pi_o = pi_orig[10 * i:10 * (i + 1)]
        mass, com, I_com = _pin_params_to_urdf_inertial(pi_i)
        _set_link_inertial(link_map[lname], mass, com, I_com)
        print(
            f"  {lname:<10} {pi_o[0]:11.4f} {mass:13.4f} "
            f"[{com[0]:+7.4f}, {com[1]:+7.4f}, {com[2]:+7.4f}]"
        )

    # 将挂在活动连杆下的 fixed 末端连杆（如 end_link）惯性置零，避免重复计入（其质量已合并在 link6 中）
    for parent_name, child_name in fixed_children:
        child_el = link_map[child_name]
        iner_el = child_el.find("inertial")
        if iner_el is not None:
            child_el.remove(iner_el)
        print(
            f"  [注] 固定子连杆 {child_name} 的等效惯性已合并至 {parent_name}，"
            f"已移除 {child_name} 的重复 <inertial>（保留其视觉/碰撞与坐标系）"
        )

    # 3. 写入关节摩擦参数 <dynamics damping="fv" friction="fc"/>
    if not args.no_friction_tag and "fv" in npz_data and "fc" in npz_data:
        fv = np.asarray(npz_data["fv"], dtype=np.float64)
        fc = np.asarray(npz_data["fc"], dtype=np.float64)
        for i, jname in enumerate(NAMES):
            _set_joint_dynamics(joint_map[jname], fv[i], fc[i])
        print(
            "  已写入关节 <dynamics> 摩擦标签: "
            + ", ".join(f"J{i+1}(d={max(0.0,fv[i]):.3f},f={max(0.0,fc[i]):.3f})" for i in range(6))
        )

    # 美化缩进并写出新 URDF
    urdf_out.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(ET, "indent"):
        ET.indent(tree, space="  ")
    tree.write(urdf_out, encoding="utf-8", xml_declaration=True)

    # 4. 闭环校验：用 Pinocchio 重新加载导出的 URDF
    g_rmse, dyn_rmse, n_spd, n_poses, min_eig = _verify_exported_urdf(urdf_out, npz_data)
    print("-" * 72)
    print(f"[闭环校验] Pinocchio 重新加载 {urdf_out.name} 成功：")
    print(f"  重力矩相对静力学辨识 RMSE:   {g_rmse:.4f} Nm")
    print(f"  纯动力学相对辨识模型 RMSE:   {dyn_rmse:.4f} Nm")
    print(f"  惯量矩阵 M(q) 正定性检查:    {n_spd}/{n_poses} 位形严格正定 (λ_min={min_eig:.5f})")
    print(f"导出完成: {urdf_out}")


if __name__ == "__main__":
    main()
