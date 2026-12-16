"""ReBot DM / RS 交互式键盘测地线轨迹控制脚本（MIT 模式 + 避奇异点）。

功能：
- 上电连接使能后直接读取电机最新位置作为起点，无需额外位置检查；
- 在终端循环输入目标位姿（关节角或末端笛卡尔坐标）与可选运动时长，每次自动从当前
  位姿规划避奇异点的辨识动力学测地线轨迹并在 MIT 模式下平滑执行，到达后继续等待
  下一个目标点；
- DM 默认读取 config/rebotDM_traj.yaml，RS 默认读取 config/rebotRS_traj.yaml。

键盘输入格式：
    0.5,-1.0,-1.0,0.3,-0.3,0.5           -> 运动到目标 6 关节角 (rad)，使用默认时长
    0.5,-1.0,-1.0,0.3,-0.3,0.5 4.0       -> 运动到目标 6 关节角，指定时长 4.0s
    xyz 0.35,0.10,0.35 3.0               -> 运动到末端坐标 [x,y,z] (m)，时长 3.0s
    pose 0.35,0.10,0.35,0,0,0 3.5        -> 运动到末端 6D 位姿 [x,y,z,r,p,y]，时长 3.5s
    home  或  0                          -> 测地线平滑回 0 位
    pos                                  -> 查看当前关节角、末端位置与最小奇异值 σ_min
    ff on / ff off                       -> 实时切换开/关辨识动力学前馈（便于 A/B 对比）
    q / quit                             -> 退出

示例（pyqt_bullet 环境）：
    # DM 实机交互控制（串口 COM16）
    D:\Miniforge3\envs\pyqt_bullet\python.exe src\interactive_geodesic_control.py --model dm --channel COM16

    # RS 实机交互控制（PCAN can0）
    D:\Miniforge3\envs\pyqt_bullet\python.exe src\interactive_geodesic_control.py --model rs --channel can0

    # 离线交互测试（不连真机）
    D:\Miniforge3\envs\pyqt_bullet\python.exe src\interactive_geodesic_control.py --model dm --dry-run
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

# 确保直接运行 `python src\interactive_geodesic_control.py` 时能导入同目录模块
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from geodesic_planner import (  # noqa: E402
    DEFAULT_BAUDRATE,
    DEFAULT_CHANNELS,
    MODELS,
    IdentifiedDynamicsModel,
    plan_cartesian_linear_trajectory,
    plan_geodesic_trajectory,
)


ROOT = SRC_DIR.parent
MUJOCO_XML = {
    "rs": ROOT / "reBot-B601-RS_fixend" / "urdf" / "ReBot_Arm_RS_sim.xml",
    "dm": ROOT / "reBot-B601_DM_fixend" / "urdf" / "reBot-DevArm_fixend.xml",
}
JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]


def _launch_dry_run_viewer(model_name, q_init):
    """为 --dry-run 启动 MuJoCo 3D 实时预览窗口，返回 (mujoco, mj_model, mj_data, qpos_ids, viewer)。"""
    xml_path = MUJOCO_XML.get(model_name)
    if xml_path is None or not xml_path.exists():
        print(f"[提示] 未找到 MuJoCo 模型 {xml_path}，仅运行终端离线模拟")
        return None
    try:
        import mujoco
        import mujoco.viewer
    except ImportError:
        print("[提示] 未安装 mujoco，仅运行终端离线模拟")
        return None

    mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
    mj_data = mujoco.MjData(mj_model)
    qpos_ids = []
    for name in JOINT_NAMES:
        jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise RuntimeError(f"MuJoCo 模型中未找到关节 {name}")
        qpos_ids.append(int(mj_model.jnt_qposadr[jid]))
    qpos_ids = np.asarray(qpos_ids, dtype=int)

    mj_data.qpos[qpos_ids] = q_init
    mujoco.mj_forward(mj_model, mj_data)
    viewer = mujoco.viewer.launch_passive(mj_model, mj_data)
    viewer.sync()
    print(f"[3D 预览] 已启动 MuJoCo 可视化窗口 ({xml_path.name})")
    return mujoco, mj_model, mj_data, qpos_ids, viewer


def _draw_ee_trail(mujoco, viewer, dyn_model, q_arr, max_dots=60):
    """在 MuJoCo 窗口中绘制本次规划的末端轨迹点（橙色圆点，直观区分直线与测地线）。"""
    try:
        scn = viewer.user_scn
        scn.ngeom = 0
        idx = np.linspace(0, len(q_arr) - 1, min(len(q_arr), max_dots), dtype=int)
        rgba = np.array([1.0, 0.45, 0.05, 0.85], dtype=np.float32)
        size = np.array([0.005, 0.0, 0.0], dtype=np.float64)
        rot = np.eye(3, dtype=np.float64).ravel()
        for k in idx:
            if scn.ngeom >= scn.maxgeom:
                break
            pos = dyn_model.forward_pos(q_arr[k])
            mujoco.mjv_initGeom(
                scn.geoms[scn.ngeom],
                mujoco.mjtGeom.mjGEOM_SPHERE,
                size,
                pos,
                rot,
                rgba,
            )
            scn.ngeom += 1
    except Exception:
        pass


def _parse_command(line, default_duration):
    """解析一行键盘输入，返回 (cmd_type, payload, duration)。"""
    raw = line.strip()
    if not raw:
        return "empty", None, default_duration

    low = raw.lower()
    if low in ("q", "quit", "exit"):
        return "quit", None, default_duration
    if low == "pos":
        return "pos", None, default_duration
    if low in ("home", "0"):
        return "move", ("joint", np.zeros(6, dtype=np.float64)), default_duration
    if low in ("ff on", "ff 1"):
        return "ff", True, default_duration
    if low in ("ff off", "ff 0"):
        return "ff", False, default_duration

    tokens = raw.split()
    pose_type = "joint"
    if tokens[0].lower() in ("movel", "line", "l"):
        pose_type = "movel"
        tokens = tokens[1:]
    elif tokens[0].lower() in ("xyz", "cart"):
        pose_type = "cartesian"
        tokens = tokens[1:]
    elif tokens[0].lower() == "pose":
        pose_type = "cartesian"
        tokens = tokens[1:]

    if not tokens:
        raise ValueError("缺少目标位姿数值")

    # 支持 `0.1,0.2,0.3,0.4,0.5,0.6 [T]` 或空格分隔 `0.1 0.2 0.3 0.4 0.5 0.6 [T]`
    if "," in tokens[0]:
        nums = [float(x) for x in tokens[0].split(",") if x != ""]
        dur = float(tokens[1]) if len(tokens) >= 2 else default_duration
    else:
        all_nums = [float(x) for x in tokens]
        if pose_type in ("cartesian", "movel") and len(all_nums) in (4, 7):
            nums, dur = all_nums[:-1], all_nums[-1]
        elif pose_type == "joint" and len(all_nums) == 7:
            nums, dur = all_nums[:6], all_nums[6]
        else:
            nums, dur = all_nums, default_duration

    if pose_type == "joint" and len(nums) == 3:
        pose_type = "cartesian"
    if pose_type == "joint" and len(nums) != 6:
        raise ValueError(f"关节目标需要 6 个数，收到 {len(nums)} 个")
    if pose_type in ("cartesian", "movel") and len(nums) not in (3, 6):
        raise ValueError(f"笛卡尔/直线目标需要 3 个数 [x,y,z] 或 6 个数 [x,y,z,r,p,y]，收到 {len(nums)} 个")
    if dur <= 0.0:
        raise ValueError(f"运动时长必须 > 0，收到 {dur}")

    return "move", (pose_type, np.asarray(nums, dtype=np.float64)), dur


def _print_help():
    print("输入格式:")
    print("  直线平移(MoveL): movel x,y,z [时长s]          例: movel 0.25,0.05,0.16 3.0（保持当前姿态）")
    print("  直线6D(MoveL):   movel x,y,z,r,p,y [时长s]    例: movel 0.25,0.0,0.16,0,1.57,0 3.0")
    print("  测地线关节(rad): q1,q2,q3,q4,q5,q6 [时长s]    例: 0.0,1.2,1.2,-1.57,0,0 3.0")
    print("  测地线坐标(m):   xyz x,y,z [时长s] / pose x,y,z,r,p,y [时长s]")
    print("  快捷命令:        home(回0位) | pos(当前位姿) | ff on/off(前馈开关) | q(退出)")


def _run_trajectory_on_handle(handle, traj, use_ff):
    times = traj["time"]
    q_arr = traj["q"]
    qd_arr = traj["qd"]
    tau_arr = traj["tau_ff"] if use_ff else np.zeros_like(q_arr)

    t0 = time.perf_counter()
    meas_q = []
    for k in range(len(times)):
        target_t = t0 + float(times[k])
        remain = target_t - time.perf_counter()
        # Windows 混合精准定时：规避 time.sleep 15.6ms 唤醒抖动
        if remain > 0.002:
            time.sleep(remain - 0.002)
        while time.perf_counter() < target_t:
            pass
        handle.move_to_joint_positions(
            positions=[*q_arr[k], 0.0],
            velocity=[*qd_arr[k], 0.0],
            torque=[*tau_arr[k], 0.0],
        )
        meas_q.append([handle.motors[i + 1].state.pos for i in range(6)])

    # 到达目标点后下发终点保持（速度 0 + 终点静态前馈力矩）
    handle.move_to_joint_positions(
        positions=[*q_arr[-1], 0.0],
        velocity=[0.0] * 7,
        torque=[*tau_arr[-1], 0.0],
    )

    meas_q = np.asarray(meas_q, dtype=np.float64)
    rmse = float(np.sqrt(np.mean((meas_q - q_arr) ** 2)))
    return meas_q[-1], rmse, meas_q


def main():
    p = argparse.ArgumentParser(
        description="ReBot DM / RS 交互式键盘测地线轨迹控制（MIT 模式 + 避奇异点）"
    )
    p.add_argument("--model", choices=list(MODELS), default="dm", help="机械臂型号：dm 或 rs")
    p.add_argument("--transport", choices=["serial", "pcan"], default=None,
                   help="通信方式（默认 dm->serial, rs->pcan）")
    p.add_argument("--channel", type=str, default=None,
                   help="通道名（默认 serial->COM16, pcan->can0）")
    p.add_argument("--baudrate", "--baud", dest="baudrate", type=int, default=DEFAULT_BAUDRATE,
                   help=f"serial 波特率（默认 {DEFAULT_BAUDRATE}）")
    p.add_argument("--config", type=str, default=None,
                   help="自定义轨迹电机配置 yaml（默认 rebotDM_traj.yaml / rebotRS_traj.yaml）")
    p.add_argument("--params", type=str, default=None,
                   help="自定义辨识参数 .npz 路径（默认自动匹配型号）")
    p.add_argument("--duration", type=float, default=3.0,
                   help="未输入时长时的默认运动时长 (s，默认 3.0)")
    p.add_argument("--dt", type=float, default=0.01, help="轨迹下发步长 (s，默认 0.01 即 100Hz)")
    p.add_argument("--knots", type=int, default=10, help="测地线内部节点数（默认 10）")
    p.add_argument(
        "--fric-scale", type=str, default="0.0",
        help="前馈摩擦补偿比例，支持单值或 6 关节逗号分隔（默认: 0.0，纯重力+惯量/科氏力前馈）",
    )
    p.add_argument(
        "--fric-v0", type=float, default=0.015,
        help="库仑摩擦前馈平滑过渡速度 v0 (rad/s，默认 0.015，便于极低速突破静摩擦)",
    )
    p.add_argument("--no-ff", action="store_true", help="启动时默认关闭动力学前馈（纯 PD）")
    p.add_argument("--dry-run", action="store_true", help="离线交互模拟（默认弹出 MuJoCo 3D 实时动画预览，不连接真机）")
    p.add_argument("--no-viewer", action="store_true", help="--dry-run 模式下关闭 MuJoCo 3D 窗口（纯终端模拟）")
    args = p.parse_args()

    fric_parts = [float(x.strip()) for x in args.fric_scale.split(",") if x.strip() != ""]
    if len(fric_parts) == 1:
        fric_scale = np.full(6, fric_parts[0], dtype=np.float64)
    elif len(fric_parts) == 6:
        fric_scale = np.asarray(fric_parts, dtype=np.float64)
    else:
        raise SystemExit(f"--fric-scale 需为 1 个或 6 个数值，收到: {args.fric_scale!r}")

    cfg = MODELS[args.model]
    cfg_path = Path(args.config) if args.config else cfg["traj_cfg"]
    dyn_model = IdentifiedDynamicsModel(
        model_name=args.model,
        params_path=args.params,
        config_path=cfg_path,
    )
    use_ff = not args.no_ff

    print("=" * 72)
    print(
        f"[交互式测地线控制] model={args.model.upper()}, cfg={cfg_path.name}, "
        f"params={dyn_model.params_path.name}, 前馈={'开' if use_ff else '关'}, "
        f"fric_scale={np.round(fric_scale, 2).tolist()}, fric_v0={args.fric_v0}"
    )
    _print_help()
    print("=" * 72)

    def interactive_loop(get_q, run_traj):
        nonlocal use_ff
        cur_q = get_q()
        p_ee = dyn_model.forward_pos(cur_q)
        sv = dyn_model.jacobian_min_sv(cur_q)
        print(
            f"当前位置: q={np.round(cur_q, 3).tolist()} | "
            f"末端={np.round(p_ee, 3).tolist()}m | σ_min={sv:.4f}"
        )

        while True:
            try:
                line = input("\n目标> ")
            except (EOFError, KeyboardInterrupt):
                print("\n[退出]")
                break

            try:
                cmd, payload, dur = _parse_command(line, args.duration)
            except Exception as exc:
                print(f"[输入格式错误] {exc}")
                continue

            if cmd == "empty":
                continue
            if cmd == "quit":
                print("[退出]")
                break
            if cmd == "ff":
                use_ff = bool(payload)
                print(f"[前馈已{'开启' if use_ff else '关闭'}]")
                continue
            if cmd == "pos":
                cur_q = get_q()
                p_ee = dyn_model.forward_pos(cur_q)
                sv = dyn_model.jacobian_min_sv(cur_q)
                print(
                    f"当前位置: q={np.round(cur_q, 3).tolist()} | "
                    f"末端={np.round(p_ee, 3).tolist()}m | σ_min={sv:.4f}"
                )
                continue

            pose_type, target_vec = payload
            cur_q = get_q()
            t_plan0 = time.perf_counter()
            if pose_type == "movel":
                traj = plan_cartesian_linear_trajectory(
                    target_pose=target_vec,
                    duration=dur,
                    model=args.model,
                    start_q=cur_q,
                    dt=args.dt,
                    fric_scale=fric_scale,
                    fric_v0=args.fric_v0,
                    dyn_model=dyn_model,
                )
                plan_ms = (time.perf_counter() - t_plan0) * 1000.0
                print(
                    f"[直线规划 MoveL] 耗时={plan_ms:.1f}ms | {len(traj['time'])}点 ({dur:.2f}s, {1.0/args.dt:.0f}Hz) | "
                    f"直线最大偏差={traj['max_pos_err_mm']:.2f}mm | "
                    f"全程最小奇异值 σ_min={traj['min_jacobian_sv']:.4f} | "
                    f"|qd|max={np.abs(traj['qd']).max():.2f}, |tau_ff|max={np.abs(traj['tau_ff']).max():.2f}Nm"
                )
            else:
                traj = plan_geodesic_trajectory(
                    target_pose=target_vec,
                    duration=dur,
                    model=args.model,
                    start_q=cur_q,
                    dt=args.dt,
                    pose_type=pose_type,
                    n_knots=args.knots,
                    fric_scale=fric_scale,
                    fric_v0=args.fric_v0,
                    dyn_model=dyn_model,
                )
                plan_ms = (time.perf_counter() - t_plan0) * 1000.0
                print(
                    f"[测地线规划] 耗时={plan_ms:.1f}ms | {len(traj['time'])}点 ({dur:.2f}s, {1.0/args.dt:.0f}Hz) | "
                    f"动能降 {traj['energy_reduction_pct']:.1f}% | "
                    f"全程最小奇异值 σ_min={traj['min_jacobian_sv']:.4f} | "
                    f"|qd|max={np.abs(traj['qd']).max():.2f}, |tau_ff|max={np.abs(traj['tau_ff']).max():.2f}Nm"
                )
            if traj["min_jacobian_sv"] < 0.02:
                print("  [提示] 目标位姿本身靠近奇异区，内部路径已自动避让")

            # 安全拦截：目标不可达、经过强奇异区或速度超限时拒绝执行，防止震荡/甩臂
            max_qd = float(np.abs(traj["qd"]).max())
            max_pos_err_mm = float(traj.get("max_pos_err_mm", 0.0))
            target_rot_err_deg = float(traj.get("target_rot_err_deg", 0.0))
            abort_reasons = []
            if max_qd > 3.5:
                abort_reasons.append(f"关节峰值速度过大 ({max_qd:.2f} > 3.50 rad/s)")
            if pose_type in ("movel", "cartesian") and max_pos_err_mm > 15.0:
                abort_reasons.append(f"目标超出工作空间/不可达 (位置偏差 {max_pos_err_mm:.1f} mm > 15 mm)")
            if pose_type == "cartesian" and target_rot_err_deg > 10.0:
                abort_reasons.append(f"目标姿态不可达 (姿态偏差 {target_rot_err_deg:.1f}° > 10°)")
            if pose_type == "movel" and traj["min_jacobian_sv"] < 0.01:
                abort_reasons.append(f"直线路径穿过奇异区 (σ_min={traj['min_jacobian_sv']:.4f} < 0.01)")
            if abort_reasons:
                print("  [安全拦截] 检测到危险或不可达轨迹，已取消执行：")
                for r in abort_reasons:
                    print(f"    - {r}")
                print("  请缩短目标距离、调整目标姿态或增大运动时长。")
                continue

            end_q, rmse, meas_q = run_traj(traj, use_ff)
            p_end = dyn_model.forward_pos(end_q)
            stride = max(1, len(meas_q) // 100)
            z_mm = np.array([dyn_model.forward_pos(meas_q[i])[2] * 1000.0 for i in range(0, len(meas_q), stride)])
            z_min, z_max = float(z_mm.min()), float(z_mm.max())
            print(
                f"[到达] q={np.round(end_q, 3).tolist()} | "
                f"末端={np.round(p_end, 3).tolist()}m | 跟踪 RMSE={rmse:.4f} rad | "
                f"实测 Z=[{z_min:.1f}, {z_max:.1f}]mm (ΔZ={z_max - z_min:.1f}mm)"
            )

    if args.dry_run:
        sim_q = np.zeros(6, dtype=np.float64)
        vis = None if args.no_viewer else _launch_dry_run_viewer(args.model, sim_q)

        def _get_sim_q():
            return sim_q.copy()

        def _run_sim(traj, ff_flag):
            nonlocal sim_q
            q_arr = traj["q"]
            times = traj["time"]
            if vis is not None:
                mujoco, mj_model, mj_data, qpos_ids, viewer = vis
                if viewer.is_running():
                    _draw_ee_trail(mujoco, viewer, dyn_model, q_arr)
                    t0 = time.perf_counter()
                    for k in range(len(times)):
                        if not viewer.is_running():
                            break
                        target_t = t0 + float(times[k])
                        remain = target_t - time.perf_counter()
                        if remain > 0.002:
                            time.sleep(remain - 0.002)
                        while time.perf_counter() < target_t:
                            pass
                        mj_data.qpos[qpos_ids] = q_arr[k]
                        mujoco.mj_forward(mj_model, mj_data)
                        viewer.sync()
            sim_q = q_arr[-1].copy()
            return sim_q.copy(), 0.0, q_arr

        try:
            interactive_loop(_get_sim_q, _run_sim)
        finally:
            if vis is not None:
                try:
                    vis[4].close()
                except Exception:
                    pass
        return

    from motorbridge import Controller
    from rebotArm_handle import reBotArm_handle

    transport = args.transport or cfg["default_transport"]
    if transport not in cfg["transports"]:
        raise SystemExit(f"错误：{args.model} 不支持通信方式 {transport}")
    channel = args.channel or DEFAULT_CHANNELS[transport]

    ctrl = (
        Controller.from_dm_serial(channel, args.baudrate)
        if transport == "serial"
        else Controller(channel)
    )
    with reBotArm_handle(
        interface=ctrl,
        arm_version=cfg["arm_version"],
        config_path=str(cfg_path),
    ) as handle:
        if not handle.is_connected:
            raise SystemExit("Controller failed to connect.")
        print(f"已连接 {cfg['arm_version']} ({transport}:{channel})，电机已使能。")

        def _get_hw_q():
            return np.array(
                [handle.motors[i + 1].state.pos for i in range(6)], dtype=np.float64
            )

        def _run_hw(traj, ff_flag):
            return _run_trajectory_on_handle(handle, traj, ff_flag)

        try:
            interactive_loop(_get_hw_q, _run_hw)
        finally:
            cur_q = _get_hw_q()
            if float(np.linalg.norm(cur_q)) > 0.03:
                print("\n[退出] 正在按 home 轨迹平滑回零（约 3.5s）...")
                try:
                    home_traj = plan_geodesic_trajectory(
                        target_pose=np.zeros(6, dtype=np.float64),
                        duration=3.5,
                        model=args.model,
                        start_q=cur_q,
                        dt=args.dt,
                        pose_type="joint",
                        n_knots=args.knots,
                        fric_scale=fric_scale,
                        fric_v0=args.fric_v0,
                        dyn_model=dyn_model,
                    )
                    _run_trajectory_on_handle(handle, home_traj, use_ff)
                except Exception as exc:
                    print(f"[警告] 平滑回零失败: {exc}")
            # 已平滑回零，直接失能并跳过 disconnect() 里急促的 return_zero_position()
            try:
                handle.ctrl.disable_all()
            finally:
                handle.is_connected = False


if __name__ == "__main__":
    main()
