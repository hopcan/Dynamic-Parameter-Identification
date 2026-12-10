"""ReBot DM / RS 实机动力学激励轨迹执行与数据采集脚本。

参考实机静态采集代码，面向动力学参数辨识的连续轨迹流式采集：
- DM（POS_VEL 模式）：按轨迹节拍直接下发目标关节角度并同步记录实测状态；
- RS（MIT 模式）：自动检查轨迹相邻两点的关节位置差 max|q[k] - q[k-1]|：
  * 若全程连续（<= --jump-thresh），无需插值，直接流式运行；
  * 若存在前后两点相差较大的跳变（> --jump-thresh），自动在该段插入五次多项式
    平滑过渡点（限速 --vmax、限加速度 --amax），防止 MIT 模式阶跃冲击。
- 采集结果直接输出标准 CSV + NPZ，可直接喂给 src/identify_dynamics.py --mode real。

示例：
    # 1. 上机前先 --dry-run 检查轨迹是否连续、是否触发 RS 插值（不连真机）
    python src/collect_hardware_dynamic.py --model rs --split train --dry-run

    # 2. DM 实机采集训练集与验证集（POS_VEL，默认 serial COM16）
    python src/collect_hardware_dynamic.py --model dm --split train --channel COM16
    python src/collect_hardware_dynamic.py --model dm --split val --channel COM16

    # 3. RS 实机采集（MIT，pcan can0；初次试跑可用 --speed 0.5 半速）
    python src/collect_hardware_dynamic.py --model rs --split train --channel can0 --speed 0.5
"""

import argparse
import csv
from pathlib import Path
import time

import numpy as np


ROOT = Path(__file__).resolve().parent.parent

MODELS = {
    "dm": {
        "arm_version": "rebotDM",
        "transports": ("serial", "pcan"),
        "default_transport": "serial",
        "auto_interp_jumps": False,   # DM 用 POS_VEL 模式，可直接跑轨迹
    },
    "rs": {
        "arm_version": "rebotRS",
        "transports": ("pcan",),
        "default_transport": "pcan",
        "auto_interp_jumps": True,    # RS 用 MIT 模式，检测到大跳变时必须插值
    },
}

DEFAULT_CHANNELS = {
    "serial": "COM16",
    "pcan": "can0",
}
DEFAULT_BAUDRATE = 921600

NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]

# RS MIT 模式跳变检测与五次多项式插值参数
DEFAULT_JUMP_THRESH = 0.08      # 相邻两点最大关节差阈值 (rad ≈ 4.6°)，超过则插值
DEFAULT_INTERP_VMAX = 0.5       # 插值段峰值速度上限 (rad/s)
DEFAULT_INTERP_AMAX = 1.0       # 插值段峰值加速度上限 (rad/s²)
DEFAULT_START_VMAX = 0.4        # 起步对齐 / 结束回零峰值速度上限 (rad/s)
DEFAULT_START_MIN_T = 2.5       # 起步对齐 / 结束回零最短过渡时长 (s)
DEFAULT_LIMIT_MARGIN = 0.0      # 硬限位检查余量 (rad)，0 允许 0 位起止点合法通过
QUINTIC_VMAX = 1.875
QUINTIC_AMAX = 5.773502691896258


def _open_controller(transport, channel, baudrate):
    from motorbridge import Controller

    if transport == "serial":
        return Controller.from_dm_serial(channel, baudrate)
    if transport == "pcan":
        return Controller(channel)
    raise ValueError(f"不支持的通信方式: {transport}")


def _current_q6(handle):
    return np.array([handle.motors[i + 1].state.pos for i in range(6)], dtype=float)


def _read_state(handle):
    q = np.array([handle.motors[i + 1].state.pos for i in range(6)], dtype=float)
    qd = np.array([handle.motors[i + 1].state.vel for i in range(6)], dtype=float)
    tau = np.array([handle.motors[i + 1].state.torq for i in range(6)], dtype=float)
    return q, qd, tau


def _send_q(handle, q6, qd6=None):
    pos = [*q6[:6], 0.0]
    vel = [*qd6[:6], 0.0] if qd6 is not None else [0.0] * 7
    handle.move_to_joint_positions(positions=pos, velocity=vel)


def load_trajectory(path):
    """读取由 dynamic_joint_generator.py 生成的轨迹文件（.csv 或 .npz）。

    返回 (times[N], q_traj[N, 6])。
    """
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"找不到轨迹文件：{path}")

    if path.suffix.lower() == ".npz":
        d = np.load(path)
        times = np.asarray(d["time"], dtype=np.float64).reshape(-1)
        key = "qpos" if "qpos" in d else "q_des"
        q = np.asarray(d[key], dtype=np.float64)
        return times, q

    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        rows = [[float(x) for x in r] for r in reader if r]

    arr = np.asarray(rows, dtype=np.float64)
    col_map = {h: i for i, h in enumerate(header)}
    t_idx = col_map.get("time", col_map.get("t"))

    q_idxs = None
    for cols in (NAMES, [f"q_{n}" for n in NAMES], [f"q{i}" for i in range(1, 7)]):
        idxs = [col_map.get(c) for c in cols]
        if all(i is not None for i in idxs):
            q_idxs = idxs
            break
    if q_idxs is None:
        raise SystemExit(f"{path} 中未找到 6 个关节角度列（joint1..6 或 q_joint1..6）")

    q = arr[:, q_idxs]
    if t_idx is not None:
        times = arr[:, t_idx] - arr[0, t_idx]
    else:
        times = np.arange(len(q), dtype=np.float64) * 0.02
    return times, q


def quintic_segment(q_start, q_end, dt, vmax, amax, min_t=0.3):
    """生成从 q_start 到 q_end 的五次多项式过渡点（不含起点、含终点）。"""
    q0 = np.asarray(q_start, dtype=np.float64)
    q1 = np.asarray(q_end, dtype=np.float64)
    dq = q1 - q0
    delta = float(np.abs(dq).max())
    if delta < 1e-9:
        return np.empty((0, 6), dtype=np.float64), np.empty((0,), dtype=np.float64)

    T = max(
        float(min_t),
        QUINTIC_VMAX * delta / max(vmax, 1e-3),
        float(np.sqrt(QUINTIC_AMAX * delta / max(amax, 1e-3))),
    )
    n_steps = max(2, int(np.ceil(T / dt)))
    s = np.arange(1, n_steps + 1, dtype=np.float64) / n_steps
    scale = 10.0 * s ** 3 - 15.0 * s ** 4 + 6.0 * s ** 5
    pts = q0[None, :] + scale[:, None] * dq[None, :]
    dts = np.full(n_steps, T / n_steps, dtype=np.float64)
    return pts, dts


def prepare_rs_trajectory(times, q, jump_thresh, vmax, amax):
    """检查轨迹相邻点是否连续；仅在 RS MIT 模式且存在大跳变时插入五次多项式过渡。

    若所有相邻点 max|q[k] - q[k-1]| <= jump_thresh，原样返回，不做多余修改。
    """
    if len(q) <= 1:
        return times, q, 0, 0.0

    diffs = np.abs(np.diff(q, axis=0)).max(axis=1)
    max_step = float(diffs.max())
    jump_indices = np.where(diffs > jump_thresh)[0]

    if jump_indices.size == 0:
        return times, q, 0, max_step

    dt_med = float(np.median(np.diff(times)))
    dt_interp = max(0.005, min(dt_med, 0.02))

    out_q = [q[0]]
    out_t = [0.0]
    t_acc = 0.0

    for k in range(len(q) - 1):
        step_dt = float(times[k + 1] - times[k])
        if diffs[k] > jump_thresh:
            pts, dts = quintic_segment(
                q[k], q[k + 1], dt=dt_interp, vmax=vmax, amax=amax
            )
            for p_i, dt_i in zip(pts, dts):
                t_acc += float(dt_i)
                out_t.append(t_acc)
                out_q.append(p_i)
        else:
            t_acc += max(step_dt, 1e-4)
            out_t.append(t_acc)
            out_q.append(q[k + 1])

    return (
        np.asarray(out_t, dtype=np.float64),
        np.vstack(out_q),
        int(jump_indices.size),
        max_step,
    )


def move_smooth_to(handle, q_start, q_end, use_interp,
                   vmax=DEFAULT_START_VMAX, amax=DEFAULT_INTERP_AMAX,
                   dt=0.02, min_t=DEFAULT_START_MIN_T):
    """起步对齐或结束回零：RS 用五次多项式插值慢移，DM 直接发送并等待到位。"""
    q0 = np.asarray(q_start, dtype=np.float64)
    q1 = np.asarray(q_end, dtype=np.float64)
    delta = float(np.abs(q1 - q0).max())
    if delta < 0.01:
        _send_q(handle, q1)
        return

    if use_interp:
        pts, dts = quintic_segment(q0, q1, dt=dt, vmax=vmax, amax=amax, min_t=min_t)
        t0 = time.perf_counter()
        t_target = 0.0
        prev_q = q0
        for p_i, dt_i in zip(pts, dts):
            qd_ff = (p_i - prev_q) / max(float(dt_i), 1e-4)
            _send_q(handle, p_i, qd_ff)
            prev_q = p_i
            t_target += float(dt_i)
            remain = (t0 + t_target) - time.perf_counter()
            if remain > 0.0:
                time.sleep(remain)
        _send_q(handle, q1, np.zeros(6))
    else:
        _send_q(handle, q1)
        t_start = time.perf_counter()
        while time.perf_counter() - t_start < max(min_t + 3.0, 6.0):
            q_now, qd_now, _ = _read_state(handle)
            if float(np.abs(q1 - q_now).max()) < 0.03 and float(np.abs(qd_now).max()) < 0.03:
                break
            _send_q(handle, q1)
            time.sleep(0.05)


def check_motor_limits(handle, q_traj, margin=DEFAULT_LIMIT_MARGIN, tol=1e-4):
    """上机执行前检查整条轨迹是否都在电机硬限位内（允许 0 位等边界点在 tol 容差内通过）。"""
    q_min = q_traj.min(axis=0)
    q_max = q_traj.max(axis=0)
    violations = []
    for i in range(6):
        lo = float(handle.motors[i + 1].pos_min) + margin
        hi = float(handle.motors[i + 1].pos_max) - margin
        if q_min[i] < lo - tol or q_max[i] > hi + tol:
            violations.append(
                f"{NAMES[i]}: 轨迹[{q_min[i]:.3f}, {q_max[i]:.3f}] "
                f"超出电机限位[{lo:.3f}, {hi:.3f}]"
            )
    if violations:
        raise SystemExit("轨迹超出电机限位，已中止执行：\n  " + "\n  ".join(violations))


def main():
    p = argparse.ArgumentParser(
        description="ReBot DM (POS_VEL) / RS (MIT) 实机动力学轨迹采集脚本"
    )
    p.add_argument(
        "--model", choices=list(MODELS), default="dm",
        help="机械臂型号：dm（POS_VEL，默认）或 rs（MIT，遇大跳变自动插值）",
    )
    p.add_argument(
        "--split", choices=["train", "val"], default="train",
        help="默认读取的轨迹分片：train（训练集）或 val（验证集）（默认: train）",
    )
    p.add_argument(
        "--traj", type=str, default=None,
        help="自定义输入轨迹 CSV/NPZ 路径（默认: result/generate_traj/<model>_<split>_traj.csv）",
    )
    p.add_argument(
        "--out", type=str, default=None,
        help="自定义输出 CSV 路径（默认: result/hardware_<model>/<model>_<split>_real_records.csv）",
    )
    p.add_argument(
        "--transport", choices=["serial", "pcan"], default=None,
        help="通信方式：dm 支持 serial/pcan（默认 serial），rs 仅支持 pcan",
    )
    p.add_argument(
        "--channel", type=str, default=None,
        help="通道名（默认 serial->COM16，pcan->can0）",
    )
    p.add_argument(
        "--baudrate", "--baud", dest="baudrate", type=int, default=DEFAULT_BAUDRATE,
        help=f"serial 波特率（默认 {DEFAULT_BAUDRATE}，仅 serial 生效）",
    )
    p.add_argument(
        "--speed", type=float, default=1.0,
        help="轨迹执行倍速（默认 1.0 原速；初次上机建议 0.5 慢速试跑）",
    )
    p.add_argument(
        "--jump-thresh", type=float, default=DEFAULT_JUMP_THRESH,
        help=f"RS MIT 模式相邻点跳变判定阈值 (rad，默认 {DEFAULT_JUMP_THRESH})，超过才插值",
    )
    p.add_argument(
        "--vmax", type=float, default=DEFAULT_INTERP_VMAX,
        help=f"RS 插值段峰值速度上限 (rad/s，默认 {DEFAULT_INTERP_VMAX})",
    )
    p.add_argument(
        "--amax", type=float, default=DEFAULT_INTERP_AMAX,
        help=f"RS 插值段峰值加速度上限 (rad/s²，默认 {DEFAULT_INTERP_AMAX})",
    )
    p.add_argument(
        "--send-vel-ff", action="store_true",
        help="RS MIT 模式流式下发时同时发送由轨迹差分算出的期望速度前馈（默认仅发位置）",
    )
    p.add_argument(
        "--no-return-home", action="store_true",
        help="采集结束后不自动回 0 位",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="仅离线检查轨迹连续性与插值情况，不连接真机",
    )
    args = p.parse_args()

    if args.speed <= 0:
        raise SystemExit("--speed 必须 > 0")

    cfg = MODELS[args.model]
    is_rs = cfg["auto_interp_jumps"]
    transport = args.transport or cfg["default_transport"]
    if transport not in cfg["transports"]:
        raise SystemExit(
            f"错误：--model {args.model} 只支持 {cfg['transports']}，不支持 {transport}"
        )
    channel = args.channel or DEFAULT_CHANNELS[transport]

    traj_path = (
        Path(args.traj)
        if args.traj
        else (ROOT / "result" / "generate_traj" / f"{args.model}_{args.split}_traj.csv")
    )
    out_csv = (
        Path(args.out)
        if args.out
        else (ROOT / "result" / f"hardware_{args.model}" / f"{args.model}_{args.split}_real_records.csv")
    )
    out_npz = out_csv.with_suffix(".npz")

    # 1. 读取轨迹并按倍速缩放时间轴
    times, q_traj = load_trajectory(traj_path)
    times = times / args.speed
    n_orig = len(q_traj)

    # 2. RS (MIT) 连续性检查：前后差大才插值，连续则原样运行；DM (POS_VEL) 直接跑轨迹
    if is_rs:
        times, q_traj, n_jumps, max_step = prepare_rs_trajectory(
            times, q_traj,
            jump_thresh=args.jump_thresh,
            vmax=args.vmax,
            amax=args.amax,
        )
        if n_jumps == 0:
            print(
                f"[RS MIT 检查] 轨迹全程连续 (max Δq={max_step:.4f} rad <= "
                f"{args.jump_thresh:.3f} rad)，无需插值，直接运行 ({n_orig} 点)"
            )
        else:
            print(
                f"[RS MIT 检查] 检测到 {n_jumps} 处相邻大跳变 "
                f"(max Δq={max_step:.4f} rad > {args.jump_thresh:.3f} rad)，"
                f"已自动五次多项式插值展开 ({n_orig} -> {len(q_traj)} 点)"
            )
    else:
        max_step = float(np.abs(np.diff(q_traj, axis=0)).max()) if len(q_traj) > 1 else 0.0
        print(
            f"[DM POS_VEL] 直接执行轨迹 ({n_orig} 点, 时长 {times[-1]:.2f}s, "
            f"max Δq={max_step:.4f} rad)"
        )

    # 预计算轨迹期望速度（仅在 RS --send-vel-ff 时使用）
    qd_traj = np.gradient(q_traj, times, axis=0, edge_order=2) if len(q_traj) > 2 else np.zeros_like(q_traj)

    print(
        f"[配置] model={args.model} ({cfg['arm_version']}), split={args.split}, "
        f"transport={transport}, channel={channel}, speed={args.speed:.2f}x"
    )
    print(f"       traj={traj_path}")
    print(f"       out ={out_csv}")

    if args.dry_run:
        print(
            f"[dry-run 完成] 总点数={len(q_traj)}, 总时长={times[-1]:.2f}s, "
            f"起点={np.round(q_traj[0], 3).tolist()}, 终点={np.round(q_traj[-1], 3).tolist()}"
        )
        return

    from rebotArm_handle import reBotArm_handle

    ctrl = _open_controller(transport, channel, args.baudrate)
    with reBotArm_handle(interface=ctrl, arm_version=cfg["arm_version"]) as handle:
        if not handle.is_connected:
            raise SystemExit("Controller failed to connect.")

        for motor_can_id in range(1, 8):
            m = handle.motors[motor_can_id]
            print(f"  Motor {motor_can_id}: id={m.motor_id}, mode={m.use_mode}")
        print("Controller is connected and ready.")

        # 上机前做一次电机硬限位检查
        check_motor_limits(handle, q_traj)

        # 起步前从当前物理位置平稳对齐到轨迹第 0 点（避免上电不在 0 位时突跳）
        cur_q = _current_q6(handle)
        start_gap = float(np.abs(q_traj[0] - cur_q).max())
        if start_gap > 0.02:
            print(f"[起步对齐] 当前位姿距轨迹起点差 {start_gap:.3f} rad，平稳过渡中...")
            move_smooth_to(handle, cur_q, q_traj[0], use_interp=is_rs)
            time.sleep(0.3)

        out_csv.parent.mkdir(parents=True, exist_ok=True)
        header = (
            ["time"]
            + [f"q_{n}" for n in NAMES]
            + [f"qd_{n}" for n in NAMES]
            + [f"tau_{n}" for n in NAMES]
            + [f"q_des_{n}" for n in NAMES]
        )

        rec_t, rec_q, rec_qd, rec_tau, rec_qdes = [], [], [], [], []
        t0 = time.perf_counter()

        try:
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(header)

                for k in range(len(q_traj)):
                    # 按轨迹节拍等待到目标发送时刻
                    remain = (t0 + float(times[k])) - time.perf_counter()
                    if remain > 0.0:
                        time.sleep(remain)

                    q_cmd = q_traj[k]
                    qd_cmd = qd_traj[k] if (is_rs and args.send_vel_ff) else None
                    _send_q(handle, q_cmd, qd_cmd)

                    t_now = time.perf_counter() - t0
                    q_meas, qd_meas, tau_meas = _read_state(handle)

                    rec_t.append(t_now)
                    rec_q.append(q_meas)
                    rec_qd.append(qd_meas)
                    rec_tau.append(tau_meas)
                    rec_qdes.append(q_cmd.copy())

                    writer.writerow([
                        f"{t_now:.6f}",
                        *q_meas, *qd_meas, *tau_meas, *q_cmd,
                    ])

                    if (k + 1) % 250 == 0 or k == len(q_traj) - 1:
                        f.flush()
                        err_max = float(np.abs(q_cmd - q_meas).max())
                        print(
                            f"  [{k + 1:4d}/{len(q_traj)}] t={t_now:6.2f}s "
                            f"|err|max={err_max:.3f} rad "
                            f"|qd|max={np.abs(qd_meas).max():.2f} "
                            f"|tau|max={np.abs(tau_meas).max():.2f} Nm"
                        )
        except KeyboardInterrupt:
            print("\n[采集] 收到 Ctrl+C，提前保存已采集数据并准备回零...")
        finally:
            if not args.no_return_home:
                try:
                    print("[收尾] 平稳回 0 位...")
                    move_smooth_to(
                        handle, _current_q6(handle), np.zeros(6),
                        use_interp=is_rs,
                    )
                except KeyboardInterrupt:
                    pass

        if rec_t:
            t_arr = np.asarray(rec_t, dtype=np.float64)
            q_arr = np.stack(rec_q)
            qd_arr = np.stack(rec_qd)
            tau_arr = np.stack(rec_tau)
            qdes_arr = np.stack(rec_qdes)
            np.savez(
                out_npz,
                time=t_arr,
                qpos=q_arr,
                qvel=qd_arr,
                tau=tau_arr,
                q_des=qdes_arr,
                names=np.array(NAMES),
                model=np.array(args.model),
                split=np.array(args.split),
            )
            track_rmse = float(np.sqrt(np.mean((q_arr - qdes_arr) ** 2)))
            print("-" * 64)
            print(
                f"[采集完成] 共 {len(t_arr)} 帧, 实际时长 {t_arr[-1]:.2f}s, "
                f"跟踪 RMSE={track_rmse:.4f} rad"
            )
            print(f"  CSV: {out_csv}")
            print(f"  NPZ: {out_npz}")
        print("finish")


if __name__ == "__main__":
    main()
