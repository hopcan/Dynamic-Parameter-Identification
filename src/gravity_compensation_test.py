"""ReBot DM / RS 实机重力补偿 / 零力拖动测试脚本（使用辨识后的动力学参数）。

加载 config/rebotDM_gravity.yaml 或 config/rebotRS_gravity.yaml（MIT 模式，kp=0, kd=0），
实时读取关节角度 q，通过 Pinocchio 结合辨识得到的最小惯性参数 β_base 计算纯重力补偿力矩：
    τ_g(q) = Y(q, 0, 0)[:, base_cols] @ β_base
并下发给电机实现悬停与零力拖动，用于直观验证动力学辨识结果的准确性。

安全设计：
- 启动时默认在 --ramp-time 秒内将补偿力矩从 0 平缓线性拉升至 100%，避免上电瞬间突跳；
- 内置各关节力矩硬限幅；
- 默认仅下发纯重力补偿（--fc-scale 0.0），确认悬停稳定后可按需微调 --fc-scale 0.3~0.5
  加入部分库仑摩擦补偿以获得更轻盈的拖动体验；
- 按 Ctrl+C 退出时先平缓降力矩，退出前请扶好机械臂。
"""
import argparse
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
        "gravity_cfg": ROOT / "config" / "rebotDM_gravity.yaml",
        "params": ROOT / "result" / "ident_dm_real" / "dm_real_identified_params.npz",
        "transports": ("serial", "pcan"),
        "default_transport": "serial",
        "tau_limit": np.array([15.0, 15.0, 15.0, 5.0, 5.0, 5.0], dtype=np.float64),
    },
    "rs": {
        "arm_version": "rebotRS",
        "urdf": ROOT / "reBot-B601-RS_fixend" / "urdf" / "ReBot_Arm_RS_sim.urdf",
        "gravity_cfg": ROOT / "config" / "rebotRS_gravity.yaml",
        "params": ROOT / "result" / "ident_rs_real" / "rs_real_identified_params.npz",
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


def _open_controller(transport, channel, baudrate):
    from motorbridge import Controller

    if transport == "serial":
        return Controller.from_dm_serial(channel, baudrate)
    if transport == "pcan":
        return Controller(channel)
    raise ValueError(f"不支持的通信方式: {transport}")


class IdentifiedGravityModel:
    """基于辨识参数（支持单阶段与两阶段 .npz）的实时重力补偿模型。

    URDF 仅用于提供运动学结构以计算回归矩阵 Y(q, 0, 0)，不使用 URDF 中的 CAD 惯性参数。
    - 两阶段 .npz（two_stage=True）：使用内嵌的静力学重力参数（static_idx_g / static_pi_g / static_offset）
      计算重力，并可叠加动力学阶段辨识的非负库仑摩擦 fc；
    - 单阶段 .npz（two_stage=False）：使用 Y(q, 0, 0)[:, base_cols] @ beta_inertial 计算重力。
    """

    def __init__(self, urdf_path, params_npz_path):
        self.pin_model = pin.buildModelFromUrdf(str(urdf_path))
        self.pin_data = self.pin_model.createData()
        self.nv = self.pin_model.nv
        self.zeros = np.zeros(self.nv, dtype=np.float64)
        self.static_cols = [10 * i + j for i in range(self.nv) for j in range(4)]

        p = Path(params_npz_path)
        if not p.exists():
            raise SystemExit(
                f"找不到辨识参数文件：{p}\n"
                "请先运行 identify_dynamics.py 生成辨识参数，或传 --params 指定路径"
            )
        d = np.load(p, allow_pickle=True)
        self.two_stage = bool(d["two_stage"]) if "two_stage" in d else False
        self.base_cols = np.asarray(d["base_cols"], dtype=int)
        self.beta_inertial = np.asarray(d["beta_inertial"], dtype=np.float64)
        self.fc = np.asarray(d["fc"], dtype=np.float64) if "fc" in d else np.zeros(self.nv)
        self.fv = np.asarray(d["fv"], dtype=np.float64) if "fv" in d else np.zeros(self.nv)
        self.bias = np.asarray(d["bias"], dtype=np.float64) if "bias" in d else np.zeros(self.nv)
        self.has_bias = bool(d["include_bias"]) if "include_bias" in d else False

        if self.two_stage:
            self.static_idx_g = np.asarray(d["static_idx_g"], dtype=int).reshape(-1)
            self.static_pi_g = np.asarray(d["static_pi_g"], dtype=np.float64).reshape(-1)
            self.static_has_offset = bool(d["static_has_offset"]) if "static_has_offset" in d else False
            self.static_offset = (
                np.asarray(d["static_offset"], dtype=np.float64).reshape(-1)
                if "static_offset" in d else np.zeros(self.nv, dtype=np.float64)
            )
            self.has_bias = self.has_bias or self.static_has_offset

    def gravity_torque(self, q6):
        """基于辨识参数计算纯重力补偿力矩 τ_g(q)（Nm，不含常值偏置）。"""
        Y = pin.computeJointTorqueRegressor(
            self.pin_model, self.pin_data, q6, self.zeros, self.zeros
        )
        if self.two_stage:
            Yg = Y[:, self.static_cols]
            return Yg[:, self.static_idx_g] @ self.static_pi_g
        return Y[:, self.base_cols] @ self.beta_inertial

    def compute_ff_torque(self, q6, qd6, scale=1.0, fc_scale=0.0,
                          fc_v0=0.10, use_bias=False, soft_kd=0.0):
        """计算总前馈补偿力矩 = scale * τ_g(q) + 可选摩擦补偿 + 可选偏置 - 软阻尼。"""
        tau = scale * self.gravity_torque(q6)
        if use_bias:
            if self.two_stage and self.static_has_offset:
                tau = tau + scale * self.static_offset
            tau = tau + self.bias
        if fc_scale > 0.0:
            # 仅补偿正向库仑摩擦的一定比例，防止低速自激抖动
            fc_pos = np.maximum(self.fc, 0.0)
            tau = tau + fc_scale * fc_pos * np.tanh(qd6 / max(fc_v0, 1e-3))
        if soft_kd > 0.0:
            tau = tau - soft_kd * qd6
        return tau


def main():
    p = argparse.ArgumentParser(
        description="ReBot DM / RS 辨识参数重力补偿 / 零力拖动测试脚本（MIT kp=0, kd=0）"
    )
    p.add_argument(
        "--model", choices=list(MODELS), default="dm",
        help="机械臂型号：dm（默认）或 rs",
    )
    p.add_argument(
        "--params", type=str, default=None,
        help="辨识参数 .npz 路径（默认: result/ident_<model>_real/<model>_real_identified_params.npz）",
    )
    p.add_argument(
        "--config", type=str, default=None,
        help="重力补偿电机配置 yaml（默认: config/rebotDM_gravity.yaml 或 rebotRS_gravity.yaml）",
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
        "--freq", type=float, default=100.0,
        help="控制循环频率 (Hz，默认 100.0)",
    )
    p.add_argument(
        "--scale", type=float, default=1.0,
        help="重力补偿缩放系数（默认 1.0；若略微上飘可调 0.92~0.98）",
    )
    p.add_argument(
        "--fc-scale", type=float, default=0.0,
        help="库仑摩擦补偿比例（默认 0.0 关闭；确认悬停稳后可试 0.3~0.5 让拖动更轻盈）",
    )
    p.add_argument(
        "--fc-v0", type=float, default=0.10,
        help="库仑摩擦平滑过渡速度阈值 (rad/s，默认 0.10，越大低速越稳)",
    )
    p.add_argument(
        "--no-bias", action="store_true",
        help="强制不叠加辨识出的常值力矩偏置 bias（默认自动与 .npz 辨识配置保持一致）",
    )
    p.add_argument(
        "--soft-kd", type=float, default=0.0,
        help="可选软件阻尼系数 (Nm·s/rad，默认 0.0；若感觉太滑可给 0.05~0.15)",
    )
    p.add_argument(
        "--ramp-time", type=float, default=1.0,
        help="启动时力矩从 0 平缓拉升至 100%% 的时长 (s，默认 1.0)",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="离线测试辨识参数重力补偿力矩输出，不连接真机",
    )
    args = p.parse_args()

    cfg = MODELS[args.model]
    transport = args.transport or cfg["default_transport"]
    if transport not in cfg["transports"]:
        raise SystemExit(
            f"错误：--model {args.model} 只支持 {cfg['transports']}，不支持 {transport}"
        )
    channel = args.channel or DEFAULT_CHANNELS[transport]
    gravity_cfg = Path(args.config) if args.config else cfg["gravity_cfg"]
    params_path = Path(args.params) if args.params else cfg["params"]
    tau_limit = cfg["tau_limit"]

    grav_model = IdentifiedGravityModel(
        urdf_path=cfg["urdf"],
        params_npz_path=params_path,
    )

    use_bias = grav_model.has_bias and (not args.no_bias)
    arch_str = "两阶段（静力学重力 + 动力学摩擦）" if grav_model.two_stage else "单阶段（联合辨识）"
    print(
        f"[重力补偿] model={args.model.upper()} ({cfg['arm_version']}), "
        f"架构={arch_str}, params={params_path}"
    )
    print(
        f"           cfg={gravity_cfg}, scale={args.scale:.2f}, "
        f"fc_scale={args.fc_scale:.2f}, use_bias={use_bias}, "
        f"soft_kd={args.soft_kd:.2f}, freq={args.freq:.0f}Hz"
    )

    if args.dry_run:
        test_poses = (
            [
                ("零位", np.zeros(6)),
                ("中位悬停", np.array([0.0, -1.0, -1.0, 0.0, 0.0, 0.0])),
                ("前伸姿态", np.array([0.0, -1.5, -0.8, -0.5, 0.0, 0.0])),
            ]
            if args.model == "dm"
            else [
                ("零位", np.zeros(6)),
                ("中位悬停", np.array([0.0, 1.0, 1.0, 0.0, 0.0, 0.0])),
                ("前伸姿态", np.array([0.0, 1.5, 0.8, 0.5, 0.0, 0.0])),
            ]
        )
        print("-" * 72)
        for label, q_test in test_poses:
            tau_id = grav_model.compute_ff_torque(
                q_test, np.zeros(6),
                scale=args.scale, fc_scale=args.fc_scale,
                fc_v0=args.fc_v0, use_bias=use_bias, soft_kd=args.soft_kd,
            )
            print(f"  [{label}] q = {np.round(q_test, 2).tolist()}")
            print(f"    辨识补偿力矩 (Nm): {np.round(tau_id, 3).tolist()}")
        print("[dry-run 完成]")
        return

    from rebotArm_handle import reBotArm_handle

    dt = 1.0 / max(args.freq, 1.0)
    ctrl = _open_controller(transport, channel, args.baudrate)
    with reBotArm_handle(
        interface=ctrl,
        arm_version=cfg["arm_version"],
        config_path=str(gravity_cfg),
    ) as handle:
        if not handle.is_connected:
            raise SystemExit("Controller failed to connect.")

        for motor_can_id in range(1, 8):
            m = handle.motors[motor_can_id]
            print(
                f"  Motor {motor_can_id}: mode={m.use_mode}, "
                f"kp={m.mit_cfg['kp']}, kd={m.mit_cfg['kd']}"
            )
            if motor_can_id <= 6 and m.use_mode != "MIT":
                raise SystemExit(
                    f"安全中止：Motor {motor_can_id} 不是 MIT 模式，"
                    f"请检查 {gravity_cfg}"
                )

        print("重力补偿 / 零力拖动已启动（按 Ctrl+C 退出，退出前请扶好机械臂）...")
        t_start = time.perf_counter()
        last_print = 0.0
        tau_last = np.zeros(6, dtype=np.float64)

        try:
            while True:
                loop_t0 = time.perf_counter()
                elapsed = loop_t0 - t_start
                ramp = (
                    min(1.0, elapsed / args.ramp_time)
                    if args.ramp_time > 0.0 else 1.0
                )

                q_now = np.array(
                    [handle.motors[i + 1].state.pos for i in range(6)], dtype=np.float64
                )
                qd_now = np.array(
                    [handle.motors[i + 1].state.vel for i in range(6)], dtype=np.float64
                )
                tau_meas = np.array(
                    [handle.motors[i + 1].state.torq for i in range(6)], dtype=np.float64
                )

                tau_ff = grav_model.compute_ff_torque(
                    q_now, qd_now,
                    scale=args.scale,
                    fc_scale=args.fc_scale,
                    fc_v0=args.fc_v0,
                    use_bias=use_bias,
                    soft_kd=args.soft_kd,
                )
                tau_cmd = np.clip(ramp * tau_ff, -tau_limit, tau_limit)
                tau_last = tau_cmd

                handle.move_to_joint_positions(
                    positions=[*q_now, 0.0],
                    velocity=[0.0] * 7,
                    torque=[*tau_cmd, 0.0],
                )

                if loop_t0 - last_print >= 0.5:
                    last_print = loop_t0
                    print(
                        f"t={elapsed:6.1f}s | q={np.round(q_now, 2).tolist()} | "
                        f"tau_cmd={np.round(tau_cmd, 2).tolist()} | "
                        f"tau_meas={np.round(tau_meas, 2).tolist()}"
                    )

                sleep_dt = dt - (time.perf_counter() - loop_t0)
                if sleep_dt > 0.0:
                    time.sleep(sleep_dt)

        except KeyboardInterrupt:
            print("\n[退出] 收到 Ctrl+C，正在平滑回零（约 3.5s，类似 home）...")
            q_start = np.array(
                [handle.motors[i + 1].state.pos for i in range(6)], dtype=np.float64
            )
            if float(np.linalg.norm(q_start)) > 0.03:
                # 临时提高到柔和安全的 MIT 刚度以平稳拖回 0 位（避免 kp=0/2 拖不动，也避免硬跳）
                home_kp = [15.0, 20.0, 20.0, 10.0, 8.0, 5.0]
                home_kd = [2.0, 2.0, 2.0, 1.0, 0.8, 0.5]
                for i in range(6):
                    m = handle.motors[i + 1]
                    if float(m.mit_cfg["kp"]) < home_kp[i]:
                        m.mit_cfg["kp"] = home_kp[i]
                        m.mit_cfg["kd"] = home_kd[i]
                home_dur = 3.5
                home_dt = 0.01
                n_steps = int(round(home_dur / home_dt))
                t_home0 = time.perf_counter()
                for k in range(n_steps + 1):
                    target_t = t_home0 + k * home_dt
                    remain = target_t - time.perf_counter()
                    if remain > 0.002:
                        time.sleep(remain - 0.002)
                    while time.perf_counter() < target_t:
                        pass
                    tau_n = k / float(n_steps)
                    s = 10.0 * tau_n ** 3 - 15.0 * tau_n ** 4 + 6.0 * tau_n ** 5
                    sd = (30.0 * tau_n ** 2 - 60.0 * tau_n ** 3 + 30.0 * tau_n ** 4) / home_dur
                    q_des = (1.0 - s) * q_start
                    qd_des = -sd * q_start
                    tau_g = grav_model.compute_ff_torque(
                        q_des, qd_des,
                        scale=args.scale, fc_scale=0.0,
                        fc_v0=args.fc_v0, use_bias=use_bias, soft_kd=0.0,
                    )
                    tau_cmd = np.clip(tau_g, -tau_limit, tau_limit)
                    handle.move_to_joint_positions(
                        positions=[*q_des, 0.0],
                        velocity=[*qd_des, 0.0],
                        torque=[*tau_cmd, 0.0],
                    )
            # 已平滑回到 0 位，直接失能并跳过 disconnect() 里急促的 return_zero_position()
            try:
                handle.ctrl.disable_all()
            finally:
                handle.is_connected = False
        print("finish")


if __name__ == "__main__":
    main()
