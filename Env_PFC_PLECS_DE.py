import numpy as np
import gymnasium as gym
from typing import Dict, Optional, Any
from PLECS_Simulator import PlecsSimulator

class Scale:
    def __init__(self, low: float, high: float):
        self.low = low
        self.high = high
        self.span = high - low

    def forward(self, x: float) -> float:
        return 2.0 * (x - self.low) / self.span - 1.0

    def invert(self, y: float) -> float:
        return 0.5 * (y + 1.0) * self.span + self.low

class PlecsParamTuning(gym.Env):
    def __init__(self, env_context: Dict):
        super().__init__()
        # PFC运行工况
        self.Pout = env_context.get("Pout", 6600)
        self.Vout = env_context.get("Vout", 400)

        # 参数区间
        self.PI_Kp = env_context.get("PI_Kp", [0.1, 10])
        self.PI_Ki = env_context.get("PI_Ki", [0.1, 800])
        self.PR_Kp = env_context.get("PR_Kp", [0.001, 1])
        self.PR_Kr1 = env_context.get("PR_Kr1", [0.001, 0.1])
        self.PR_Kr3 = env_context.get("PR_Kr3", [0.001, 0.1])
        self.PR_Kr5 = env_context.get("PR_Kr5", [0.001, 0.1])
        self.PR_Kr7 = env_context.get("PR_Kr7", [0.001, 0.1])

        self.PF_range = env_context.get("PF_range", [0.9, 1.0])
        self.THD_range = env_context.get("THD_range", [0.0, 0.1])
        self.Vpp_range = env_context.get("Vpp_range", [0.0, 50])
        self.Vavg_range = env_context.get("Vavg_range", [380.0, 420.0])
        self.Overshoot_range = env_context.get("Overshoot_range", [0.0, 40.0])
        self.SettleTime_range = env_context.get("SettleTime_range", [0.0, 0.02])

        self.max_steps = env_context.get("max_steps", 1)

        self.scale = {
            "PR_Kp": Scale(*self.PR_Kp),
            "PI_Kp": Scale(*self.PI_Kp),
            "PI_Ki": Scale(*self.PI_Ki),
            "PR_Kr1": Scale(*self.PR_Kr1),
            "PR_Kr3": Scale(*self.PR_Kr3),
            "PR_Kr5": Scale(*self.PR_Kr5),
            "PR_Kr7": Scale(*self.PR_Kr7),
            "PF": Scale(*self.PF_range),
            "THD": Scale(*self.THD_range),
            "Vpp": Scale(*self.Vpp_range),
            "Vavg": Scale(*self.Vavg_range),
            "Overshoot": Scale(*self.Overshoot_range),
            "SettleTime": Scale(*self.SettleTime_range),
        }

        self.param_names = ["PI_Kp", "PI_Ki", "PR_Kp", "PR_Kr1", "PR_Kr3", "PR_Kr5", "PR_Kr7"]
        self.fixed_params = {
            "Pout": self.Pout,
            "Vout": self.Vout,
            # "PR_Kr3": self.PR_Kr3[0.5],
            # "PR_Kr5": self.PR_Kr5[0.5],
            # "PR_Kr7": self.PR_Kr7[0.5]
        }

        self.state_names = ["PF", "THD", "Vpp", "Vavg", "Overshoot", "SettleTime"]

        self.action_space = gym.spaces.Box(-1.0, 1.0, (len(self.param_names),), np.float32)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (len(self.state_names) + len(self.param_names),), np.float32)

        self.simulator = PlecsSimulator(
            model_path=env_context.get("model_path"),
            rpc_addr=env_context.get("rpc_addr", "http://localhost:1080/RPC2"),
            print_flag=False
        )
        self.current_step = 0

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        super().reset(seed=seed)
        self.current_step = 0
        self._reset_design()
        return self._get_state(), {}

    def step(self, action):
        self.current_step += 1
        action = np.asarray(action, dtype=np.float32)
        self.last_action = np.clip(action, -1.0, 1.0)

        # 构造完整参数集
        self.params = {k: 0.5 * (self.last_action[i] + 1) * (getattr(self, k)[1] - getattr(self, k)[0]) + getattr(self, k)[0] for i, k in enumerate(self.param_names)}
        self.params.update(self.fixed_params)

        state_values = self.simulator.run_simulation(self.params)
        state_values = np.nan_to_num(state_values, nan=0.0, posinf=0.0, neginf=0.0)

        if state_values is None:
            state_values = [0] * len(self.state_names)

        PF, THD, Vpp, Vavg, Overshoot, SettleTime = state_values

        def gaussian_reward(x, mu, sigma):
            return np.exp(-((x - mu) ** 2) / (2 * sigma ** 2))

        r_pf = np.clip((PF - self.PF_range[0]) / (self.PF_range[1] - self.PF_range[0]), 0, 1)
        r_thd = 1.0 - np.clip((THD - self.THD_range[0]) / (self.THD_range[1] - self.THD_range[0]), 0, 1)
        r_vpp = 1.0 - np.clip((Vpp - self.Vpp_range[0]) / (self.Vpp_range[1] - self.Vpp_range[0]), 0, 1)
        r_vavg = gaussian_reward(Vavg, self.Vout, 2)
        r_overshoot = 1.0 - np.clip(Overshoot / self.Overshoot_range[1], 0, 1)
        r_settle = 1.0 - np.clip(SettleTime / self.SettleTime_range[1], 0, 1)

        reward_raw = 0.3 * r_pf + 0.3 * r_thd + 0.1 * r_vpp + 0.1 * r_vavg + 0.1 * r_overshoot + 0.1 * r_settle
        reward = reward_raw * 2.0 - 1.0


        terminated = False
        truncated = self.current_step >= self.max_steps

        info = {
            "reward": reward,

            # -------- 控制参数（flatten） ---------
            **self.params,  # 直接展开字典

            # -------- 测量指标（真实值） ----------
            "PF": PF,
            "THD": THD,
            "Vpp": Vpp,
            "Vavg": Vavg,
            "Overshoot": Overshoot,
            "SettleTime": SettleTime,

            "PF_score": r_pf,
            "THD_score": r_thd,
            "Vpp_score": r_vpp,
            "Vavg_score": r_vavg,
            "Overshoot_score": r_overshoot,
            "SettleTime_score": r_settle,
        }

        state = self._get_state(state_values)
        return state, reward, terminated, truncated, info

    def _reset_design(self):
        self.params = {k: np.mean(getattr(self, k)) for k in self.param_names}
        self.params.update(self.fixed_params)
        self.last_action = np.zeros(len(self.param_names), dtype=np.float32)
        # self.last_state_values = self.simulator.run_simulation(self.params)
        # if self.last_state_values is None:
        self.last_state_values = [0] * len(self.state_names)

    def _get_state(self, state_values=None):
        if state_values is None:
            state_values = self.last_state_values
        state_norm = [self.scale[n].forward(float(v)) for n, v in zip(self.state_names, state_values)]
        params_norm = [self.scale[n].forward(self.params[n]) for n in self.param_names]
        return np.clip(np.array(state_norm + params_norm, dtype=np.float32), -1.0, 1.0)

if __name__ == "__main__":
    np.random.seed(42)
    env = PlecsParamTuning({
        "model_path": r"D:\2025\PFC\PLECS\PFC-C-Eval.plecs",
        "rpc_addr": "http://localhost:1080/RPC2",
        "max_steps": 1,
        "Pout": 6600,
        "Vout": 470,
    })

    obs, info = env.reset(seed=42)
    print("------ Step 0 (Reset) ------")
    print(f"State: {obs}\nInfo: {info}\n")


    action = [-0.261075962, 0.17689983, -0.943846304, 0, 0, 0, 0]
    # action = [-0.371225983, -0.0791163, -0.934603751, 0, 0, 0, 0]
    obs, reward, terminated, truncated, info = env.step(action)
    print("------ Step 1  ------")
    print(f"Action: {action}")
    print(f"Normalized State: {obs}")
    print(f"Reward: {reward:.4f}")
    print(f"info: {info}")


