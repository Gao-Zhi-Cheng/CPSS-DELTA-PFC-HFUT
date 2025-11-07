import xmlrpc.client
import os
import pandas as pd
import time
import numpy as np

class PlecsSimulator:
    def __init__(self, model_path, rpc_addr, print_flag=True):
        import xmlrpc.client, os
        self.model_path = model_path  # 绝对路径
        self.ModelName = os.path.splitext(os.path.basename(model_path))[0]
        self.print_flag = print_flag
        self.server = xmlrpc.client.Server(rpc_addr)
        try:
            self.server.plecs.load(self.model_path)
        except xmlrpc.client.Fault as e:
            if "already loaded" in str(e):
                if self.print_flag:
                    print(f"Model '{self.model_path}' already loaded, skipping reload.")
            else:
                raise

    _FALLBACK = [0.0, 1.0, 1000.0, 1000.0, 1000.0, 0.2]

    def run_simulation(self, params: dict) -> list:
        opts = {
            'SolverOpts': {
                'TimeSpan': 0.5,
                'OutputTimes': [0.5],
                'OutputTimesOption': 'specified',
                # 例如可加 RefineFactor 提高稳健性：
                # 'RefineFactor': 16
            },
            'ModelVars': {
                'Pout': np.round(params['Pout'], 3),
                'Vout_ref': np.round(params['Vout'], 3),
                'F_control': 50e3,
                'PI_kp': np.round(params['PI_Kp'], 3),
                'PI_ki': np.round(params['PI_Ki'], 3),
                'PR_kp': np.round(params['PR_Kp'], 3),
                'PR_kr1': np.round(params['PR_Kr1'], 3),
                'PR_kr3': np.round(params['PR_Kr3'], 3),
                'PR_kr5': np.round(params['PR_Kr5'], 3),
                'PR_kr7': np.round(params['PR_Kr7'], 3),
            }
        }

        opts = self._to_builtin(opts)  # NumPy → Python 内建

        # ---------- 1. 运行仿真，捕获 Fault ----------
        try:
            result_raw = self.server.plecs.simulate(self.ModelName, opts)
        except xmlrpc.client.Fault as e:
            if self.print_flag:
                print("[PLECS Fault] 直接返回兜底数据:", e)
            return self._FALLBACK.copy()

        # ---------- 2. 检查返回结构 ----------
        if 'Values' not in result_raw or not result_raw['Values']:
            if self.print_flag:
                print("仿真无有效 outport 输出，返回兜底数据！")
            return self._FALLBACK.copy()

        # ---------- 3. 正常解析 ----------
        try:
            data = [v[0] for v in result_raw['Values']]
            # 若不足 6 个端口，用兜底值补齐
            if len(data) < 6:
                data += self._FALLBACK[len(data):]
            return data[:6]
        except Exception as e:
            if self.print_flag:
                print(f"解析 Values 数据异常: {e}\n返回兜底数据！")
            return self._FALLBACK.copy()

    @staticmethod
    def _to_builtin(obj):
        """递归地把 NumPy 标量 / 数组化成 Python 内建类型"""
        import collections.abc
        if isinstance(obj, np.generic):          # float32/64、int32/64 ...
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, collections.abc.Mapping):
            return {k: PlecsSimulator._to_builtin(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [PlecsSimulator._to_builtin(v) for v in obj]
        return obj

if __name__ == "__main__":
    # 仿真模型路径、结果目录
    sim = PlecsSimulator(
        model_path=r"D:\2025\PFC\PLECS\PFC-C.plecs",
        rpc_addr="http://localhost:1080/RPC2",
        print_flag=True
    )

    param_list = [
        {"PI_Kp": 3.19, "PI_Ki": 39.82, "PR_Kp": 0.25, "PR_Kr1": 0.05, "PR_Kr3": 0.05, "PR_Kr5": 0.05, "PR_Kr7": 0.05, "Pout":6600, "Vout":400},
        {"PI_Kp": 3.319, "PI_Ki": 423.1, "PR_Kp": 0.031, "PR_Kr1": 0.05, "PR_Kr3": 0.05, "PR_Kr5": 0.05, "PR_Kr7": 0.05,"Pout": 6600, "Vout": 498},
    ]

    state = sim.run_simulation(param_list[0])
    print(f"已完成: {state}")