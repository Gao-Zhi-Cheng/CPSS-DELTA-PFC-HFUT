# DE_Train.py
import os, datetime
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from Env_PFC_PLECS_DE import PlecsParamTuning

# ============ 用户配置 =====================
VOUT_LIST   = np.array([460])   # 待优化 Vout 列表
POUT_VAL    = 6600              # 固定 Pout
MAX_ITER    = 20                # 迭代次数
POP_SIZE    = 10                # 种群规模
RESULT_DIR  = "./results"

os.makedirs(RESULT_DIR, exist_ok=True)

# ============ 主循环 ======================
for vout in VOUT_LIST:
    print(f"\n=== 优化：Pout={POUT_VAL} W,  Vout={vout} V ===")

    # ---------- 初始化环境 ----------
    env = PlecsParamTuning({
        "model_path": r"D:\2025\PFC\PLECS\PFC-C.plecs",
        "rpc_addr":   "http://localhost:1080/RPC2",
        "max_steps":  1,
        "Pout":       POUT_VAL,
        "Vout":       vout,
    })
    dim          = env.action_space.shape[0]
    param_names  = env.param_names                          # ['PI_Kp', 'PI_Ki', ...]
    metric_real  = ["PF", "THD", "Vpp", "Vavg", "Overshoot", "SettleTime"]
    metric_norm  = [m + "_score" for m in metric_real]

    # -------- 当前代记录 ----------
    cur_gen  = [0]          # 用列表包裹以便在回调中修改
    gen_logs = []           # 当前代所有评估条目

    # -------- 单次评估 ----------
    def evaluate_once(action):
        env.reset()
        _, reward, _, _, info = env.step(action)

        rec = {
            "Reward": reward,
            "Time":   datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        # 控制参数
        for i, n in enumerate(param_names):
            rec[f"{n}_norm"] = float(action[i])
            rec[n]           = float(info[n])
        # 性能指标
        for key in metric_real + metric_norm:
            rec[key] = float(info[key])

        gen_logs.append(rec)
        return reward

    # -------- SciPy 接口 ----------
    def objective(x):
        return -evaluate_once(x)          # 差分进化是最小化

    bounds = [(-1.0, 1.0)] * dim

    # -------- 每代回调 ----------
    def de_callback(xk, convergence=None):
        # 写本代 Excel
        file_name = f"{POUT_VAL}_{vout}_{cur_gen[0]}.xlsx"
        pd.DataFrame(gen_logs).to_excel(
            os.path.join(RESULT_DIR, file_name),
            index=False, engine="openpyxl"
        )
        print(f"✓ Generation {cur_gen[0]:>2} 已保存 → {file_name}")

        # 准备下一代
        cur_gen[0] += 1
        gen_logs.clear()
        return False                     # 继续迭代

    # -------- 运行差分进化 ----------
    result = differential_evolution(
        objective,
        bounds,
        maxiter=MAX_ITER,
        popsize=POP_SIZE,
        callback=de_callback,
        disp=False,
    )

    # -------- 保存最后一代（防止遗漏） --------
    if gen_logs:
        file_name = f"{POUT_VAL}_{vout}_{cur_gen[0]}.xlsx"
        pd.DataFrame(gen_logs).to_excel(
            os.path.join(RESULT_DIR, file_name),
            index=False, engine="openpyxl"
        )
        print(f"✓ Generation {cur_gen[0]:>2} 已保存 → {file_name}")

    # -------- 报告最佳 --------
    best_reward = -result.fun
    print(f"◎ Best Reward = {best_reward:.5f}\n")
    try:
        env.close()
    except Exception:
        pass

print(">>> 全部 Vout 优化完成！")
