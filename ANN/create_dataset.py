import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from common import save_scaler, INPUT_COLS, OUTPUT_COLS
from utils   import seed_everything, save_csv

# ----------------- 可按需修改的超参数 -----------------
seed           = 42
test_size      = 0.4   # 测试集占总体比例
evaluate_size  = 0.1   # 验证集占总体比例
n_bins         = 7     # 电压分层桶数（等频分箱）
# ----------------------------------------------------

data_path            = "./src/summary.xlsx"
scaler_path          = "./dataset/scaler.pkl"
train_data_path      = "./dataset/train_dataset.csv"
test_data_path       = "./dataset/test_dataset.csv"
evaluate_data_path   = "./dataset/evaluate_dataset.csv"


def main():
    seed_everything(seed)

    # ---------- 1. 读取数据 ----------
    df: pd.DataFrame = pd.read_excel(data_path)

    xs = df[INPUT_COLS].to_numpy()
    ys = df[OUTPUT_COLS].to_numpy()

    # ---------- 2. 缩放器 ----------
    x_scaler = MinMaxScaler().fit(xs)
    y_scaler = MinMaxScaler().fit(ys)
    save_scaler(scaler_path, x_scaler, y_scaler)

    # ---------- 3. 生成分层标签（按电压均匀分布） ----------
    # 假设电压列名叫 "Vout"，若不同请自行替换
    voltage_series = df["Vout"]
    # 等频分箱（qcut）：把样本按电压均分到 n_bins 个桶
    strat_labels = pd.qcut(voltage_series, q=n_bins, duplicates="drop", labels=False)

    # ---------- 4. 首次划分：测试集 ----------
    xs_temp, xs_test, ys_temp, ys_test, strat_temp, strat_test = train_test_split(
        xs, ys, strat_labels, test_size=test_size, random_state=seed, stratify=strat_labels
    )

    # ---------- 5. 再划分：验证集 ----------
    #   验证集相对剩余集的比例
    val_size_relative = evaluate_size / (1 - test_size)

    xs_train, xs_eval, ys_train, ys_eval = train_test_split(
        xs_temp, ys_temp,
        test_size=val_size_relative,
        random_state=seed,
        stratify=strat_temp          # 对剩余集再次分层
    )

    # ---------- 6. 输出统计 ----------
    print(f"train  dataset size: {len(ys_train)}")
    print(f"eval   dataset size: {len(ys_eval)}")
    print(f"test   dataset size: {len(ys_test)}")

    # ---------- 7. 保存 CSV ----------
    save_csv(pd.DataFrame(np.hstack([xs_train, ys_train]), columns=INPUT_COLS + OUTPUT_COLS), train_data_path)
    save_csv(pd.DataFrame(np.hstack([xs_eval,  ys_eval ]), columns=INPUT_COLS + OUTPUT_COLS), evaluate_data_path)
    save_csv(pd.DataFrame(np.hstack([xs_test,  ys_test ]), columns=INPUT_COLS + OUTPUT_COLS), test_data_path)


if __name__ == "__main__":
    main()
