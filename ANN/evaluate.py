import os
import shutil

import pandas as pd
import torch
from matplotlib import pyplot as plt
from tqdm import tqdm

from common import read_scaler, INPUT_COLS, OUTPUT_COLS
from model import OriginNeuralNetwork
from utils import seed_everything, read_csv, plt_seaborn_style, save_csv

seed = 42
ckpt_path = "./ckpt/PFC_GAINS_16"
evaluate_data_path = "./dataset/evaluate_dataset.csv"
scaler_path = "./dataset/scaler.pkl"


def main():
    seed_everything(seed)

    # 创建网络实例，加载模型参数
    model = torch.load(os.path.join(ckpt_path, "model.pth"))
    model.eval()

    # 读取数据集
    x_scaler, y_scaler = read_scaler(scaler_path)
    evaluate_data = read_csv(evaluate_data_path)

    datas = []
    with tqdm(total=len(evaluate_data)) as pbar:
        with torch.no_grad():
            for idx, item in evaluate_data.iterrows():
                inputs = [item[col] for col in INPUT_COLS]
                outputs = [item[col] for col in OUTPUT_COLS]

                xs = x_scaler.transform([inputs])
                ys_pred = model(torch.tensor(xs, dtype=torch.float32)).detach().numpy()
                ys_pred = y_scaler.inverse_transform(ys_pred)[0]

                datas.append(inputs + outputs + ys_pred.tolist())

                pbar.update(1)

    data = pd.DataFrame(datas, columns=INPUT_COLS + OUTPUT_COLS + ["pred1", "pred2", "pred3"])
    save_csv(data, os.path.join(ckpt_path, "predict.csv"))
    pass


if __name__ == "__main__":
    main()
    pass
