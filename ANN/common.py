from typing import Tuple

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import TensorDataset

from utils import read_object, save_object, read_csv

INPUT_COLS = ['Vout']
OUTPUT_COLS = ['PI_Kp', 'PI_Ki', 'PR_Kp']


def read_scaler(scaler_path) -> Tuple[MinMaxScaler, MinMaxScaler]:
    return read_object(scaler_path)


def save_scaler(scaler_path, scaler_x, scaler_y):
    save_object((scaler_x, scaler_y), scaler_path)
    pass


def read_dataset(data_path, x_scaler, y_scaler) -> TensorDataset:
    data = read_csv(data_path)

    # 前三列作为输入，后两列作为输出
    xs = data[INPUT_COLS].to_numpy()
    ys = data[OUTPUT_COLS].to_numpy()

    # 归一化
    xs = x_scaler.transform(xs)
    ys = y_scaler.transform(ys)

    # 使用TensorDataset封装数据集
    xs = torch.tensor(xs, dtype=torch.float32)
    ys = torch.tensor(ys, dtype=torch.float32)
    dataset = TensorDataset(xs, ys)

    return dataset


def squared_error(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2, axis=1)


def absolute_error(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred), axis=1)


def absolute_percentage_error(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred) / (y_true + 1), axis=1)
