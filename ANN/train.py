import datetime
import os
import shutil
import time
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from matplotlib import pyplot as plt  # 导入 Matplotlib

from common import INPUT_COLS, OUTPUT_COLS, read_scaler, read_dataset, squared_error, absolute_error, absolute_percentage_error
from model import MLP
from utils import seed_everything, save_json

# 设定超参数
input_size = len(INPUT_COLS)  # 输入特征数量为3
hidden_size = [16]  # 隐藏层神经元数量
output_size = len(OUTPUT_COLS)  # 输出层神经元数量
batch_size = 128  # 每批数据的数量
num_epochs = 3000  # 训练迭代次数
num_epoch_to_save_model = 100  # 迭代多少轮保存一次模型

lr = 0.001  # 学习率
seed = 42  # 随机种子
train_data_path = "./dataset/train_dataset.csv"
test_data_path = "./dataset/test_dataset.csv"
scaler_path = "./dataset/scaler.pkl"

load_path = None
ckpt_path = "./ckpt/PFC_GAINS_{}".format("_".join(map(str, hidden_size)))

def evaluate(model, criterion, dataloader, y_scaler):
    total_loss = 0.0
    total_mse = 0.0
    total_mae = 0.0
    total_mape = 0.0
    with torch.no_grad():
        for inputs, targets in dataloader:
            outputs = model(inputs)
            total_loss += criterion(outputs, targets).item()
            y_true = y_scaler.inverse_transform(targets.detach().numpy())
            y_pred = y_scaler.inverse_transform(outputs.detach().numpy())
            mse = np.sum(squared_error(y_true, y_pred))
            mae = np.sum(absolute_error(y_true, y_pred))
            mape = np.sum(absolute_percentage_error(y_true, y_pred))
            total_mse += mse
            total_mae += mae
            total_mape += mape
    return {
        "test_loss": total_loss / len(dataloader),
        "mse": float(total_mse) / len(dataloader.dataset),
        "mae": float(total_mae) / len(dataloader.dataset),
        "mape_percent": 100 * float(total_mape) / len(dataloader.dataset)
    }

def plot_losses(train_losses, test_losses, ckpt_path):
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(test_losses, label="Test Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train and Test Loss Over Epochs")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(ckpt_path, "loss_curve.png"))
    plt.show()

def main():
    seed_everything(seed)

    # 重置存档目录
    if os.path.exists(ckpt_path):
        shutil.rmtree(ckpt_path)
    os.makedirs(ckpt_path)

    # 保存超参数
    save_json({
        "input_size": input_size,
        "hidden_size": hidden_size,
        "output_size": output_size,
        "batch_size": batch_size,
        "num_epochs": num_epochs,
        "num_epoch_to_save_model": num_epoch_to_save_model,
        "lr": lr,
        "seed": seed,
        "train_data_path": train_data_path,
        "test_data_path": test_data_path,
        "scaler_path": scaler_path,
        "ckpt_path": ckpt_path,
    }, os.path.join(ckpt_path, "param.json"))

    # 读取数据集
    x_scaler, y_scaler = read_scaler(scaler_path)
    train_dataset = read_dataset(train_data_path, x_scaler, y_scaler)
    test_dataset = read_dataset(test_data_path, x_scaler, y_scaler)
    print("train dataset size: {}".format(len(train_dataset)))
    print("test dataset size: {}".format(len(test_dataset)))

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = MLP(input_size, hidden_size, output_size)
    if load_path is not None:
        model = torch.load(os.path.join(load_path, "model.pth"))

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)

    train_losses = []  # 用于存储每个 epoch 的训练损失
    test_losses = []  # 用于存储每个 epoch 的测试损失

    with open(os.path.join(ckpt_path, "log.csv"), "w") as log_file:
        log_file.write("epoch,datetime,time_s,train_loss,test_loss,mse,mae,mape_percent\n")
        start_time = time.time()

        for epoch in range(num_epochs):
            model.train()
            total_loss = 0.0
            for inputs, targets in train_dataloader:
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            train_losses.append(total_loss / len(train_dataloader))

            model.eval()
            metrics = evaluate(model, criterion, test_dataloader, y_scaler)
            test_losses.append(metrics["test_loss"])

            scheduler.step(metrics["test_loss"])

            print(f'Epoch: {epoch + 1}/{num_epochs}, Train loss: {total_loss / len(train_dataloader):.8f}, Test loss: {metrics["test_loss"]:.8f}, Metrics: {metrics}')
            log_file.write("{},{},{:.2f},{:.8f},{:.8f},{:.6f},{:.4f},{:.4f}\n".format(
                epoch,
                datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                time.time() - start_time,
                total_loss / len(train_dataloader),
                metrics["test_loss"],
                metrics["mse"],
                metrics["mae"],
                metrics["mape_percent"],
            ))
            log_file.flush()

            if epoch % num_epoch_to_save_model == 0:
                torch.save(model, os.path.join(ckpt_path, f"model_{epoch}.pth"))
        torch.save(model, os.path.join(ckpt_path, "model.pth"))

    # 训练完成后绘制损失曲线
    plot_losses(train_losses, test_losses, ckpt_path)
    pass

if __name__ == "__main__":
    main()
    pass
