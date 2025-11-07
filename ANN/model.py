from torch import nn

import torch.nn as nn

class RELU_MLP(nn.Module):
    def __init__(self, input_size, hidden_size_list, output_size):
        super().__init__()
        layers = []

        # Linear → ReLU（包含最后一层）
        for in_dim, out_dim in zip(
            [input_size] + hidden_size_list,
            hidden_size_list + [output_size]
        ):
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.ReLU())      # 所有层都接 ReLU

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class MLP(nn.Module):
    def __init__(self, input_size, hidden_size_list, output_size):
        super(MLP, self).__init__()
        layers = []
        for in_dim, out_dim in zip([input_size] + hidden_size_list, hidden_size_list + [output_size]):
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.Tanh())
        layers[-1] = nn.Sigmoid()
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        x = self.model(x)
        return x


class OriginNeuralNetwork(nn.Module):
    def __init__(self):
        super(OriginNeuralNetwork, self).__init__()
        self.hidden1 = nn.Linear(7, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.hidden2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.hidden3 = nn.Linear(256, 128)
        self.bn3 = nn.BatchNorm1d(128)
        self.hidden4 = nn.Linear(128, 64)
        self.bn4 = nn.BatchNorm1d(64)
        self.output = nn.Linear(64, 3)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = nn.functional.selu(self.bn1(self.hidden1(x)))
        x = self.dropout(x)
        x = nn.functional.selu(self.bn2(self.hidden2(x)))
        x = self.dropout(x)
        x = nn.functional.selu(self.bn3(self.hidden3(x)))
        x = self.dropout(x)
        x = nn.functional.selu(self.bn4(self.hidden4(x)))
        x = self.dropout(x)
        x = nn.functional.softplus(self.output(x))
        return x
