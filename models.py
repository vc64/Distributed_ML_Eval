import torch.nn as nn

class LogisticRegression(nn.Module):
    def __init__(self, input_dim=54, num_classes=7):
        super().__init__()
        self.linear = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.linear(x)

class MLP(nn.Module):
    def __init__(self, input_dim=54, num_classes=7, hidden_dims=(128, 64)):
        super().__init__()
        prev_dim = input_dim
        layers = []
        for curr_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, curr_dim))
            layers.append(nn.ReLU())
            prev_dim = curr_dim
        layers.append(nn.Linear(curr_dim, num_classes))
        self.net = nn.Sequential(*layers)
        # self.net = nn.Sequential(
        #     nn.Linear(input_dim, hidden_dims[0]),
        #     nn.ReLU(),
        #     nn.Linear(hidden_dims[0], hidden_dims[1]),
        #     nn.ReLU(),
        #     nn.Linear(hidden_dims[1], num_classes)
        # )

    def forward(self, x):
        return self.net(x)