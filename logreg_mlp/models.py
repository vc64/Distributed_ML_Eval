import torch.nn as nn

class LogisticRegression(nn.Module):
    # simple logistic regression implementation using torch
    # omits last layer (sigmoid) since loss function (cross entropy) will result in numerical instability otherwise
    # softmax is applied when evaluating the model
    def __init__(self, input_dim=54, num_classes=7):
        super().__init__()
        self.linear = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.linear(x)

class MLP(nn.Module):
    # simple MLP implementation using torch
    # supports any number of hidden dimensions, but our experiments only use 2
    # uses ReLU nonlinearities as activations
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

    def forward(self, x):
        return self.net(x)