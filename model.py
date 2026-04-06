import torch.nn as nn

class EvolvedNN(nn.Module):
    def __init__(self, layers):
        super(EvolvedNN, self).__init__()
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)
