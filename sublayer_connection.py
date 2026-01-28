from torch import nn


class SublayerConnection(nn.Module):
    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        self.size = size
        self.dropout = dropout

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))
