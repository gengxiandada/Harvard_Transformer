from torch import nn


class PositionWiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionWiseFeedForward, self).__init__()
        pass

    def forward(self, x):
        return self.w_2(self.dropout(self.w_1(x).relu()))
