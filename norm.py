from torch import nn


class LayerNorm(nn.Module):
    def __init__(self, size):
        super(LayerNorm, self).__init__()
        self.size = size
