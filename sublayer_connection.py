from torch import nn

from norm import LayerNorm


class SublayerConnection(nn.Module):
    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(size) # 定义一个层归一化 (Layer Normalization) 操作，使用 size 作为输入维度
        self.dropout = nn.Dropout(dropout) # 定义一个 dropout 层

    def forward(self, x, sublayer):
        """Apply residual connection to any sublayer with the same size."""

        # 将残差连接应用于任何具有相同大小的子层
        # 首先对输入 x 进行层归一化，然后将结果传给子层，执行子层操作（如 self-attention 或 ffn）
        # 接着应用 dropout，dropout 是为了随机停止一些网络中神经元的作用，来防止过拟合。
        # 最后将结果与原始输入 x 相加。
        # 因为存在跳跃连接，所以是将输入 x 与 dropout 后的子层输出结果相加作为最终的子层连接输出。
        return x + self.dropout(sublayer(self.norm(x)))
