from torch import nn

from norm import LayerNorm
from sublayer_connection import SublayerConnection
from utils import clones


class EncoderLayer(nn.Module):
    """Encoder is made up of self-attn and feed forward (defined below)."""

    def __init__(self, d_model, attn, ff, dropout):
        super(EncoderLayer, self).__init__()
        self.d_model = d_model
        self.attn = attn
        self.ff = ff
        self.dropout = dropout
        # 创建两个具有相同参数的 SublayerConnection 实例，一个用于自注意力，一个用于 FFN
        self.sublayer = clones(SublayerConnection(self.d_model, dropout), 2)

    def forward(self, input, mask):
        # 顺序运行两个函数：self_attn()，self.sublayer[0]()
        # 1. 对输入 x 进行自注意力操作
        # 2. 将自注意力结果传递给第一个 SublayerConnection 实例，SublayerConnection 实例内部会做残差连接和层归一化
        x = self.sublayer[0](input, lambda embedding: self.attn(embedding, embedding, embedding, mask))

        # 用上面计算结果来顺序运行两个函数：self.feed_forward() 和 self.sublayer[1]
        # 1. FFN 进行运算
        # 2. 将 FFN 计算结果传递给第二个 SublayerConnection 实例，SublayerConnection 实例内部会做残差连接和层归一化
        return self.sublayer[1](x, self.ff)


class Encoder(nn.Module):
    """Core encoder is a stack of N layers."""

    def __init__(self, encoder_layer, n):
        super(Encoder, self).__init__()
        self.layers = clones(encoder_layer, n)
        self.norm = LayerNorm(encoder_layer.d_model)

    def forward(self, x, mask):
        for encoder_layer in self.layers:
            x = encoder_layer(x, mask)

        return self.norm(x)
