import math

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    """Implement the PE function."""

    def __init__(self, d_model, dropout=0.1, max_len=5000):
        """
        :param d_model: 词嵌入维度
        :param dropout: 置 0 比率
        :param max_len: 序列的最大长度

        PE(pos, 2i)     = sin(pos / pow(10000, (2 * i) / d_model)), (0 <= i <= d_model)
        PE(pos, 2i + 1) = cos(pos / pow(10000, (2 * i) / d_model)),
        PE(p + k, 2i) = PE(p, 2i)PE(k, 2i + 1) + PE(p, 2i + 1)PE(k, 2i)
        sin(a + b) = sin(a)cos(b) + cos(a)sin(b)

        注: 序列上不同位置 token 的同一个维度 i 上才具有线性关系
        """

        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 初始化一个全 0 位置矩阵 pe，矩阵的大小是 max_len x d_model，后续计算的位置编码会存储在 pe 中
        pe = torch.zeros(max_len, d_model)

        """
        初始化一个绝对位置矩阵 position, 在这里，词汇的绝对位置用它的索引表示，具体操作是：
        1. 使用 arange 方法获得一个连续自然数向量（ 0 到 max_len-1 的整数序列）。
        2. 使用 unsqueeze 方法拓展向量维度使其成为矩阵，目的是为了和 div_term 进行计算
        假设 max_len 是 500，则 position 是 tensor([[0, 1, 2, ..., 499]])，形状是 torch.Size([500, 1])
        """
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        """
        构建一个 1 x d_model 形状的变换矩阵 div_term，具体操作是：
        1. 将自然数的绝对位置编码缩放成足够小的数字 10000 ^ (2i / d_model)，这样有助于在之后的梯度下降过程中更快地收敛。
        2. 用 torch.exp() 函数来构建一个形状为 (1, d_model) 变换矩阵 div_term，用于缩放不同位置的正弦和余弦函数。
            div_term 是 256 维的张量，即公式里面 sin 和 cos 括号中的内容。和原始论文不同，此处通过 e 和 ln 进行了变换，这样速度会快一些。
        """
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        """
        使用 position 和 div_term 共同构建位置编码 pe，计算每个维度（每一列）的相关位置信息
        具体是使用正弦和余弦函数生成位置编码，d_model 的偶数索引使用正弦函数，奇数索引使用余弦函数
        此时 pe 形状是 [max_len, d_model]
        """
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # 在第一个维度添加一个维度 batch_size，以便进行批处理
        pe = pe.unsqueeze(0)
        # 此时 pe 形状是 [1, max_len, d_model]
        self.register_buffer("pe", pe)  # 将 pe 注册为缓冲区，以便在不同设备之间传输模型时保持其状态

    def forward(self, x):
        """
        forward 函数的参数是 x, 表示文本序列的词嵌入表示。
        目的是返回 Embedding + PositionEncoding
        """

        # 在位置矩阵中取与输入序列长度相等的前 x.size(1) 行，然后和 Token Embedding 相加，因为默认 max_len 一般太大了，所以要进行与输入张量的适配。
        # 这里需要注意的一点便是，在输入 x 的维度中，batch_size 是第 1 个维度，seq_len 是第 2 个维度，x.size(1) 实际获取的是第 2 个维度。
        # 因为不需要进行梯度求解，所以把 requires_grad 设置成 false。
        x = x + self.pe[:, : x.size(1)].requires_grad_(False)
        # 返回最后得到的结果并进行 dropout 操作
        return self.dropout(x)


class Embedding(nn.Module):
    def __init__(self, vocab_size, d_model):
        super(Embedding, self).__init__()

        # 创建一个 nn.Embedding 作为词嵌入层，参数为词表大小和词嵌入维度
        self.lut = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model

    def forward(self, x):
        # 通过词嵌入层将输入 x 编码为向量，并乘以词嵌入维度的平方根进行缩放
        # x 是 token 的索引（token id）
        return self.lut(x) * math.sqrt(self.d_model)


# class SrcEmbedding(Embedding):
#     def __init__(self):
#         super(SrcEmbedding, self).__init__()
#
#     def forward(self, src):
#         pass
#
#
# class TgtEmbedding(Embedding):
#     def __init__(self):
#         super(TgtEmbedding, self).__init__()
#         pass
#
#     def forward(self, tgt):
#         pass



# positional_encoding = PositionalEncoding(4)
# x = torch.tensor([
#     [
#         [0,1,2,4],
#         [5,6,7,8],
#         [9,7,4,5]
#     ],
#     [
#         [4,1,78,4],
#         [5,7,3,8],
#         [91,2,55,3]
#     ]
# ])
# positional_encoding.forward(x)
