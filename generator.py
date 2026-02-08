import torch.nn.functional as F
from torch import nn


class Generator(nn.Module):
    """Define standard linear + softmax generation step."""

    def __init__(self, d_model, vocab_size):
        """d_model 代表词嵌入维度, vocab_size 代表词表大小."""

        super(Generator, self).__init__()  # 调用 nn.Module 的初始化方法
        self.proj = nn.Linear(d_model, vocab_size)  # 定义一个线性层，将向量从模型的输出维度映射到词汇表大小

    def forward(self, x):
        """
        前向传播方法，输入 x 是 Decoder 的输出，将 x 传入线性层，然后对输出应用 log_softmax 激活函数（在最后一个维度上）
        log_softmax 是对 softmax 的结果又取了对数, 因为对数函数是单调递增函数, 因此对最终取最大的概率值没有影响，最后返回结果即可
        """

        return F.log_softmax(self.proj(x), dim=-1)
