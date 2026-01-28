import copy

import torch
from torch import nn, Generator

from Transformer.embed import Embedding
from Transformer.ffn import PositionWiseFeedForward
from Transformer.embed import PositionalEncoding


def clones(module, n):
    """Produce n identical layers."""

    return nn.ModuleList([copy.deepcopy(module) for _ in range(n)])


def subsequent_mask(size):
    """Mask out subsequent positions."""

    attn_shape = (1, size, size)
    return torch.tril(torch.ones(attn_shape)).type(torch.bool)


def greedy_clone(model, src, src_mask, max_len, start_symbol):
    memory = model.encode(src, src_mask) # memory 是 encoder 的中间结果
    batch_size = src.shape[0]
    ys = torch.ones(batch_size, 1).fill_(start_symbol).type_as(src)

    # 预测句子的初始化
    for i in range(max_len - 1):
        out = model.decode(memory, src_mask, ys, transformer.subsequent_mask(ys.size(1)).type_as(src))
        # ys 的维度是 batch_size * times, 所以target_mask 矩阵必须是 times * times
        # 根据 decoder 的训练步骤, 这里的 out 输出就应该是 batch_size * (times+1) 的矩阵
        prob = model.generator(out[:, -1])
        # out[:, -1] 这里是最新的一个单词的 embedding 向量
        # generator 就是产生最后的 vocabulary 的概率, 是一个全连接层
        _, next_word = torch.max(prob, dim = 1)
        # 返回每一行的最大值, 并且会返回索引
        next_word = next_word.unsqueeze(1)
        ys = torch.cat([ys, next_word.type_as(src)], dim=1)
        # 将句子拼接起来
    return ys


def make_model(src_vocab, tgt_vocab, n=6, d_model=512, d_ff=2048, h=8, dropout=0.1):
    """Construct a model from the hyperparameters."""

    c = copy.deepcopy

    attn = MultiHeadAttention(h, d_model)
    ff = PositionWiseFeedForward(d_model, d_ff, dropout)
    position = PositionalEncoding(d_model, dropout)

    model = EncoderDecoder(
        Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout, n)),
        Decoder(DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout), n),
        nn.Sequential(Embedding(d_model, src_vocab), c(position)),
        nn.Sequential(Embedding(d_model, tgt_vocab), c(position)),
        Generator(d_model, tgt_vocab)
    )

    "如果参数的维度大于1，则将其初始化成一个服从均匀分布的矩阵"
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return model


# causal_mask = subsequent_mask(3)
# print(causal_mask)