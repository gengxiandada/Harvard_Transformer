import copy
from os.path import exists

import torch
from torch import nn

from EncoderDecoder import EncoderDecoder
from attention import MultiHeadAttention
from decoder import DecoderLayer, Decoder
from embed import Embedding
from embed import PositionalEncoding
from encoder import EncoderLayer, Encoder
from ffn import PositionWiseFeedForward
from generator import Generator



def make_model(src_vocab, tgt_vocab, n=6, d_model=512, d_ff=2048, h=8, dropout=0.1):
    """Construct a model from the hyperparameters.
    src_vocab：源语言词表中单词数目，即源词典的大小。
    tgt_vocab：目标语言词表中单词数目，即目标词典的大小。
    n=6：编码器和解码器堆叠数，即编码器层数和解码器层数。
    d_model=512：模型所处理数据的维度，即词向量（word embedding）的大小。
    d_ff=2048：FFN（前馈全连接层）中变换矩阵的维度，即隐层神经元的数量。
    head=8：多头注意力层中的注意力头数。
    dropout=0.1：防止过拟合。
    """

    c = copy.deepcopy

    attn = MultiHeadAttention(h, d_model)
    ff = PositionWiseFeedForward(d_model, d_ff, dropout)
    position = PositionalEncoding(d_model, dropout)

    model = EncoderDecoder(
        Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout), n),
        Decoder(DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout), n),
        nn.Sequential(Embedding(src_vocab, d_model), c(position)),
        nn.Sequential(Embedding(tgt_vocab, d_model), c(position)),
        Generator(d_model, tgt_vocab)
    )

    "如果参数的维度大于1，则将其初始化成一个服从均匀分布的矩阵"
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    return model


# from train.train_model import train_model
#
# def load_trained_model():
#     config = {
#         "batch_size": 2,
#         "distributed": False,  # 不进行分布式训练
#         "num_epochs": 8,
#         "accum_iter": 10,  # 每训练 10 个 batch 后会更新一次模型参数
#         "base_lr": 1.0,  # 基础学习率
#         "max_padding": 10,  # 句子最大长度
#         "warmup": 3000,  # 依据基础学习率会预热 3000 次，此后学习率会下降
#         "file_prefix": "multi30k_model_",
#     }
#     model_path = "multi30k_model_final.pt"
#     if not exists(model_path):
#         train_model(vocab_src, vocab_tgt, spacy_de, spacy_en, config)
#
#     # 初始化模型
#     model = make_model(len(vocab_src), len(vocab_tgt), n=6)
#     # 从模型文件中加载模型参数
#     model.load_state_dict(torch.load("multi30k_model_final.pt"))
#     return model