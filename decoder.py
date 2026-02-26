from torch import nn

from norm import LayerNorm
from sublayer_connection import SublayerConnection
from utils import clones


class DecoderLayer(nn.Module):
    """Decoder is made of self-attn, cross-attn, and feed forward (defined below)."""

    def __init__(self, d_model, self_attn, cross_attn, ff, dropout):
        super(DecoderLayer, self).__init__()
        self.d_model = d_model
        self.self_attn = self_attn
        self.cross_attn = cross_attn
        self.ff = ff
        self.sublayer = clones(SublayerConnection(self.d_model, dropout), 3)

    def forward(self, input, memory, src_mask, tgt_mask):
        """
        Args:
            input: 目标数据的嵌入表示，input 的形状是 (batch_size, seq_len, d_model)，在预测时，input 的词数会不断增加，比如第一次是(1, 1, 512)，第二次是(1, 2, 512)，以此类推。input 可能是上一层的输出或者是整个解码器的输出
            memory: 编码器的输出
            src_mask: 源序列的掩码
            tgt_mask: 目标序列的掩码
        """

        # 第一个子层执行掩码多头自注意力计算。相当于顺序运行了两个函数：self_attn() 和 self.sublayer[0]()。这里的 Q、K、V 都是 input。tgt_mask 的作用是防止预测时看到未来的单词。
        x = self.sublayer[0](input, lambda embedding: self.self_attn(embedding, embedding, embedding, tgt_mask))
        # 第二个子层执行交叉注意力操作，此时 Q 是输入 embedding，K 和 V 是编码器输出 memory。src_mask 在此处的作用是遮挡填充符号，避免无意义的计算，提升模型效果和训练速度。
        # 此刻需要注意的是，两个注意力计算的 mask 参数不同，上一个是 tgt_mask，此处是 src_mask
        x = self.sublayer[1](x, lambda embedding: self.cross_attn(embedding, memory, memory, src_mask))
        # 第三个子层是 FFN，经过它的处理后就可返回结果
        return self.sublayer[2](x, self.ff)


class Decoder(nn.Module):
    """Generic N layer decoder with masking."""

    def __init__(self, decoder_layer, n):
        super(Decoder, self).__init__()
        self.decoder_layers = clones(decoder_layer, n)
        self.norm = LayerNorm(decoder_layer.d_model)

    def forward(self, x, memory, src_mask, tgt_mask):
        for decoder_layer in self.decoder_layers:
            x = decoder_layer(x, memory, src_mask, tgt_mask)

        return self.norm(x)
