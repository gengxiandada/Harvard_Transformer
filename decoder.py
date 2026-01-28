from torch import nn

from Transformer.norm import LayerNorm
from Transformer.sublayer_connection import SublayerConnection
from Transformer.utils import clones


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
        x = self.sublayer[0](input, lambda embedding: self.self_attn(embedding, embedding, embedding, tgt_mask))
        x = self.sublayer[1](x, lambda embedding: self.cross_attn(embedding, memory, memory, src_mask))

        return self.sublayer[2](x, self.ff)


class Decoder(nn.Module):
    """Generic N layer decoder with masking."""

    def __init__(self, decoder_layer, n):
        super(Decoder, self).__init__()
        self.decoder_layers = clones(decoder_layer, n)
        self.norm = LayerNorm(decoder_layer.size)

    def forward(self, x, memory, src_mask, tgt_mask):
        for decoder_layer in self.decoder_layers:
            x = decoder_layer(input, memory, src_mask, tgt_mask)

        return self.norm(x)
