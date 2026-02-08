import torch

from utils import subsequent_mask


class Batch:
    """Object for holding a batch of data with mask during training."""

    def __init__(self, src, tgt=None, pad=2):
        self.src = src # 源语言句子列表，形状是 [batch_size, seq_len]
        # 创建源语言的掩码，这样可以忽略填充部分，unsqueeze() 的作用是增加一个维度，因为后续要和注意力分数进行掩码计算，而注意力分数是三个维度，所以这里要保持一致。
        # (src != pad) 返回一个等大的布尔张量，src 元素等于 pad 的位置为 False,否则为 True
        # 最终得到返回一个 [batch_size, 1, seq_len] 大小的布尔张量，False 是需要 mask 掉的位置
        self.src_mask = (src != pad).unsqueeze(-2)
        if tgt is not None:
            # 去掉 tgt 的最后一个单词 <eos>。
            # 因为 tgt 存储的是解码器的输入，而解码器的输入不应该有 <eos>。
            # 比如一个句子 “<bos>新年好<eos>”，下面代码处理之后，self.tgt 就应该是 "<bos>新年好"。
            self.tgt = tgt[:, : -1]
            # 去掉 tgt 的第一个词 <bos>。
            # 因为 tgt_y 存储的是希望预测的结果，所以不需要 <bos>。
            # 假设 tgt 是 “<bos>新年好<eos>”，下面语句运行之后， self.tgt_y 内容就是 “新年好<eos>”，即我们希望模型预测出这几个 token。
            self.tgt_y = tgt[:, 1:]

            self.tgt_mask = self.make_std_mask(self.tgt, pad)
            # 计算目标语言句子中非填充词的数量，<bos> 和 <eos> 也算是句子的 token，所以依然要计算
            self.num_tokens = (self.tgt_y != pad).data.sum()

    @staticmethod
    def make_std_mask(tgt, pad):
        """Create a mask to hide padding and future words."""

        tgt_mask = (tgt != pad).unsqueeze(-2)
        # subsequent_mask() 函数会生成未来词汇相关的掩码，然后填充词对应的掩码和未来词汇相关的掩码会做与操作，得到最终掩码
        # tgt.size(-1) 表示的是序列的长度
        tgt_mask = tgt_mask & subsequent_mask(tgt.size(-1)).type_as(
            tgt_mask.data
        )
        return tgt_mask


# src = torch.LongTensor([[1, 2, 3, 4, 5, 6, 7, 2, 2, 2]])
# tgt = torch.LongTensor([[1, 2, 3, 4, 5, 6, 7, 2, 2, 2]])
# batch = Batch(src, tgt)
