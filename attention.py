import math

import torch
from torch import nn

from Transformer.utils import clones


def attention(query, key, value, mask=None, dropout=None):
    """
    本函数计算缩放点积注意力（Scaled Dot Product Attention）
    query, key, value：是经过权重矩阵线性转换过的Q,K,V矩阵。
    query, key, value 的形状为(batch size, head数, 词数，d_model/head数)
    mask（掩码矩阵）：有两种参数，一种是src_mask，另一种是tgt_mask。
    """

    """
    用query最后一个维度的大小来给d_model赋值。之所以这样可以获取，是因为query和输入的shape相同，
    若注意力为单头自注意力，则最后一维都是词向量的维度，也就是d_model的值。
    若注意力为多头自注意力，则最后一维是 d_model / h，h为head数    
    """
    d_k = query.size(-1)

    """
    执行QK^T/√d_k，得到注意力分数。
    1. key.transpose(-2, -1)将将最后两个维度进行转置，得到key的转置矩阵K^T。
    2. torch.matmul()函数做矩阵乘法，即将query矩阵的每一行与key的转置矩阵的每一列进行点积（对应元素相乘并求和），得到新矩阵的每个元素。
    3. math.sqrt(d_k)操作会对矩阵相乘结果进行缩放。此处操作对于上图的标号2。
    scores是一个方阵, 形状为(batch_size, head数，词数，词数)  
    """
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    # 判断是否使用掩码张量
    if mask is not None:
        # 如果使用掩码，则屏蔽不想要的元素
        # masked_fill()将掩码张量和scores张量每个位置一一比较, 如果掩码张量处为0，则把注意力分数中对应元素设置为-1e9
        # 因为后续还要进行softmax操作，softmax会让负无穷变为0（理论上还是用到了很少一点点未来的信息，因为毕竟还是有一个小小的数值）。
        scores = scores.masked_fill(mask == 0, -1e9)

    """
    执行公式中的softmax，对scores的最后一维做归一化操作，得到注意力权重，这些权重值加起来的和为1。
    p_attn的形状如下：
    1. 若p_attn是自注意力，则形状为(batch size, seq_length, seq_length)
    2. 若p_attn是多头注意力，则形状为(batch size, head_num, seq_length，seq_length)  
    # 这样获得最终的注意力张量    
    """
    p_attn = scores.softmax(dim=-1)  # 得到注意力权重

    # 判断是否使用dropout进行随机置0
    if dropout is not None:
        # 如果提供了dropout，则对p_attn进行dropout操作。
        p_attn = dropout(p_attn)

    """
    用注意力权重p_attn对value向量进行加权求和，得到最终的输出softmax(QK^T/√d_k)V，我们命名为Z。
    1. 对于自注意力，Z的形状为(batch size, seq_length, d_model)，即最终结果。
    2. 对于多头注意力，Z的形状为(batch size, head_num, seq_length，d_model/head_num), 而并非最终结果，
    后续在MultiHeadAttention的forward()函数中还要将多头的结果进行合并，变为(batch size, seq_length, d_model)
    """
    return torch.matmul(p_attn, value), p_attn  # 返回Z和权重p_attn


class MultiHeadAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        """Take in model size and number of heads."""

        super(MultiHeadAttention, self).__init__()
        # 因为后续要给每个头分配等量的词特征，把词嵌入拆分成h组Q/K/V，所以要确保d_model可以被h整除，保证 d_k = d_v = d_model/h
        assert d_model % h == 0
        # We assume d_v always equals d_k
        self.d_k = d_model // h  # 单个头的注意力维度
        self.h = h  # 注意力头数量
        # 定义W^Q, W^K, W^V和W^O矩阵，即四个线性层，每个线性层都具有d_model的输入维度和d_model的输出维度，
        # 前三个线性层分别用于对Q向量、K向量、V向量进行线性变换，第四个用来融合多头结果
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None  # 初始化注意力权重
        self.dropout = nn.Dropout(p=dropout)  # 进行dropout操作时置0比率，默认是0.1

    def forward(self, query, key, value, mask=None):
        """
         - query, key, value：并非论文公式中经过W^Q, W^K, W^V计算后的Q, K, V，而是原始输入X。
         query, key, value的维度是(batch_size, seq_len, d_model)
         - mask：注意力机制中可能需要的mask掩码张量，默认是None
         """

        if mask is not None:
            # 对所有h个头应用同样的mask
            # 单头注意力下，mask和X的维度都是3，即(batch_size, seq_len, d_model)
            # 但是多头注意力机制下，会在第二个维度插入head数量，因此X的维度变成(batch_size, h, seq_len, d_model/h)，所以mask也要相应的把自己拓展成4维，这样才能和后续的注意力分数进行处理
            mask = mask.unsqueeze(1)  # mask增加一个维度

        num_batches = query.size(0)  # 获取batch_size

        # 1) Do all the linear projections in batch from d_model => h x d_k
        """
        1). 批量执行从 d_model 到 h x d_k 的线性投影，即计算多头注意力的Q,K,V，所以query、value和key的shape从(batch_size,seq_len,d_model)变化为(batch_size,h,seq_len,d_model/h)。
           zip(self.linears, (query, key, value)) 是把(self.linears[0],self.linears[1],self.linears[2])这三个线性层和(query, key, value)放到一起
           然后利用for循环将(query, key, value)分别传到线性层中进行遍历，每次循环操作如下：
            1.1 通过W^Q,W^K,W^V（self.linears的前三项）求出自注意力的Q,K,V，此时Q,K,V的shape为(batch_size,seq_len,d_model), 对应代码为linear(x)。
            以self.linears[0](query)为例，self.linears[0] 是一个 (512, 512) 的矩阵，query是(batch_size,seq_len,d_model)，相乘之后得到的新query还是512(d_model)维的向量。
            key和value 的运算完全相同。
            1.2 把投影输出拆分成多头，即增加一个维度，将最后一个维度变成(h,d_model/h)，投影输出的shape由(batch_size,seq_len,d_model)变为(batch_size,seq_len,h,d_model/h)。对应代码为`view(nbatches, -1, self.h, self.d_k)`，其中的-1代表自适应维度，计算机会根据这种变换自动计算这里的值。
            因此我们分别得到8个头的64维的key和64维的value。这样就意味着每个头可以获得一部分词特征组成的句子。
            1.3 交换“seq_len”和“head数”这两个维度，将head数放在前面，最终shape变为(batch_size,h,seq_len，d_model/h)。对应代码为`transpose(1, 2)`。交换的目的是方便后续矩阵乘法和不同头部的注意力计算。也是为了让代表句子长度维度和词向量维度能够相邻，这样注意力机制才能找到词义与句子位置的关系，从attention函数中可以看到，利用的是原始输入的倒数第一和第二维.这样我们就得到了每个头的输入。
            多头与batch本质上都是并行计算。所以计算时把它们放在同一个维度上，在用GPU计算时，大多依据batch_size * head数来并行划分。就是多个样本并行计算，具体到某一个token上，可以理解为n个head一起并行计算。
        """
        query, key, value = [
            linear(x).view(num_batches, -1, self.h, self.d_k).transpose(1, 2)
            for linear, x in zip(self.linears, (query, key, value))
        ]

        # 2) Apply attention on all the projected vectors in batch.
        """
        2) 在投影的向量上批量应用注意力机制，具体就是求出Q,K,V后，通过attention函数计算出Attention结果。因为head数量已经放到了第二维度，所以就是Q、K、V的每个头进行一一对应的点积。则：     
           x的shape为(batch_size,h,seq_len,d_model/h)。
           self.attn的shape为(batch_size,h,seq_len,seq_len)
        """
        x, self.attn = attention(
            query, key, value, mask=mask, dropout=self.dropout
        )

        # 3) "Concat" using a view and apply a final linear.
        """
        3) 把多个头的输出拼接起来，变成和输入形状相同。
           通过多头注意力计算后，我们就得到了每个头计算结果组成的4维张量，我们需要将其转换为输入的形状以方便后续的计算，即将多个头再合并起来，进行第一步处理环节的逆操作，先对第二和第三维进行转置，将x的shape由(batch_size,h,seq_len,d_model/h)转换为 (batch_size,seq_len,d_model)。
           3.1 交换“head数”和“seq_len”这两个维度，结果为(batch_size,seq_len,h,d_model/h)，对应代码为：`x.transpose(1, 2).contiguous()`。`contiguous()`方法将变量放到一块连续的物理内存中，是深拷贝，不改变原数据，这样能够让转置后的张量应用view方法，否则将无法直接使用。
           3.2 然后将“head数”和“d_model/head数”这两个维度合并，结果为(batch_size,seq_len,d_model)，代码是view(nbatches, -1, self.h * self.d_k)。
           比如，把8个head的64维向量拼接成一个512的向量。然后再使用一个线性变换(512,512)，shape不变。因为有残差连接的存在使得输入和输出的维度至少是一样的。
           即(5, 8, 10, 64)  ==> (5, 10, 512)
        """
        x = (
            x.transpose(1, 2)
            .contiguous()
            .view(num_batches, -1, self.h * self.d_k)
        )
        del query
        del key
        del value
        # 当多头注意力机制计算完成后，将会得到一个形状为[src_len, d_model]的矩阵，也就是多个z_i水平堆叠后的结果。
        # 因此会初始化一个线性层（W^O矩阵）来对这一结果进行一个线性变换得到最终结果，并且作为多头注意力的输出来返回。
        # self.linears[-1]形状是(512, 512)，因此最终输出还是(batch_size, seq_len, d_model)。
        return self.linears[-1](x)
