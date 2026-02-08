import torch
from torch import nn


class LabelSmoothingLoss(nn.Module):
    """Implement label smoothing."""

    def __init__(self, voc_size, padding_idx, smoothing=0.0):
        """
        :param voc_size: 目标语言词典大小。
        :param padding_idx: <pad> 在词典中对应的序号
        :param smoothing: 平滑因子，0 表示不做平滑处理
        """

        super(LabelSmoothingLoss, self).__init__()
        self.voc_size = voc_size
        self.padding_idx = padding_idx
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing
        self.criterion = nn.KLDivLoss(reduction='sum')  # 最终使用的 loss function
        self.true_dist = None  # 平滑后的标签

    def forward(self, x, target):
        """
        x: generator 输出的概率分布。形状为 (batch_size, voc_size)
        target: 目标真值标签，内容是 token index。形状为 (batch_size)
        """

        # 确保 generator 的输出维度和词典大小一致，否则后面计算 loss 的时候就会出错
        assert x.size(1) == self.voc_size

        # 创建一个与 x 有相同形状的张量
        true_dist = x.data.clone()
        # 将 true_dist 全部填充为 self.smoothing / (self.voc_size - 2)
        """
        假设 smoothing=0.2，词表大小为 6，batch size 为 2
        则 true_dist 全部填充为 0.2 / (6 - 2) = 0.05，此时 true_dist 为：
        [[0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
         [0.05, 0.05, 0.05, 0.05, 0.05, 0.05]]
        """
        true_dist.fill_(self.smoothing / (self.voc_size - 2))  # K - 2 = 6 - 2

        """
        target.data.unsqueeze(1) 会给 target.data 增加一维，假设 target.data 是 [2,3]，则 target.data.unsqueeze(1) 的结果是 [[2],[3]]
        将 true_dist 的第一个 1 维度上与 target.data.unsqueeze(1) 对应的值变为 self.confidence。
        假设此例中 target.data.unsqueeze(1) 为 [[2], [3]]，即 2 个数据的标签分别为 2，3，就是把 true_dist 上设置为 self.confidence，则 true_dist 执行过 scatter 后变为:
        [[0.05, 0.05, 0.8, 0.05, 0.05, 0.05],
         [0.05, 0.05, 0.05, 0.8, 0.05, 0.05]]
        """
        true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)  # 1 代表作用到第一个维度上
        # 将 <pad> 所在的 index 填充为 0
        true_dist[:, self.padding_idx] = 0

        # 找出 target 中为 <pad> 的标签。例如 target 为 ['i', 'love', 'you', '<pad>', '<pad>']，mask 则为 [[3], [4]]，表示第 3 个和第 4 个为空格。
        mask = torch.nonzero(target.data == self.padding_idx)
        if mask.dim() > 0:
            # 将 <pad> 所在的 label 设置为 0
            true_dist.index_fill_(0, mask.squeeze(), 0.0)
        # 保存平滑标签后的 label
        self.true_dist = true_dist

        """
        使用平滑后的标签计算损失
        由于对 `<pad>` 部分进行了 mask，所以这部分不会参与损失计算
        """
        return self.criterion(x, true_dist.clone().detach())

# label_smoothing_loss = LabelSmoothingLoss(voc_size=6, padding_idx=2, smoothing=0.2)
# x = torch.tensor([
#     [1,2,3,4,5,6],
#     [6,5,4,3,2,1],
#     [3,4,5,2,3,4],
#     [1,2,3,4,5,6],
#     [6,5,4,3,2,1],
#     [3,4,5,2,3,4],
#     [1,2,3,4,5,6]
# ], dtype=torch.float)
# target = torch.tensor([1,5,4,5,2,2,2], dtype=torch.int64)
# result = label_smoothing_loss.forward(x, target)
# print(result)
