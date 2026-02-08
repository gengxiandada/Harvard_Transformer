class SimpleLossCompute:
    """A simple loss compute and train function."""

    def __init__(self, generator, criterion):
        self.generator = generator  # Generator 类对象，依据解码器的输出预测下一个 token
        self.criterion = criterion  # LabelSmoothingLoss 类对象，对标签进行平滑和计算损失

    def __call__(self, x, y, num_tokens):
        """
        x: 解码器的输出
        y: tgt_y，要被预测的所有 token，例如 src 为 `<bos>我吃了一个苹果<eos>`，则 tgt_y 是 "I ate an apple<eos>"
        num_tokens: batch.num_tokens, 一个 batch 中的有效 token 数
        """

        x = self.generator(x)  # 生成预测输出
        # 首先使用 KLDivLoss 进行损失计算，随后除以 batch.num_tokens 对损失进行正则化。
        s_loss = self.criterion(x.contiguous().view(-1, x.size(-1)), y.contiguous().view(-1)) / num_tokens  # 对损失进行正则化

        return s_loss.data * num_tokens, s_loss
