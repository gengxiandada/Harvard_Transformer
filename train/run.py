import time

from train.train_state import TrainState


def run_epoch(
        data_iter,  # 可迭代对象，一次返回一个 Batch 对
        model,  # Transformer 模型，EncoderDecoder 类对象
        loss_compute,  # SimpleLossCompute 对象，用于计算损失
        optimizer,  # Adam 优化器。验证时，optimizer 是 DummyOptimizer
        scheduler,  # LambdaLR 对象，用于调整 Adam 的学习率，实现 WarmUp
        mode="train",
        accum_iter=1,  # 多少个 batch 更新一次参数，默认为 1，也就是每个 batch 都对参数进行更新
        train_state=TrainState(),  # TrainState 对象，用于保存一些训练状态
):
    """Train a single epoch."""

    start = time.time()
    total_tokens = 0
    total_loss = 0
    tokens = 0
    num_accum = 0

    # 遍历数据集中的每个 batch
    for i, batch in enumerate(data_iter):
        # 对每个 batch 进行前向传播，等价于 model(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)。
        # 这里的 out 是 Decoder 的输出，并不是 Generator 的输出，因为在 EncoderDecoder 的 forward 中并没有使用 Generator。
        # Generator 的调用放在了 loss_compute 中
        out = model.forward(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)
        """
        调用 loss_compute() 函数来计算每个批次的损失，传入的三个参数分别为：
        1. out: EncoderDecoder的输出
        2. tgt_y: 要被预测的所有 token，例如 src 为 `<bos> I love you <eos>`，则 `tgt_y` 则为 `我 爱 你 <eos>`
        3. num_tokens：这批 batch 中有效 token 的数量，用于对 loss 进行正则化。
        """
        loss, loss_node = loss_compute(out, batch.tgt_y, batch.num_tokens)

        if mode == "train" or mode == "train+log":
            loss_node.backward()  # 计算梯度
            train_state.step += 1  # 记录 step 次数
            train_state.num_samples += batch.src.shape[0]  # 记录样本数量。batch.src.shape[0] 获取的是 Batch size
            train_state.num_tokens += batch.num_tokens  # 记录处理过的 token 数
            # 如果达到了 accum_iter 次，就进行一次参数更新
            if i % accum_iter == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                num_accum += 1
                train_state.accum_step += 1
            # 更新学习率
            scheduler.step()

        total_loss += loss
        total_tokens += batch.num_tokens

        if i % 40 == 1 and (mode == "train" or mode == "train+log"):
            lr = optimizer.param_groups[0]["lr"]
            elapsed = time.time() - start
            start = time.time()
            tokens = 0
        del loss
        del loss_node

    # 返回平均损失和训练状态
    return total_loss / total_tokens, train_state
