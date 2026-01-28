import time

from Transformer.train.train_state import TrainState


def run_epoch(
        data_iter,  # 可迭代对象，一次返回一个Batch对
        model,  # Transformer模型，EncoderDecoder类对象
        loss_compute,  # SimpleLossCompute对象，用于计算损失
        optimizer,  # Adam优化器。验证时，optimizer是DummyOptimizer
        scheduler,  # LambdaLR对象，用于调整Adam的学习率，实现WarmUp
        mode="train",
        accum_iter=1,  # 多少个batch更新一次参数，默认为1，也就是每个batch都对参数进行更新
        train_state=TrainState(),  # TrainState对象，用于保存一些训练状态
):
    """Train a single epoch."""

    start = time.time()
    total_tokens = 0
    total_loss = 0
    tokens = 0
    num_accum = 0

    # 遍历数据集中的每个batch
    for i, batch in enumerate(data_iter):
        # 对每个batch进行前向传播，等价于model(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)。
        # 这里的out是Decoder的输出，并不是Generator的输出，因为在EncoderDecoder的forward中并没有使用generator。
        # generator的调用放在了loss_compute中
        out = model.forward(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)
        """
        调用loss_compute()函数来计算每个批次的损失，传入的三个参数分别为：
        1. out: EncoderDecoder的输出
        2. tgt_y: 要被预测的所有token，例如src为`<bos> I love you <eos>`，则`tgt_y`则为`我 爱 你 <eos>`
        3. num_tokens：这批batch中有效token的数量，用于对loss进行正则化。
        """
        loss, loss_node = loss_compute(out, batch.tgt_y, batch.num_tokens)

        if mode == "train" or mode == "train+log":
            loss_node.backward()  # 计算梯度
            train_state.step += 1  # 记录step次数
            train_state.num_samples += batch.src.shape[0]  # 记录样本数量。batch.src.shape[0]获取的是Batch size
            train_state.num_tokens += batch.num_tokens  # 记录处理过的token数
            # 如果达到了accum_iter次，就进行一次参数更新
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
