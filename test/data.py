import torch

from train.batch import Batch


def data_gen(v_size, batch_size, num_batches):
    """
    生成一组随机数据。（该方法仅用于 Demo）
    :param v_size: 词典的大小
    :param batch_size
    :param num_batches: 生成多少个 batch
    :return: yield 一个 Batch 对象
    """

    # 生成 num_batches 个batch
    for i in range(num_batches):
        # 生成一组输入数据
        data = torch.randint(1, v_size, size=(batch_size, 10))
        # 将每行的第一个词都改为 0，即 "<bos>"
        data[:, 0] = 0
        # 该数据不需要梯度下降
        src = data.requires_grad_(False).clone().detach()
        tgt = data.requires_grad_(False).clone().detach()
        # 返回一个 Batch 对象
        yield Batch(src, tgt, 2)


data_gen(15, 3, 4)
