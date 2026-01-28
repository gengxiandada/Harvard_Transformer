import torch


def data_gen(v_size, batch_size, batches_num):
    """
    生成一组随机数据。（该方法仅用于Demo）
    :param v_size: 词典的大小
    :param batch_size
    :param batches_num: 生成多少个batch
    :return: yield一个Batch对象
    """

    for i in range(batches_num):
        data = torch.randint(1, v_size, size=(batch_size, 10))
        data[:, 0] = 1  # 将每行的第一个词都改为1，即"<bos>"
        src = data.requires_grad_(False).clone().detach()
        tgt = data.requires_grad_(False).clone().detach()

        yield src, tgt


data_gen(15, 3, 4)
