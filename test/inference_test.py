import torch


from model import make_model
from utils import subsequent_mask


def inference_test():
    test_model = make_model(11, 11, 2)
    test_model.eval()

    src = torch.LongTensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    src_mask = torch.ones(1, 1, 10)

    memory = test_model.encode(src, src_mask)
    ys = torch.zeros(1, 1).type_as(src)

    # 循环调用解码器来预测下一个 token。例如：假设我们要将 “I love you” 翻译成
    # “我爱你”，则第一次的 `ys` 为 (<bos>)，然后输出为 “I” 。然后第二次 `ys` 为 (<bos>, I)
    # 输出为 "love"，依次类推，直到 decoder 输出 “<eos>” 或达到句子长度。
    for i in range(9):
        # 将编码器的输出 memory 和之前解码器的所有输出作为参数，让解码器来预测下一个 token
        out = test_model.decode(
            # ys 就是 Decoder 之前的所有输出
            memory, src_mask, ys, subsequent_mask(ys.size(1)).type_as(src.data)
        )
        # 将 Decoder 的输出送给 generator 进行预测。这里只取最后一个词的输出进行预测。
        # 因为传入 tgt 的词数是变化的，第一次是 (<bos>)，第二次是 (<bos>, I)
        # 所以输出 out 的维度也是变化的，变化的就是 (batch_size, 词数，词向量) 中词数这个维度
        prob = test_model.generator(out[:, -1])
        # 取出数值最大的那个 token，它的 index 在词典中对应的词就是预测结果
        _, next_word = torch.max(prob, dim=1)
        # 取出预测结果
        next_word = next_word.data[0]
        # 将这一次的预测结果和之前的拼到一块，作为之后 Decoder 的输入
        ys = torch.cat(
            [ys, torch.empty(1, 1).type_as(src.data).fill_(next_word)], dim=1
        )

    print("Example Untrained Model Prediction:", ys)
    print("run ended")


inference_test()
