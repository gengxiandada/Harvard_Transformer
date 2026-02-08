import torch

from tokenizer import tokenize


class DataLoader:
    def __init__(self):
        pass


def collate_batch(
        batch,  # 句子对的列表。比如[(源句子 1, 目标句子 1), (源句子 2, 目标句子 2), ......]，列表大小为 batch size
        src_pipeline,  # 德语分词功能，即 spacy_de 的封装器
        tgt_pipeline,  # 英语分词功能，即 spacy_en 的封装器
        src_vocab,  # 德语词典，Vocab 对象
        tgt_vocab,  # 英语词典，Vocab 对象
        device,
        max_padding=128,  # 序列最大长度
        bos_id=0,
        eos_id=1,
        pad_id=2,
):
    bos_id = torch.tensor([bos_id], device=device)
    eos_id = torch.tensor([eos_id], device=device)
    src_list, tgt_list = [], []

    for (_src, _tgt) in batch:
        processed_src = torch.cat(
            [bos_id, torch.tensor(
                src_vocab(src_pipeline(_src)),
                dtype=torch.int64,
                device=device), eos_id],
            dim=0
        )
        processed_tgt = torch.cat(
            [bos_id, torch.tensor(
                tgt_vocab(tgt_pipeline(_tgt)),
                dtype=torch.int64,
                device=device), eos_id],
            dim=0
        )

        # 如果序列长度大于 max_padding，则截断；如果小于 max_padding，则填充
        src_list.append(
            pad(
                processed_src,
                (0, max_padding - len(processed_src)),
                value=pad_id
            )
        )
        tgt_list.append(
            pad(
                processed_tgt,
                (0, max_padding - len(processed_tgt)),
                value=pad_id
            )
        )

    # 把列表堆叠在一起
    src = torch.stack(src_list)
    tgt = torch.stack(tgt_list)

    return src, tgt


def create_dataloaders(
        device,
        vocab_src,  # 源词表（德语词表）
        vocab_tgt,  # 目标词表（英语词表）
        spacy_de,  # 德语分词器
        spacy_en,  # 英语分词器
        batch_size=12000,  # 批次大小
        max_padding=128,  # 句子最大填充长度
        is_distributed=False,
):
    # 德语分词函数，其会调用德语分词器对语句进行分词
    def tokenize_de(text):
        return tokenize(text, spacy_de)

    # 英语分词函数，其会调用英语分词器对语句进行分词
    def tokenize_en(text):
        return tokenize(text, spacy_en)

    # 定义构建 batch 功能，即把若干数据聚集成一个 batch
    def collate_fn(batch):
        return collate_batch(
            batch,
            tokenize_de,
            tokenize_en,
            vocab_src,  # 源词表（德语词表）
            vocab_tgt,  # 目标词表（英语词表）
            device,
            max_padding=max_padding,
            pad_id=vocab_src.get_stoi()["<blank>"],
        )

    # 加载数据集
    train_iter, valid_iter, test_iter = datasets.Multi30k(
        language_pair=("de", "en")
    )

    # 将 train_iter 转换为 map
    train_iter_map = to_map_style_dataset(
        train_iter
    )  # DistributedSampler needs a dataset len()
    train_sampler = (
        DistributedSampler(train_iter_map) if is_distributed else None
    )
    valid_iter_map = to_map_style_dataset(valid_iter)
    valid_sampler = (
        DistributedSampler(valid_iter_map) if is_distributed else None
    )

    # 构建训练数据加载器
    train_dataloader = DataLoader(
        train_iter_map,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        collate_fn=collate_fn,
    )
    # 构建验证数据加载器
    valid_dataloader = DataLoader(
        valid_iter_map,
        batch_size=batch_size,
        shuffle=(valid_sampler is None),
        sampler=valid_sampler,
        collate_fn=collate_fn,
    )
    return train_dataloader, valid_dataloader
