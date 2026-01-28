import os

import torch

from Transformer.train.worker import train_worker


def train_distributed_model(vocab_src, vocab_tgt, spacy_de, spacy_en, config):
    num_gpus = torch.cuda.device_count()
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12356"
    print(f"Number of GPUs detected: {num_gpus}")
    print("Spawning training processes ...")
    mp.spawn(
        train_worker,
        nprocs=num_gpus,
        args=(num_gpus, vocab_src, vocab_tgt, spacy_de, spacy_en, config, True),
    )


def train_model(vocab_src, vocab_tgt, spacy_de, spacy_en, config):
    if config["distributed"]:
        train_distributed_model(  # 分布式训练
            vocab_src, vocab_tgt, spacy_de, spacy_en, config
        )
    else:
        train_worker(  # 使用0号GPU进行单机训练
            0, 1, vocab_src, vocab_tgt, spacy_de, spacy_en, config, False
        )
