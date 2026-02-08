import os
from os.path import exists

import spacy
import torch
from torchtext.vocab import build_vocab_from_iterator


def load_tokenizers():
    try:
        spacy_de = spacy.load("de_core_news_sm")
    except IOError:
        os.system("python -m spacy download de_core_news_sm")
        spacy_de = spacy.load("de_core_news_sm")

    try:
        spacy_en = spacy.load("en_core_web_sm")
    except IOError:
        os.system("python -m spacy download en_core_web_sm")
        spacy_en = spacy.load("en_core_web_sm")

    return spacy_de, spacy_en


def load_vocab(spacy_de, spacy_en):
    # 如果文件不存在，则构建字典，否则直接加载词典
    if not exists("vocab.pt"):
        vocab_src, vocab_tgt = build_vocabulary(spacy_de, spacy_en)
        torch.save((vocab_src, vocab_tgt), "vocab.pt")
    else:
        vocab_src, vocab_tgt = torch.load("vocab.pt")
    return vocab_src, vocab_tgt


def tokenize(text, tokenizer):
    """
    功能：调用分词模型 tokenizer 对 text 进行分词
    示例：tokenize("How are you", spacy_en)
    返回：['How', 'are', 'you']
    """

    return [tok.text for tok in tokenizer.tokenizer(text)]


def yield_tokens(data_iter, tokenizer, index):
    """
    从 iterator 之中获取句子，调用分词器进行分词，返回一个 token 列表。
    比如，从 data_iter 之中得到的 from_to_tuple 为：
    ('Zwei junge weiße Männer sind im Freien in der Nähe vieler Büsche.', 'Two young, White males are outside near many bushes.')
    如果 index 为 0，则说明对德语进行分词，返回德语 token 列表，如果 index 为 1，则说明对英语进行分词，返回英语 token 列表
    """

    for from_to_tuple in data_iter:
        yield tokenizer(from_to_tuple[index])


def build_vocabulary(spacy_de, spacy_en):
    # 德语分词方法
    def tokenize_de(text):
        return tokenize(text, spacy_de)

    # 英语分词方法
    def tokenize_en(text):
        return tokenize(text, spacy_en)

    train, val, test = datasets.Multi30k(language_pair=("de", "en"))
    # 调用 datasets.Multi30k 得到三个 Iterators
    print("Building German Vocabulary ...")
    # 调用 PyTorch 函数 build_vocab_from_iterator() 来构建德语词典
    vocab_src = build_vocab_from_iterator(
        # 使用分词器从三个 Iterator 之中获取 token
        yield_tokens(train + val + test, tokenize_de, index=0),
        min_freq=2,
        specials=["<s>", "</s>", "<blank>", "<unk>"],
    )

    print("Building English Vocabulary ...")
    vocab_tgt = build_vocab_from_iterator(
        yield_tokens(train + val + test, tokenize_en, index=1),
        min_freq=2,
        specials=["<s>", "</s>", "<blank>", "<unk>"],
    )

    # 设置缺省 index 为 `<unk>`，分词器无法识别的单词会被归为 `<unk>`
    vocab_src.set_default_index(vocab_src["<unk>"])
    vocab_tgt.set_default_index(vocab_tgt["<unk>"])

    return vocab_src, vocab_tgt  # 返回德语词典和英语词典
