from torchtext.vocab import build_vocab_from_iterator


def tokenize(text, tokenizer):
    """
    功能：调用分词模型tokenizer对text进行分词
    示例：tokenize("How are you", spacy_en)
    返回：['How', 'are', 'you']
    """

    return [tok.text for tok in tokenizer.tokenizer(text)]


def yield_tokens(data_iter, tokenizer, index):
    """
    从iterator之中获取句子，调用分词器进行分词，返回一个token列表。
    比如，从data_iter之中得到了from_to_tuple为：
    ('Zwei junge weiße Männer sind im Freien in der Nähe vieler Büsche.', 'Two young, White males are outside near many bushes.')
    如果index为0，则说明对德语进行分词，返回德语token列表，如果index为1，则说明对英语进行分词，返回英语token列表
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
    # 调用datasets.Multi30k得到三个Iterator
    print("Building German Vocabulary ...")
    # 调用PyTorch函数build_vocab_from_iterator()来构建德语词典
    vocab_src = build_vocab_from_iterator(
        # 使用分词器从三个Iterator之中获取token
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

    # 设置缺省index为"<unk>"，分词器无法识别的单词会被归为`<unk>`
    vocab_src.set_default_index(vocab_src["<unk>"])
    vocab_tgt.set_default_index(vocab_tgt["<unk>"])

    return vocab_src, vocab_tgt  # 返回德语词典和英语词典
