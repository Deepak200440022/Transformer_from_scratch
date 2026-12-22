from datasets import load_dataset

from config import get_config
from dataset import BilingualDataset
from train import get_or_build_tokenizer


def get_ds(config):
    raw = load_dataset("json", data_files={
        "train": "./jesc_train.jsonl",
        "test": "./jesc_test.jsonl",
    },
                       )
    full_train = raw["train"]
    test_raw = raw["test"]

    # validation split
    v  = full_train.train_test_split(test_size=2000, seed= 42)
    train_raw, val_raw = v["train"],v["test"]


    #     build tokenizers
    tokenizer_target = get_or_build_tokenizer(config, train_raw, config["lang_target"])
    tokenizer_src = get_or_build_tokenizer(config, train_raw, config["lang_src"])

    # train_ds = BilingualDataset(train_raw, tokenizer_src, tokenizer_target, config["lang_src"], config["lang_target"], config["seq_len"])
    # val_ds = BilingualDataset(val_raw, tokenizer_src, tokenizer_target, config["lang_src"], config["lang_target"], config["seq_len"])


    max_len_src = 0
    max_len_target = 0

    for item in train_raw:
        src_ids = tokenizer_src.encode(item["translation"][config["lang_src"]]).ids
        target_ids = tokenizer_target.encode(item["translation"][config["lang_target"]]).ids

        max_len_src = max(max_len_src, len(src_ids))
        max_len_target= max(max_len_target, len(target_ids))


    print(f"Max length of source sentence : {max_len_src}")
    print(f"Max length of target sentence : {max_len_target}")


    # train_dataloader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True)
    # val_dataloader = DataLoader(val_ds, batch_size=1, shuffle=True)
    #
    #
    # return train_dataloader, val_dataloader, tokenizer_src, tokenizer_target

get_ds(get_config())