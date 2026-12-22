import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from config import get_config, get_weigths_files_path
from train import get_ds, get_model, run_test


def main(epoch="29", beam_size=3, max_samples=None):
    config = get_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device {device}")

    # builds dataloaders and loads the saved tokenizers
    _, _, test_dataloader, tokenizer_src, tokenizer_target = get_ds(config)

    model = get_model(config, tokenizer_src.get_vocab_size(),
                      tokenizer_target.get_vocab_size()).to(device)

    path = get_weigths_files_path(config, epoch)
    print(f"Loading {path}")
    state = torch.load(path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    run_test(model, test_dataloader, tokenizer_target, config["seq_len"], device,
             beam_size=beam_size, max_samples=max_samples, num_print=10)


if __name__ == "__main__":
    main(epoch="29", beam_size=3, max_samples=None)