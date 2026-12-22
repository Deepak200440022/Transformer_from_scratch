from pathlib import Path


def get_config():
    return {
        "batch_size": 64,
        "num_epoches": 30,
        "lr": 10e-4,
        "seq_len": 64,
        "d_model" : 512,
        "lang_src": "ja",
        "lang_target":"en",
        "model_folder": "weights",
        "model_basename": "model_",
        "preload": None,
        "tokenizer_file": "tokenizer_{0}.json",
        "experiment_name": "runs/tmodel"

    }


def get_weigths_files_path(config,epoch: str):
    model_folder = config["model_folder"]
    model_basename = config["model_basename"]
    model_filename = f"{model_basename}{epoch}.pt"
    return str(Path(".")/model_folder / model_filename)
