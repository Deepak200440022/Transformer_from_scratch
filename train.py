import torch
import torch.nn as nn

from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter

import warnings
from config import get_weights_file_path, get_config
from model import build_transformer
from tqdm import tqdm
from torch.utils.data import DataLoader

from dataset import BiLingualModel, casual_mask

def get_all_sentences(dataset, lang):
    for item in dataset:
        yield item['translation'][lang]


def get_or_build_tokenizer(config, dataset, lang):
    tokenizer_path = Path(config['tokenizer_file'].format(lang))
    if not Path.exists(tokenizer_path):
        tokenizer = Tokenizer(WordLevel(unk_token='[UNK]'))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = WordLevelTrainer(special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"], min_frequency=2)
        tokenizer.train_from_iterator(get_all_sentences(dataset, lang), trainer=trainer)
        tokenizer.save(str(tokenizer_path))
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))

    return tokenizer

def get_ds(config):
    ds_train_raw = load_dataset("Helsinki-NLP/opus-100", f"{config['src_lang']}-{config['trg_lang']}", split='train')
    ds_valid_raw = load_dataset("Helsinki-NLP/opus-100", f"{config['src_lang']}-{config['trg_lang']}", split='test')

    tokenizer_src = get_or_build_tokenizer(config, ds_train_raw, config["src_lang"])
    tokenizer_trg = get_or_build_tokenizer(config, ds_train_raw, config["trg_lang"])

    ds_train = BiLingualModel(ds_train_raw, tokenizer_src, tokenizer_trg, config['src_lang'], config["trg_lang"], config['seq_len'])
    ds_valid= BiLingualModel(ds_valid_raw, tokenizer_src, tokenizer_trg, config['src_lang'], config["trg_lang"],config['seq_len'])

    max_seq_src = 0
    max_seq_trg = 0

    for item in ds_valid_raw:
        src_ids = tokenizer_src.encode(item['translation'][config["src_lang"]]).ids
        trg_ids= tokenizer_trg.encode(item['translation'][config["trg_lang"]]).ids
        max_seq_src = max(max_seq_src, len(src_ids))
        max_seq_trg = max(max_seq_trg, len(trg_ids))


    for item in ds_valid_raw:
        src_ids = tokenizer_src.encode(item['translation'][config["src_lang"]]).ids
        trg_ids= tokenizer_trg.encode(item['translation'][config["trg_lang"]]).ids
        max_seq_src = max(max_seq_src, len(src_ids))
        max_seq_trg = max(max_seq_trg, len(trg_ids))

    print("Maximum length of source text is :", max_seq_src)
    print("Maximum length of target text is :", max_seq_trg)

    train_dataloader = DataLoader(ds_train, batch_size=config['batch_size'], shuffle=True)
    val_dataloader = DataLoader(ds_valid, batch_size=1, shuffle=True)

    return train_dataloader, val_dataloader, tokenizer_src, tokenizer_trg


def get_model(config, vocab_src_len, vocab_trg_len ):
    model = build_transformer(vocab_src_len, vocab_trg_len, config['seq_len'], config['seq_len'], config["d_model"])
    return model

def train_model(config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"using device {device}")

    Path(config['model_folder']).mkdir(parents=True, exist_ok=True)

    train_dataloader, val_dataloader , src_tokenizer, trg_tokenizer = get_ds(config)
    model = get_model(config, src_tokenizer.get_vocab_size(), trg_tokenizer.get_vocab_size()).to(device)

    writer = SummaryWriter(config['experiment_name'])
    optimizer = torch.optim.Adam(model.parameters(),lr = config["lr"], eps=1e-9)

    initial_epoch = 0
    global_step = 0
    if config["preload"]:
        model_filename = get_weights_file_path(config, config["preload"])
        print(f"Preloading model {model_filename}")
        state = torch.load(model_filename)
        initial_epoch = state['epoch'] + 1
        optimizer.load_state_dict(state['optimizer_state_dict'])
        global_step = state["global_step"]

    loss_fn = nn.CrossEntropyLoss(ignore_index=src_tokenizer.token_to_id('[PAD]'),label_smoothing= 0.1).to(device)

    for epoch in range(initial_epoch, config["num_epoch"]):
        model.train()
        batch_iterator = tqdm(train_dataloader, desc=f"Processing epoch {epoch:02d}")
        for batch in batch_iterator:

            encoder_input = batch["encoder_input"].to(device)
            decoder_input = batch["decoder_input"].to(device)
            encoder_mask = batch["encoder_mask"].to(device)
            decoder_mask = batch['decoder_mask'].to(device)


            encoder_output = model.encoder(encoder_input, encoder_mask)
            decoder_output = model.decoder(encoder_output, encoder_mask, decoder_input, decoder_mask )
            proj_output =  model.project(decoder_output)

            output = batch['output'].to(device)
            loss = loss_fn(proj_output.view(-1, trg_tokenizer.get_vocab_size()), output.view(-1))
            batch_iterator.set_postfix({f"loss": f"{loss.item():6.3f}"})

            writer.add_scalar('train_loss', loss.item(), global_step)
            writer.flush()

            loss.backward()

            optimizer.step()
            optimizer.zero_grad()

            global_step += 1


        model_filename = get_weights_file_path(config, f'{epoch:02d}')
        torch.save({
            'epoch': epoch,
            "model_state_dict":model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            "global_step": global_step
        }, model_filename)

if __name__ =="__main__":

    warnings.filterwarnings('ignore')
    config = get_config()
    train_model(config)