from pathlib import Path

import torch
import torch.nn as nn
import torchmetrics

from datasets import load_dataset
from sympy.physics.continuum_mechanics import truss
from tokenizers import Tokenizer
from tokenizers.models import Unigram
from tokenizers.normalizers import NFKC
from tokenizers.pre_tokenizers import Metaspace
from tokenizers.decoders import Metaspace as MetaspaceDecoder
from tokenizers.trainers import UnigramTrainer
from torch.utils.data import DataLoader
# from torch.utils.tensorboard import SummaryWriter
from tqdm.asyncio import tqdm

from config import get_config, get_weigths_files_path
from dataset import BilingualDataset, casual_mask
from model import build_transformer

def run_validation(model, validation_ds,  tokenizer_target, max_len, device, print_msg, global_state, writer, num_examples = 2):
    model.eval()
    count = 0

    source_texts = []
    expected = []
    predicted = []


    # size of the console window
    console_width = 80

    with torch.no_grad():
        for batch in validation_ds:
            count += 1
            encoder_input = batch["encoder_input"].to(device)
            encoder_mask = batch["encoder_mask"].to(device)

            assert encoder_input.size(0) ==1 , "Batch size must of be 1 for Validation!!"

            model_out = beam_search_decoder(model, 3 ,encoder_input, encoder_mask,  tokenizer_target, max_len, device)

            source_text = batch["src_text"][0]
            target_text = batch["target_text"][0]
            model_out_text = tokenizer_target.decode(model_out.detach().cpu().numpy())

            source_texts.append(source_text)
            expected.append(target_text)
            predicted.append(model_out_text)

            # print it in the console
            print_msg("-"* console_width)
            print_msg(f"SOURCE : {source_text}" )
            print_msg(f"TARGET: {target_text}")
            print_msg(f"PREDICTED: {model_out_text}")

            if count == num_examples:
                break

    # if writer:
    #     Character error rate
    #     cer = torchmetrics.CharErrorRate()(predicted, expected)
    #     writer.add_scalar("validation cer", cer, global_state)
    #
    #     Word error rate
        # wer = torchmetrics.WordErrorRate()(predicted, expected)
        # writer.add_scalar("validation wer", wer, global_state)
        #
        # BLEU (refs must be list of lists)
        # bleu = torchmetrics.BLEUScore()(predicted, [[e] for e in expected])
        # writer.add_scalar("validation BLEU", bleu, global_state)
        #
        # writer.flush()




def beam_search_decoder(model, beam_size, source, source_mask, tokenizer_target ,max_len, device ):
    sos_idx = tokenizer_target.token_to_id("[SOS]")
    eos_idx = tokenizer_target.token_to_id("[EOS]")


    # Precompute the encoder once and then use it everytime to predict the new token
    encoder_output = model.encode(source, source_mask)

    # initialize the decoder input
    decoder_input = torch.empty(1,1).fill_(sos_idx).type_as(source).to(device)
    candidates= [(decoder_input, 0.0)]  # (sequence, cumulative log-prob)
    while True:
        if any(cand.size(1) == max_len for cand, _ in candidates):
            break

        new_candidates = []

        for candidate, score in candidates:
            if candidate[0,-1].item() == eos_idx:
                new_candidates.append((candidate, score))
                continue

            candidate_mask = casual_mask(candidate.size(1)).type_as(source_mask).to(device)
            out = model.decode(encoder_output, source_mask, candidate, candidate_mask)
            prob = model.project(out[:, -1])

            topk_prob , topk_indx = torch.topk(prob, beam_size, dim=1)

            for i in range(beam_size):
                token = topk_indx[0][i].unsqueeze(0).unsqueeze(0)
                token_prob = topk_prob[0][i].item()
                new_candidates.append((torch.cat([candidate, token], dim=1), score + token_prob))

        candidates = sorted(new_candidates, key= lambda x: x[1], reverse=True)[:beam_size]

        if all(c[0,-1].item() == eos_idx for c,_ in candidates):
            break

    best_seq , best_score = candidates[0]
    return best_seq.squeeze(0)



def get_all_sentences(ds, lang):
    for item in ds:
        yield item["translation"][lang]

def get_or_build_tokenizer(config, ds , lang):
    tokenizer_path = Path(config["tokenizer_file"].format(lang))

    if not Path.exists(tokenizer_path):
        tokenizer = Tokenizer(Unigram())
        tokenizer.normalizer = NFKC()
        tokenizer.pre_tokenizer = Metaspace()
        tokenizer.decoder = MetaspaceDecoder()
        trainer = UnigramTrainer(
            vocab_size=16000,
            unk_token="[UNK]",
            special_tokens=["[UNK]","[PAD]","[SOS]", "[EOS]" ]
        )
        tokenizer.train_from_iterator(get_all_sentences(ds, lang), trainer=trainer)
        tokenizer.save(str(tokenizer_path))

    else :
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return tokenizer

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

    train_ds = BilingualDataset(train_raw, tokenizer_src, tokenizer_target, config["lang_src"], config["lang_target"], config["seq_len"])
    val_ds = BilingualDataset(val_raw, tokenizer_src, tokenizer_target, config["lang_src"], config["lang_target"], config["seq_len"])
    test_ds = BilingualDataset(test_raw, tokenizer_src, tokenizer_target, config["lang_src"],config["lang_target"], config["seq_len"])



    max_len_src = 0
    max_len_target = 0

    for item in train_raw:
        src_ids = tokenizer_src.encode(item["translation"][config["lang_src"]]).ids
        target_ids = tokenizer_target.encode(item["translation"][config["lang_target"]]).ids

        max_len_src = max(max_len_src, len(src_ids))
        max_len_target= max(max_len_target, len(target_ids))


    print(f"Max length of source sentence : {max_len_src}")
    print(f"Max length of target sentence : {max_len_target}")


    train_dataloader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True, num_workers=8,pin_memory=True, persistent_workers=True, prefetch_factor=4)
    val_dataloader = DataLoader(val_ds, batch_size=1, shuffle=True)
    test_dataloader = DataLoader(test_ds, batch_size=1 ,shuffle=False)



    return train_dataloader, val_dataloader, test_dataloader,  tokenizer_src, tokenizer_target



def get_model(config, vocab_src_len,vocab_target_len ):
    model = build_transformer(vocab_src_len, vocab_target_len, config["seq_len"], config["seq_len"], config["d_model"])
    return model




def train_model(config):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    #define the device gpu or cpu
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device {device}")

    # Folder path
    Path(config['model_folder']).mkdir(parents=True, exist_ok=True)

    train_dataloader, val_dataloader, test_dataloader ,tokenizer_src, tokenizer_target = get_ds(config)


    model = get_model(config, tokenizer_src.get_vocab_size(), tokenizer_target.get_vocab_size()).to(device)

    # writer = SummaryWriter(config["experiment_name"])

    optimizer= torch.optim.Adam(model.parameters(), lr= config["lr"], eps = 1e-9)

    initial_epoch = 0
    global_step= 0

    if config["preload"]:
        model_filename = get_weigths_files_path(config,config["preload"])
        print(f"Preloading model {model_filename}")
        state = torch.load(model_filename, map_location=device)
        initial_epoch = state["epoch"] + 1
        optimizer.load_state_dict(state['optimizer_state_dict'])
        global_step = state["global_step"]
        model.load_state_dict(state["model_state_dict"])

    loss_fn = nn.CrossEntropyLoss(ignore_index=tokenizer_src.token_to_id('[PAD]'), label_smoothing=0.1 ).to(device)

    for epoch in range(initial_epoch, config["num_epoches"]):
        model.train()
        batch_iterator = tqdm(train_dataloader, desc=f'Processing epoch {epoch:02d}')

        for batch in batch_iterator:
            encoder_input = batch["encoder_input"].to(device, non_blocking=True)  # (Batch , seq_len)
            decoder_input = batch["decoder_input"].to(device, non_blocking=True)  # (Batch, seq_len)
            encoder_mask = batch["encoder_mask"].to(device, non_blocking=True) # (B, 1, 1,  seq_len)
            decoder_mask = batch["decoder_mask"].to(device, non_blocking=True) # (Batch, 1,  seq_len, seq_len)

            label = batch["label"].to(device, non_blocking=True) # (B, seq_len)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                encoder_output = model.encode(encoder_input, encoder_mask)
                decoder_output = model.decode(encoder_output, encoder_mask, decoder_input, decoder_mask) # (B, seq_len, d_model)

                proj_output = model.project(decoder_output) # (B, seq_len ,targ_voc_size)


            #(B , seq_len, target_vocb_size) -> (B, seq_len * target_vocb_size)
            loss = loss_fn(proj_output.view(-1, tokenizer_target.get_vocab_size()), label.view(-1))

            # log the loss every 100 steps (loss.item() forces a device sync)
            if global_step % 100 == 0:
                batch_iterator.set_postfix(loss=f"{loss.item():.4f}")

            # back propagation
            loss.backward()


            # weight update
            optimizer.step()
            optimizer.zero_grad()



            global_step +=1

        run_validation(model, val_dataloader, tokenizer_target, config["seq_len"], device, lambda msg: batch_iterator.write(msg), global_step, None)

        # saving the model
        model_filename = get_weigths_files_path(config, f'{epoch:02d}')

        torch.save(
            {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                "global_step": global_step,

            }, model_filename
        )

    run_test(model, test_dataloader, tokenizer_target, config["seq_len"], device,
             beam_size=3, max_samples=500, writer=None, global_state=global_step)



def run_test(model, test_dataloader, tokenizer_target, max_len, device, beam_size=3, max_samples = None, num_print= 5, writer = None, global_state= 0):
    model.eval()
    expected=[]
    predicted =[]


    with torch.no_grad():
        for i , batch  in enumerate(tqdm(test_dataloader, desc= "Testing")):
            if max_samples is not None and i >= max_samples:
                break

            encoder_input = batch["encoder_input"].to(device)
            encoder_mask = batch["encoder_mask"].to(device)

            model_out = beam_search_decoder(model, beam_size , encoder_input, encoder_mask,
                                            tokenizer_target, max_len, device)

            target_text = batch["target_text"][0]
            model_out_text = tokenizer_target.decode(model_out.detach().cpu().numpy())

            expected.append(target_text)
            predicted.append(model_out_text)

            if i < num_print:
                print("-" * 80)
                print(f"SOURCE:    {batch['src_text'][0]}")
                print(f"TARGET:    {target_text}")
                print(f"PREDICTED: {model_out_text}")

    cer = torchmetrics.CharErrorRate()(predicted, expected)
    wer = torchmetrics.WordErrorRate()(predicted, expected)
    bleu = torchmetrics.BLEUScore()(predicted, [[e] for e in expected])

    print("=" * 80)
    print(f"TEST CER: {cer:.4f} | WER: {wer:.4f} | BLEU: {bleu:.4f}")

    # if writer:
    #     writer.add_scalar("test cer", cer, global_state)
    #     writer.add_scalar("test wer", wer, global_state)
    #     writer.add_scalar("test BLEU", bleu, global_state)
    #     writer.flush()



if __name__ == '__main__':
    config = get_config()
    train_model(config)

