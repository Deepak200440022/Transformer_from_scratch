import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


class BilingualDataset(Dataset):
    """Pre-tokenized bilingual dataset.

    Tokenization happens once in __init__ using the batched (Rust) encoder,
    and the padded tensors are cached, so __getitem__ is a cheap lookup
    instead of re-tokenizing every sentence on every epoch.
    """

    def __init__(self, ds, tokenizer_src, tokenizer_target, src_lang, target_lang, seq_len) -> None:
        super().__init__()

        self.ds = ds
        self.seq_len = seq_len
        self.src_lang = src_lang
        self.target_lang = target_lang

        self.sos_id = tokenizer_src.token_to_id('[SOS]')
        self.eos_id = tokenizer_src.token_to_id('[EOS]')
        self.pad_id = tokenizer_src.token_to_id('[PAD]')

        # collect raw texts once
        src_texts = []
        tgt_texts = []
        for item in ds:
            src_texts.append(item["translation"][self.src_lang])
            tgt_texts.append(item["translation"][self.target_lang])

        # batched encoding (fast, single Rust call per chunk)
        enc_ids = [enc.ids for enc in tokenizer_src.encode_batch(src_texts)]
        dec_ids = [enc.ids for enc in tokenizer_target.encode_batch(tgt_texts)]

        n = len(src_texts)
        encoder_inputs = np.full((n, seq_len), self.pad_id, dtype=np.int32)
        decoder_inputs = np.full((n, seq_len), self.pad_id, dtype=np.int32)
        labels = np.full((n, seq_len), self.pad_id, dtype=np.int32)

        # truncate over-long sentences instead of crashing
        max_enc = seq_len - 2  # room for [SOS] ... [SOS]
        max_dec = seq_len - 1  # room for [SOS] ...

        for i in range(n):
            enc = enc_ids[i][:max_enc]
            dec = dec_ids[i][:max_dec]

            # encoder: [SOS] + tokens + [SOS] + pad
            encoder_inputs[i, 0] = self.sos_id
            encoder_inputs[i, 1:1 + len(enc)] = enc
            encoder_inputs[i, 1 + len(enc)] = self.sos_id

            # decoder: [SOS] + tokens + pad
            decoder_inputs[i, 0] = self.sos_id
            decoder_inputs[i, 1:1 + len(dec)] = dec

            # label: tokens + [EOS] + pad
            labels[i, :len(dec)] = dec
            labels[i, len(dec)] = self.eos_id

        self.encoder_inputs = torch.from_numpy(encoder_inputs)
        self.decoder_inputs = torch.from_numpy(decoder_inputs)
        self.labels = torch.from_numpy(labels)

        self._casual_mask_cache: dict[int, Tensor] = {}

    def __len__(self):
        return len(self.ds)

    def _casual_mask(self, size: int) -> Tensor:
        if size not in self._casual_mask_cache:
            self._casual_mask_cache[size] = casual_mask(size)
        return self._casual_mask_cache[size]

    def __getitem__(self, index) -> dict[str, Tensor]:
        encoder_input = self.encoder_inputs[index].long()
        decoder_input = self.decoder_inputs[index].long()
        label = self.labels[index].long()

        item = self.ds[index]

        return {
            "encoder_input": encoder_input, # (seq_len)
            "decoder_input": decoder_input, # (seq_len)
            "encoder_mask": (encoder_input != self.pad_id).unsqueeze(0).unsqueeze(0).int(), # (1,1, seq_len)
            "decoder_mask": (decoder_input != self.pad_id).unsqueeze(0).unsqueeze(0).int() & self._casual_mask(decoder_input.size(0)), # (1,1, seq_len, seq_len)
            "label": label, # (seq_len)
            "src_text": item["translation"][self.src_lang],
            "target_text": item["translation"][self.target_lang]
        }


def casual_mask(size):
    mask = torch.triu(torch.ones(1, size, size), diagonal=1).type(torch.int)
    return mask == 0
