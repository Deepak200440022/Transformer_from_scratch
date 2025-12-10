import torch
import torch.nn as nn
import math

from mpmath.calculus.differentiation import hsteps
from torch.ao.nn.quantized import Dropout
from torch.nn.functional import dropout


class InputEmbedding(nn.Module):
    def __init__(self, d_model: int,voc_size: int)-> None:
        super().__init__()
        self.d_model= d_model
        self.voc_size = voc_size
        self.emb = nn.Embedding(voc_size, d_model)

    def forward(self,x):
        return self.emb(x) * math.sqrt(self.d_model)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int,seq_len : int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(seq_len, d_model)

        positions = torch.arange(0,seq_len, dtype=torch.float).unsqueeze(1)


        div_term = torch.exp(torch.arange(0,d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(positions* div_term)
        pe[:, 1::2] = torch.cos(positions* div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):

        x = x+(self.pe[:, :x.shape[1],:]).requires_grad_(False)
        return self.dropout(x)



class LayerNormalization(nn.Module):
    def __init__(self, eps: float = 10**-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1))
        self.beta = nn.Parameter(torch.zeros((1)))


    def forward(self, x):
        mean = x.mean(dim= -1, keepdim = True)
        std = x.std(dim = -1, keepdim=True)

        return self.gamma * (x -mean )/ (std+ self.eps) + self.beta

class FeedFordarLayer(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.layer_1 = nn.Linear(d_model, d_ff)
        self.layer_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.layer_2(self.dropout(torch.relu(self.layer_1(x))))


class MultiHeadAttentionModel(nn.Module):
    def __init__(self, h:int,  d_model:int, dropout: float):
        super().__init__()
        self.h = h
        self.d_model = d_model
        self.dropout = nn.Dropout(dropout)
        self.d_k = self.d_model// h

        assert self.d_model % h ==0 , "d_model is not divisible by h"

        self.w_q = nn.Linear(self.d_model, self.d_model)
        self.w_k = nn.Linear(self.d_model, self.d_model)
        self.w_v = nn.Linear(self.d_model, self.d_model)
        self.w_o = nn.Linear(self.d_model, self.d_model)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def attention(query, key, value, mask , dropout : nn.Dropout):
        d_k = query.shape[-1]
        attention_score =( query @ key.transpose(-2,-1))/ math.sqrt(d_k)
        if mask is not None:
            attention_score.masked_fill_(mask ==0 , -1e9)
        attention_score = attention_score.softmax(dim = -1)
        if dropout is not None:
            attention_score = dropout(attention_score)


        return (attention_score @ value), attention_score

    def forward(self, k, v, q, mask):
        query = self.w_q(q)
        key = self.w_k(k)
        value = self.w_v(v)

        query = query.view(query.shape[0], query.shape[1], self.h, self.d_k).tanspose(1, 2)
        key= query.view(key.shape[0], key.shape[1], self.h, self.d_k).tanspose(1, 2)
        value= query.view(value.shape[0], value.shape[1],self.h, self.d_k).tanspose(1,2)
        x, attention_score = MultiHeadAttentionModel.attention(query, key, value, mask, self.dropout)
        x = x.transpose(1,2).contiguous().view(x.shape[0], -1, self.d_k * self.h)

        return self.w_o(x)


class ResidualLayer(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization()
    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))



class EndoderBlock(nn.Module):
    def __init__(self, selfattention: MultiHeadAttentionModel, feedforward: FeedFordarLayer, dropout : float):
        super().__init__()
        self.attentionblock = selfattention
        self.ff_layer = feedforward
        self.residual_connection = nn.ModuleList([ResidualLayer(dropout) for _ in range(2)])

    def forward(self,x, src_mask):
        x = self.residual_connection[0](x, lambda x: self.attentionblock(x,x,x,src_mask))
        x = self.residual_connection[1](x, self.ff_layer)
        return x

class Encoder(nn.Module):
    def __init__(self, layer : nn.ModuleList):
        super().__init__()
        self.layers = layer
        self.norm = LayerNormalization()

    def forward(self,x ,mask):
        for layer in self.layers:
            x = layer(x, mask)

        return self.norm(x)

class DecoderBlock(nn.Module):
    def __init__(self, selfattention: MultiHeadAttentionModel, cross_attention : MultiHeadAttentionModel,feedforward: FeedFordarLayer, dropout : float):
        super().__init__()
        self.attentionblock = selfattention
        self.ff_layer = feedforward
        self.crossattentionblock = cross_attention
        self.residual_connection = nn.ModuleList([ResidualLayer(dropout) for _ in range(3)])

    def forward(self,x, encoder_output, src_mask, target_mask):
        x = self.residual_connection[0](x, lambda x: self.attentionblock(x,x,x,target_mask))
        x = self.residual_connection[1](x, lambda x: self.attentionblock(x,encoder_output, encoder_output, src_mask))
        x = self.residual_connection[2](x, self.ff_layer)
        return x

class Decoder(nn.Module):
    def __init__(self, layer : nn.ModuleList):
        super().__init__()
        self.layers = layer
        self.norm = LayerNormalization()

    def forward(self,x , encoder_output, src_mask,target_mask):
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, target_mask)

        return self.norm(x)

class ProjectionLayer(nn.Module):
    def __init__(self, d_model: int, voc_size :int):
        super().__init__()
        self.proj = nn.Linear(d_model, voc_size)

    def forward(self, x):
        return torch.log_softmax(self.proj(x), dim=-1)


class Tranformer(nn.Module):
    def __init__(self, encoder: Encoder, decoder : Decoder, porjection_layer : ProjectionLayer, src_emb : InputEmbedding, tgt_emb : InputEmbedding, src_pos: PositionalEncoding, tgt_pos: PositionalEncoding)->None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_emb = src_emb
        self.tgt_emb = tgt_emb
        self.src_pos = src_pos
        self.tgt_pos = tgt_pos
        self.projectionLayer = porjection_layer

    def encoder(self, src, src_mask):
        src = self.src_emb(src)
        src = self.src_pos(src)
        return self.encoder(src, src_mask)

    def decoder(self, encoder_output, tgt, src_mask, tgt_mask):
        tgt = self.tgt_emb(tgt)
        tgt = self.tgt_pos(tgt)
        return(self.decoder(tgt, encoder_output, src_mask,tgt_mask))
    def project(self,x):
        return self.projectionLayer(x)


def build_transformer(src_voc_size :int, tgt_voc_size : int, src_seq_len : int, tgt_seq_len : int, d_model: int = 512, N: int= 6, h: int = 8, dropout :float = 0.1, d_ff = 2048)-> Tranformer:
    src_embbed = InputEmbedding(d_model,src_voc_size)
    trg_embbed = InputEmbedding(d_model, tgt_voc_size)

    src_pos = PositionalEncoding(d_model, src_seq_len, dropout)
    trg_pos = PositionalEncoding(d_model, tgt_seq_len, dropout)

    encoder_blocks = []
    for _ in range(N):
        encoder_self_attention_block = MultiHeadAttentionModel(d_model=d_model, h=h, dropout=dropout)
        feed_forward_layer = FeedFordarLayer(d_model=d_model,d_ff=d_ff, dropout=dropout )
        encoder_block = EndoderBlock(selfattention=encoder_self_attention_block, feedforward=feed_forward_layer, dropout=dropout)
        encoder_blocks.append(encoder_block)


    decoder_blocks= []
    for _ in range(N):
        decoder_self_attention_block = MultiHeadAttentionModel(d_model=d_model, h=h, dropout=dropout)
        decocer_cross_attention_block = MultiHeadAttentionModel(d_model=d_model, h=h, dropout=dropout)
        feed_forward_layer = FeedFordarLayer(d_model=d_model,d_ff=d_ff, dropout=dropout )
        decoder_block =DecoderBlock(selfattention=decoder_self_attention_block, cross_attention= decocer_cross_attention_block, feedforward=feed_forward_layer, dropout=dropout)
        decoder_blocks.append(decoder_block)

    encoder = Encoder(nn.ModuleList(encoder_blocks))
    decoder = Decoder(nn.ModuleList(decoder_blocks))

    projection_layer = ProjectionLayer(d_model=d_model, voc_size= tgt_voc_size)

    transformer = Tranformer(encoder, decoder, projection_layer, src_embbed, trg_embbed, src_pos , trg_pos)

    for p in transformer.parameters():
        if p.dim() >1:
            nn.init.xavier_uniform_(p)

    return transformer


