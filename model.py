import math

import torch
import torch.nn as nn


class InputEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model : int):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)


    def forward(self, x):
        return self.embedding(x) * math.sqrt(self.d_model)
    
    
class PositionalEncoding(nn.Module):
    def __init__(self, d_model : int , seq_length : int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.seq_length = seq_length
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(seq_length , d_model)

        # Numerator
        top_pos = torch.arange(0, seq_length, dtype= torch.float).unsqueeze(1)

        # denominator
        div = torch.exp(
            torch.arange(0, d_model, 2).float() *
            (-math.log(10000) / d_model)
        )

        pe[:, ::2] = torch.sin(top_pos * div)
        pe[:, 1::2] = (torch.cos(top_pos * div))

        pe = pe.unsqueeze(0)  # ( 1, seq_length, d_model)

        self.register_buffer("pe",pe )


    def forward(self, x):
        x = x + (self.pe[:, :x.shape[1], : ]).requires_grad_(False)
        return self.dropout(x)


class LayerNormalization(nn.Module):
    def __init__(self, eps  = 10 ** -6):
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(1))
        self.beta = nn.Parameter(torch.zeros(1))



    def forward(self, x):

        mean = x.mean(dim = -1 , keepdim= True)
        std = x.std(dim = -1, keepdim= True)

        return self.alpha * ( x - mean) / (std + self.eps) + self.beta



class FeedForwardBlock(nn.Module):
    def __init__(self, d_ff : int , d_model : int, dropout : float):
        super().__init__()

        # layer one or up projection
        self.linear_1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)

        # layer two or down projection
        self.linear_2 = nn.Linear(d_ff, d_model)


    def forward(self, x):
        # (batch, seq , d_model ) -> (batch, seq , d_ff) -> (batch , seq, d_model)

        return self.linear_2(       # up projection
            self.dropout(
                torch.relu(          # RELU
                    self.linear_1(x)  # down projection 
                )
            )
        )



class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int , head : int, dropout : float):
        super().__init__()

        self.d_model = d_model
        self.head = head
        assert d_model % head == 0, "d_model is not divisible by head"

        self.d_k = d_model // head
        self.w_k = nn.Linear(d_model, d_model) # Wk
        self.w_q = nn.Linear(d_model, d_model) # Wq
        self.w_v = nn.Linear(d_model, d_model) # Wv
        self.w_o = nn.Linear(d_model, d_model) # Wo


        self.dropout = nn.Dropout(dropout)


    @staticmethod
    def attention(key , query, value, mask , dropout: nn.Dropout):

        # d_k = query.shape[-1]
        #
        # (batch, head, seq_len, d_k )  -- > (batch, head, seq_len, seq_len)
        # attention_scores = (query @ key.transpose(-2,-1)) / math.sqrt(d_k)
        #
        # if mask is not None:
        #     attention_scores.masked_fill_(mask == 0 , -1e9)
        #
        # attention_scores = attention_scores.softmax(dim = -1) # (batch ,head, seq_len , seq_len)
        #
        # attention_scores = dropout(attention_scores)
        #
        # return (attention_scores @ value) , attention_scores


        x = torch.nn.functional.scaled_dot_product_attention(
            query , key, value, attn_mask= mask.bool() if mask is not None else None,
            dropout_p=dropout.p if dropout.training else 0.0,
        )

        return x, None




    def forward(self, k, q, v , mask):
        key = self.w_k(k)   # (batch , seq_len , d_model) -> (batch, seq_len, dmodel)
        value = self.w_v(v) # (batch , seq_len , d_model) -> (batch, seq_len, dmodel)
        query = self.w_q(q) # (batch , seq_len , d_model) -> (batch, seq_len, dmodel)


        key = key.view(key.shape[0], key.shape[1], self.head, self.d_k).transpose(1,2)   # (batch, seq_len , d_model) --> (batch, seq_len, head , d_k ) -> (batch, head, seq_len, d_kk)
        query= query.view(query.shape[0], query.shape[1], self.head, self.d_k).transpose(1,2)   # (batch, seq_len , d_model) --> (batch, seq_len, head , d_k ) -> (batch, head, seq_len, d_kk)
        value= value.view(value.shape[0], value.shape[1], self.head, self.d_k).transpose(1,2)   # (batch, seq_len , d_model) --> (batch, seq_len, head , d_k ) -> (batch, head, seq_len, d_kk)


        x, attention_score = MultiHeadAttention.attention( key , query, value, mask , self.dropout)


        # (batch, head, seq_len, d_k) --> (batch, seq_len, head , d_k) --> (batch , seq_len, d_model)
        x = x.transpose(1,2).contiguous().view(x.shape[0], -1 , self.head * self.d_k)
        # (batch, seq_len, d_model) --> (batch, seq_len, d_model)
        return self.w_o(x)



class ResidualConnection(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization()


    def forward(self, x, sublayer):

        return x + self.dropout(sublayer(self.norm(x)))



class EncoderBlock(nn.Module):
    def __init__(self, self_attention: MultiHeadAttention, feed_forward : FeedForwardBlock, dropout: float):
        super().__init__()

        self.self_attention = self_attention
        self.feed_forward = feed_forward
        self.dropout = nn.Dropout(dropout)

        self.residualConnections = nn.ModuleList([ResidualConnection(dropout) for _ in range(2)])


    def forward(self, x, src_mask):

        x = self.residualConnections[0](x, lambda y: self.self_attention( y , y, y, src_mask))
        x = self.residualConnections[1](x, self.feed_forward)

        return x



class Encoder(nn.Module):
    def __init__(self, layers : nn.ModuleList ):
        super().__init__()

        self.layers = layers
        self.norm = LayerNormalization()


    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)

        return self.norm(x)


class DecoderBlock(nn.Module):
    def __init__(self, self_attention: MultiHeadAttention , cross_attention: MultiHeadAttention, feed_forward_block : FeedForwardBlock , dropout : float):
        super().__init__()

        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.feedforward_block = feed_forward_block
        self.residual_connections = nn.ModuleList([ResidualConnection(dropout) for _ in range(3)])


    def forward(self, x, encoder_output, src_mask, target_mask):
        x = self.residual_connections[0](x, lambda  y : self.self_attention(y,y,y, target_mask))
        x = self.residual_connections[1](x, lambda y : self.cross_attention(encoder_output, y, encoder_output, src_mask))
        x = self.residual_connections[2](x, self.feedforward_block)

        return x

class Decoder(nn.Module):
    def __init__(self, layers  : nn.ModuleList):
        super().__init__()
        self.layers = layers

        self.norm = LayerNormalization()

    def forward(self, x,encoder_output, src_mask, target_mask):
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, target_mask)

        return self.norm(x)

class ProjectionLayer(nn.Module):
    def __init__(self, d_model , vocab_size):
        super().__init__()

        self.projection = nn.Linear(d_model, vocab_size)


    def forward(self, x):

        # (batch, seq_len , d_model )  --> (batch ,seq_len , voc_size)

        return torch.log_softmax(self.projection(x), dim= -1)


class Transformer(nn.Module):
    def __init__(self, encoder: Encoder, decoder : Decoder, src_embedding: InputEmbedding, target_embedding: InputEmbedding, src_pos_encoding: PositionalEncoding, target_pos_encoding: PositionalEncoding, projection_layer: ProjectionLayer):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.src_embedding = src_embedding
        self.target_embedding = target_embedding
        self.src_pos_encoding = src_pos_encoding
        self.target_pos_encoding = target_pos_encoding
        self.projection = projection_layer

    def encode(self, src, src_mask):
        src = self.src_embedding(src)
        src = self.src_pos_encoding(src)
        return self.encoder(src, src_mask)


    def decode(self, encoder_output, src_mask, target, target_mask):
        target = self.target_embedding(target)
        target= self.target_pos_encoding(target)
        return self.decoder(target, encoder_output, src_mask, target_mask)

    def project(self,x):
        return self.projection(x)


def build_transformer(src_vocab_size :int , target_vocab_size : int, src_seq_len : int, target_seq_len : int , d_model: int = 512, N: int = 8, H :int = 8, dropout : float = 0.1, d_ff = 2048) -> Transformer:

    #creating the embeddings
    src_embedding = InputEmbedding(src_vocab_size, d_model)
    target_embedding = InputEmbedding(target_vocab_size, d_model)

    # creating the positional encoding
    src_pos = PositionalEncoding(d_model, src_seq_len, dropout)
    target_pos = PositionalEncoding(d_model, target_seq_len,dropout)

    # encoders
    encoder_blocks = []
    for _ in range(N):
        encoder_self_attention = MultiHeadAttention(d_model, H, dropout)
        encoder_feed_forward = FeedForwardBlock(d_ff, d_model, dropout)
        encoder_block = EncoderBlock(encoder_self_attention, encoder_feed_forward, dropout)
        encoder_blocks.append(encoder_block)

    # decoders
    decoders_blocks = []
    for _ in range(N):
        decoder_self_attention = MultiHeadAttention(d_model, H, dropout)
        decoder_cross_attention = MultiHeadAttention(d_model, H, dropout)
        decoder_feed_forward = FeedForwardBlock(d_ff,d_model, dropout)
        decoder_block = DecoderBlock(decoder_self_attention, decoder_cross_attention, decoder_feed_forward, dropout)
        decoders_blocks.append(decoder_block)


    # encoder and decoder
    encoder = Encoder(nn.ModuleList(encoder_blocks))
    decoder = Decoder(nn.ModuleList(decoders_blocks))

    # create the projection layer
    projection_layer = ProjectionLayer(d_model, target_vocab_size)


    # create teh transformer
    transformer = Transformer(encoder, decoder, src_embedding, target_embedding, src_pos, target_pos, projection_layer)

    # initialize the parameters

    for p in transformer.parameters():
        if p.dim() > 1 :
            nn.init.xavier_uniform_(p)

    return transformer