"""
Sequence-to-sequence transformer model for addition task.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from attention import MultiHeadAttention, create_causal_mask


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding.

    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """

    def __init__(self, d_model, max_len=5000):
        super().__init__()

        # TODO: Create positional encoding matrix
        position = torch.arange(max_len).unsqueeze(1) 
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, d_model)  # [max_len, d_model]
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # TODO: Register as buffer (not a parameter)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        """Add positional encoding to input embeddings."""
        # TODO: Add positional encoding to x
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]
    


class FeedForward(nn.Module):
    """
    Position-wise feed-forward network.

    FFN(x) = max(0, xW1 + b1)W2 + b2
    """

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()

        # TODO: Initialize two linear layers and dropout
        self.lin1 = nn.Linear(d_model, d_ff)
        self.lin2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        Apply feed-forward network.

        Args:
            x: Input tensor [batch, seq_len, d_model]

        Returns:
            Output tensor [batch, seq_len, d_model]
        """
        # TODO: Implement feed-forward with ReLU activation
        return self.lin2(self.dropout(F.relu(self.lin1(x))))


class EncoderLayer(nn.Module):
    """
    Single transformer encoder layer.

    Consists of multi-head self-attention and position-wise feed-forward,
    with residual connections and layer normalization.
    """

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()

        # TODO: Initialize components
        # - self-attention
        self.self_attn = MultiHeadAttention(d_model, num_heads)

        # - feed-forward
        self.ffn = FeedForward(d_model, d_ff, dropout=dropout)
        
        # - layer normalizations
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

        # - dropout layers
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        """
        Forward pass of encoder layer.

        Args:
            x: Input tensor [batch, seq_len, d_model]
            mask: Optional attention mask

        Returns:
            Output tensor [batch, seq_len, d_model]
        """
        # TODO: Self-attention with residual
        x_norm = self.ln1(x)  
        attn_out, _ = self.self_attn(x_norm, x_norm, x_norm, mask=mask)
        x = x + self.dropout1(attn_out)
        # TODO: Layer norm
        x_norm = self.ln2(x)

        # TODO: Feed-forward with residual
        ffn_out = self.ffn(x_norm)
        x = x + self.dropout2(ffn_out)

        # TODO: Layer norm
        return x


class DecoderLayer(nn.Module):
    """
    Single transformer decoder layer.

    Consists of masked self-attention, encoder-decoder attention,
    and position-wise feed-forward, with residual connections and layer normalization.
    """

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()

        # TODO: Initialize components
        # - masked self-attention
        self.self_attn = MultiHeadAttention(d_model, num_heads)

        # - encoder-decoder cross-attention
        self.cross_attn = MultiHeadAttention(d_model, num_heads)

        # - feed-forward
        self.ffn = FeedForward(d_model, d_ff, dropout=dropout)

        # - layer normalizations
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ln3 = nn.LayerNorm(d_model)

        # - dropout layers
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)


    def forward(self, x, encoder_output, src_mask=None, tgt_mask=None):
        """
        Forward pass of decoder layer.

        Args:
            x: Decoder input [batch, tgt_len, d_model]
            encoder_output: Encoder output [batch, src_len, d_model]
            src_mask: Source mask for cross-attention
            tgt_mask: Target mask for self-attention (causal)

        Returns:
            Output tensor [batch, tgt_len, d_model]
        """
        # TODO: Masked self-attention with residual
        x_norm = self.ln1(x)  # pre-LN
        self_out, _ = self.self_attn(x_norm, x_norm, x_norm, mask=tgt_mask)
        x = x + self.dropout1(self_out)

        # TODO: Layer norm
        x_norm = self.ln2(x) 
        
        # TODO: Cross-attention with residual
        cross_out, _ = self.cross_attn(x_norm, encoder_output, encoder_output, mask=src_mask)
        x = x + self.dropout2(cross_out)

        # TODO: Layer norm
        x_norm = self.ln3(x)  # pre-LN for FFN

        # TODO: Feed-forward with residual
        ffn_out = self.ffn(x_norm)
        x = x + self.dropout3(ffn_out)

        # TODO: Layer norm
        return x


class Seq2SeqTransformer(nn.Module):
    """
    Full sequence-to-sequence transformer model.
    """

    def __init__(
        self,
        vocab_size,
        d_model=128,
        num_heads=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        d_ff=512,
        dropout=0.1,
        max_len=100
    ):
        super().__init__()

        self.d_model = d_model
        self.vocab_size = vocab_size

        # Embeddings
        self.encoder_embedding = nn.Embedding(vocab_size, d_model)
        self.decoder_embedding = nn.Embedding(vocab_size, d_model)

        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_len)

        # TODO: Initialize encoder layers
        self.encoder_layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, d_ff, dropout=dropout) for _ in range(num_encoder_layers)]
        )
        # TODO: Initialize decoder layers
        self.decoder_layers = nn.ModuleList(
            [DecoderLayer(d_model, num_heads, d_ff, dropout=dropout) for _ in range(num_decoder_layers)]
        )

        # Output projection
        self.output_projection = nn.Linear(d_model, vocab_size)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize model weights."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _expand_src_mask(self, src_mask, src_len, num_heads, device):
        """
        Expand a [batch, src_len] or [batch, 1, 1, src_len] mask to broadcast over heads and queries.
        """
        if src_mask is None:
            return None
        if src_mask.dim() == 2:
            # [b, src_len] -> [b, 1, 1, src_len]
            src_mask = src_mask.unsqueeze(1).unsqueeze(1)
        elif src_mask.dim() == 3:
            # [b, 1, src_len] -> [b, 1, 1, src_len]
            src_mask = src_mask.unsqueeze(1)
        # Ensure device
        return src_mask.to(device)

    def _expand_tgt_mask(self, tgt_mask, tgt_len, num_heads, device):
        """
        Accepts:
          - causal: [1, 1, tgt_len, tgt_len]
          - padding: [batch, tgt_len] or [batch, 1, 1, tgt_len]
          - combined (already): broadcastable to [batch, num_heads, tgt_len, tgt_len]
        Returns broadcastable mask.
        """
        if tgt_mask is None:
            return None
        # Keep as is if already 4D
        if tgt_mask.dim() == 4:
            return tgt_mask.to(device)
        if tgt_mask.dim() == 2:
            # [b, tgt_len] -> [b, 1, 1, tgt_len]
            tgt_mask = tgt_mask.unsqueeze(1).unsqueeze(1)
            return tgt_mask.to(device)
        if tgt_mask.dim() == 3:
            # [b, 1, tgt_len] -> [b, 1, 1, tgt_len]
            tgt_mask = tgt_mask.unsqueeze(1)
            return tgt_mask.to(device)
        return tgt_mask.to(device)

    def encode(self, src, src_mask=None):
        """
        Encode source sequence.

        Args:
            src: Source tokens [batch, src_len]
            src_mask: Source padding mask

        Returns:
            Encoder output [batch, src_len, d_model]
        """
        # Embed and scale
        x = self.encoder_embedding(src) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        x = self.dropout(x)

        # TODO: Pass through encoder layers
        b, src_len = src.size(0), src.size(1)
        attn_mask = self._expand_src_mask(src_mask, src_len, num_heads=1, device=x.device)

        for layer in self.encoder_layers:
            x = layer(x, mask=attn_mask)

        return x


    def decode(self, tgt, encoder_output, src_mask=None, tgt_mask=None):
        """
        Decode target sequence given encoder output.

        Args:
            tgt: Target tokens [batch, tgt_len]
            encoder_output: Encoder output [batch, src_len, d_model]
            src_mask: Source padding mask
            tgt_mask: Target causal mask

        Returns:
            Decoder output [batch, tgt_len, d_model]
        """
        # Embed and scale
        x = self.decoder_embedding(tgt) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        x = self.dropout(x)

        # TODO: Pass through decoder layers
        b, tgt_len = tgt.size(0), tgt.size(1)
        # src_mask -> [b, 1, 1, src_len]
        src_attn_mask = self._expand_src_mask(src_mask, encoder_output.size(1), num_heads=1, device=x.device)
        # tgt_mask can be causal or padding or combined; keep broadcastable
        tgt_attn_mask = self._expand_tgt_mask(tgt_mask, tgt_len, num_heads=1, device=x.device)

        for layer in self.decoder_layers:
            x = layer(x, encoder_output, src_mask=src_attn_mask, tgt_mask=tgt_attn_mask)

        return x

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        """
        Full forward pass.

        Args:
            src: Source tokens [batch, src_len]
            tgt: Target tokens [batch, tgt_len]
            src_mask: Source padding mask
            tgt_mask: Target causal mask

        Returns:
            Output logits [batch, tgt_len, vocab_size]
        """
        # TODO: Encode source
        memory = self.encode(src, src_mask=src_mask)
        # TODO: Decode target
        decoder_output = self.decode(tgt, memory, src_mask=src_mask, tgt_mask=tgt_mask)
        # TODO: Project to vocabulary
        logits = self.output_projection(decoder_output)
        return logits


    def generate(self, src, max_len=20, start_token=12, pad_token=11):
        """
        Generate output sequence using greedy decoding.

        Args:
            src: Source tokens [batch, src_len]
            max_len: Maximum generation length
            start_token: Start-of-sequence token

        Returns:
            Generated tokens [batch, max_len]
        """
        self.eval()
        device = src.device
        B = src.size(0)

        tgt = torch.full((B, 1), start_token, dtype=torch.long, device=device)

        with torch.no_grad():
            for _ in range(max_len - 1):
                T = tgt.size(1)
                causal = create_causal_mask(T, device=device).bool()
                src_mask = (src != pad_token)
                tgt_key_mask = (tgt != pad_token).unsqueeze(1).unsqueeze(1)
                tgt_mask = causal & tgt_key_mask

                logits = self(src, tgt, src_mask=src_mask, tgt_mask=tgt_mask)
                next_tok = logits[:, -1].argmax(-1, keepdim=True)
                tgt = torch.cat([tgt, next_tok], dim=1)

        return tgt