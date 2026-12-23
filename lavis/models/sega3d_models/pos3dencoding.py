
import torch.nn as nn
import torch
import math
class SinusoidalPositionalEncoding3D(nn.Module):
    def __init__(self, in_channels=6, num_freqs=10):
        super().__init__()
        self.num_freqs = num_freqs
        self.in_channels = in_channels
        # Each frequency adds a sine and cosine term per input channel.
        self.out_channels = in_channels * (2 * num_freqs + 1)
        
        # Use powers of two scaled by pi.
        freq_bands = (2 ** torch.arange(num_freqs).float()) * math.pi
        self.register_buffer('freq_bands', freq_bands)

    def forward(self, x):
        # Input shape [B, I_max, 6]
        out = [x]
        for freq in self.freq_bands:
            out.append(torch.sin(x * freq))
            out.append(torch.cos(x * freq))
        return torch.cat(out, dim=-1)  # Output shape [B, I_max, in_channels * (2 * num_freqs + 1)]
    

class VisualTextCrossAttention(nn.Module):
    """Use instance queries to attend to token-level text keys and values."""
    def __init__(self, d_model=256, nhead=8, dropout=0.0):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, vis_query, text_kv, text_padding_mask=None):
        # vis_query: [B, N_vis, D]
        # text_kv: [B, L_text, D]
        # True marks padding in the [B, L_text] mask.
        attn_out, _ = self.cross_attn(
            query=vis_query,
            key=text_kv,
            value=text_kv,
            key_padding_mask=text_padding_mask
        )
        x = self.norm1(vis_query + attn_out)
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        return x