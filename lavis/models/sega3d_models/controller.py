import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# Fourier features for 3D coordinates
class FourierPositionalEncoding(nn.Module):
    def __init__(self, in_channels=3, num_freqs=8, d_model=256):
        super().__init__()
        # Use powers of two for the frequency bands.
        freqs = 2 ** torch.arange(num_freqs, dtype=torch.float32)
        self.register_buffer("freqs", freqs * math.pi) 
        
        # Include the original coordinates and both sine and cosine terms.
        out_dim = in_channels * (1 + 2 * num_freqs)
        self.proj = nn.Sequential(
            nn.Linear(out_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model)
        )
        
    def forward(self, x):
        # x shape: [..., 3]
        freqs = self.freqs.to(x.device)
        scaled = x.unsqueeze(-1) * freqs # [..., 3, 8]
        sin_feats = torch.sin(scaled)
        cos_feats = torch.cos(scaled)
        feats = torch.cat([x.unsqueeze(-1), sin_feats, cos_feats], dim=-1)
        feats = feats.view(*x.shape[:-1], -1) # [..., 51]
        return self.proj(feats)
    

class Iterative3DMaskDecoder(nn.Module):
    def __init__(self, d_model=256, nhead=8, num_layers=3, dropout=0.0, p_in_dim=32):
        super().__init__()
        self.num_layers = num_layers
        self.nhead = nhead

        # Project SparseUNet features to the attention dimension.
        self.point_proj_in = nn.Sequential(
            nn.Linear(p_in_dim, d_model),
            nn.LayerNorm(d_model)
        )
        
        # Encode relative 3D coordinates.
        self.pos_enc = FourierPositionalEncoding(in_channels=3, num_freqs=8, d_model=d_model)
        
        self.sa_layers = nn.ModuleList([nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True) for _ in range(num_layers)])
        self.sa_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        
        self.ca_layers = nn.ModuleList([nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True) for _ in range(num_layers)])
        self.ca_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        
        self.ffn_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(d_model * 4, d_model), nn.Dropout(dropout)
            ) for _ in range(num_layers)
        ])
        self.ffn_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])

        self.mask_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, d_model))

    def forward(self, query, p_feats, rel_xyz):
        """
        query: [K_sel, 256] 
        p_feats: [N, 32] 
        rel_xyz: [K_sel, N, 3] 
        """
        K_sel, D = query.shape
        N = p_feats.shape[0]
        
        p_feats = self.point_proj_in(p_feats) # [N, 32] -> [N, 256]
        
        # Queries have shape [1, K_sel, 256].
        q = query.unsqueeze(0) 
        
        # Prepare keys, values and mask features.
        base_k = p_feats.unsqueeze(0).expand(K_sel, -1, -1) 
        v = base_k
        mask_feats = self.mask_proj(p_feats) # [N, 256]
        
        pe = self.pos_enc(rel_xyz) # [K_sel, N, 256]
        k = base_k + pe 
        
        attn_mask = None
        final_mask_logits = None
        
        for i in range(self.num_layers):
            # A. Self-Attention 
            q_sa, _ = self.sa_layers[i](q, q, q)
            q = self.sa_norms[i](q + q_sa)
            
            q_ca = q.transpose(0, 1) # [K_sel, 1, 256]
            
            # B. Cross-Attention 
            if attn_mask is not None and i > 0:
                ca_out, _ = self.ca_layers[i](q_ca, k, v, attn_mask=attn_mask)
            else:
                ca_out, _ = self.ca_layers[i](q_ca, k, v)
                
            q_ca = self.ca_norms[i](q_ca + ca_out)
            
            # C. FFN
            q_ca = self.ffn_norms[i](q_ca + self.ffn_layers[i](q_ca))
            q = q_ca.transpose(0, 1)  # Restore the batch dimension for self-attention.
            
            # Predict masks by taking query-point dot products.
            pred_masks = torch.einsum('k q d, n d -> k n', q_ca, mask_feats) 
            final_mask_logits = pred_masks 
            
            # Expand [K_sel, N] logits to [K_sel, 1, N].
            attn_mask_bool = (pred_masks.unsqueeze(1).sigmoid() < 0.5).bool() 
            
            # Unmask fully blocked rows to keep the softmax finite.
            all_masked = attn_mask_bool.all(dim=-1, keepdim=True)
            attn_mask_bool = attn_mask_bool.masked_fill(all_masked, False)
            
            # Repeat each query mask across attention heads.
            attn_mask = attn_mask_bool.repeat_interleave(self.nhead, dim=0)
            
        return final_mask_logits

