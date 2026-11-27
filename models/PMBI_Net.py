"""PMBI-Net traffic flow forecasting model."""
import torch
from torch import nn
from models.TQNet import Model as OriginalTQNet
from utils.pmbi_helpers import preserve_rng, mlp

class Model(OriginalTQNet):
    def __init__(self, configs):
        super().__init__(configs)
        self.r = r = configs.pyramid_dim
        self.patch_len = configs.pyramid_patch_len
        if self.seq_len != 96 or self.patch_len != 24 or r % configs.pyramid_heads:
            raise ValueError('PMBI-Net uses four 24-step patches and a hidden width divisible by the number of heads')
        self.npatch = 4
        heads, expansion, dropout = configs.pyramid_heads, configs.pyramid_expansion, configs.pyramid_dropout
        with preserve_rng():
            self.patch_encoder = nn.Sequential(nn.Linear(24,r),nn.LayerNorm(r),nn.GELU())
            self.patch_position = nn.Parameter(torch.empty(1,1,4,r))
            nn.init.normal_(self.patch_position,std=.02)
            self.patch_attention = nn.MultiheadAttention(r,heads,dropout=dropout,batch_first=True)
            self.patch_norm = nn.LayerNorm(r)
            self.patch_dropout = nn.Dropout(dropout)
            self.window_encoder = nn.Sequential(nn.Linear(96,r),nn.LayerNorm(r),nn.GELU())
            self.period_encoder = nn.Linear(96,r)
            self.bottom_attention = nn.MultiheadAttention(r, heads, dropout=dropout, batch_first=True)
            self.fusion_24_96 = mlp(2*r, r, r, expansion, dropout)
            self.bottom_window_norm = nn.LayerNorm(r)
            self.fusion_96_p = mlp(2*r, r, r, expansion, dropout)
            self.bottom_period_norm = nn.LayerNorm(r)
            self.fusion_p_96 = mlp(2*r, r, r, expansion, dropout)
            self.top_window_norm = nn.LayerNorm(r)
            self.phase_encoder = nn.Linear(24, r)
            self.feedback_96_24 = mlp(3*r, r, r, expansion, dropout)
            # All three final scales feed one nonlinear readout. Only the LAST
            # output projection is zero; there is no second zero multiplier.
            self.multiscale_readout = mlp((2+self.npatch)*r,self.seq_len,r,expansion,dropout)
            nn.init.zeros_(self.multiscale_readout[-1].weight)
            nn.init.zeros_(self.multiscale_readout[-1].bias)

    def forward(self, x, cycle_index):
        if x.shape[1:] != (self.seq_len,self.enc_in) or cycle_index.shape != (x.shape[0],):
            raise ValueError('Expected x[B,96,C] and forecast-start cycle_index[B]')
        if self.use_revin:
            mean=x.mean(1,keepdim=True)
            var=torch.var(x,dim=1,keepdim=True)+1e-5
            x=(x-mean)/torch.sqrt(var)
        xc=x.permute(0,2,1)
        b,c,_=xc.shape
        offsets=torch.arange(self.seq_len,device=cycle_index.device)
        future=(cycle_index.long()[:,None]+offsets)%self.cycle_len
        history=(cycle_index.long()[:,None]-self.seq_len+offsets)%self.cycle_len
        q0=self.temporalQuery[future].permute(0,2,1)
        # Independent initial patch and full-window representations.
        with preserve_rng(x):
            z24=self.patch_encoder(xc.reshape(b,c,4,24))+self.patch_position
            patch = z24.reshape(b*c, 4, self.r)
            attended = self.patch_attention(patch, patch, patch, need_weights=False)[0]
            z24 = self.patch_norm(patch + self.patch_dropout(attended)).reshape(b, c, 4, self.r)
            z96=self.window_encoder(xc)
        # EXACT original Q/K/V, heads4, dropout.5, default attention call flags.
        # No bottom-up operation has executed at this point.
        g=self.channelAggregator(query=q0,key=xc,value=xc)[0]
        with preserve_rng(x):
            zp=self.period_encoder(g)
            patches = z24.reshape(b*c, 4, self.r)
            attended = self.bottom_attention(z96.reshape(b*c, 1, self.r), patches, patches,
                                             need_weights=False)[0].reshape(b, c, self.r)
            u96 = self.bottom_window_norm(z96 + self.fusion_24_96(torch.cat((z96, attended), -1)))
            up = self.bottom_period_norm(zp + self.fusion_96_p(torch.cat((zp, u96), -1)))
            d96 = self.top_window_norm(u96 + self.fusion_p_96(torch.cat((u96, up), -1)))
            phase24 = self.phase_encoder(self.temporalQuery[history].permute(0, 2, 1).reshape(b, c, 4, 24))
            conditions = (z24, d96.unsqueeze(2).expand(-1, -1, 4, -1), phase24)
            d24 = z24 + self.feedback_96_24(torch.cat(conditions, -1))
            residual=self.multiscale_readout(torch.cat((up,d96,d24.flatten(2)),-1))
        inp=self.input_proj(xc+g+residual)
        out=self.output_proj(self.model(inp)+inp).permute(0,2,1)
        if self.use_revin:
            out=out*torch.sqrt(var)+mean
        return out
