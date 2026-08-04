"""
Hydraulic Pump Fault Detection Models
Pure PyTorch — no CUDA-specific libraries required.
Compatible with Kaggle training and Streamlit CPU inference.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ─────────────────────────────────────────────────────────────────────────────
# 1. LEARNABLE FILTERBANK
# ─────────────────────────────────────────────────────────────────────────────
class LearnableFilterbank(nn.Module):
    """
    K Gaussian bandpass filters with learnable centre frequency (mu) and
    bandwidth (sigma). Replaces fixed FFT frequency bands.
    """
    def __init__(self, K: int = 32, sample_rate: int = 100, n_channels: int = 8):
        super().__init__()
        self.K = K
        self.sample_rate = sample_rate
        self.n_channels = n_channels
        # Initialise filters spread across 2–48 Hz
        self.mu    = nn.Parameter(torch.linspace(2.0, 48.0, K))
        self.sigma = nn.Parameter(torch.ones(K) * 4.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)  B=batch, T=timesteps, C=channels
        B, T, C = x.shape
        freqs = torch.fft.rfftfreq(T, 1.0 / self.sample_rate).to(x.device)  # (T//2+1,)
        X_f   = torch.fft.rfft(x, dim=1)                                     # (B, T//2+1, C)

        out_parts = []
        for k in range(self.K):
            H = torch.exp(-0.5 * ((freqs - self.mu[k]) / (self.sigma[k].abs() + 1e-6)) ** 2)
            filtered = torch.fft.irfft(X_f * H.unsqueeze(0).unsqueeze(-1), n=T, dim=1)
            out_parts.append(filtered)          # each: (B, T, C)

        return torch.cat(out_parts, dim=-1)     # (B, T, K*C)


# ─────────────────────────────────────────────────────────────────────────────
# 2. SELECTIVE SSM BLOCK (Pure PyTorch Mamba approximation)
# ─────────────────────────────────────────────────────────────────────────────
class SelectiveSSMBlock(nn.Module):
    """
    Input-dependent selective state space model.
    Implements the core Mamba concept (selective gating) using standard PyTorch
    ops — no CUDA kernel required. Compatible with CPU inference.

    Key property: Delta (update gate) is computed FROM the input,
    allowing the model to selectively ignore noise and focus on fault signatures.
    """
    def __init__(self, d_model: int = 256, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2):
        super().__init__()
        self.d_model  = d_model
        self.d_inner  = d_model * expand
        self.d_state  = d_state

        # Input projection — split into x and z (gate)
        self.in_proj  = nn.Linear(d_model, self.d_inner * 2, bias=False)

        # Depthwise conv for local context
        self.conv1d   = nn.Conv1d(
            self.d_inner, self.d_inner,
            kernel_size=d_conv, padding=d_conv - 1,
            groups=self.d_inner, bias=True
        )

        # Project to SSM parameters: B, C, Delta
        self.x_proj   = nn.Linear(self.d_inner, d_state * 2 + 1, bias=False)

        # Delta projection (input-dependent update rate)
        self.dt_proj  = nn.Linear(1, self.d_inner, bias=True)
        nn.init.constant_(self.dt_proj.bias, math.log(0.1))

        # Fixed diagonal A matrix (negative → stable)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).expand(
            self.d_inner, -1)
        self.A_log = nn.Parameter(torch.log(A))

        # Output projection
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.norm     = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d_model)
        B, T, _ = x.shape
        residual = x

        # Split into x and gating signal z
        xz     = self.in_proj(x)                           # (B, T, 2*d_inner)
        x_part = xz[..., :self.d_inner]                    # (B, T, d_inner)
        z      = xz[..., self.d_inner:]                    # (B, T, d_inner)

        # Local conv (depthwise)
        x_part = self.conv1d(x_part.transpose(1, 2))       # (B, d_inner, T+pad)
        x_part = x_part[..., :T].transpose(1, 2)           # (B, T, d_inner)
        x_part = F.silu(x_part)

        # Compute input-dependent SSM params
        x_dbl  = self.x_proj(x_part)                       # (B, T, 2*d_state+1)
        dt_raw = x_dbl[..., :1]                            # (B, T, 1)
        B_mat  = x_dbl[..., 1: 1 + self.d_state]           # (B, T, d_state)
        C_mat  = x_dbl[..., 1 + self.d_state:]             # (B, T, d_state)

        # Delta: input-dependent update rate (softplus for positivity)
        dt = F.softplus(self.dt_proj(dt_raw))               # (B, T, d_inner)

        # Discretised A: exp(-dt * exp(A_log))
        A  = -torch.exp(self.A_log.float())                 # (d_inner, d_state)

        # Sequential scan (approximated with GRU-style update for efficiency)
        # h: (B, d_inner, d_state)
        h = torch.zeros(B, self.d_inner, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(T):
            # Discrete A, B at this timestep
            dA = torch.exp(dt[:, t, :].unsqueeze(-1) * A.unsqueeze(0))  # (B, d_inner, d_state)
            dB = dt[:, t, :].unsqueeze(-1) * B_mat[:, t, :].unsqueeze(1)  # (B, d_inner, d_state)
            h  = dA * h + dB * x_part[:, t, :].unsqueeze(-1)              # (B, d_inner, d_state)
            y  = (h * C_mat[:, t, :].unsqueeze(1)).sum(-1)                # (B, d_inner)
            ys.append(y)

        y_seq = torch.stack(ys, dim=1)                     # (B, T, d_inner)
        y_seq = y_seq * F.silu(z)                          # gated output

        out = self.out_proj(y_seq)                         # (B, T, d_model)
        return self.norm(out + residual)                   # residual connection


# ─────────────────────────────────────────────────────────────────────────────
# 3. BIDIRECTIONAL SELECTIVE SSM ENCODER
# ─────────────────────────────────────────────────────────────────────────────
class BidirectionalSSMEncoder(nn.Module):
    """
    Bidirectional selective SSM:
    - Forward pass: captures past degradation ramp
    - Backward pass: captures precursor patterns
    """
    def __init__(self, d_model: int = 256, n_layers: int = 4, d_state: int = 16):
        super().__init__()
        self.fwd_layers = nn.ModuleList([
            SelectiveSSMBlock(d_model, d_state) for _ in range(n_layers)
        ])
        self.bwd_layers = nn.ModuleList([
            SelectiveSSMBlock(d_model, d_state) for _ in range(n_layers)
        ])
        self.merge = nn.Linear(d_model * 2, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Forward
        h_fwd = x
        for layer in self.fwd_layers:
            h_fwd = layer(h_fwd)

        # Backward
        h_bwd = torch.flip(x, dims=[1])
        for layer in self.bwd_layers:
            h_bwd = layer(h_bwd)
        h_bwd = torch.flip(h_bwd, dims=[1])

        return self.merge(torch.cat([h_fwd, h_bwd], dim=-1))  # (B, T, d_model)


# ─────────────────────────────────────────────────────────────────────────────
# 4. HYDRAULIC FAULT DETECTOR — FULL MODEL
# ─────────────────────────────────────────────────────────────────────────────
class HydraulicFaultDetector(nn.Module):
    """
    Complete fault severity detection model:
    LearnableFilterbank → InputProjection → BidirectionalSSM → SeverityHead

    Input:  (B, T, n_sensors) raw sensor windows
    Output: (B, n_severity) severity logits
    """
    def __init__(self, n_sensors: int = 8, K_filters: int = 32,
                 d_model: int = 256, n_layers: int = 4,
                 d_state: int = 16, n_severity: int = 4,
                 window_size: int = 100):
        super().__init__()
        self.filterbank   = LearnableFilterbank(K=K_filters, n_channels=n_sensors)
        filter_out_dim    = K_filters * n_sensors
        self.input_proj   = nn.Linear(filter_out_dim, d_model)
        self.encoder      = BidirectionalSSMEncoder(d_model, n_layers, d_state)
        self.pool_attn    = nn.Linear(d_model, 1)     # learned temporal pooling
        self.severity_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, n_severity)
        )
        self.norm_in = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, n_sensors)
        x_filt  = self.filterbank(x)                   # (B, T, K*C)
        x_proj  = self.norm_in(self.input_proj(x_filt))# (B, T, d_model)
        x_enc   = self.encoder(x_proj)                 # (B, T, d_model)
        # Attention pooling over time
        attn_w  = torch.softmax(self.pool_attn(x_enc), dim=1)  # (B, T, 1)
        pooled  = (x_enc * attn_w).sum(dim=1)          # (B, d_model)
        logits  = self.severity_head(pooled)            # (B, n_severity)
        return logits

    def get_representation(self, x: torch.Tensor) -> torch.Tensor:
        """Return pooled representation before severity head (for RAPS)."""
        x_filt = self.filterbank(x)
        x_proj = self.norm_in(self.input_proj(x_filt))
        x_enc  = self.encoder(x_proj)
        attn_w = torch.softmax(self.pool_attn(x_enc), dim=1)
        return (x_enc * attn_w).sum(dim=1)              # (B, d_model)


# ─────────────────────────────────────────────────────────────────────────────
# 5. MODEL FACTORY
# ─────────────────────────────────────────────────────────────────────────────
def build_model(config: dict) -> HydraulicFaultDetector:
    mc = config["model"]
    return HydraulicFaultDetector(
        n_sensors   = mc["n_sensors"],
        K_filters   = mc["n_filters"],
        d_model     = mc["d_model"],
        n_layers    = mc["n_layers"],
        d_state     = mc["d_state"],
        n_severity  = mc["n_severity"],
        window_size = mc["window_size"],
    )


def load_model(path: str, config: dict, device: str = "cpu") -> HydraulicFaultDetector:
    model = build_model(config)
    state = torch.load(path, map_location=device)
    if "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model
