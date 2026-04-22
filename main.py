# Standard library imports
import argparse
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Third-party imports
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ==============================================================================
# CONFIGURATION & VALIDATION
# ==============================================================================


def validate_config(config: Dict) -> None:
    """
    Validate training configuration parameters.

    Args:
        config: Dictionary containing all hyperparameters.

    Raises:
        ValueError: If any configuration value is outside its valid range.
        TypeError: If any configuration value has an unexpected type.
    """
    int_fields = {
        "timesteps": (1, 10_000),
        "epochs": (1, 10_000),
        "batch_size": (1, 4096),
        "image_size": (8, 512),
        "channels": (1, 512),
        "num_workers": (0, 32),
        "sample_interval": (1, 10_000),
        "save_interval": (1, 10_000),
        "num_samples": (1, 256),
    }
    float_fields = {
        "lr": (1e-6, 1.0),
        "beta_start": (1e-6, 0.999),
        "beta_end": (1e-6, 0.999),
        "ema_decay": (0.0, 1.0),
    }

    for field, (lo, hi) in int_fields.items():
        val = config.get(field)
        if not isinstance(val, int):
            raise TypeError(f"Config '{field}' must be int, got {type(val).__name__}")
        if not (lo <= val <= hi):
            raise ValueError(f"Config '{field}' = {val} is outside [{lo}, {hi}]")

    for field, (lo, hi) in float_fields.items():
        val = config.get(field)
        if not isinstance(val, (int, float)):
            raise TypeError(
                f"Config '{field}' must be numeric, got {type(val).__name__}"
            )
        if not (lo <= float(val) <= hi):
            raise ValueError(f"Config '{field}' = {val} is outside [{lo}, {hi}]")

    if config["beta_start"] >= config["beta_end"]:
        raise ValueError(
            f"beta_start ({config['beta_start']}) must be < beta_end ({config['beta_end']})"
        )

    valid_schedules = {"linear", "cosine", "quadratic"}
    if config.get("schedule") not in valid_schedules:
        raise ValueError(
            f"'schedule' must be one of {valid_schedules}, got '{config.get('schedule')}'"
        )

    logger.info("Configuration validated successfully.")


def get_default_config() -> Dict:
    """
    Return a default configuration dictionary for the DDPM pipeline.

    Returns:
        A dictionary with all hyperparameters set to sensible defaults.
    """
    return {
        # Diffusion schedule
        "timesteps": 1000,
        "beta_start": 1e-4,
        "beta_end": 0.02,
        "schedule": "linear",  # "linear" | "cosine" | "quadratic"
        # Architecture
        "image_size": 28,
        "channels": 1,
        "model_channels": 64,  # Base channel multiplier for the U-Net
        "channel_mults": (1, 2, 4),  # Channel width multipliers per U-Net level
        "attention_resolutions": (7,),  # Spatial sizes where self-attention is applied
        # Training
        "epochs": 30,
        "batch_size": 128,
        "lr": 2e-4,
        "ema_decay": 0.9999,
        "num_workers": 2,
        # Logging & checkpointing
        "sample_interval": 5,  # Generate samples every N epochs
        "save_interval": 10,  # Save checkpoint every N epochs
        "num_samples": 64,  # Number of samples to generate for visualization
        # Paths
        "output_dir": "ddpm_outputs",
        "data_dir": "./data",
    }


# ==============================================================================
# DIFFUSION NOISE SCHEDULES
# ==============================================================================


def make_beta_schedule(
    schedule: str,
    n_timestep: int,
    beta_start: float,
    beta_end: float,
) -> Tensor:
    """
    Create a beta noise schedule for the diffusion process.

    Args:
        schedule: Schedule type — "linear", "cosine", or "quadratic".
        n_timestep: Total number of diffusion timesteps T.
        beta_start: Starting value of beta (smallest noise level).
        beta_end: Ending value of beta (largest noise level).

    Returns:
        A 1-D tensor of shape ``(n_timestep,)`` containing beta values.

    Raises:
        ValueError: If ``schedule`` is not a recognised string.
    """
    if schedule == "linear":
        # Linearly spaced betas: simple and commonly used
        betas = torch.linspace(beta_start, beta_end, n_timestep, dtype=torch.float64)

    elif schedule == "quadratic":
        # Quadratic schedule concentrates noise later in the process
        betas = (
            torch.linspace(
                beta_start**0.5, beta_end**0.5, n_timestep, dtype=torch.float64
            )
            ** 2
        )

    elif schedule == "cosine":
        # Cosine schedule (Nichol & Dhariwal, 2021) — smoother noise progression
        # Prevents extremely large beta values at the end of the schedule
        s = 0.008  # Small offset to prevent singularity near t=0
        steps = n_timestep + 1
        t = torch.linspace(0, n_timestep, steps, dtype=torch.float64) / n_timestep
        alphas_bar = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
        alphas_bar = alphas_bar / alphas_bar[0]  # Normalise so alpha_bar[0] == 1
        betas = 1 - (alphas_bar[1:] / alphas_bar[:-1])
        betas = torch.clamp(betas, 0.0001, 0.9999)

    else:
        raise ValueError(
            f"Unknown schedule '{schedule}'. Choose linear/cosine/quadratic."
        )

    return betas.float()


def precompute_diffusion_params(betas: Tensor) -> Dict[str, Tensor]:
    """
    Precompute all tensors derived from the beta schedule.

    These cached values allow O(1) computation of the forward process at
    any arbitrary timestep t via the closed-form q(x_t | x_0) formula.

    Args:
        betas: 1-D tensor of shape ``(T,)`` with noise schedule values.

    Returns:
        Dictionary mapping parameter name → precomputed tensor.
    """
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

    # Quantities needed for the forward process (noising)
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
    log_one_minus_alphas_cumprod = torch.log(1.0 - alphas_cumprod)
    sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod)
    sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod - 1)

    # Quantities needed for the reverse process (denoising posterior)
    posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
    posterior_log_variance_clipped = torch.log(
        torch.clamp(posterior_variance, min=1e-20)
    )
    posterior_mean_coef1 = (
        betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
    )
    posterior_mean_coef2 = (
        (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)
    )

    return {
        "betas": betas,
        "alphas": alphas,
        "alphas_cumprod": alphas_cumprod,
        "alphas_cumprod_prev": alphas_cumprod_prev,
        "sqrt_alphas_cumprod": sqrt_alphas_cumprod,
        "sqrt_one_minus_alphas_cumprod": sqrt_one_minus_alphas_cumprod,
        "log_one_minus_alphas_cumprod": log_one_minus_alphas_cumprod,
        "sqrt_recip_alphas_cumprod": sqrt_recip_alphas_cumprod,
        "sqrt_recipm1_alphas_cumprod": sqrt_recipm1_alphas_cumprod,
        "posterior_variance": posterior_variance,
        "posterior_log_variance_clipped": posterior_log_variance_clipped,
        "posterior_mean_coef1": posterior_mean_coef1,
        "posterior_mean_coef2": posterior_mean_coef2,
    }


def _extract(a: Tensor, t: Tensor, x_shape: Tuple[int, ...]) -> Tensor:
    """
    Extract tensor values at given timestep indices and reshape for broadcasting.

    Args:
        a: 1-D schedule tensor of shape ``(T,)``.
        t: Integer timestep indices of shape ``(B,)``.
        x_shape: Full shape ``(B, C, H, W)`` of the target tensor.

    Returns:
        Extracted values reshaped to ``(B, 1, 1, 1)`` for broadcasting.
    """
    batch_size = t.shape[0]
    # gather requires both tensors on the same device.
    # Move t to a's device for indexing, then send the result back to t's device.
    out = a.gather(-1, t.to(a.device))  # Shape: (B,)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)


# ==============================================================================
# FORWARD DIFFUSION PROCESS
# ==============================================================================


def q_sample(
    x_start: Tensor,
    t: Tensor,
    params: Dict[str, Tensor],
    noise: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """
    Sample from the forward diffusion process q(x_t | x_0).

    Uses the closed-form reparameterisation:
        x_t = sqrt(ᾱ_t) * x_0 + sqrt(1 - ᾱ_t) * ε,   ε ~ N(0, I)

    Args:
        x_start: Clean input images of shape ``(B, C, H, W)``.
        t: Diffusion timesteps of shape ``(B,)``.
        params: Precomputed diffusion parameters.
        noise: Optional pre-generated noise; sampled from N(0,I) if None.

    Returns:
        Tuple of (noisy image x_t, noise epsilon) both of shape ``(B, C, H, W)``.
    """
    if noise is None:
        noise = torch.randn_like(x_start)

    sqrt_alphas_cumprod_t = _extract(params["sqrt_alphas_cumprod"], t, x_start.shape)
    sqrt_one_minus_t = _extract(
        params["sqrt_one_minus_alphas_cumprod"], t, x_start.shape
    )

    # Closed-form forward process — no iterative loop required
    x_noisy = sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_t * noise
    return x_noisy, noise


# ==============================================================================
# U-NET BUILDING BLOCKS
# ==============================================================================


def sinusoidal_embedding(timesteps: Tensor, dim: int) -> Tensor:
    """
    Compute sinusoidal position embeddings for diffusion timesteps.

    Encodes the scalar timestep t into a continuous vector representation
    similar to positional encoding used in transformers.

    Args:
        timesteps: Integer timestep indices of shape ``(B,)``.
        dim: Output embedding dimensionality (must be even).

    Returns:
        Embedding tensor of shape ``(B, dim)``.
    """
    assert dim % 2 == 0, "Embedding dimension must be even."
    half_dim = dim // 2
    # Exponentially-spaced frequencies on a logarithmic scale
    emb = math.log(10_000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, device=timesteps.device) * -emb)
    # Outer product: (B, 1) * (1, half_dim) → (B, half_dim)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    return emb


def make_norm(channels: int) -> nn.GroupNorm:
    """
    Create a GroupNorm layer with 8 groups (DDPM default).

    Args:
        channels: Number of channels for normalisation.

    Returns:
        A GroupNorm module.
    """
    # GroupNorm with 8 groups works well for DDPM feature maps
    num_groups = min(8, channels)
    # Ensure divisibility
    while channels % num_groups != 0 and num_groups > 1:
        num_groups //= 2
    return nn.GroupNorm(num_groups, channels)


def resblock(
    in_channels: int,
    out_channels: int,
    time_emb_dim: int,
    dropout: float = 0.0,
) -> nn.Module:
    """
    Build a residual block with time-step conditioning.

    Architecture:
        GroupNorm → SiLU → Conv2d → time_proj → GroupNorm → SiLU → Dropout → Conv2d
        + skip connection (1x1 conv if channels differ)

    Args:
        in_channels: Number of input feature channels.
        out_channels: Number of output feature channels.
        time_emb_dim: Dimensionality of the time embedding vector.
        dropout: Dropout probability applied between convolutions.

    Returns:
        An nn.Module implementing the residual block.
    """

    class ResBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # First conv group: normalise → activate → convolve
            self.norm1 = make_norm(in_channels)
            self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)

            # Time projection: scale (and shift) the feature map by timestep info
            self.time_proj = nn.Sequential(
                nn.SiLU(),
                nn.Linear(time_emb_dim, out_channels),
            )

            # Second conv group: normalise → activate → dropout → convolve
            self.norm2 = make_norm(out_channels)
            self.dropout = nn.Dropout(dropout)
            self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

            # Skip connection — only needed when channel dimensions differ
            self.skip = (
                nn.Conv2d(in_channels, out_channels, 1)
                if in_channels != out_channels
                else nn.Identity()
            )

        def forward(self, x: Tensor, t_emb: Tensor) -> Tensor:
            h = self.conv1(F.silu(self.norm1(x)))
            # Add time embedding (broadcast over spatial dimensions)
            h = h + self.time_proj(t_emb)[:, :, None, None]
            h = self.conv2(self.dropout(F.silu(self.norm2(h))))
            return h + self.skip(x)

    return ResBlock()


def attention_block(channels: int) -> nn.Module:
    """
    Build a spatial self-attention block.

    Applies multi-head self-attention over spatial positions, enabling the
    model to capture long-range dependencies across the image.

    Args:
        channels: Number of feature map channels.

    Returns:
        An nn.Module implementing the attention block.
    """

    class AttentionBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = make_norm(channels)
            self.qkv = nn.Conv2d(channels, channels * 3, 1)  # Q, K, V projections
            self.proj_out = nn.Conv2d(channels, channels, 1)
            self.scale = channels**-0.5

        def forward(self, x: Tensor) -> Tensor:
            B, C, H, W = x.shape
            h = self.norm(x)

            # Compute queries, keys, values in a single convolution
            qkv = self.qkv(h).reshape(B, 3, C, H * W)
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # Each: (B, C, H*W)

            # Scaled dot-product attention
            attn = torch.bmm(q.permute(0, 2, 1), k) * self.scale  # (B, HW, HW)
            attn = F.softmax(attn, dim=-1)

            # Aggregate values weighted by attention scores
            out = torch.bmm(v, attn.permute(0, 2, 1))  # (B, C, HW)
            out = self.proj_out(out.reshape(B, C, H, W))
            return x + out  # Residual connection

    return AttentionBlock()


def downsample_block(channels: int) -> nn.Module:
    """
    2x spatial downsampling via strided convolution.

    Args:
        channels: Number of feature channels.

    Returns:
        A Conv2d module halving spatial resolution.
    """
    # Strided convolution is preferred over pooling in diffusion models
    return nn.Conv2d(channels, channels, 3, stride=2, padding=1)


def upsample_block(channels: int) -> nn.Module:
    """
    2x spatial upsampling via nearest-neighbour interpolation + conv.

    Args:
        channels: Number of feature channels.

    Returns:
        An nn.Sequential module doubling spatial resolution.
    """
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(channels, channels, 3, padding=1),
    )


# ==============================================================================
# U-NET ARCHITECTURE
# ==============================================================================


def build_unet(
    image_size: int,
    in_channels: int,
    model_channels: int,
    channel_mults: Tuple[int, ...],
    attention_resolutions: Tuple[int, ...],
    dropout: float = 0.1,
) -> nn.Module:
    """
    Construct the U-Net noise prediction network.

    The U-Net follows the standard encoder-bottleneck-decoder structure with:
    - Sinusoidal time embeddings injected into every residual block
    - Skip connections from encoder to decoder
    - Self-attention at specified spatial resolutions

    Args:
        image_size: Spatial size of the input image (assumed square).
        in_channels: Number of input image channels (1 for greyscale).
        model_channels: Base channel width; multiplied per level by ``channel_mults``.
        channel_mults: Tuple of channel multipliers for each U-Net depth level.
        attention_resolutions: Spatial sizes at which to apply self-attention.
        dropout: Dropout probability in residual blocks.

    Returns:
        An nn.Module implementing the full U-Net.
    """

    class UNet(nn.Module):
        """
        U-Net that predicts the noise ε added at timestep t.

        Attributes:
            time_embed: MLP that maps sinusoidal timestep features to embeddings.
            input_blocks: Encoder (downsampling) path.
            middle_block: Bottleneck blocks.
            output_blocks: Decoder (upsampling) path.
            out: Final projection to image channel space.
        """

        def __init__(self) -> None:
            super().__init__()
            time_emb_dim = model_channels * 4

            # Time embedding MLP
            # Transforms the sinusoidal encoding into a rich embedding vector
            self.time_embed = nn.Sequential(
                nn.Linear(model_channels, time_emb_dim),
                nn.SiLU(),
                nn.Linear(time_emb_dim, time_emb_dim),
            )

            # Encoder (downsampling path) ──
            self.input_blocks = nn.ModuleList()
            self.input_block_chans: List[
                int
            ] = []  # Track channels for skip connections

            # Initial convolution: project input image into feature space
            ch = model_channels
            self.input_blocks.append(
                nn.ModuleList([nn.Conv2d(in_channels, ch, 3, padding=1)])
            )
            self.input_block_chans.append(ch)

            current_res = image_size
            for level, mult in enumerate(channel_mults):
                out_ch = model_channels * mult

                # Two residual blocks per encoder level
                for _ in range(2):
                    block = resblock(ch, out_ch, time_emb_dim, dropout)
                    layers: List[nn.Module] = [block]
                    ch = out_ch

                    # Add attention if this spatial resolution is in the list
                    if current_res in attention_resolutions:
                        layers.append(attention_block(ch))

                    self.input_blocks.append(nn.ModuleList(layers))
                    self.input_block_chans.append(ch)

                # Downsample at the end of each level except the last
                if level != len(channel_mults) - 1:
                    self.input_blocks.append(nn.ModuleList([downsample_block(ch)]))
                    self.input_block_chans.append(ch)
                    current_res //= 2

            # Bottleneck ─
            # Two residual blocks with attention in between
            self.middle_block = nn.ModuleList(
                [
                    resblock(ch, ch, time_emb_dim, dropout),
                    attention_block(ch),
                    resblock(ch, ch, time_emb_dim, dropout),
                ]
            )

            # Decoder (upsampling path) ─
            self.output_blocks = nn.ModuleList()
            for level, mult in reversed(list(enumerate(channel_mults))):
                out_ch = model_channels * mult

                # Three decoder blocks (2 normal + 1 extra to consume skip connection)
                for i in range(3):
                    # Concatenate skip connection from the corresponding encoder block
                    skip_ch = self.input_block_chans.pop()
                    layers = [resblock(ch + skip_ch, out_ch, time_emb_dim, dropout)]
                    ch = out_ch

                    if current_res in attention_resolutions:
                        layers.append(attention_block(ch))

                    # Upsample at the end of each level except the last
                    if level > 0 and i == 2:
                        layers.append(upsample_block(ch))
                        current_res *= 2

                    self.output_blocks.append(nn.ModuleList(layers))

            # Output projection
            # Project features back to image channel space
            self.out = nn.Sequential(
                make_norm(ch),
                nn.SiLU(),
                nn.Conv2d(ch, in_channels, 3, padding=1),
            )

        def forward(self, x: Tensor, t: Tensor) -> Tensor:
            """
            Forward pass: predict noise ε from noisy image x at timestep t.

            Args:
                x: Noisy image tensor of shape ``(B, C, H, W)``.
                t: Timestep indices of shape ``(B,)``.

            Returns:
                Predicted noise of shape ``(B, C, H, W)``.
            """
            # Compute sinusoidal time embedding and project through MLP
            t_emb = sinusoidal_embedding(t, model_channels)
            t_emb = self.time_embed(t_emb)

            # Helper: only ResBlock instances accept a time embedding argument.
            # AttentionBlock, Conv2d, and Sequential all take only (x).
            def _fwd(layer: nn.Module, h: Tensor) -> Tensor:
                if hasattr(layer, "time_proj"):  # ResBlock has this attribute
                    return layer(h, t_emb)
                return layer(h)

            # Encoder forward pass
            hs: List[Tensor] = []
            h = x
            for module_list in self.input_blocks:
                for layer in module_list:
                    h = _fwd(layer, h)
                hs.append(h)  # Store for skip connection

            # Bottleneck forward pass
            for layer in self.middle_block:
                h = _fwd(layer, h)

            # Decoder forward pass
            for module_list in self.output_blocks:
                # Concatenate the matching encoder skip connection
                h = torch.cat([h, hs.pop()], dim=1)
                for layer in module_list:
                    h = _fwd(layer, h)

            return self.out(h)

    return UNet()


# ==============================================================================
# EXPONENTIAL MOVING AVERAGE (EMA)
# ==============================================================================


def create_ema_model(model: nn.Module) -> nn.Module:
    """
    Create a deep copy of the model to serve as the EMA shadow model.

    Args:
        model: The original trained model.

    Returns:
        A parameter-frozen copy initialised with the same weights.
    """
    import copy

    ema = copy.deepcopy(model)
    # EMA parameters are never updated via gradient descent
    for param in ema.parameters():
        param.requires_grad_(False)
    return ema


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    """
    Update EMA shadow model weights using exponential moving average.

    θ_ema ← decay * θ_ema + (1 - decay) * θ

    Args:
        ema_model: The EMA shadow model to update in-place.
        model: The current trained model.
        decay: EMA decay rate (typically 0.9999).
    """
    with torch.no_grad():
        for ema_param, model_param in zip(ema_model.parameters(), model.parameters()):
            ema_param.data.mul_(decay).add_(model_param.data, alpha=1.0 - decay)


# ==============================================================================
# REVERSE DIFFUSION PROCESS (SAMPLING)
# ==============================================================================


@torch.no_grad()
def p_sample(
    model: nn.Module,
    x: Tensor,
    t: Tensor,
    params: Dict[str, Tensor],
    clip_denoised: bool = True,
) -> Tensor:
    """
    Perform one step of the reverse diffusion process p(x_{t-1} | x_t).

    Args:
        model: Trained U-Net that predicts noise from (x_t, t).
        x: Current noisy image tensor of shape ``(B, C, H, W)``.
        t: Current timestep indices of shape ``(B,)``.
        params: Precomputed diffusion parameters.
        clip_denoised: Whether to clip the predicted x_0 to [-1, 1].

    Returns:
        Denoised image x_{t-1} of shape ``(B, C, H, W)``.
    """
    # Predict the noise ε in x_t
    pred_noise = model(x, t)

    # Reconstruct x_0 estimate using the predicted noise
    sqrt_recip_t = _extract(params["sqrt_recip_alphas_cumprod"], t, x.shape)
    sqrt_recipm1_t = _extract(params["sqrt_recipm1_alphas_cumprod"], t, x.shape)
    pred_x0 = sqrt_recip_t * x - sqrt_recipm1_t * pred_noise

    if clip_denoised:
        pred_x0 = pred_x0.clamp(-1.0, 1.0)

    # Compute the posterior mean μ_θ(x_t, t)
    coef1 = _extract(params["posterior_mean_coef1"], t, x.shape)
    coef2 = _extract(params["posterior_mean_coef2"], t, x.shape)
    posterior_mean = coef1 * pred_x0 + coef2 * x

    # Add posterior variance (only for t > 0 — no noise at final step)
    posterior_log_var = _extract(params["posterior_log_variance_clipped"], t, x.shape)
    noise = torch.randn_like(x)
    # Mask out noise at t == 0 to avoid adding noise at the very end
    nonzero_mask = (t != 0).float().reshape(-1, *((1,) * (len(x.shape) - 1)))
    x_prev = posterior_mean + nonzero_mask * (0.5 * posterior_log_var).exp() * noise

    return x_prev


@torch.no_grad()
def p_sample_loop(
    model: nn.Module,
    shape: Tuple[int, ...],
    params: Dict[str, Tensor],
    device: torch.device,
    timesteps: int,
    progress: bool = True,
) -> Tensor:
    """
    Run the full reverse diffusion loop from pure noise to a clean sample.

    Args:
        model: Trained noise-prediction U-Net.
        shape: Output shape ``(B, C, H, W)`` of the generated batch.
        params: Precomputed diffusion parameters.
        device: Target device for computation.
        timesteps: Total number of diffusion steps T.
        progress: Whether to log sampling progress to stdout.

    Returns:
        Generated images of shape ``(B, C, H, W)`` in range [-1, 1].
    """
    model.eval()
    # Start from pure Gaussian noise x_T ~ N(0, I)
    x = torch.randn(shape, device=device)
    batch_size = shape[0]

    # Iteratively denoise from T → 0
    for i in reversed(range(timesteps)):
        t = torch.full((batch_size,), i, device=device, dtype=torch.long)
        x = p_sample(model, x, t, params)

        if progress and (i % 200 == 0 or i == timesteps - 1):
            logger.info(f"  Sampling step {timesteps - i}/{timesteps}")

    return x


@torch.no_grad()
def ddim_sample(
    model: nn.Module,
    shape: Tuple[int, ...],
    params: Dict[str, Tensor],
    device: torch.device,
    timesteps: int,
    ddim_steps: int = 50,
    eta: float = 0.0,
) -> Tensor:
    """
    Accelerated sampling using DDIM (Song et al., 2020).

    DDIM allows sampling with far fewer steps than DDPM by using a
    deterministic (non-Markovian) reverse process (eta=0) or an
    interpolated stochastic process (0 < eta <= 1).

    Args:
        model: Trained noise-prediction U-Net.
        shape: Output shape ``(B, C, H, W)``.
        params: Precomputed diffusion parameters.
        device: Target device.
        timesteps: Total training diffusion steps T.
        ddim_steps: Number of DDIM steps to use (much less than T).
        eta: Stochasticity parameter (0 = deterministic, 1 = full DDPM).

    Returns:
        Generated images of shape ``(B, C, H, W)`` in range [-1, 1].
    """
    model.eval()

    # Uniformly sub-sample timesteps from the full schedule
    c = timesteps // ddim_steps
    ddim_timesteps = list(reversed(range(0, timesteps, c)))
    batch_size = shape[0]

    x = torch.randn(shape, device=device)

    for i, step in enumerate(ddim_timesteps):
        t = torch.full((batch_size,), step, device=device, dtype=torch.long)

        alpha_bar = _extract(params["alphas_cumprod"], t, x.shape)
        alpha_bar_prev_val = (
            _extract(params["alphas_cumprod"], t - 1, x.shape)
            if step > 0
            else torch.ones_like(alpha_bar)
        )

        pred_noise = model(x, t)

        # Reconstruct x_0 estimate
        pred_x0 = (x - (1 - alpha_bar).sqrt() * pred_noise) / alpha_bar.sqrt()
        pred_x0 = pred_x0.clamp(-1.0, 1.0)

        # DDIM update rule
        sigma = (
            eta
            * ((1 - alpha_bar_prev_val) / (1 - alpha_bar))
            * (1 - alpha_bar / alpha_bar_prev_val)
        ).sqrt()
        direction = (1 - alpha_bar_prev_val - sigma**2).clamp(min=0).sqrt() * pred_noise
        noise = sigma * torch.randn_like(x)

        x = alpha_bar_prev_val.sqrt() * pred_x0 + direction + noise

        if i % 10 == 0:
            logger.info(f"  DDIM step {i + 1}/{ddim_steps}")

    return x


# ==============================================================================
# TRAINING LOSS
# ==============================================================================


def compute_loss(
    model: nn.Module,
    x_start: Tensor,
    t: Tensor,
    params: Dict[str, Tensor],
    loss_type: str = "l2",
) -> Tensor:
    """
    Compute the simplified DDPM training objective.

    The loss is the (pixel-wise) discrepancy between the true noise ε
    and the model's prediction ε_θ(x_t, t):
        L_simple = E[‖ε - ε_θ(x_t, t)‖²]

    Args:
        model: U-Net noise predictor.
        x_start: Clean images of shape ``(B, C, H, W)`` in range [-1, 1].
        t: Randomly sampled timesteps of shape ``(B,)``.
        params: Precomputed diffusion parameters.
        loss_type: "l1" for mean absolute error, "l2" for mean squared error.

    Returns:
        Scalar loss tensor.

    Raises:
        ValueError: If ``loss_type`` is not "l1" or "l2".
    """
    x_noisy, noise = q_sample(x_start, t, params)
    pred_noise = model(x_noisy, t)

    if loss_type == "l2":
        loss = F.mse_loss(pred_noise, noise)
    elif loss_type == "l1":
        loss = F.l1_loss(pred_noise, noise)
    else:
        raise ValueError(f"Unknown loss type '{loss_type}'. Choose 'l1' or 'l2'.")

    return loss


# ==============================================================================
# METRICS
# ==============================================================================


def compute_metrics(
    model: nn.Module,
    real_images: Tensor,
    params: Dict[str, Tensor],
    device: torch.device,
    timesteps: int,
    num_t_samples: int = 10,
) -> Dict[str, float]:
    """
    Compute evaluation metrics for the DDPM model.

    Metrics:
        - **MSE Loss** — average prediction error across random timesteps.
        - **SNR** — signal-to-noise ratio of the noisy image at t=T/2.
        - **Reconstruction MSE** — how well x_0 can be reconstructed at t=T/2.
        - **Max abs error** — maximum absolute prediction error.

    Args:
        model: Trained U-Net.
        real_images: Batch of real images of shape ``(B, C, H, W)``.
        params: Precomputed diffusion parameters.
        device: Target device.
        timesteps: Total diffusion steps T.
        num_t_samples: Number of timesteps to average the loss over.

    Returns:
        Dictionary mapping metric name → scalar value.
    """
    model.eval()
    total_mse = 0.0
    total_max_err = 0.0

    with torch.no_grad():
        # Average MSE loss over several random timestep values
        for _ in range(num_t_samples):
            t = torch.randint(0, timesteps, (real_images.shape[0],), device=device)
            x_noisy, noise = q_sample(real_images, t, params)
            pred_noise = model(x_noisy, t)

            mse = F.mse_loss(pred_noise, noise).item()
            max_err = (pred_noise - noise).abs().max().item()
            total_mse += mse
            total_max_err = max(total_max_err, max_err)

        avg_mse = total_mse / num_t_samples

        # SNR at mid-diffusion step (t = T // 2)
        t_mid = torch.full(
            (real_images.shape[0],), timesteps // 2, device=device, dtype=torch.long
        )
        alpha_bar_mid = _extract(params["alphas_cumprod"], t_mid, real_images.shape)
        signal_power = (alpha_bar_mid * real_images**2).mean().item()
        noise_power = (1 - alpha_bar_mid).mean().item()
        snr = signal_power / (noise_power + 1e-8)

        # Reconstruction quality: predict x_0 from x_T/2
        x_mid, true_noise = q_sample(real_images, t_mid, params)
        pred_noise_mid = model(x_mid, t_mid)
        sqrt_recip = _extract(
            params["sqrt_recip_alphas_cumprod"], t_mid, real_images.shape
        )
        sqrt_recipm1 = _extract(
            params["sqrt_recipm1_alphas_cumprod"], t_mid, real_images.shape
        )
        pred_x0 = (sqrt_recip * x_mid - sqrt_recipm1 * pred_noise_mid).clamp(-1.0, 1.0)
        recon_mse = F.mse_loss(pred_x0, real_images).item()

    return {
        "avg_mse_loss": avg_mse,
        "max_abs_error": total_max_err,
        "snr_at_T2": snr,
        "reconstruction_mse_T2": recon_mse,
    }


# ==============================================================================
# VISUALISATION UTILITIES
# ==============================================================================


def visualize_forward_process(
    x_start: Tensor,
    params: Dict[str, Tensor],
    timesteps: int,
    output_dir: Path,
    n_steps: int = 10,
) -> None:
    """
    Visualise the forward noising process at evenly-spaced timesteps.

    Args:
        x_start: A single clean image of shape ``(1, C, H, W)``.
        params: Precomputed diffusion parameters.
        timesteps: Total number of diffusion timesteps.
        output_dir: Directory in which to save the figure.
        n_steps: Number of intermediate noising steps to display.
    """
    step_indices = np.linspace(0, timesteps - 1, n_steps, dtype=int)
    noisy_images = []

    for step in step_indices:
        # t must be on the same device as x_start so _extract can index
        # into the CUDA params tensors without a device mismatch.
        t = torch.tensor([step], dtype=torch.long, device=x_start.device)
        x_noisy, _ = q_sample(x_start, t, params)
        # Detach and move to CPU immediately — ready for NumPy conversion below.
        noisy_images.append(x_noisy.squeeze(0).cpu())  # Remove batch dimension

    fig, axes = plt.subplots(1, n_steps, figsize=(2 * n_steps, 2.5))
    for ax, img, step in zip(axes, noisy_images, step_indices):
        # img is already on CPU; rescale from [-1, 1] to [0, 1] for display
        img_np = (img.numpy().squeeze() + 1) / 2.0
        ax.imshow(img_np, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"t={step}", fontsize=8)
        ax.axis("off")

    fig.suptitle("Forward Diffusion Process (x₀ → xₜ)", fontweight="bold")
    plt.tight_layout()
    save_path = output_dir / "forward_process.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved forward process visualisation → {save_path}")


def visualize_samples(
    samples: Tensor,
    epoch: int,
    output_dir: Path,
    nrow: int = 8,
    title_suffix: str = "",
) -> None:
    """
    Save a grid of generated samples to disk.

    Args:
        samples: Generated images in range [-1, 1] of shape ``(B, C, H, W)``.
        epoch: Current training epoch (used in filename).
        output_dir: Directory in which to save the image grid.
        nrow: Number of images per grid row.
        title_suffix: Optional string appended to the plot title.
    """
    # Normalise to [0, 1] for display
    samples = (samples.clamp(-1, 1) + 1) / 2.0
    # .detach().cpu() — required when samples come from a CUDA device or carry
    # gradient tracking; NumPy cannot handle either.
    grid = make_grid(samples.detach().cpu(), nrow=nrow, padding=2, normalize=False)
    grid_np = grid.permute(1, 2, 0).numpy()

    plt.figure(figsize=(12, 12))
    plt.imshow(grid_np.squeeze(), cmap="gray" if grid_np.shape[-1] == 1 else None)
    plt.axis("off")
    plt.title(
        f"Generated Samples — Epoch {epoch} {title_suffix}",
        fontweight="bold",
        fontsize=14,
    )
    save_path = output_dir / f"samples_epoch_{epoch:04d}{title_suffix}.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved sample grid → {save_path}")


def visualize_denoising_trajectory(
    model: nn.Module,
    params: Dict[str, Tensor],
    device: torch.device,
    timesteps: int,
    image_size: int,
    channels: int,
    output_dir: Path,
    n_frames: int = 10,
) -> None:
    """
    Visualise the iterative denoising trajectory of a single sample.

    Args:
        model: Trained U-Net.
        params: Precomputed diffusion parameters.
        device: Target device.
        timesteps: Total diffusion steps T.
        image_size: Spatial image dimension.
        channels: Number of image channels.
        output_dir: Output directory.
        n_frames: Number of denoising frames to capture.
    """
    model.eval()
    # Capture frames at evenly-spaced steps during denoising
    capture_at = set(int(timesteps * (1 - i / (n_frames - 1))) for i in range(n_frames))
    capture_at.add(0)  # Always include the final clean sample

    x = torch.randn(1, channels, image_size, image_size, device=device)
    frames = []

    with torch.no_grad():
        for i in reversed(range(timesteps)):
            t = torch.full((1,), i, device=device, dtype=torch.long)
            x = p_sample(model, x, t, params)
            if i in capture_at:
                frames.append(x.squeeze(0).cpu())

    n_cols = len(frames)
    fig, axes = plt.subplots(1, n_cols, figsize=(2 * n_cols, 2.5))
    if n_cols == 1:
        axes = [axes]

    for ax, frame in zip(axes, frames):
        img_np = (frame.numpy().squeeze() + 1) / 2.0
        ax.imshow(img_np, cmap="gray", vmin=0, vmax=1)
        ax.axis("off")

    fig.suptitle("Denoising Trajectory (xₜ → x₀)", fontweight="bold")
    plt.tight_layout()
    save_path = output_dir / "denoising_trajectory.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved denoising trajectory → {save_path}")


def visualize_beta_schedule(
    params: Dict[str, Tensor],
    output_dir: Path,
) -> None:
    """
    Plot the beta schedule and related cumulative quantities.

    Args:
        params: Precomputed diffusion parameters.
        output_dir: Output directory for the saved figure.
    """
    T = len(params["betas"])
    t = np.arange(T)

    # params tensors live on the training device (CUDA/MPS).
    # NumPy requires host memory, so every tensor must be moved to CPU first.
    betas_np = params["betas"].cpu().numpy()
    alphas_cumprod_np = params["alphas_cumprod"].cpu().numpy()
    sqrt_alphas_np = params["sqrt_alphas_cumprod"].cpu().numpy()
    sqrt_one_minus_np = params["sqrt_one_minus_alphas_cumprod"].cpu().numpy()
    posterior_var_np = params["posterior_variance"].cpu().numpy()

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # β_t
    axes[0, 0].plot(t, betas_np, color="steelblue")
    axes[0, 0].set_title("β (beta) schedule")
    axes[0, 0].set_xlabel("Timestep t")
    axes[0, 0].set_ylabel("β_t")
    axes[0, 0].grid(True, alpha=0.3)

    # ᾱ_t
    axes[0, 1].plot(t, alphas_cumprod_np, color="coral")
    axes[0, 1].set_title("ᾱ (alpha_bar) cumulative product")
    axes[0, 1].set_xlabel("Timestep t")
    axes[0, 1].set_ylabel("ᾱ_t")
    axes[0, 1].grid(True, alpha=0.3)

    # √ᾱ_t and √(1-ᾱ_t)
    axes[1, 0].plot(t, sqrt_alphas_np, label="√ᾱ (signal)", color="green")
    axes[1, 0].plot(t, sqrt_one_minus_np, label="√(1-ᾱ) (noise)", color="orange")
    axes[1, 0].set_title("Signal vs. Noise scaling")
    axes[1, 0].set_xlabel("Timestep t")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Posterior variance
    axes[1, 1].plot(t, posterior_var_np, color="purple")
    axes[1, 1].set_title("Posterior variance β̃_t")
    axes[1, 1].set_xlabel("Timestep t")
    axes[1, 1].set_ylabel("β̃_t")
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle("Diffusion Schedule Parameters", fontweight="bold", fontsize=14)
    plt.tight_layout()
    save_path = output_dir / "beta_schedule.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved beta schedule plot → {save_path}")


def visualize_training_curves(
    history: Dict[str, List[float]],
    output_dir: Path,
) -> None:
    """
    Plot training loss and metric curves over epochs.

    Args:
        history: Dictionary mapping metric name → list of per-epoch values.
        output_dir: Output directory for the saved figure.
    """
    metric_keys = list(history.keys())
    n_metrics = len(metric_keys)
    n_cols = min(n_metrics, 3)
    n_rows = math.ceil(n_metrics / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 4 * n_rows))
    if n_metrics == 1:
        axes = [[axes]]
    elif n_rows == 1:
        axes = [axes]

    ax_list = [
        ax for row in axes for ax in (row if hasattr(row, "__iter__") else [row])
    ]

    for ax, key in zip(ax_list, metric_keys):
        values = history[key]
        ax.plot(
            range(1, len(values) + 1), values, marker="o", markersize=3, linewidth=1.5
        )
        ax.set_title(key.replace("_", " ").title())
        ax.set_xlabel("Epoch")
        ax.set_ylabel(key)
        ax.grid(True, alpha=0.3)

    # Hide unused subplots
    for ax in ax_list[n_metrics:]:
        ax.set_visible(False)

    fig.suptitle("Training Curves", fontweight="bold", fontsize=14)
    plt.tight_layout()
    save_path = output_dir / "training_curves.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved training curves → {save_path}")


def visualize_noise_prediction(
    model: nn.Module,
    real_images: Tensor,
    params: Dict[str, Tensor],
    device: torch.device,
    output_dir: Path,
    timestep: int = 500,
) -> None:
    """
    Compare true noise with predicted noise at a given timestep.

    Args:
        model: Trained U-Net.
        real_images: Batch of real images; only the first sample is used.
        params: Precomputed diffusion parameters.
        device: Target device.
        output_dir: Output directory.
        timestep: The diffusion step at which to evaluate noise prediction.
    """
    model.eval()
    x_single = real_images[:1].to(device)  # Use only the first image
    t = torch.tensor([timestep], device=device, dtype=torch.long)

    with torch.no_grad():
        x_noisy, true_noise = q_sample(x_single, t, params)
        pred_noise = model(x_noisy, t)
        residual = (pred_noise - true_noise).abs()

    images_to_plot = [
        ("Original x₀", x_single),
        (f"Noisy x_t (t={timestep})", x_noisy),
        ("True noise ε", true_noise),
        ("Predicted noise ε_θ", pred_noise),
        ("Absolute error |ε - ε_θ|", residual),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(15, 3))
    for ax, (title, img) in zip(axes, images_to_plot):
        # .detach().cpu() ensures the tensor leaves CUDA and drops grad tracking
        # before NumPy conversion.
        img_np = img.detach().squeeze().cpu().numpy()
        if "error" in title.lower():
            ax.imshow(img_np, cmap="hot", vmin=0)
        else:
            img_np = (img_np + 1) / 2.0 if "error" not in title.lower() else img_np
            ax.imshow(img_np, cmap="gray")
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    fig.suptitle(f"Noise Prediction Quality (t={timestep})", fontweight="bold")
    plt.tight_layout()
    save_path = output_dir / f"noise_prediction_t{timestep}.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved noise prediction comparison → {save_path}")


# ==============================================================================
# DATA LOADING
# ==============================================================================


def get_mnist_loaders(
    data_dir: str,
    batch_size: int,
    num_workers: int,
    image_size: int,
) -> Tuple[DataLoader, DataLoader]:
    """
    Download and prepare MNIST data loaders.

    Applies the standard DDPM pre-processing:
        Resize → ToTensor → Normalise to [-1, 1]

    Args:
        data_dir: Root directory for MNIST download / caching.
        batch_size: Mini-batch size for both loaders.
        num_workers: Number of dataloader worker processes.
        image_size: Target spatial size (images are resized if != 28).

    Returns:
        Tuple of (train_loader, test_loader).
    """
    transform = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.ToTensor(),
            # Normalise pixel values from [0, 1] to [-1, 1] as expected by DDPM
            transforms.Normalize(mean=(0.5,), std=(0.5,)),
        ]
    )

    try:
        train_dataset = datasets.MNIST(
            root=data_dir, train=True, download=True, transform=transform
        )
        test_dataset = datasets.MNIST(
            root=data_dir, train=False, download=True, transform=transform
        )
    except Exception as exc:
        logger.error(f"Failed to load MNIST: {exc}")
        raise

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,  # Ensures uniform batch size throughout training
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    logger.info(
        f"MNIST loaded — train: {len(train_dataset):,} | test: {len(test_dataset):,}"
    )

    return train_loader, test_loader


# ==============================================================================
# CHECKPOINT UTILITIES
# ==============================================================================


def save_checkpoint(
    epoch: int,
    model: nn.Module,
    ema_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    history: Dict[str, List[float]],
    output_dir: Path,
) -> None:
    """
    Persist the current training state to a checkpoint file.

    Args:
        epoch: Current epoch index.
        model: Trained U-Net.
        ema_model: EMA shadow model.
        optimizer: Optimiser state.
        scheduler: LR scheduler state.
        history: Training metric history.
        output_dir: Directory in which to save the checkpoint.
    """
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "ema_model_state_dict": ema_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "history": history,
    }
    ckpt_path = output_dir / f"checkpoint_epoch_{epoch:04d}.pt"
    torch.save(checkpoint, ckpt_path)
    logger.info(f"Checkpoint saved → {ckpt_path}")


def load_checkpoint(
    ckpt_path: str,
    model: nn.Module,
    ema_model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    device: Optional[torch.device] = None,
) -> Tuple[int, Dict[str, List[float]]]:
    """
    Load a training checkpoint from disk.

    Args:
        ckpt_path: Filesystem path to the ``.pt`` checkpoint file.
        model: Model to load weights into.
        ema_model: EMA model to load weights into.
        optimizer: Optional optimiser to restore state into.
        scheduler: Optional LR scheduler to restore state into.
        device: Target device for loading (defaults to CPU).

    Returns:
        Tuple of (start_epoch, history) where start_epoch is the next
        epoch to run and history is the previously recorded metrics.

    Raises:
        FileNotFoundError: If ``ckpt_path`` does not exist.
    """
    if not Path(ckpt_path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device or "cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    ema_model.load_state_dict(ckpt["ema_model_state_dict"])

    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    start_epoch = ckpt["epoch"] + 1
    history = ckpt.get("history", {})
    logger.info(f"Checkpoint loaded from epoch {ckpt['epoch']} → {ckpt_path}")
    return start_epoch, history


# ==============================================================================
# TRAINING LOOP
# ==============================================================================


def train(config: Dict, resume_from: Optional[str] = None) -> nn.Module:
    """
    Run the full DDPM training pipeline.

    Steps:
    1. Validate config and set up directories.
    2. Load MNIST data.
    3. Build U-Net and precompute diffusion parameters.
    4. Optionally resume from a checkpoint.
    5. Train for ``config['epochs']`` epochs.
    6. Save checkpoints and sample visualisations at configured intervals.

    Args:
        config: Hyperparameter dictionary (see ``get_default_config``).
        resume_from: Optional path to a ``.pt`` checkpoint to resume from.

    Returns:
        The trained EMA model (recommended for inference).
    """
    validate_config(config)

    # Setup ─
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "checkpoints").mkdir(exist_ok=True)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    logger.info(f"Using device: {device}")

    # Data
    train_loader, test_loader = get_mnist_loaders(
        data_dir=config["data_dir"],
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        image_size=config["image_size"],
    )

    # Diffusion parameters
    betas = make_beta_schedule(
        schedule=config["schedule"],
        n_timestep=config["timesteps"],
        beta_start=config["beta_start"],
        beta_end=config["beta_end"],
    ).to(device)
    params = {k: v.to(device) for k, v in precompute_diffusion_params(betas).items()}

    logger.info(
        f"Diffusion: T={config['timesteps']}, schedule={config['schedule']}, "
        f"β∈[{config['beta_start']}, {config['beta_end']}]"
    )

    # Model
    model = build_unet(
        image_size=config["image_size"],
        in_channels=config["channels"],
        model_channels=config["model_channels"],
        channel_mults=config["channel_mults"],
        attention_resolutions=config["attention_resolutions"],
    ).to(device)

    ema_model = create_ema_model(model).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"U-Net parameters: {n_params:,}")

    # Optimiser & Scheduler
    optimizer = Adam(model.parameters(), lr=config["lr"])
    scheduler = CosineAnnealingLR(optimizer, T_max=config["epochs"], eta_min=1e-6)

    # Optional checkpoint resume
    start_epoch = 0
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "avg_mse_loss": [],
        "max_abs_error": [],
        "snr_at_T2": [],
        "reconstruction_mse_T2": [],
        "lr": [],
        "epoch_time_s": [],
    }

    if resume_from is not None:
        start_epoch, history = load_checkpoint(
            resume_from, model, ema_model, optimizer, scheduler, device
        )

    # Initial visualisations
    sample_batch, _ = next(iter(train_loader))
    visualize_beta_schedule(params, output_dir)
    visualize_forward_process(
        sample_batch[:1].to(device), params, config["timesteps"], output_dir
    )
    visualize_noise_prediction(
        model, sample_batch[:8].to(device), params, device, output_dir, timestep=500
    )

    # Training epochs
    logger.info("=" * 60)
    logger.info("Starting training")
    logger.info("=" * 60)

    for epoch in range(start_epoch, config["epochs"]):
        model.train()
        epoch_start = time.time()
        running_loss = 0.0

        for step, (images, _) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)

            # Sample random timesteps uniformly in [0, T)
            t = torch.randint(0, config["timesteps"], (images.shape[0],), device=device)

            loss = compute_loss(model, images, t, params, loss_type="l2")

            optimizer.zero_grad(set_to_none=True)  # Faster than zero_grad()
            loss.backward()
            # Gradient clipping prevents exploding gradients in deep U-Nets
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # Update EMA weights after each gradient step
            update_ema(ema_model, model, config["ema_decay"])

            running_loss += loss.item()

        scheduler.step()
        epoch_time = time.time() - epoch_start
        avg_train_loss = running_loss / len(train_loader)
        current_lr = scheduler.get_last_lr()[0]

        # Epoch-end evaluation ──
        eval_images, _ = next(iter(test_loader))
        eval_images = eval_images.to(device)
        metrics = compute_metrics(
            ema_model, eval_images, params, device, config["timesteps"]
        )

        # Record history
        history["train_loss"].append(avg_train_loss)
        history["lr"].append(current_lr)
        history["epoch_time_s"].append(epoch_time)
        for k, v in metrics.items():
            history[k].append(v)

        logger.info(
            f"Epoch [{epoch + 1:>4}/{config['epochs']}] "
            f"loss={avg_train_loss:.5f} | "
            f"MSE={metrics['avg_mse_loss']:.5f} | "
            f"SNR@T/2={metrics['snr_at_T2']:.4f} | "
            f"ReconMSE={metrics['reconstruction_mse_T2']:.5f} | "
            f"lr={current_lr:.2e} | "
            f"time={epoch_time:.1f}s"
        )

        # Periodic sample visualisation ──
        if (epoch + 1) % config["sample_interval"] == 0 or epoch == config[
            "epochs"
        ] - 1:
            logger.info("Generating samples with EMA model (DDPM)…")
            samples = p_sample_loop(
                ema_model,
                shape=(
                    config["num_samples"],
                    config["channels"],
                    config["image_size"],
                    config["image_size"],
                ),
                params=params,
                device=device,
                timesteps=config["timesteps"],
                progress=False,
            )
            visualize_samples(samples, epoch + 1, output_dir, title_suffix="_ddpm")

            # Also generate faster DDIM samples for comparison
            logger.info("Generating samples with EMA model (DDIM 50 steps)…")
            ddim_samples = ddim_sample(
                ema_model,
                shape=(
                    config["num_samples"],
                    config["channels"],
                    config["image_size"],
                    config["image_size"],
                ),
                params=params,
                device=device,
                timesteps=config["timesteps"],
                ddim_steps=50,
                eta=0.0,
            )
            visualize_samples(ddim_samples, epoch + 1, output_dir, title_suffix="_ddim")

        # Periodic checkpoint
        if (epoch + 1) % config["save_interval"] == 0 or epoch == config["epochs"] - 1:
            save_checkpoint(
                epoch + 1,
                model,
                ema_model,
                optimizer,
                scheduler,
                history,
                output_dir / "checkpoints",
            )

    # Post-training diagnostics ─
    logger.info("Generating post-training visualisations…")
    visualize_training_curves(history, output_dir)
    visualize_denoising_trajectory(
        ema_model,
        params,
        device,
        config["timesteps"],
        config["image_size"],
        config["channels"],
        output_dir,
    )
    visualize_noise_prediction(
        ema_model, eval_images[:8], params, device, output_dir, timestep=500
    )

    logger.info("Training complete.")
    return ema_model


# ==============================================================================
# INFERENCE / STANDALONE GENERATION
# ==============================================================================


def generate_samples(
    checkpoint_path: str,
    config: Dict,
    num_samples: int = 64,
    use_ddim: bool = False,
    ddim_steps: int = 50,
    output_path: Optional[str] = None,
) -> Tensor:
    """
    Generate new MNIST-like digits from a trained DDPM checkpoint.

    This function is the primary inference entry point. It:
    1. Loads a checkpoint.
    2. Runs the reverse diffusion loop (DDPM or DDIM).
    3. Saves a sample grid and returns the raw tensors.

    Args:
        checkpoint_path: Path to a ``.pt`` checkpoint file.
        config: Model configuration (must match the training config).
        num_samples: Number of images to generate.
        use_ddim: If True, use accelerated DDIM sampling; else DDPM.
        ddim_steps: Number of DDIM steps (only used when ``use_ddim=True``).
        output_path: Optional path for saving the generated grid image.

    Returns:
        Generated images of shape ``(num_samples, C, H, W)`` in range [-1, 1].

    Raises:
        FileNotFoundError: If ``checkpoint_path`` does not exist.
        RuntimeError: If the checkpoint architecture does not match ``config``.
    """
    validate_config(config)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    logger.info(f"Inference on device: {device}")

    # Rebuild model and load weights ──
    model = build_unet(
        image_size=config["image_size"],
        in_channels=config["channels"],
        model_channels=config["model_channels"],
        channel_mults=config["channel_mults"],
        attention_resolutions=config["attention_resolutions"],
    ).to(device)

    ema_model = create_ema_model(model).to(device)
    _, _ = load_checkpoint(checkpoint_path, model, ema_model, device=device)

    # Diffusion parameters ─
    betas = make_beta_schedule(
        schedule=config["schedule"],
        n_timestep=config["timesteps"],
        beta_start=config["beta_start"],
        beta_end=config["beta_end"],
    ).to(device)
    params = {k: v.to(device) for k, v in precompute_diffusion_params(betas).items()}

    # Sampling
    shape = (
        num_samples,
        config["channels"],
        config["image_size"],
        config["image_size"],
    )

    if use_ddim:
        logger.info(f"Running DDIM inference ({ddim_steps} steps)…")
        samples = ddim_sample(
            ema_model, shape, params, device, config["timesteps"], ddim_steps=ddim_steps
        )
    else:
        logger.info(f"Running DDPM inference ({config['timesteps']} steps)…")
        samples = p_sample_loop(ema_model, shape, params, device, config["timesteps"])

    # Save results ──
    if output_path is not None:
        samples_norm = (samples.clamp(-1, 1) + 1) / 2.0
        grid = make_grid(samples_norm.detach().cpu(), nrow=8, padding=2)
        plt.figure(figsize=(12, 12))
        plt.imshow(grid.permute(1, 2, 0).numpy().squeeze(), cmap="gray")
        plt.axis("off")
        plt.title("Generated Samples (Inference)", fontweight="bold", fontsize=14)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Inference samples saved → {output_path}")

    return samples


# ==============================================================================
# COMMAND-LINE INTERFACE
# ==============================================================================


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(
        description="DDPM on MNIST — Denoising Diffusion Probabilistic Models",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["train", "sample"],
        default="train",
        help="Run training or standalone inference.",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument(
        "--schedule", choices=["linear", "cosine", "quadratic"], default="linear"
    )
    parser.add_argument("--model_channels", type=int, default=64)
    parser.add_argument("--num_samples", type=int, default=64)
    parser.add_argument("--output_dir", type=str, default="ddpm_outputs")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="(sample mode) Path to checkpoint for inference.",
    )
    parser.add_argument(
        "--ddim",
        action="store_true",
        help="Use DDIM accelerated sampling during inference.",
    )
    parser.add_argument("--ddim_steps", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    """Entry point: parse args, run training or inference."""
    args = parse_args()

    # Build config, overriding defaults with CLI values
    config = get_default_config()
    config.update(
        {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "timesteps": args.timesteps,
            "schedule": args.schedule,
            "model_channels": args.model_channels,
            "num_samples": args.num_samples,
            "output_dir": args.output_dir,
            "data_dir": args.data_dir,
        }
    )

    if args.mode == "train":
        train(config, resume_from=args.resume)

    elif args.mode == "sample":
        if args.checkpoint is None:
            logger.error("--checkpoint must be specified in sample mode.")
            sys.exit(1)
        output_path = os.path.join(args.output_dir, "inference_samples.png")
        generate_samples(
            checkpoint_path=args.checkpoint,
            config=config,
            num_samples=args.num_samples,
            use_ddim=args.ddim,
            ddim_steps=args.ddim_steps,
            output_path=output_path,
        )


if __name__ == "__main__":
    main()
