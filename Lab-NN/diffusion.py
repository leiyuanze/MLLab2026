import math
import os
from argparse import ArgumentParser

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from utils.data_processor import create_flower_dataloaders


data_root = "./flowers"
model_root = "./model"
log_root = "./log"
vis_root = "./vis"
img_channel = 3
img_width, img_height = 32, 32
num_steps = 300
batch_size = 16
num_epochs = 150
learning_rate = 2e-4
ema_decay = 0.999
eval_every = 5

device = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if hasattr(torch, "mps") and torch.mps.is_available()
    else "cpu"
)


def make_beta_schedule(n_steps, device="cpu"):
    schedule = torch.linspace(-6, 6, n_steps, device=device)
    return torch.sigmoid(schedule) * (5e-2 - 1e-4) + 1e-4


betas = make_beta_schedule(num_steps, device)
alphas = 1.0 - betas
alphas_bar = torch.cumprod(alphas, dim=0)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        frequencies = torch.exp(
            -math.log(10000)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        angles = t.float()[:, None] * frequencies[None, :]
        embedding = torch.cat((angles.sin(), angles.cos()), dim=1)
        if self.dim % 2:
            embedding = F.pad(embedding, (0, 1))
        return embedding


class TimeConditionedBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()
        groups = min(8, out_channels)
        self.norm1 = nn.GroupNorm(groups, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time_projection = nn.Linear(time_dim, out_channels * 2)
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.shortcut = (
            nn.Conv2d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x, time_embedding):
        hidden = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.time_projection(time_embedding).chunk(2, dim=1)
        hidden = hidden * (1 + scale[:, :, None, None])
        hidden = hidden + shift[:, :, None, None]
        hidden = self.conv2(F.silu(self.norm2(hidden)))
        return (hidden + self.shortcut(x)) / math.sqrt(2)


class SelfAttentionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.output = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        batch, channels, height, width = x.shape
        query, key, value = self.qkv(self.norm(x)).chunk(3, dim=1)
        query = query.reshape(batch, channels, height * width).transpose(1, 2)
        key = key.reshape(batch, channels, height * width)
        attention = torch.softmax(
            query @ key / math.sqrt(channels),
            dim=-1,
        )
        value = value.reshape(batch, channels, height * width)
        hidden = (value @ attention.transpose(1, 2)).reshape(
            batch, channels, height, width
        )
        return x + self.output(hidden)


class Diffuser(nn.Module):
    def __init__(self, n_steps, img_channels=3, base_channels=64):
        super().__init__()
        self.n_steps = n_steps
        time_dim = 256
        self.time_embedding = SinusoidalTimeEmbedding(time_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        self.input_conv = nn.Conv2d(img_channels, c1, 3, padding=1)
        self.down1 = nn.Conv2d(c1, c2, 4, stride=2, padding=1)
        self.block1 = TimeConditionedBlock(c2, c2, time_dim)
        self.down2 = nn.Conv2d(c2, c3, 4, stride=2, padding=1)
        self.block2 = TimeConditionedBlock(c3, c3, time_dim)
        self.mid1 = TimeConditionedBlock(c3, c3, time_dim)
        self.attention = SelfAttentionBlock(c3)
        self.mid2 = TimeConditionedBlock(c3, c3, time_dim)
        self.up1 = nn.ConvTranspose2d(c3, c2, 4, stride=2, padding=1)
        self.up_block1 = TimeConditionedBlock(c2 + c2, c2, time_dim)
        self.up2 = nn.ConvTranspose2d(c2, c1, 4, stride=2, padding=1)
        self.up_block2 = TimeConditionedBlock(c1 + c1, c1, time_dim)
        self.output_norm = nn.GroupNorm(8, c1)
        self.output_conv = nn.Conv2d(c1, img_channels, 3, padding=1)

    def forward(self, x, t):
        t = t.long().reshape(-1)
        if t.numel() == 1 and x.shape[0] != 1:
            t = t.expand(x.shape[0])
        time_embedding = self.time_mlp(self.time_embedding(t))

        skip1 = self.input_conv(x)
        skip2 = self.block1(F.silu(self.down1(skip1)), time_embedding)
        hidden = self.block2(F.silu(self.down2(skip2)), time_embedding)
        hidden = self.mid1(hidden, time_embedding)
        hidden = self.attention(hidden)
        hidden = self.mid2(hidden, time_embedding)
        hidden = self.up_block1(
            torch.cat((F.silu(self.up1(hidden)), skip2), dim=1),
            time_embedding,
        )
        hidden = self.up_block2(
            torch.cat((F.silu(self.up2(hidden)), skip1), dim=1),
            time_embedding,
        )
        return self.output_conv(F.silu(self.output_norm(hidden)))

    @torch.no_grad()
    def sample(self, shape, n_steps=None):
        self.eval()
        n_steps = self.n_steps if n_steps is None else n_steps
        x_t = torch.randn(shape, device=next(self.parameters()).device)
        sequence = [x_t]
        for t in reversed(range(n_steps)):
            x_t = self.p_theta_sampling(x_t, t)
            sequence.append(x_t)
        return sequence

    def p_theta_sampling(self, x, t):
        batch_size = x.shape[0]
        t_tensor = torch.full(
            (batch_size,), t, dtype=torch.long, device=x.device
        )
        predicted_noise = self(x, t_tensor)
        beta_t = betas.to(x.device)[t].reshape(1, 1, 1, 1)
        alpha_t = alphas.to(x.device)[t].reshape(1, 1, 1, 1)
        alpha_bar_t = alphas_bar.to(x.device)[t].reshape(1, 1, 1, 1)
        if t > 0:
            alpha_bar_previous = alphas_bar.to(x.device)[t - 1].reshape(
                1, 1, 1, 1
            )
        else:
            alpha_bar_previous = torch.ones_like(alpha_bar_t)

        mean = self.posterior_mean(
            x,
            predicted_noise,
            beta_t,
            alpha_bar_t,
            alpha_bar_previous,
        )

        if t == 0:
            return mean
        posterior_variance = (
            beta_t * (1 - alpha_bar_previous) / (1 - alpha_bar_t)
        )
        noise = torch.randn_like(x)
        return mean + torch.sqrt(posterior_variance) * noise

    @staticmethod
    def posterior_mean(
        x,
        predicted_noise,
        beta_t,
        alpha_bar_t,
        alpha_bar_previous,
    ):
        del alpha_bar_previous
        alpha_t = 1 - beta_t
        return (
            x
            - beta_t / torch.sqrt(1 - alpha_bar_t) * predicted_noise
        ) / torch.sqrt(alpha_t)

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.state_dict(), path)


def diffusion_loss_fn(model, x_0):
    batch_size = x_0.shape[0]
    t = torch.randint(0, model.n_steps, (batch_size,), device=x_0.device)
    noise = torch.randn_like(x_0)
    alpha_bar_t = alphas_bar.to(x_0.device)[t].reshape(-1, 1, 1, 1)
    noisy_images = (
        torch.sqrt(alpha_bar_t) * x_0
        + torch.sqrt(1 - alpha_bar_t) * noise
    )
    predicted_noise = model(noisy_images, t)
    return F.mse_loss(predicted_noise, noise)


def update_ema(ema_state, model_state, decay):
    with torch.no_grad():
        for key, value in model_state.items():
            if value.dtype.is_floating_point:
                ema_state[key].mul_(decay).add_(
                    value.detach(), alpha=1 - decay
                )
            else:
                ema_state[key].copy_(value)


def evaluate(model, dataloader, device):
    model.eval()
    losses = []
    with torch.no_grad():
        for images, _ in dataloader:
            images = images.to(device).float() * 2 - 1
            losses.append(diffusion_loss_fn(model, images).item())
    return float(np.mean(losses))


def image_from_tensor(image):
    return (
        (image.detach().clamp(-1, 1) + 1) / 2
    ).permute(1, 2, 0).cpu().numpy()


def save_sample_grid(model, path, n_images=16):
    generator = torch.Generator(device="cpu").manual_seed(1234)
    initial_noise = torch.randn(
        (n_images, img_channel, img_width, img_height),
        generator=generator,
    ).to(next(model.parameters()).device)
    model.eval()
    with torch.no_grad():
        x_t = initial_noise
        for t in reversed(range(num_steps)):
            x_t = model.p_theta_sampling(x_t, t)
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    for index, ax in enumerate(axes.flat):
        ax.imshow(image_from_tensor(x_t[index]))
        ax.axis("off")
    fig.suptitle("DDPM samples from fixed random noise")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_sampling_trajectory(model, path):
    generator = torch.Generator(device="cpu").manual_seed(1234)
    x_t = torch.randn(
        (1, img_channel, img_width, img_height),
        generator=generator,
    ).to(next(model.parameters()).device)
    sequence = [x_t]
    model.eval()
    with torch.no_grad():
        for t in reversed(range(num_steps)):
            x_t = model.p_theta_sampling(x_t, t)
            sequence.append(x_t)
    indices = np.linspace(0, len(sequence) - 1, num=10, dtype=int)
    timesteps = np.linspace(num_steps, 0, num=10, dtype=int)
    fig, axes = plt.subplots(1, 10, figsize=(20, 2.4))
    for ax, index, timestep in zip(axes, indices, timesteps):
        ax.imshow(image_from_tensor(sequence[index][0]))
        ax.set_title(f"t={timestep}", fontsize=9)
        ax.axis("off")
    fig.suptitle("DDPM reverse diffusion")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    global num_steps, img_width, img_height, betas, alphas, alphas_bar

    parser = ArgumentParser()
    parser.add_argument("--epochs", type=int, default=num_epochs)
    parser.add_argument("--batch-size", type=int, default=batch_size)
    parser.add_argument("--num-steps", type=int, default=num_steps)
    parser.add_argument("--image-size", type=int, default=img_width)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=learning_rate)
    parser.add_argument("--eval-every", type=int, default=eval_every)
    args = parser.parse_args()

    num_steps = args.num_steps
    img_width = args.image_size
    img_height = args.image_size
    betas = make_beta_schedule(num_steps, device)
    alphas = 1.0 - betas
    alphas_bar = torch.cumprod(alphas, dim=0)

    torch.manual_seed(0)
    np.random.seed(0)
    os.makedirs(model_root, exist_ok=True)
    os.makedirs(log_root, exist_ok=True)
    os.makedirs(vis_root, exist_ok=True)
    print(f"using device {device}")
    print(
        f"image_size={img_width} batch_size={args.batch_size} "
        f"num_steps={num_steps} base_channels={args.base_channels} "
        f"learning_rate={args.learning_rate}"
    )

    training_loader, validation_loader = create_flower_dataloaders(
        args.batch_size, data_root, img_width, img_height
    )
    model = Diffuser(
        n_steps=num_steps,
        img_channels=img_channel,
        base_channels=args.base_channels,
    ).to(device)
    ema_model = Diffuser(
        n_steps=num_steps,
        img_channels=img_channel,
        base_channels=args.base_channels,
    ).to(device)
    ema_model.load_state_dict(model.state_dict())
    ema_state = {
        key: value.detach().clone()
        for key, value in ema_model.state_dict().items()
    }
    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )
    scheduler = CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1), eta_min=1e-5
    )

    best_valid_loss = float("inf")
    best_epoch = -1
    best_state = None
    train_losses = []
    validation_losses = []
    validation_epochs = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_losses = []
        for images, _ in training_loader:
            images = images.to(device).float() * 2 - 1
            flip_mask = torch.rand(images.shape[0], device=device) < 0.5
            if flip_mask.any():
                images[flip_mask] = torch.flip(images[flip_mask], dims=[3])
            optimizer.zero_grad(set_to_none=True)
            loss = diffusion_loss_fn(model, images)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            update_ema(ema_state, model.state_dict(), ema_decay)
            epoch_losses.append(loss.item())
        scheduler.step()
        train_loss = float(np.mean(epoch_losses))
        train_losses.append(train_loss)

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            ema_model.load_state_dict(ema_state)
            validation_loss = evaluate(ema_model, validation_loader, device)
            validation_epochs.append(epoch)
            validation_losses.append(validation_loss)
            if validation_loss < best_valid_loss:
                best_valid_loss = validation_loss
                best_epoch = epoch
                best_state = {
                    key: value.detach().cpu()
                    for key, value in ema_model.state_dict().items()
                }
                torch.save(best_state, os.path.join(model_root, "Best_diffusion.pth"))
                torch.save(
                    best_state,
                    os.path.join(model_root, "BestModel_diffusion.pkl"),
                )
            print(
                f"Epoch: {epoch}/{args.epochs}, Train Loss: {train_loss:.4f}, "
                f"Valid Loss: {validation_loss:.4f}, Best: {best_valid_loss:.4f}"
            )
        else:
            print(
                f"Epoch: {epoch}/{args.epochs}, Train Loss: {train_loss:.4f}"
            )

    if best_state is None:
        raise RuntimeError("No EMA checkpoint was created")
    model.load_state_dict(best_state)
    model.eval()
    save_sample_grid(model, os.path.join(vis_root, "random_images_diffusion.png"))
    print(
        f"Best epoch: {best_epoch}, best validation noise MSE: "
        f"{best_valid_loss:.6f}"
    )


if __name__ == "__main__":
    main()
