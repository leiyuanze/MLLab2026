import argparse
import concurrent.futures
import gc
import json
import math
import os
import random
import time
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets, transforms


DATA_ROOT = Path(os.getenv("DATA_ROOT", "/kaggle/input"))
OUTPUT_ROOT = Path(os.getenv("OUTPUT_ROOT", "/kaggle/working"))
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "256"))
NUM_STEPS = int(os.getenv("NUM_STEPS", "1000"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "16"))
BASE_CHANNELS = int(os.getenv("BASE_CHANNELS", "64"))
MAX_EPOCHS = int(os.getenv("MAX_EPOCHS", "150"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "2e-4"))
EMA_DECAY = float(os.getenv("EMA_DECAY", "0.9995"))
LABEL_DROPOUT = float(os.getenv("LABEL_DROPOUT", "0.1"))
GUIDANCE_SCALE = float(os.getenv("GUIDANCE_SCALE", "4.0"))
DDIM_STEPS = int(os.getenv("DDIM_STEPS", "100"))
EVAL_EVERY = int(os.getenv("EVAL_EVERY", "10"))
MAX_TRAIN_MINUTES = float(os.getenv("MAX_TRAIN_MINUTES", "480"))
NUM_WORKERS = int(os.getenv("NUM_WORKERS", "2"))
SEED = int(os.getenv("SEED", "0"))

LOG_PATH = OUTPUT_ROOT / "train_frontier_256.log"


def log(message):
    print(message, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as stream:
        stream.write(message + "\n")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_cache(source_root, image_size, output_root):
    source_root = Path(source_root)
    cache_path = output_root / f"frontier_cache_{image_size}.pt"
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu")
        return (
            cached["images"],
            cached["labels"],
            cached["class_names"],
            cache_path,
        )

    source = datasets.ImageFolder(root=str(source_root))
    paths = [path for path, _ in source.samples]
    labels = torch.tensor(
        [label for _, label in source.samples], dtype=torch.long
    )
    transform = transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.ToTensor(),
            transforms.Lambda(
                lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x
            ),
        ]
    )

    def decode(path):
        from PIL import Image

        with Image.open(path) as image:
            image = image.convert("RGB")
            tensor = transform(image)
        return (tensor * 255).round().clamp(0, 255).to(torch.uint8)

    decoded = [None] * len(paths)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        for index, tensor in enumerate(
            executor.map(decode, paths)
        ):
            decoded[index] = tensor
    images = torch.stack(decoded)
    cache = {
        "images": images,
        "labels": labels,
        "class_names": source.classes,
    }
    torch.save(cache, cache_path)
    return images, labels, source.classes, cache_path


def find_imagefolder_root(root):
    root = Path(root)
    direct_candidates = [root]
    direct_candidates.extend(
        path for path in root.rglob("dataset-metadata.json")
    )
    for candidate in direct_candidates:
        folder = candidate if candidate.is_dir() else candidate.parent
        class_dirs = [
            path
            for path in folder.iterdir()
            if path.is_dir()
            and any(
                child.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
                for child in path.iterdir()
                if child.is_file()
            )
        ]
        if len(class_dirs) >= 2:
            return folder

    search_roots = [root]
    archives = list(root.rglob("*.zip"))
    if archives:
        extraction_root = Path("/tmp/mllab2026_frontier_dataset")
        extraction_root.mkdir(parents=True, exist_ok=True)
        for archive_path in archives:
            archive_output = extraction_root / archive_path.stem
            archive_output.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive_path) as archive:
                archive.extractall(archive_output)
        search_roots.append(extraction_root)

    candidates = []
    for search_root in search_roots:
        candidates.append(search_root)
        candidates.extend(path.parent for path in search_root.rglob("*"))

    best = None
    best_classes = 0
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        class_dirs = [
            path
            for path in candidate.iterdir()
            if path.is_dir()
            and any(
                child.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
                for child in path.iterdir()
                if child.is_file()
            )
        ]
        if len(class_dirs) > best_classes:
            best = candidate
            best_classes = len(class_dirs)
    if best is None or best_classes < 2:
        raise FileNotFoundError(f"No ImageFolder dataset found below {root}")
    return best


class CachedFlowerDataset(Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return self.labels.shape[0]

    def __getitem__(self, index):
        image = self.images[index].float() / 127.5 - 1.0
        return image, self.labels[index]


def make_cosine_schedule(num_steps, offset=0.008):
    timesteps = torch.linspace(0, num_steps, num_steps + 1)
    alpha_bar = torch.cos(
        ((timesteps / num_steps + offset) / (1 + offset)) * math.pi / 2
    ) ** 2
    alpha_bar = alpha_bar / alpha_bar[0]
    betas = torch.clamp(
        1 - alpha_bar[1:] / alpha_bar[:-1],
        min=1e-4,
        max=0.999,
    )
    alphas_bar = torch.cumprod(1 - betas, dim=0)
    return betas, alphas_bar


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim, num_steps):
        super().__init__()
        self.dim = dim
        self.num_steps = num_steps

    def forward(self, t):
        half = self.dim // 2
        frequencies = torch.exp(
            -math.log(10000)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        normalized_t = t.float() / max(self.num_steps - 1, 1)
        angles = normalized_t[:, None] * frequencies[None, :]
        embedding = torch.cat((angles.sin(), angles.cos()), dim=1)
        if self.dim % 2:
            embedding = F.pad(embedding, (0, 1))
        return embedding


class AdaGNResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim, class_dim):
        super().__init__()
        groups = min(8, out_channels)
        self.norm1 = nn.GroupNorm(groups, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time_mod1 = nn.Linear(time_dim, in_channels * 2)
        self.class_mod1 = nn.Linear(class_dim, in_channels * 2)
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.time_mod2 = nn.Linear(time_dim, out_channels * 2)
        self.class_mod2 = nn.Linear(class_dim, out_channels * 2)
        self.time_gate = nn.Linear(time_dim, out_channels)
        self.class_gate = nn.Linear(class_dim, out_channels)
        self.shortcut = (
            nn.Conv2d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

        for layer in (
            self.time_mod1,
            self.class_mod1,
            self.time_mod2,
            self.class_mod2,
            self.time_gate,
            self.class_gate,
        ):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def _modulate(self, x, time_embedding, class_embedding, time_layer, class_layer):
        scale, shift = (
            time_layer(time_embedding) + class_layer(class_embedding)
        ).chunk(2, dim=1)
        return x * (1 + scale[:, :, None, None]) + shift[:, :, None, None]

    def forward(self, x, time_embedding, class_embedding):
        hidden = self._modulate(
            self.norm1(x),
            time_embedding,
            class_embedding,
            self.time_mod1,
            self.class_mod1,
        )
        hidden = self.conv1(F.silu(hidden))
        hidden = self._modulate(
            self.norm2(hidden),
            time_embedding,
            class_embedding,
            self.time_mod2,
            self.class_mod2,
        )
        hidden = self.conv2(F.silu(hidden))
        gate = self.time_gate(time_embedding) + self.class_gate(class_embedding)
        return self.shortcut(x) + gate[:, :, None, None] * hidden


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, channels, heads=4):
        super().__init__()
        if channels % heads != 0:
            raise ValueError("channels must be divisible by heads")
        self.channels = channels
        self.heads = heads
        self.norm = nn.GroupNorm(min(8, channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.output = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        batch, channels, height, width = x.shape
        head_dim = channels // self.heads
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=1)

        def split_heads(tensor):
            return tensor.reshape(
                batch, self.heads, head_dim, height * width
            ).transpose(-2, -1)

        q = split_heads(q)
        k = split_heads(k)
        v = split_heads(v)
        hidden = F.scaled_dot_product_attention(q, k, v)
        hidden = hidden.transpose(-2, -1).reshape(
            batch, channels, height, width
        )
        return x + self.output(hidden)


class FrontierDiffuser(nn.Module):
    def __init__(
        self,
        num_steps,
        num_classes,
        image_size,
        base_channels=64,
        time_dim=256,
        class_dim=256,
    ):
        super().__init__()
        self.num_steps = num_steps
        self.num_classes = num_classes
        self.null_class = num_classes
        self.image_size = image_size

        betas, alphas_bar = make_cosine_schedule(num_steps)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", 1 - betas)
        self.register_buffer("alphas_bar", alphas_bar)

        self.time_embedding = SinusoidalTimeEmbedding(time_dim, num_steps)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.class_embedding = nn.Embedding(num_classes + 1, class_dim)
        self.class_mlp = nn.Sequential(
            nn.Linear(class_dim, class_dim),
            nn.SiLU(),
            nn.Linear(class_dim, class_dim),
        )

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 4

        self.input_conv = nn.Conv2d(3, c1, 3, padding=1)
        self.down1 = nn.Conv2d(c1, c2, 4, stride=2, padding=1)
        self.res1 = AdaGNResBlock(c2, c2, time_dim, class_dim)
        self.down2 = nn.Conv2d(c2, c3, 4, stride=2, padding=1)
        self.res2 = AdaGNResBlock(c3, c3, time_dim, class_dim)
        self.down3 = nn.Conv2d(c3, c4, 4, stride=2, padding=1)
        self.res3 = AdaGNResBlock(c4, c4, time_dim, class_dim)
        self.mid1 = AdaGNResBlock(c4, c4, time_dim, class_dim)
        self.attention = MultiHeadSelfAttention(c4, heads=4)
        self.mid2 = AdaGNResBlock(c4, c4, time_dim, class_dim)

        self.up1 = nn.ConvTranspose2d(c4, c3, 4, stride=2, padding=1)
        self.up_block1 = AdaGNResBlock(c3 + c3, c3, time_dim, class_dim)
        self.up2 = nn.ConvTranspose2d(c3, c2, 4, stride=2, padding=1)
        self.up_block2 = AdaGNResBlock(c2 + c2, c2, time_dim, class_dim)
        self.up3 = nn.ConvTranspose2d(c2, c1, 4, stride=2, padding=1)
        self.up_block3 = AdaGNResBlock(c1 + c1, c1, time_dim, class_dim)
        self.output_norm = nn.GroupNorm(min(8, c1), c1)
        self.output_conv = nn.Conv2d(c1, 3, 3, padding=1)

    def forward(self, x, t, labels):
        t = t.long().reshape(-1)
        if t.numel() == 1 and x.shape[0] != 1:
            t = t.expand(x.shape[0])
        labels = labels.long().reshape(-1)
        time_embedding = self.time_mlp(self.time_embedding(t))
        class_embedding = self.class_mlp(self.class_embedding(labels))

        skip1 = self.input_conv(x)
        hidden = self.res1(
            F.silu(self.down1(skip1)), time_embedding, class_embedding
        )
        skip2 = hidden
        hidden = self.res2(
            F.silu(self.down2(skip2)), time_embedding, class_embedding
        )
        skip3 = hidden
        hidden = self.res3(
            F.silu(self.down3(skip3)), time_embedding, class_embedding
        )
        hidden = self.mid1(hidden, time_embedding, class_embedding)
        hidden = self.attention(hidden)
        hidden = self.mid2(hidden, time_embedding, class_embedding)
        hidden = self.up_block1(
            torch.cat((F.silu(self.up1(hidden)), skip3), dim=1),
            time_embedding,
            class_embedding,
        )
        hidden = self.up_block2(
            torch.cat((F.silu(self.up2(hidden)), skip2), dim=1),
            time_embedding,
            class_embedding,
        )
        hidden = self.up_block3(
            torch.cat((F.silu(self.up3(hidden)), skip1), dim=1),
            time_embedding,
            class_embedding,
        )
        return self.output_conv(F.silu(self.output_norm(hidden)))

    def predict_guided_v(self, x, t, labels, guidance_scale):
        conditional = self(x, t, labels)
        if guidance_scale == 1.0:
            return conditional
        unconditional_labels = torch.full_like(labels, self.null_class)
        unconditional = self(x, t, unconditional_labels)
        return unconditional + guidance_scale * (conditional - unconditional)

    @torch.no_grad()
    def sample_ddim(self, labels, guidance_scale, sample_steps):
        self.eval()
        x_t = torch.randn(
            labels.shape[0],
            3,
            self.image_size,
            self.image_size,
            device=labels.device,
        )
        sequence = [x_t]
        timesteps = np.linspace(
            self.num_steps - 1, 0, sample_steps, dtype=int
        )
        for index, timestep in enumerate(timesteps):
            t = torch.full(
                (labels.shape[0],),
                int(timestep),
                dtype=torch.long,
                device=labels.device,
            )
            predicted_v = self.predict_guided_v(
                x_t, t, labels, guidance_scale
            )
            alpha_bar_t = self.alphas_bar[int(timestep)].reshape(
                1, 1, 1, 1
            )
            alpha_t = torch.sqrt(alpha_bar_t)
            sigma_t = torch.sqrt(1 - alpha_bar_t)
            predicted_x0 = alpha_t * x_t - sigma_t * predicted_v
            predicted_x0 = predicted_x0.clamp(-1, 1)
            predicted_noise = sigma_t * x_t + alpha_t * predicted_v

            if index + 1 < len(timesteps):
                previous_t = int(timesteps[index + 1])
                alpha_bar_previous = self.alphas_bar[previous_t].reshape(
                    1, 1, 1, 1
                )
            else:
                alpha_bar_previous = torch.ones_like(alpha_bar_t)
            x_t = (
                torch.sqrt(alpha_bar_previous) * predicted_x0
                + torch.sqrt(1 - alpha_bar_previous) * predicted_noise
            )
            sequence.append(x_t)
        return sequence


def make_v_target(images, noise, t, alphas_bar):
    alpha_bar_t = alphas_bar.to(images.device)[t].reshape(-1, 1, 1, 1)
    alpha_t = torch.sqrt(alpha_bar_t)
    sigma_t = torch.sqrt(1 - alpha_bar_t)
    noisy = alpha_t * images + sigma_t * noise
    target = alpha_t * noise - sigma_t * images
    return noisy, target


def train_v_loss(model, images, labels, label_dropout=0.0):
    batch_size = images.shape[0]
    t = torch.randint(0, model.num_steps, (batch_size,), device=images.device)
    noise = torch.randn_like(images)
    noisy, target = make_v_target(images, noise, t, model.alphas_bar)
    training_labels = labels
    if label_dropout > 0:
        dropped = torch.rand(batch_size, device=images.device) < label_dropout
        training_labels = labels.clone()
        training_labels[dropped] = model.null_class
    predicted_v = model(noisy, t, training_labels)
    return F.mse_loss(predicted_v, target)


def evaluate_v_loss(model, dataloader, device, seed):
    model.eval()
    losses = []
    if device.type == "cuda":
        generator = torch.Generator(device="cuda")
        generator.manual_seed(seed)
        noise_device = device
        generator_device = "cuda"
    else:
        generator = torch.Generator()
        generator.manual_seed(seed)
        noise_device = "cpu"
        generator_device = "cpu"
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device).float()
            labels = labels.to(device)
            if generator_device == "cuda":
                t = torch.randint(
                    0,
                    model.num_steps,
                    (images.shape[0],),
                    generator=generator,
                    device=device,
                )
                noise = torch.randn(
                    images.shape,
                    generator=generator,
                    device=device,
                    dtype=images.dtype,
                )
            else:
                t = torch.randint(
                    0,
                    model.num_steps,
                    (images.shape[0],),
                    generator=generator,
                ).to(device)
                noise = torch.randn(
                    images.shape,
                    generator=generator,
                    dtype=images.dtype,
                ).to(device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                noisy, target = make_v_target(
                    images, noise, t, model.alphas_bar
                )
                predicted_v = model(noisy, t, labels)
                loss = F.mse_loss(predicted_v, target)
            losses.append(loss.item())
    return float(np.mean(losses))


def update_ema(ema_model, model, decay):
    with torch.no_grad():
        for ema_parameter, parameter in zip(
            ema_model.parameters(), model.parameters()
        ):
            ema_parameter.mul_(decay).add_(
                parameter.detach(), alpha=1 - decay
            )
        for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
            ema_buffer.copy_(buffer)


def image_from_tensor(image):
    return (
        (image.detach().clamp(-1, 1) + 1) / 2
    ).permute(1, 2, 0).cpu().numpy()


def save_sample_grid(model, class_names, path, guidance_scale, samples_per_class=4):
    labels = torch.arange(
        len(class_names), device=next(model.parameters()).device
    ).repeat_interleave(samples_per_class)
    sequence = model.sample_ddim(labels, guidance_scale, DDIM_STEPS)
    final_images = sequence[-1]
    fig, axes = plt.subplots(
        len(class_names),
        samples_per_class,
        figsize=(samples_per_class * 3.0, len(class_names) * 3.0),
    )
    if len(class_names) == 1:
        axes = np.array([axes])
    for class_index, class_name in enumerate(class_names):
        for sample_index in range(samples_per_class):
            flat_index = class_index * samples_per_class + sample_index
            ax = axes[class_index, sample_index]
            ax.imshow(image_from_tensor(final_images[flat_index]))
            ax.axis("off")
            if sample_index == 0:
                ax.set_ylabel(
                    class_name,
                    rotation=0,
                    labelpad=48,
                    fontsize=11,
                    va="center",
                )
    fig.suptitle(
        f"{IMAGE_SIZE}x{IMAGE_SIZE} conditional DDIM samples "
        f"(guidance={guidance_scale:.1f})",
        fontsize=15,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return sequence


def save_denoising(model, class_names, sequence, path):
    indices = np.linspace(0, len(sequence) - 1, num=9, dtype=int)
    fig, axes = plt.subplots(
        len(class_names),
        len(indices),
        figsize=(len(indices) * 2.0, len(class_names) * 2.2),
    )
    if len(class_names) == 1:
        axes = np.array([axes])
    for class_index, class_name in enumerate(class_names):
        flat_index = class_index * 4
        for column, sequence_index in enumerate(indices):
            ax = axes[class_index, column]
            ax.imshow(image_from_tensor(sequence[sequence_index][flat_index]))
            ax.axis("off")
            ax.set_title(
                f"t={int(np.linspace(NUM_STEPS - 1, 0, len(sequence))[sequence_index])}",
                fontsize=8,
            )
            if column == 0:
                ax.set_ylabel(
                    class_name,
                    rotation=0,
                    labelpad=48,
                    fontsize=11,
                    va="center",
                )
    fig.suptitle("v-prediction DDIM reverse diffusion", fontsize=15)
    fig.tight_layout()
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def save_curve(train_losses, validation_epochs, validation_losses, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(
        np.arange(1, len(train_losses) + 1),
        train_losses,
        label="Train v-loss",
    )
    ax.plot(
        validation_epochs,
        validation_losses,
        marker="o",
        label="Validation EMA v-loss",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("v-prediction MSE")
    ax.set_title("256x256 conditional diffusion with v-prediction")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    global IMAGE_SIZE, NUM_STEPS, DDIM_STEPS

    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--num-steps", type=int, default=NUM_STEPS)
    parser.add_argument("--base-channels", type=int, default=BASE_CHANNELS)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--ema-decay", type=float, default=EMA_DECAY)
    parser.add_argument("--label-dropout", type=float, default=LABEL_DROPOUT)
    parser.add_argument("--guidance-scale", type=float, default=GUIDANCE_SCALE)
    parser.add_argument("--ddim-steps", type=int, default=DDIM_STEPS)
    parser.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    parser.add_argument(
        "--max-train-minutes", type=float, default=MAX_TRAIN_MINUTES
    )
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()

    IMAGE_SIZE = args.image_size
    NUM_STEPS = args.num_steps
    DDIM_STEPS = args.ddim_steps
    seed_everything(SEED)
    args.output_root.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if hasattr(torch, "mps") and torch.mps.is_available()
        else "cpu"
    )
    log(
        f"start device={device} image_size={IMAGE_SIZE} "
        f"batch_size={args.batch_size} base_channels={args.base_channels} "
        f"epochs={args.epochs} num_steps={NUM_STEPS}"
    )
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        log(
            f"gpu={torch.cuda.get_device_name(0)} "
            f"memory_gb={torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f}"
        )

    root = find_imagefolder_root(args.data_root)
    log(f"dataset_root={root}")
    log("cache_start")
    images, labels, class_names, cache_path = build_cache(
        root,
        IMAGE_SIZE,
        args.output_root,
    )
    log(f"cache_ready path={cache_path} images={images.shape}")
    cached = CachedFlowerDataset(images, labels)
    train_size = int(0.8 * len(cached))
    train_dataset, validation_dataset = random_split(
        cached,
        [train_size, len(cached) - train_size],
        generator=torch.Generator().manual_seed(SEED),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
        persistent_workers=NUM_WORKERS > 0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
        persistent_workers=NUM_WORKERS > 0,
    )
    log(
        f"train_images={len(train_dataset)} "
        f"validation_images={len(validation_dataset)} "
        f"classes={class_names}"
    )

    model = FrontierDiffuser(
        NUM_STEPS,
        len(class_names),
        IMAGE_SIZE,
        args.base_channels,
    ).to(device)
    ema_model = FrontierDiffuser(
        NUM_STEPS,
        len(class_names),
        IMAGE_SIZE,
        args.base_channels,
    ).to(device)
    ema_model.load_state_dict(model.state_dict())
    log(f"parameters={sum(p.numel() for p in model.parameters())}")

    optimizer = AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    scheduler = CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1), eta_min=1e-5
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda"
    )

    best_ema_loss = float("inf")
    best_epoch = 0
    best_ema_state = None
    train_losses = []
    validation_epochs = []
    validation_losses = []
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_losses = []
        for images_batch, labels_batch in train_loader:
            images_batch = images_batch.to(device, non_blocking=True)
            labels_batch = labels_batch.to(device, non_blocking=True)
            flip_mask = torch.rand(images_batch.shape[0], device=device) < 0.5
            if flip_mask.any():
                images_batch[flip_mask] = torch.flip(
                    images_batch[flip_mask], dims=[3]
                )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                loss = train_v_loss(
                    model,
                    images_batch,
                    labels_batch,
                    label_dropout=args.label_dropout,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            update_ema(ema_model, model, args.ema_decay)
            epoch_losses.append(loss.item())

        scheduler.step()
        train_loss = float(np.mean(epoch_losses))
        train_losses.append(train_loss)

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            raw_validation = evaluate_v_loss(
                model, validation_loader, device, seed=1000 + epoch
            )
            ema_validation = evaluate_v_loss(
                ema_model, validation_loader, device, seed=1000 + epoch
            )
            validation_epochs.append(epoch)
            validation_losses.append(ema_validation)
            if ema_validation < best_ema_loss:
                best_ema_loss = ema_validation
                best_epoch = epoch
                best_ema_state = {
                    key: value.detach().cpu().half()
                    if value.is_floating_point()
                    else value.detach().cpu()
                    for key, value in ema_model.state_dict().items()
                }
                torch.save(
                    best_ema_state,
                    args.output_root / "BestModel_frontier_ema.pkl",
                )
                torch.save(
                    best_ema_state,
                    args.output_root / "BestModel_frontier_ema_state.pth",
                )
            log(
                f"epoch={epoch} train_v={train_loss:.5f} "
                f"raw_valid_v={raw_validation:.5f} "
                f"ema_valid_v={ema_validation:.5f} "
                f"best_ema={best_ema_loss:.5f} "
                f"elapsed_min={(time.time() - start_time) / 60:.2f}"
            )
        else:
            log(
                f"epoch={epoch} train_v={train_loss:.5f} "
                f"elapsed_min={(time.time() - start_time) / 60:.2f}"
            )

        if (time.time() - start_time) / 60 >= args.max_train_minutes:
            log("stopping_at_max_train_minutes")
            break

    if best_ema_state is None:
        raise RuntimeError("No EMA checkpoint was created")
    ema_model.load_state_dict(
        torch.load(
            args.output_root / "BestModel_frontier_ema.pkl",
            map_location=device,
        )
    )
    ema_model.eval()
    sequence = save_sample_grid(
        ema_model,
        class_names,
        args.output_root / "samples_frontier_256.png",
        args.guidance_scale,
    )
    save_denoising(
        ema_model,
        class_names,
        sequence,
        args.output_root / "denoising_frontier_256.png",
    )
    save_curve(
        train_losses,
        validation_epochs,
        validation_losses,
        args.output_root / "training_curve_frontier_256.png",
    )

    metrics = {
        "device": str(device),
        "gpu": (
            torch.cuda.get_device_name(0)
            if device.type == "cuda"
            else "cpu"
        ),
        "image_size": IMAGE_SIZE,
        "batch_size": args.batch_size,
        "base_channels": args.base_channels,
        "num_steps": NUM_STEPS,
        "ddim_steps": DDIM_STEPS,
        "max_epochs": args.epochs,
        "completed_epochs": len(train_losses),
        "best_epoch": best_epoch,
        "best_ema_validation_v_loss": best_ema_loss,
        "final_train_v_loss": train_losses[-1],
        "guidance_scale": args.guidance_scale,
        "label_dropout": args.label_dropout,
        "ema_decay": args.ema_decay,
        "elapsed_minutes": (time.time() - start_time) / 60,
    }
    (args.output_root / "metrics_frontier_256.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    log("complete " + json.dumps(metrics))


if __name__ == "__main__":
    main()
