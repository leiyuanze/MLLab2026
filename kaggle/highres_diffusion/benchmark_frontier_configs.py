import gc
import json
import statistics
import time

import torch
import torch.nn.functional as F
from torch.optim import AdamW

from train_frontier_256 import FrontierDiffuser


CONFIGS = [
    {"name": "128_b64", "image_size": 128, "batch_size": 64},
    {"name": "256_b16", "image_size": 256, "batch_size": 16},
    {"name": "256_b8", "image_size": 256, "batch_size": 8},
]

NUM_STEPS = 1000
BASE_CHANNELS = 64
WARMUP_STEPS = 2
TIMED_STEPS = 5
TRAIN_IMAGES = 2070
VALIDATION_IMAGES = 518


def measure_config(config, device):
    torch.manual_seed(0)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = FrontierDiffuser(
        NUM_STEPS,
        3,
        config["image_size"],
        BASE_CHANNELS,
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    batch = config["batch_size"]
    images = torch.randn(
        batch, 3, config["image_size"], config["image_size"], device=device
    )
    labels = torch.randint(0, 3, (batch,), device=device)

    def train_step():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            t = torch.randint(0, NUM_STEPS, (batch,), device=device)
            noise = torch.randn_like(images)
            alpha_bar = model.alphas_bar[t].reshape(-1, 1, 1, 1)
            alpha = torch.sqrt(alpha_bar)
            sigma = torch.sqrt(1 - alpha_bar)
            noisy = alpha * images + sigma * noise
            target = alpha * noise - sigma * images
            prediction = model(noisy, t, labels)
            loss = F.mse_loss(prediction, target)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

    for _ in range(WARMUP_STEPS):
        train_step()
    torch.cuda.synchronize()

    step_times = []
    for _ in range(TIMED_STEPS):
        torch.cuda.synchronize()
        start = time.perf_counter()
        train_step()
        torch.cuda.synchronize()
        step_times.append(time.perf_counter() - start)

    median_step = statistics.median(step_times)
    train_batches = (TRAIN_IMAGES + batch - 1) // batch
    validation_batches = (VALIDATION_IMAGES + batch - 1) // batch
    estimated_train_seconds = median_step * train_batches
    estimated_validation_seconds = (
        median_step * validation_batches * 0.33
    )
    estimated_epoch_seconds = (
        estimated_train_seconds + estimated_validation_seconds
    )

    sample_labels = torch.arange(3, device=device).repeat_interleave(2)
    torch.cuda.synchronize()
    sample_start = time.perf_counter()
    model.sample_ddim(sample_labels, guidance_scale=4.0, sample_steps=20)
    torch.cuda.synchronize()
    sample_20_seconds = time.perf_counter() - sample_start

    result = {
        "name": config["name"],
        "image_size": config["image_size"],
        "batch_size": batch,
        "parameters": sum(p.numel() for p in model.parameters()),
        "step_times_seconds": [round(value, 4) for value in step_times],
        "median_step_seconds": round(median_step, 4),
        "estimated_train_seconds": round(estimated_train_seconds, 2),
        "estimated_validation_seconds": round(
            estimated_validation_seconds, 2
        ),
        "estimated_epoch_seconds": round(estimated_epoch_seconds, 2),
        "estimated_epoch_minutes": round(
            estimated_epoch_seconds / 60, 3
        ),
        "sample_20_step_seconds": round(sample_20_seconds, 3),
        "max_memory_allocated_gb": round(
            torch.cuda.max_memory_allocated() / 1024**3, 3
        ),
        "max_memory_reserved_gb": round(
            torch.cuda.max_memory_reserved() / 1024**3, 3
        ),
    }
    del model, optimizer, scaler, images, labels, sample_labels
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda")
    print(
        json.dumps(
            {
                "event": "start",
                "gpu": torch.cuda.get_device_name(0),
                "memory_gb": round(
                    torch.cuda.get_device_properties(0).total_memory
                    / 1024**3,
                    2,
                ),
            }
        ),
        flush=True,
    )
    results = []
    for config in CONFIGS:
        print(
            json.dumps({"event": "config_start", **config}),
            flush=True,
        )
        try:
            result = measure_config(config, device)
            results.append(result)
            print(json.dumps(result), flush=True)
        except torch.cuda.OutOfMemoryError as error:
            print(
                json.dumps(
                    {
                        "event": "oom",
                        **config,
                        "message": str(error),
                    }
                ),
                flush=True,
            )
            gc.collect()
            torch.cuda.empty_cache()
    print(json.dumps({"event": "complete", "results": results}), flush=True)


if __name__ == "__main__":
    main()
