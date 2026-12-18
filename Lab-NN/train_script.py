from argparse import ArgumentParser

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from utils.train import train
from utils.scheduler import exponential_decay
from utils.data_processor import create_flower_dataloaders

from MLPAutoencoder import MLPAutoencoder, MLPAE_ENCODING_DIM
from VarAutoencoder import VarAutoencoder, VAE_loss_function, VAE_ENCODING_DIM
from Autoencoder import Autoencoder, AE_ENCODING_DIM

parser = ArgumentParser()
parser.add_argument("--model", type=str, default="AE", choices=["VAE", "AE", "MLPAE"])
parser.add_argument("--optimizer", type=str, default=None, choices=["adam", "sgd"])
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--lr", type=float, default=None)
args = parser.parse_args()

# Set seeds
torch.manual_seed(0)
np.random.seed(0)


data_root = "./flowers"
model_save_root = "./model"

batch_size = args.batch_size
num_epochs = args.epochs
early_stopping_patience = 5
img_width, img_height = 24, 24
model = Autoencoder(AE_ENCODING_DIM) if args.model == 'AE' \
    else VarAutoencoder(VAE_ENCODING_DIM) if args.model == 'VAE' \
    else MLPAutoencoder(MLPAE_ENCODING_DIM, img_width, img_height)
loss_fn = VAE_loss_function if args.model == 'VAE' else F.mse_loss

optimizer_name = args.optimizer or ("adam" if args.model == "VAE" else "sgd")
lr = args.lr if args.lr is not None else (1e-3 if optimizer_name == "adam" else 1.0)
if optimizer_name == "sgd":
    optimizer = optim.SGD(model.parameters(), lr=lr)
else:
    optimizer = optim.Adam(model.parameters(), lr=lr)
scheduler = exponential_decay(
    initial_learning_rate=lr,
    decay_rate=0.9,
    decay_epochs=10,
)

training_dataloader, validation_dataloader = create_flower_dataloaders(batch_size, data_root, img_width, img_height)
device = "cuda" if torch.cuda.is_available() else "mps" if torch.mps.is_available() else "cpu"
model.to(device)


# Start training
metrics = train(
    optimizer=optimizer,
    scheduler=scheduler,
    model=model,
    training_dataloader=training_dataloader,
    validation_dataloader=validation_dataloader,
    num_epochs=num_epochs,
    early_stopping_patience=early_stopping_patience,
    device=device,
    model_save_root=model_save_root,
    loss_fn=loss_fn,
)

thresholds = {
    "MLPAE": (0.03, 0.03),
    "AE": (0.01, 0.012) if optimizer_name == "adam" else (0.015, None),
    "VAE": (800.0, 800.0),
}
train_threshold, valid_threshold = thresholds[args.model]
budget_passes = {
    "MLPAE": True,
    "AE": (
        metrics["best_epoch"] < 60
        if optimizer_name == "sgd"
        else metrics["best_epoch"] <= 15
    ),
    "VAE": metrics["best_epoch"] <= 20,
}[args.model]
valid_passes = valid_threshold is None or metrics["valid_loss"] < valid_threshold
if (
    budget_passes
    and metrics["final_train_loss"] < train_threshold
    and valid_passes
):
    print(
        f"PASS: {args.model} thresholds met "
        f"(train < {train_threshold}, valid < {valid_threshold})."
    )
else:
    print(
        f"FAIL: {args.model} thresholds not met "
        f"(optimizer={optimizer_name}, epochs={args.epochs}, "
        f"train={metrics['final_train_loss']:.6f}, "
        f"valid={metrics['valid_loss']:.6f})."
    )
