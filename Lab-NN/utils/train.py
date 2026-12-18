import os

import torch
import torch.nn.functional as F


def _forward_loss(model, images, loss_fn):
    outputs = model(images)
    loss = loss_fn(outputs, images)
    return outputs, loss


def train(
    optimizer,
    scheduler,
    model,
    training_dataloader,
    validation_dataloader,
    num_epochs,
    early_stopping_patience,
    device,
    model_save_root,
    loss_fn=F.mse_loss,
):
    model_name = model.name
    os.makedirs(model_save_root, exist_ok=True)
    best_pth_path = os.path.join(model_save_root, f"Best_{model_name}.pth")
    best_pkl_path = os.path.join(model_save_root, f"BestModel_{model_name}.pkl")

    best_valid_loss = float("inf")
    best_epoch = -1
    final_train_loss = float("inf")
    last_valid_loss = float("inf")
    no_improve = 0

    for epoch in range(num_epochs):
        model.train()
        learning_rate = scheduler(epoch)
        for param_group in optimizer.param_groups:
            param_group["lr"] = learning_rate

        train_losses = []
        train_sample_count = 0
        for images, _ in training_dataloader:
            images = images.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            _, loss = _forward_loss(model, images, loss_fn)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item() * images.shape[0])
            train_sample_count += images.shape[0]

        avg_train_loss = sum(train_losses) / train_sample_count
        final_train_loss = avg_train_loss

        if epoch % 3 == 0:
            model.eval()
            valid_losses = []
            valid_sample_count = 0
            with torch.no_grad():
                for images, _ in validation_dataloader:
                    images = images.to(device, non_blocking=True)
                    _, loss = _forward_loss(model, images, loss_fn)
                    valid_losses.append(loss.item() * images.shape[0])
                    valid_sample_count += images.shape[0]
            last_valid_loss = sum(valid_losses) / valid_sample_count

            if last_valid_loss < best_valid_loss:
                best_valid_loss = last_valid_loss
                best_epoch = epoch
                no_improve = 0
                state_dict = {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                }
                torch.save(state_dict, best_pth_path)
                torch.save(state_dict, best_pkl_path)
            else:
                no_improve += 1

            print(
                f"Epoch: {epoch}, Train Loss: {avg_train_loss}, "
                f"Valid Loss: {last_valid_loss}"
            )

            if no_improve >= early_stopping_patience:
                print(
                    f"Early stopping after epoch {epoch}: validation loss did "
                    f"not improve for {early_stopping_patience} checks."
                )
                break
        else:
            print(
                f"Epoch: {epoch}, Train Loss: {avg_train_loss}, "
                f"Valid Loss: {last_valid_loss}"
            )

    model.load_state_dict(torch.load(best_pth_path, map_location=device))
    print(
        f"Best epoch: {best_epoch}, Final train loss: {final_train_loss}, "
        f"Best validation loss: {best_valid_loss}"
    )
    return {
        "best_epoch": best_epoch,
        "final_train_loss": final_train_loss,
        "valid_loss": best_valid_loss,
    }
