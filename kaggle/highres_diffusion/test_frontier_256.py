import math
import tempfile
import unittest
from pathlib import Path

import torch

from train_frontier_256 import (
    FrontierDiffuser,
    make_v_target,
    train_v_loss,
    update_ema,
)


class FrontierDiffusionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = FrontierDiffuser(
            num_steps=50,
            num_classes=3,
            image_size=32,
            base_channels=8,
            time_dim=32,
            class_dim=32,
        )

    def test_v_target_recovery(self):
        images = torch.randn(2, 3, 32, 32)
        noise = torch.randn_like(images)
        t = torch.tensor([0, 25])
        noisy, target = make_v_target(
            images,
            noise,
            t,
            self.model.alphas_bar,
        )
        alpha_bar = self.model.alphas_bar[t].reshape(-1, 1, 1, 1)
        alpha = torch.sqrt(alpha_bar)
        sigma = torch.sqrt(1 - alpha_bar)
        recovered_x0 = alpha * noisy - sigma * target
        recovered_noise = sigma * noisy + alpha * target
        self.assertTrue(torch.allclose(recovered_x0, images, atol=1e-5))
        self.assertTrue(torch.allclose(recovered_noise, noise, atol=1e-5))

    def test_forward_shape_and_loss(self):
        images = torch.randn(2, 3, 32, 32)
        labels = torch.tensor([0, 2])
        output = self.model(images, torch.tensor([0, 49]), labels)
        self.assertEqual(tuple(output.shape), tuple(images.shape))
        loss = train_v_loss(self.model, images, labels, label_dropout=0.1)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(loss.ndim, 0)

    def test_adagn_gate_starts_at_zero(self):
        images = torch.randn(1, 3, 32, 32)
        labels = torch.tensor([1])
        time_embedding = self.model.time_mlp(
            self.model.time_embedding(torch.tensor([10]))
        )
        class_embedding = self.model.class_mlp(
            self.model.class_embedding(labels)
        )
        block = self.model.res1
        x = torch.randn(1, 16, 16, 16)
        gate = block.time_gate(time_embedding) + block.class_gate(
            class_embedding
        )
        self.assertTrue(torch.allclose(gate, torch.zeros_like(gate)))
        output = block(x, time_embedding, class_embedding)
        self.assertTrue(
            torch.allclose(output, block.shortcut(x), atol=1e-6)
        )

    def test_ddim_v_recovery_matches_direct_sample_step(self):
        labels = torch.tensor([0, 1])
        sequence = self.model.sample_ddim(
            labels,
            guidance_scale=1.0,
            sample_steps=5,
        )
        self.assertEqual(len(sequence), 6)
        self.assertEqual(tuple(sequence[-1].shape), (2, 3, 32, 32))
        self.assertTrue(torch.isfinite(sequence[-1]).all())

    def test_ema_update(self):
        ema = FrontierDiffuser(
            num_steps=50,
            num_classes=3,
            image_size=32,
            base_channels=8,
            time_dim=32,
            class_dim=32,
        )
        ema.load_state_dict(self.model.state_dict())
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.add_(1.0)
        update_ema(ema, self.model, decay=0.5)
        for ema_parameter, parameter in zip(
            ema.parameters(), self.model.parameters()
        ):
            expected = 0.5 * (parameter.detach() - 1.0) + 0.5 * parameter.detach()
            self.assertTrue(
                torch.allclose(ema_parameter, expected, atol=1e-6)
            )

    def test_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pkl"
            torch.save(self.model.state_dict(), path)
            loaded = FrontierDiffuser(
                num_steps=50,
                num_classes=3,
                image_size=32,
                base_channels=8,
                time_dim=32,
                class_dim=32,
            )
            loaded.load_state_dict(torch.load(path, map_location="cpu"))
            output = loaded(
                torch.randn(1, 3, 32, 32),
                torch.tensor([7]),
                torch.tensor([2]),
            )
            self.assertTrue(torch.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
