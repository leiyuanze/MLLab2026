import unittest

import torch

import diffusion


class DiffusionNumericsTest(unittest.TestCase):
    def setUp(self):
        diffusion.betas = diffusion.make_beta_schedule(300, "cpu")
        diffusion.alphas = 1.0 - diffusion.betas
        diffusion.alphas_bar = torch.cumprod(diffusion.alphas, dim=0)

    def test_forward_noise_shape_and_finiteness(self):
        model = diffusion.Diffuser(300, base_channels=16)
        images = torch.randn(2, 3, 24, 24)
        loss = diffusion.diffusion_loss_fn(model, images)
        output = model(images, torch.tensor([0, 299]))
        self.assertEqual(tuple(output.shape), tuple(images.shape))
        self.assertTrue(torch.isfinite(loss))

    def test_posterior_mean_matches_closed_form(self):
        torch.manual_seed(0)
        x_t = torch.randn(1, 3, 24, 24)
        noise = torch.randn_like(x_t)
        t = 120
        beta_t = diffusion.betas[t]
        alpha_bar_t = diffusion.alphas_bar[t]
        alpha_bar_previous = diffusion.alphas_bar[t - 1]
        recovered = diffusion.Diffuser.posterior_mean(
            x_t,
            noise,
            beta_t,
            alpha_bar_t,
            alpha_bar_previous,
        )
        expected = (
            x_t - beta_t / torch.sqrt(1 - alpha_bar_t) * noise
        ) / torch.sqrt(diffusion.alphas[t])
        self.assertTrue(torch.allclose(recovered, expected, atol=1e-5))

    def test_zero_noise_prediction_scales_by_alpha(self):
        model = diffusion.Diffuser(300, base_channels=16)
        x = torch.randn(1, 3, 24, 24)
        with torch.no_grad():
            model.output_conv.weight.zero_()
            model.output_conv.bias.zero_()
        result = model.p_theta_sampling(x, 0)
        expected = x / torch.sqrt(diffusion.alphas[0])
        self.assertTrue(torch.allclose(result, expected, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
