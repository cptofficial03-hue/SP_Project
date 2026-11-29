import unittest

import torch

from dct_bands import BlockDCT


class BlockDCTTests(unittest.TestCase):
    def setUp(self):
        self.transform = BlockDCT()

    def test_round_trip_and_energy_conservation(self):
        images = torch.rand(2, 3, 16, 24, generator=torch.Generator().manual_seed(0))
        coefficients = self.transform.forward(images)
        torch.testing.assert_close(self.transform.inverse(coefficients), images, atol=2e-6, rtol=0)
        torch.testing.assert_close(coefficients.square().sum(), images.square().sum())

    def test_band_masks_preserve_dc_and_partition_ac(self):
        membership = torch.stack(list(self.transform.masks.values())).sum(dim=0)
        self.assertEqual(int(membership[0, 0]), 0)
        self.assertTrue(bool((membership.flatten()[1:] == 1).all()))

    def test_removing_one_band_preserves_other_coefficients(self):
        original = torch.zeros(1, 1, 1, 1, 8, 8)
        original[..., 0, 0] = 4.0
        original[..., 0, 1] = 0.4
        original[..., 3, 4] = -0.3
        original[..., 7, 7] = 0.2
        for band in self.transform.masks:
            with self.subTest(band=band):
                images, removed, total, clipped = self.transform.attenuate(original, band, 1.0)
                expected = original.masked_fill(self.transform.masks[band], 0)
                torch.testing.assert_close(self.transform.forward(images), expected, atol=2e-6, rtol=0)
                torch.testing.assert_close(removed, (original - expected).square().sum())
                torch.testing.assert_close(total, torch.tensor(0.29))
                self.assertEqual(int(clipped), 0)


if __name__ == "__main__":
    unittest.main()
