import unittest

import torch
import torch.nn as nn

from diffracture.registry import get_element
from diffracture.kernels.bending_kernel import AblateKernel


def ablate_element(**metadata):
    return get_element("ablate").from_metadata("conv", {"indices": [], "cluster": None, "cluster_map": None, **metadata})


class TestBendingChannelSelection(unittest.TestCase):
    """Which channels a bending element applies to: explicit indices, a cluster, or every channel."""

    def setUp(self):
        self.conv = nn.Conv2d(4, 4, 1)
        self.x = torch.ones(1, 4, 2, 2)
        self.kernel = AblateKernel()
        self.cluster_map = [
            {"feature_index": 0, "cluster_index": 0},
            {"feature_index": 1, "cluster_index": 1},
            {"feature_index": 2, "cluster_index": 1},
            {"feature_index": 3, "cluster_index": 0},
        ]

    def ablated_channels(self, element):
        out = self.kernel._apply_transform(self.x, element, self.conv)
        return [c for c in range(4) if torch.all(out[:, c] == 0)]

    def test_no_target_applies_to_every_channel(self):
        self.assertEqual(self.ablated_channels(ablate_element()), [0, 1, 2, 3])

    def test_explicit_indices(self):
        self.assertEqual(self.ablated_channels(ablate_element(indices=[2])), [2])

    def test_cluster_resolves_through_map(self):
        element = ablate_element(cluster=1, cluster_map=self.cluster_map)
        self.assertEqual(self.ablated_channels(element), [1, 2])

    def test_empty_cluster_raises(self):
        element = ablate_element(cluster=5, cluster_map=self.cluster_map)
        with self.assertRaisesRegex(ValueError, "contains no channels"):
            self.ablated_channels(element)

    def test_cluster_without_map_raises(self):
        with self.assertRaisesRegex(ValueError, "no cluster map"):
            self.ablated_channels(ablate_element(cluster=0))


if __name__ == "__main__":
    unittest.main()
