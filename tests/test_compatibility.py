import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from diffracture import Grating, IncompatibleGratingError
from diffracture.topology.bending import AblateElement
from diffracture.topology.dora import DoRAElement
from diffracture.topology.lora import LoRAElement


class ModulatedConv(nn.Module):
    """Holds a StyleGAN2-style [1, out, in, k, k] weight."""
    def __init__(self, in_channel, out_channel, kernel_size):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(1, out_channel, in_channel, kernel_size, kernel_size))
        self.out_channel = out_channel


def grating_of(*elements):
    grating = Grating()
    for element in elements:
        grating.add_element(element)
    return grating


def lora(address, in_features, out_features, kernel_size=None, cls=LoRAElement):
    return cls(address, rank=2, alpha=2.0, in_features=in_features, out_features=out_features, kernel_size=kernel_size)


class TestFindIncompatibilities(unittest.TestCase):
    def setUp(self):
        self.model = nn.ModuleDict({
            "linear": nn.Linear(8, 4),
            "conv1d": nn.Conv1d(3, 6, 5),
            "conv2d": nn.Conv2d(3, 6, 3),
            "modulated": ModulatedConv(4, 6, 3),
            "act": nn.ReLU(),
        })

    def problems(self, *elements):
        return grating_of(*elements).find_incompatibilities(self.model)

    def test_matching_elements_fit(self):
        self.assertEqual(self.problems(
            lora("linear", 8, 4),
            lora("linear", 8, 4, cls=DoRAElement),
            lora("conv1d", 3, 6, (5,)),
            lora("conv2d", 3, 6, (3, 3)),
            LoRAElement.for_parameter("modulated", self.model["modulated"].weight, rank=2),
            AblateElement("linear", indices=[0, 3]),
            AblateElement("modulated", indices=[5]),
            AblateElement("act", indices=[100]),
        ), [])

    def test_a_grating_still_fits_after_a_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "g.safetensors")
            grating_of(
                lora("conv2d", 3, 6, (3, 3)),
                LoRAElement.for_parameter("modulated", self.model["modulated"].weight, rank=2),
            ).save(path)
            self.assertEqual(Grating.load(path).find_incompatibilities(self.model), [])

    def test_lists_every_problem(self):
        problems = self.problems(lora("missing.layer", 8, 4), lora("linear", 8, 4), lora("act", 8, 4))
        self.assertEqual(len(problems), 2)
        self.assertIn("missing.layer [lora]: the model has no such layer", problems[0])
        self.assertIn("act [lora]: the layer (ReLU) has no 'weight'", problems[1])

    def test_wrong_lora_sizes(self):
        for element in (
            lora("linear", 16, 4),
            lora("linear", 8, 8),
            # Would broadcast at generation instead of raising
            lora("linear", 8, 1),
            lora("linear", 8, 1, cls=DoRAElement),
            lora("conv1d", 3, 6, (3,)),
            lora("conv2d", 3, 6),
            # Same number of elements as the [6, 3, 3, 3] weight, arranged differently
            lora("conv2d", 9, 6, (3, 1)),
        ):
            with self.subTest(element.metadata):
                self.assertEqual(len(self.problems(element)), 1)

    def test_wrong_size_for_a_modulated_conv(self):
        other = ModulatedConv(8, 6, 3)
        problems = self.problems(LoRAElement.for_parameter("modulated", other.weight, rank=2))
        self.assertEqual(len(problems), 1)

    def test_bend_targeting_channels_the_layer_lacks(self):
        self.assertIn("targets channel 4", self.problems(AblateElement("linear", indices=[0, 4]))[0])
        cluster_map = [{"feature_index": i, "cluster_index": i % 2} for i in range(12)]
        self.assertIn("targets channel 11", self.problems(AblateElement("conv2d", cluster=1, cluster_map=cluster_map))[0])


class TestIncompatibleGratingError(unittest.TestCase):
    def test_long_lists_are_shortened_in_the_message_only(self):
        error = IncompatibleGratingError([f"layer{i}" for i in range(12)], "Grating 'x'")
        self.assertEqual(len(error.problems), 12)
        self.assertIn("Grating 'x' doesn't fit this model", str(error))
        self.assertIn("and 2 more", str(error))
        self.assertNotIn("layer11", str(error))


if __name__ == "__main__":
    unittest.main()
