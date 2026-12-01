"""CPU-only checks of quantization-before-transfer ordering and argument handling."""
import unittest
import torch
from torch import nn

from experiments.instrument import load_with_variant
from experiments.quant import W8A16Linear, model_size_bytes
from experiments.runner import ladder, parser


class FakeWorldModel:
    def __init__(self, device):
        self.device = device
        self.transition_model = nn.Sequential(nn.Linear(16, 16))
        self.encoder = nn.Linear(16, 16)
        self.transfers = []

    def to(self, device):
        # No GPU access: inspect the model exactly when transfer is requested.
        self.transfers.append((device, isinstance(self.transition_model[0], W8A16Linear),
                               self.transition_model.training, self.encoder.training))
        return self


def load(cls, checkpoint_path, load_compiled=False, load_compiled_decoder=False, device="cuda"):
    assert checkpoint_path == "test-checkpoint"
    return cls(device)


class CPUQuantLoadTest(unittest.TestCase):
    def test_quantization_precedes_device_transfer(self):
        wm, before, info = load_with_variant(load, FakeWorldModel, ("test-checkpoint",), {},
                                             "w8a16", load_cpu=True)
        self.assertEqual(wm.transfers, [("cuda", True, False, False)])
        self.assertEqual(wm.device, "cuda")
        self.assertEqual(info["quantized_linears"], 1)
        self.assertLess(model_size_bytes(wm.transition_model), before)
        self.assertFalse(any(p.requires_grad for p in wm.encoder.parameters()))
        self.assertEqual(wm.transition_model[0].w_int8.device.type, "cpu")

    def test_positional_device_and_cpu_target(self):
        wm, _, _ = load_with_variant(load, FakeWorldModel,
                                     ("test-checkpoint", False, False, "cpu"), {},
                                     "w8a16", load_cpu=True)
        self.assertEqual(wm.transfers[0][0], "cpu")

    def test_legacy_load_does_not_add_transfer(self):
        wm, _, _ = load_with_variant(load, FakeWorldModel, ("test-checkpoint",), {}, "none")
        self.assertEqual(wm.device, "cuda")
        self.assertEqual(wm.transfers, [])
        self.assertIsInstance(wm.transition_model[0], nn.Linear)

    def test_reject_compiled_or_unquantized_staging(self):
        for kwargs, quant in [({"load_compiled": True}, "w8a16"),
                              ({"load_compiled_decoder": True}, "w8a16"), ({}, "none")]:
            with self.assertRaises(ValueError):
                load_with_variant(load, FakeWorldModel, ("test-checkpoint",), kwargs, quant, load_cpu=True)

    def test_runner_records_only_opt_in(self):
        def config(*extra):
            return ladder(parser().parse_args(["run", "--preset", "legacy", "--output", "/tmp/quant-test", *extra]))[0]
        self.assertNotIn("quant_load_cpu", config())
        self.assertTrue(config("--quant", "fp16", "--quant-load-cpu")["quant_load_cpu"])
        with self.assertRaises(ValueError):
            config("--quant-load-cpu")


if __name__ == "__main__":
    unittest.main()
