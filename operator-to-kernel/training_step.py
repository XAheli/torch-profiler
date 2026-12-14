"""Probe gradient accumulation in an eager Transformer encoder training step."""

import argparse
import contextlib
import csv
import json
import random
import sys
import time
from pathlib import Path

import torch


CONDITIONS = ("fresh_grad", "existing_grad", "metadata_hook", "retained_hook")


class Experiment:
    def __init__(self):
        torch.manual_seed(123)
        torch.set_float32_matmul_precision("highest")
        self.model = torch.nn.TransformerEncoderLayer(
            d_model=512, nhead=8, dim_feedforward=2048, dropout=0.0,
            batch_first=True, device="cuda",
        )
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.001, foreach=False)
        self.parameter = self.model.linear1.weight
        self.buffer = torch.empty_like(self.parameter)
        self.inputs = torch.randn(4, 128, 512, device="cuda")
        self.target = torch.randn_like(self.inputs)
        self.initial_state = {
            name: tensor.detach().clone() for name, tensor in self.model.state_dict().items()
        }

    @contextlib.contextmanager
    def observe_gradient(self, condition):
        observed = []

        def metadata_hook(grad):
            observed.append(grad.data_ptr())

        def retained_hook(grad):
            observed.append(grad)

        hooks = {"metadata_hook": metadata_hook, "retained_hook": retained_hook}
        handle = self.parameter.register_hook(hooks[condition]) if condition in hooks else None
        try:
            yield observed
        finally:
            if handle is not None:
                handle.remove()

    def run(self, condition, annotate=contextlib.nullcontext):
        self.optimizer.zero_grad(set_to_none=True)
        if condition == "existing_grad":
            self.parameter.grad = self.buffer.zero_()
        loss = self.loss()
        with annotate(condition):
            loss.backward()
        self.optimizer.step()
        return loss.detach()

    def loss(self):
        return torch.nn.functional.mse_loss(self.model(self.inputs), self.target)

    def reset(self):
        self.model.load_state_dict(self.initial_state)
        torch.cuda.synchronize()

    def verify(self):
        expected = None
        checks = {}
        for condition in CONDITIONS:
            self.reset()
            with self.observe_gradient(condition) as observed:
                loss = self.run(condition)
            named = dict(self.model.named_parameters())
            gradients = {name: parameter.grad for name, parameter in named.items()}
            if expected is None:
                expected = (
                    loss,
                    {name: gradient.clone() for name, gradient in gradients.items()},
                    {name: parameter.detach().clone() for name, parameter in named.items()},
                )
            else:
                torch.testing.assert_close(loss, expected[0], rtol=0, atol=0)
                torch.testing.assert_close(gradients, expected[1], rtol=0, atol=0)
                torch.testing.assert_close(named, expected[2], rtol=0, atol=0)

            grad = self.parameter.grad
            expected_hook_calls = int(condition in {"metadata_hook", "retained_hook"})
            if len(observed) != expected_hook_calls:
                raise RuntimeError(f"Unexpected hook call count in {condition}: {len(observed)}")
            if condition == "metadata_hook":
                aliased = grad.data_ptr() == observed[0]
            elif condition == "retained_hook":
                torch.testing.assert_close(grad, observed[0], rtol=0, atol=0)
                aliased = grad.data_ptr() == observed[0].data_ptr()
            else:
                aliased = None
            checks[condition] = {
                "loss": loss.item(),
                "gradient_tensors_checked": len(gradients),
                "updated_parameters_checked": len(named),
                "incoming_hook_pointer_matches_grad": aliased,
                "gradient_bytes": grad.numel() * grad.element_size(),
            }
        if checks["metadata_hook"]["incoming_hook_pointer_matches_grad"] is not True:
            raise RuntimeError("Metadata-only hook did not reuse the incoming gradient")
        if checks["retained_hook"]["incoming_hook_pointer_matches_grad"] is not False:
            raise RuntimeError("Retaining hook did not force distinct storage")
        return checks

    def verify_microbatches(self):
        self.reset()
        self.optimizer.zero_grad(set_to_none=True)
        self.loss().backward()
        first_grad = self.parameter.grad.detach().clone()
        first_storage = self.parameter.grad.data_ptr()
        self.loss().backward()
        torch.testing.assert_close(self.parameter.grad, first_grad * 2, rtol=0, atol=0)
        if self.parameter.grad.data_ptr() != first_storage:
            raise RuntimeError("The second microbatch replaced the gradient buffer")
        self.optimizer.zero_grad(set_to_none=True)
        self.loss().backward()
        torch.testing.assert_close(self.parameter.grad, first_grad, rtol=0, atol=0)
        return {"microbatches": 2, "same_buffer": True, "reset_discards_first_gradient": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plain", "torch", "nsys", "autograd_nvtx"))
    parser.add_argument("--output", type=Path, default=Path("."))
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--order-seed", type=int, default=123)
    parser.add_argument("--warmup-rounds", type=int, default=4)
    args = parser.parse_args()
    if args.rounds < 4 or args.rounds % len(CONDITIONS):
        parser.error("--rounds must be a positive multiple of 4")
    if args.warmup_rounds < 1:
        parser.error("--warmup-rounds must be positive")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA device")
    args.output.mkdir(parents=True, exist_ok=True)
    experiment = Experiment()
    device = torch.cuda.get_device_properties(0)
    metadata = {
        "mode": args.mode, "python": sys.version, "torch": torch.__version__,
        "torch_commit": torch.version.git_version, "cuda": torch.version.cuda,
        "torch_path": torch.__file__, "native_path": torch._C.__file__,
        "gpu": device.name, "gpu_uuid": str(device.uuid),
        "sm_count": device.multi_processor_count, "conditions": experiment.verify(),
        "weight_shape": list(experiment.parameter.shape),
        "input_shape": list(experiment.inputs.shape),
        "order_seed": args.order_seed, "warmup_rounds": args.warmup_rounds,
        "accumulation_control": experiment.verify_microbatches(),
    }
    (args.output / f"{args.mode}-runtime.json").write_text(json.dumps(metadata, indent=2) + "\n")

    rng = random.Random(args.order_seed)
    for _ in range(args.warmup_rounds):
        for condition in CONDITIONS:
            experiment.reset()
            with experiment.observe_gradient(condition):
                experiment.run(condition)
                torch.cuda.synchronize()
    if args.mode == "plain":
        order = list(CONDITIONS)
        with (args.output / "step-wall.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("round", "order", "condition", "wall_us"))
            for index in range(args.rounds):
                position_in_block = index % len(CONDITIONS)
                if position_in_block == 0:
                    rng.shuffle(order)
                rotated = order[position_in_block:] + order[:position_in_block]
                for position, condition in enumerate(rotated):
                    experiment.reset()
                    with experiment.observe_gradient(condition):
                        start = time.perf_counter_ns()
                        experiment.run(condition)
                        torch.cuda.synchronize()
                        elapsed_us = (time.perf_counter_ns() - start) / 1000
                    writer.writerow((index, position, condition, elapsed_us))
    elif args.mode == "torch":
        with torch.profiler.profile(activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]) as profile:
            for condition in CONDITIONS:
                experiment.reset()
                with experiment.observe_gradient(condition):
                    experiment.run(condition, torch.profiler.record_function)
                    torch.cuda.synchronize()
        profile.export_chrome_trace(str(args.output / "training.json"))
    else:
        autograd_ranges = (
            torch.autograd.profiler.emit_nvtx(record_shapes=False)
            if args.mode == "autograd_nvtx" else contextlib.nullcontext()
        )
        with autograd_ranges:
            torch.cuda.cudart().cudaProfilerStart()
            try:
                for condition in CONDITIONS:
                    experiment.reset()
                    with experiment.observe_gradient(condition):
                        experiment.run(condition, torch.cuda.nvtx.range)
                        torch.cuda.synchronize()
            finally:
                torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
