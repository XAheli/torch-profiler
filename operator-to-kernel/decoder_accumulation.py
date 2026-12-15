"""Test the gradient-retention intervention in a two-microbatch AdamW step."""

import argparse
import contextlib
import copy
import csv
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F


CONDITIONS = ("fresh_grad", "metadata_hook", "retained_hook", "released_hook")


class Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(1024, 512, device="cuda")
        self.layers = torch.nn.ModuleList(
            torch.nn.TransformerEncoderLayer(
                512, 8, 2048, dropout=0.0, batch_first=True, norm_first=True, device="cuda"
            )
            for _ in range(4)
        )
        self.lm_head = torch.nn.Linear(512, 1024, bias=False, device="cuda")
        self.register_buffer("causal_mask", torch.ones(128, 128, dtype=torch.bool, device="cuda").triu(1))

    def forward(self, tokens):
        x = self.embedding(tokens)
        for layer in self.layers:
            x = layer(x, src_mask=self.causal_mask, is_causal=True)
        return self.lm_head(x)


class Experiment:
    def __init__(self):
        torch.manual_seed(123)
        torch.set_float32_matmul_precision("highest")
        self.model = Decoder()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.001, fused=False, foreach=False)
        self.parameter = self.model.layers[0].linear1.weight
        self.batches = torch.randint(1024, (2, 4, 129), device="cuda")
        self.run("fresh_grad")
        self.initial_model = copy.deepcopy(self.model.state_dict())
        self.initial_optimizer = copy.deepcopy(self.optimizer.state_dict())

    def reset(self):
        self.model.load_state_dict(self.initial_model)
        self.optimizer.load_state_dict(copy.deepcopy(self.initial_optimizer))
        torch.cuda.synchronize()

    def run(self, condition, annotate=contextlib.nullcontext, inspect=False):
        self.optimizer.zero_grad(set_to_none=True)
        losses = []
        pointer = []
        live = []

        def observe(grad):
            pointer.append(grad.data_ptr())
            if condition in ("retained_hook", "released_hook"):
                live.append(grad)
                if condition == "released_hook":
                    live.pop()

        first_storage_matches = None
        for index, tokens in enumerate(self.batches):
            handle = (
                self.parameter.register_hook(observe)
                if index == 0 and condition != "fresh_grad" else None
            )
            try:
                logits = self.model(tokens[:, :-1])
                loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].reshape(-1)) / len(self.batches)
                with annotate(f"{condition}:microbatch_{index + 1}"):
                    loss.backward()
            finally:
                if handle is not None:
                    handle.remove()
            if index == 0 and pointer:
                first_storage_matches = pointer[0] == self.parameter.grad.data_ptr()
            if index == 1:
                live.clear()
            losses.append(loss.detach())

        if inspect:
            grads = {name: param.grad.detach().clone() for name, param in self.model.named_parameters()}
        self.optimizer.step()
        if inspect:
            return losses, grads, first_storage_matches
        return None

    def verify(self):
        expected = None
        results = {}
        for condition in CONDITIONS:
            self.reset()
            losses, grads, alias = self.run(condition, inspect=True)
            model_state = self.model.state_dict()
            optimizer_state = self.optimizer.state_dict()
            if expected is None:
                expected = copy.deepcopy((losses, grads, model_state, optimizer_state))
            for actual, reference in zip((losses, grads, model_state, optimizer_state), expected):
                torch.testing.assert_close(actual, reference, atol=0, rtol=0)
            results[condition] = {
                "gradient_tensors_checked": len(grads),
                "losses": [loss.item() for loss in losses],
                "first_microbatch_reuses_hook_storage": alias,
            }
        for condition, expected in [("retained_hook", False), ("released_hook", True), ("metadata_hook", True)]:
            if results[condition]["first_microbatch_reuses_hook_storage"] is not expected:
                raise RuntimeError(f"Unexpected gradient storage in {condition}")
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plain", "torch", "nsys"))
    parser.add_argument("--order-seed", type=int, default=123)
    parser.add_argument("--rounds", type=int, default=16)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or args.rounds < 4 or args.rounds % 4:
        parser.error("Expose one CUDA device and choose a positive multiple of four rounds")
    experiment = Experiment()
    device = torch.cuda.get_device_properties(0)
    checks = experiment.verify()
    Path(f"{args.mode}-runtime.json").write_text(json.dumps({
        "mode": args.mode, "torch_version": torch.__version__,
        "torch_commit": torch.version.git_version, "cuda_build": torch.version.cuda,
        "python": sys.version, "gpu": device.name, "gpu_uuid": str(device.uuid),
        "parameter": "layers.0.linear1.weight", "parameter_shape": list(experiment.parameter.shape),
        "gradient_bytes": experiment.parameter.numel() * experiment.parameter.element_size(),
        "order_seed": args.order_seed, "checks": checks,
    }, indent=2) + "\n")

    for condition in CONDITIONS:
        experiment.reset()
        experiment.run(condition)
        torch.cuda.synchronize()

    if args.mode == "plain":
        order = list(CONDITIONS)
        rng = random.Random(args.order_seed)
        with Path("time.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("round", "position", "condition", "wall_us"))
            for index in range(args.rounds):
                shift = index % len(CONDITIONS)
                if shift == 0:
                    rng.shuffle(order)
                for position, condition in enumerate(order[shift:] + order[:shift]):
                    experiment.reset()
                    start = time.perf_counter_ns()
                    experiment.run(condition)
                    torch.cuda.synchronize()
                    writer.writerow((index, position, condition, (time.perf_counter_ns() - start) / 1000))
    elif args.mode == "torch":
        with torch.profiler.profile(activities=[
            torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA,
        ]) as profile:
            for condition in CONDITIONS:
                experiment.reset()
                experiment.run(condition, torch.profiler.record_function)
                torch.cuda.synchronize()
        profile.export_chrome_trace("decoder.json")
    else:
        with torch.autograd.profiler.emit_nvtx(record_shapes=False):
            torch.cuda.cudart().cudaProfilerStart()
            try:
                for condition in CONDITIONS:
                    experiment.reset()
                    experiment.run(condition, torch.cuda.nvtx.range)
                    torch.cuda.synchronize()
            finally:
                torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
