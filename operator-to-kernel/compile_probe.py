"""Check which gradient-storage effects survive compilation of the encoder forward."""

import argparse
import contextlib
import json
import sys
from pathlib import Path

import torch

from training_step import Experiment


CONDITIONS = ("retain_until_accumulate", "release_before_accumulate")
CACHE_ABLATION = "temporarily_unregister_cached_grad"


class Probe(Experiment):
    def __init__(self, mode, inspect_cache):
        super().__init__()
        self.mode = mode
        self.inspect_cache = inspect_cache
        self.forward = self.model
        self.accumulate_grad = torch.autograd.graph.get_gradient_edge(self.parameter).node

    def compile_forward(self):
        if self.mode != "eager":
            self.forward = torch.compile(self.model, backend="inductor", mode=self.mode, fullgraph=True)

    @contextlib.contextmanager
    def intervention(self, condition):
        saved = []
        info = {}
        removed_registration = False

        def remember(grad):
            info["hook_pointer"] = grad.data_ptr()
            saved.append(grad)

        def before_accumulate(grads):
            nonlocal removed_registration
            info["incoming_pointer"] = grads[0].data_ptr()
            if condition == "release_before_accumulate":
                saved.clear()
            info["retained_references"] = len(saved)
            if self.inspect_cache:
                # Read-only diagnostics at the Python prehook boundary. These
                # are not the reference counts used later inside AccumulateGrad.
                info["incoming_is_cached_tensor"] = torch._C._is_cached_tensor(grads[0])
                info["prehook_tensorimpl_refs"] = grads[0]._use_count()
            if condition == CACHE_ABLATION:
                if not torch._C._is_cached_tensor(grads[0]):
                    raise RuntimeError("Cache ablation requires a registered CUDA Graph tensor")
                torch._C._remove_cached_tensor(grads[0])
                removed_registration = True
                info["cached_registration_at_node_entry"] = torch._C._is_cached_tensor(grads[0])

        hook = self.parameter.register_hook(remember)
        prehook = self.accumulate_grad.register_prehook(before_accumulate)
        try:
            yield info
        finally:
            if removed_registration:
                torch._C._add_cached_tensor(saved[0])
                info["restored_cached_registration"] = torch._C._is_cached_tensor(saved[0])
            prehook.remove()
            hook.remove()

    def step(self, condition, annotate=contextlib.nullcontext):
        if self.mode != "eager":
            torch.compiler.cudagraph_mark_step_begin()
        self.optimizer.zero_grad(set_to_none=True)
        with self.intervention(condition) as info:
            with annotate(condition):
                prediction = self.forward(self.inputs)
                loss = torch.nn.functional.mse_loss(prediction, self.target)
                loss.backward()
            info["stored_alias_of_incoming"] = self.parameter.grad.data_ptr() == info["incoming_pointer"]
            info["incoming_alias_of_hook"] = info.pop("hook_pointer") == info.pop("incoming_pointer")
        self.optimizer.step()
        return loss.detach(), info

    def snapshot(self, loss):
        return (loss.clone(),
                {n: p.grad.detach().clone() for n, p in self.model.named_parameters()},
                {n: p.detach().clone() for n, p in self.model.named_parameters()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("eager", *torch._inductor.list_mode_options()))
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--inspect-cache", action="store_true")
    parser.add_argument("--test-cache-registration", action="store_true")
    args = parser.parse_args()
    if args.test_cache_registration and (not args.inspect_cache or args.mode not in ("reduce-overhead", "max-autotune")):
        parser.error("Cache registration ablation requires --inspect-cache and a graph-enabled mode")
    cases = (*CONDITIONS, CACHE_ABLATION) if args.test_cache_registration else CONDITIONS
    if torch.cuda.device_count() != 1 or args.warmup < 6:
        parser.error("Expose one GPU and choose at least six warmup steps")
    experiment = Probe(args.mode, args.inspect_cache)

    loss, _ = experiment.step("release_before_accumulate")
    baseline = experiment.snapshot(loss)
    experiment.reset()
    experiment.compile_forward()
    for i in range(args.warmup):
        experiment.reset()
        experiment.step(CONDITIONS[i % len(CONDITIONS)])
        torch.cuda.synchronize()

    verified = {}
    reference = None
    for condition in cases:
        experiment.reset()
        loss, info = experiment.step(condition)
        state = experiment.snapshot(loss)
        torch.testing.assert_close(state, baseline, rtol=2e-4, atol=2e-6)
        if reference is None:
            reference = state
        else:
            torch.testing.assert_close(state, reference, rtol=0, atol=0)
        verified[condition] = info

    with torch.profiler.profile(activities=[
        torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA,
    ]) as profiler:
        traced = {}
        for condition in cases:
            experiment.reset()
            _, traced[condition] = experiment.step(condition, torch.profiler.record_function)
            torch.cuda.synchronize()
    if verified != traced:
        raise RuntimeError(f"Storage outcome changed when profiling: {verified!r} vs {traced!r}")
    profiler.export_chrome_trace("compile.json")

    from torch._dynamo.utils import counters
    device = torch.cuda.get_device_properties(0)
    Path("result.json").write_text(json.dumps({
        "mode": args.mode, "compile_scope": "encoder forward; AOTAutograd backward",
        "warmup_steps": args.warmup, "ordered_cases": list(cases),
        "inspect_cache": args.inspect_cache,
        "torch": torch.__version__, "torch_commit": torch.version.git_version,
        "cuda": torch.version.cuda, "python": sys.version,
        "gpu": device.name, "gpu_uuid": str(device.uuid), "sm_count": device.multi_processor_count,
        "gradient_bytes": experiment.parameter.numel() * experiment.parameter.element_size(),
        "mode_options": {} if args.mode == "eager" else torch._inductor.list_mode_options(args.mode),
        "checks": verified, "dynamo_counters": {name: dict(values) for name, values in counters.items()},
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
