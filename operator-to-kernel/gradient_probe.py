"""Compare eager gradient accumulation paths with identical gradient values."""

import argparse
from contextlib import nullcontext

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("torch", "nsys"))
    parser.add_argument("--trace", default="gradients.json")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA device")

    model = torch.nn.Linear(2048, 2048, bias=False, device="cuda")
    with torch.no_grad():
        model.weight.fill_(0.25)
    inputs = torch.ones((64, 2048), device="cuda")
    observed_gradients = []
    retained_gradients = []
    conditions = ("fresh_grad", "existing_grad", "retained_grad")

    def step(condition):
        # Allocate any pre-existing buffer before the marked backward pass.
        model.weight.grad = (
            torch.zeros_like(model.weight) if condition == "existing_grad" else None
        )
        output = model(inputs)
        annotate = (
            torch.profiler.record_function if args.mode == "torch" else torch.cuda.nvtx.range
        )
        hook = (
            model.weight.register_hook(retained_gradients.append)
            if condition == "retained_grad" else None
        )
        try:
            with annotate(condition):
                output.sum().backward()
        finally:
            if hook is not None:
                hook.remove()
        observed_gradients.append(model.weight.grad)

    for _ in range(4):
        for condition in conditions:
            step(condition)
    torch.cuda.synchronize()
    observed_gradients.clear()
    retained_gradients.clear()

    profile = (
        torch.profiler.profile(activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ])
        if args.mode == "torch" else nullcontext()
    )
    with profile:
        for condition in conditions:
            step(condition)
        torch.cuda.synchronize()
    for grad in observed_gradients[1:]:
        torch.testing.assert_close(observed_gradients[0], grad)
    torch.testing.assert_close(observed_gradients[-1], retained_gradients[-1])
    print("Retained and stored gradients share storage:",
          observed_gradients[-1].data_ptr() == retained_gradients[-1].data_ptr())
    if args.mode == "torch":
        profile.export_chrome_trace(args.trace)


if __name__ == "__main__":
    main()
