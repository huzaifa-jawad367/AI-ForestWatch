from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT))
from run_experiment_B import ARCH_CONFIGS, architecture_factories
import model.model as module_arch


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('Experiment B requires the CUDA device used by all runs')
    architecture_factories()
    device = torch.device('cuda:0')
    rows = []
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for arch, config_path in ARCH_CONFIGS.items():
        config = json.loads(config_path.read_text(encoding='utf-8'))
        args = dict(config['arch']['args'])
        args['dropout_p'] = 0.6
        model = getattr(module_arch, arch)(**args).to(device)
        model.eval()
        x = torch.randn((1, 18, 128, 128), dtype=torch.float32, device=device)
        with torch.inference_mode():
            for _ in range(10):
                model(x)
            torch.cuda.synchronize()
            timings = []
            for _ in range(50):
                start = time.perf_counter()
                model(x)
                torch.cuda.synchronize()
                timings.append(time.perf_counter() - start)
        latency = sum(timings) / len(timings)
        torch.cuda.reset_peak_memory_stats(device)
        with torch.inference_mode():
            model(x)
        torch.cuda.synchronize()
        inference_peak = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        flops = None
        profiler_note = 'PyTorch operator FLOPs; convolution/linear only where supported'
        try:
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_flops=True) as prof:
                with torch.inference_mode():
                    model(x)
                torch.cuda.synchronize()
            flops = sum((event.flops or 0) for event in prof.key_averages())
        except Exception as exc:
            profiler_note += f'; profiler unavailable: {type(exc).__name__}: {exc}'
        macs = float(flops) / 2.0 if flops is not None else None

        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        x_train = torch.randn((32, 18, 128, 128), dtype=torch.float32, device=device)
        y = torch.randint(0, 2, (32, 128, 128), dtype=torch.long, device=device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(x_train)
        loss = torch.nn.functional.cross_entropy(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        torch.cuda.synchronize()
        training_peak = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

        rows.append({
            'architecture': arch, 'input_shape': '1x18x128x128',
            'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
            'profiler_flops': flops, 'estimated_macs': macs,
            'mac_convention': 'profiler FLOPs / 2; multiply-add is 2 FLOPs',
            'profiler_note': profiler_note,
            'batch1_latency_ms_mean': latency * 1000,
            'batch1_fps': 1.0 / latency,
            'warmup_iterations': 10, 'timed_iterations': 50,
            'inference_peak_allocated_mb_batch1': inference_peak,
            'training_peak_allocated_mb_batch32': training_peak,
            'hardware': torch.cuda.get_device_name(0),
            'torch': str(torch.__version__), 'cuda': str(torch.version.cuda),
            'precision': 'FP32, TF32 disabled',
        })
        del optimizer, x_train, y, x, model
        torch.cuda.empty_cache()
    out_path = OUT / 'resource_metrics.csv'
    with out_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
