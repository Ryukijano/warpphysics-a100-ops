import json, time, torch
out = {'torch': torch.__version__, 'cuda_available': torch.cuda.is_available()}
if torch.cuda.is_available():
    d = torch.device('cuda'); p = torch.cuda.get_device_properties(0)
    out.update(device=p.name, vram_gb=round(p.total_memory / 1e9, 1), cuda=torch.version.cuda)
    for dt in (torch.float32, torch.bfloat16):
        a = torch.randn(8192, 8192, device=d, dtype=dt); b = torch.randn(8192, 8192, device=d, dtype=dt)
        for _ in range(3): a @ b
        torch.cuda.synchronize(); t = time.time()
        for _ in range(20): a @ b
        torch.cuda.synchronize()
        out['matmul_tflops_' + str(dt).split('.')[-1]] = round(20 * 2 * 8192 ** 3 / (time.time() - t) / 1e12, 1)
    out['peak_vram_mb_after_bench'] = round(torch.cuda.max_memory_allocated() / 1e6)
json.dump(out, open('warp_ops/results/gpu_bench.json', 'w'), indent=1); print(json.dumps(out, indent=1))
