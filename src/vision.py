"""Frozen feature extraction for RGB clips. Run directly for the CUDA smoke test."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModel, AutoVideoProcessor

class FrozenVision:
    def __init__(self):
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        path = ".cache/model"
        self.processor = AutoVideoProcessor.from_pretrained(path, local_files_only=True)
        full = AutoModel.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16,
                                         attn_implementation="sdpa").requires_grad_(False).eval()
        self.encoder = full.encoder.to("cuda")
        self.encoder.eval()
        assert not any(p.requires_grad for p in self.encoder.parameters())

    @torch.inference_mode()
    def __call__(self, rgb):
        # One independent two-frame encoder invocation per clip within a batch.
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).to("cuda").permute(0, 1, 4, 2, 3)
        batch = self.processor(videos=list(tensor), input_data_format="channels_first",
                               do_sample_frames=False, return_tensors="pt", device="cuda")
        pixels = batch["pixel_values_videos"].to(torch.bfloat16)
        tokens = self.encoder(pixel_values_videos=pixels).last_hidden_state
        self.shapes = {"pixels": list(pixels.shape), "tokens": list(tokens.shape)}
        return tokens.float().mean(dim=1).cpu().numpy()

if __name__ == "__main__":
    vision = FrozenVision()
    rng = np.random.default_rng(11)
    x = rng.integers(0, 256, (1, 2, 256, 256, 3), dtype=np.uint8)
    vision(x)
    times = []
    for _ in range(8):
        start = perf_counter()
        z = vision(x)
        times.append(1000 * (perf_counter() - start))
    assert z.shape == (1, 1024) and np.isfinite(z).all() and z.std() > 0
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                  dtype="bfloat16", frozen_parameters=sum(p.numel() for p in vision.encoder.parameters()),
                  trainable_parameters=0, **vision.shapes, pooled=list(z.shape),
                  latency_ms_batch1=float(np.median(times)), peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    Path("results").mkdir(exist_ok=True)
    Path("results/encoder_smoke.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)
