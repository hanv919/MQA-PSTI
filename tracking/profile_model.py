"""Profile one RGB-T frame using the four template slots used at inference."""
import argparse
import sys
from pathlib import Path
from time import perf_counter

import torch
from thop import profile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.config.mqa_psti.config import cfg, update_config_from_file
from lib.models import build_mqa_psti


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--script", default="mqa_psti", choices=["mqa_psti"])
    parser.add_argument("--config", default="vitb_256_lasher_sot")
    args = parser.parse_args()
    update_config_from_file(ROOT / "experiments" / args.script / (args.config + ".yaml"))
    model = build_mqa_psti(cfg, training=False).eval().cuda()
    z, x = cfg.TEST.TEMPLATE_SIZE, cfg.TEST.SEARCH_SIZE
    templates = [torch.randn(cfg.DATA.TEMPLATE.NUMBER, 3, z, z, device="cuda") for _ in range(2)]
    searches = [torch.randn(1, 3, x, x, device="cuda") for _ in range(2)]
    macs, counted_params = profile(model, inputs=(templates, searches), verbose=False)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"THOP-counted parameters: {int(counted_params):,}")
    print(f"THOP-counted MACs per frame: {macs / 1e9:.2f} G")

    for _ in range(50):
        model(templates, searches)
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(1000):
        model(templates, searches)
    torch.cuda.synchronize()
    print(f"Model forward: {1000 / (perf_counter() - start):.2f} FPS")


if __name__ == "__main__":
    main()
