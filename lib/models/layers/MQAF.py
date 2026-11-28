"""Frequency-domain correlation and modality quality scores (Eqs. 8 and 9)."""
import torch


def fft_template_matching(search, template):
    size = search.shape[-2:]
    # Use float32 FFTs for mixed-precision training; preserve double inputs.
    if search.dtype in (torch.float16, torch.bfloat16):
        search = search.float()
    if template.dtype in (torch.float16, torch.bfloat16):
        template = template.float()
    template_freq = torch.fft.fft2(template, s=size)
    search_freq = torch.fft.fft2(search)
    return torch.fft.ifft2(template_freq.conj() * search_freq).abs()


def rgbt_weight(search_v, template_v, search_i, template_i):
    responses = [fft_template_matching(search_v, template_v),
                 fft_template_matching(search_i, template_i)]
    peaks = torch.stack([r.amax(dim=(1, 2, 3)) for r in responses], dim=1)
    means = torch.stack([r.mean(dim=(1, 2, 3)) for r in responses], dim=1)
    weights = (0.6 * peaks / (peaks.sum(dim=1, keepdim=True) + 1e-5)
               + 0.4 * means / (means.sum(dim=1, keepdim=True) + 1e-5))
    return weights[:, 0, None, None], weights[:, 1, None, None]
