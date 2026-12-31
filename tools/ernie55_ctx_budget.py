"""Exact cache bytes per token for ERNIE-5.5 on the core engine (AttnKernels, fp16 rows) and on the MLX path, and the max context per machine.
usage: ernie55_ctx_budget.py config.json   (prints markdown)"""
import json
import sys

GiB = 2**30
c = json.load(open(sys.argv[1]))
c = c.get("text_config", c)
hd, W, D = c["head_dim"], c["sliding_window"], c["hidden_size"]
R, P = c["hybrid_mla_kv_lora_rank"], c["hybrid_mla_qk_rope_head_dim"]
rat = c["compress_ratios"]
hca = [r for r in rat if r > 0]
nmla = sum(1 for r in rat if r <= 0)
rows = []
# core engine: HCA pool row hd * 2 B per `ratio` tokens; MLA latent (R + P) * 2 B per token; ring (W-1) rows; pending x rows (ratio-1) * D * 4 B (+ one prefill chunk of x fp32)
core_hca_tok = sum(hd * 2 / r for r in hca)
core_mla_tok = nmla * (R + P) * 2
core_fix = len(hca) * ((W - 1) * hd * 2 + (max(hca) - 1) * D * 4)
# MLX path: pool f32 (16 B x hd/512 per ratio), MLA latent in the stream dtype (bf16 2 B); window f32 W rows; pk/ps f32 [ratio, hd] x2; POOL_CAP caps the context
mlx_hca_tok = sum(hd * 4 / r for r in hca)
mlx_fix = len(hca) * (W * hd * 4 + 2 * max(hca) * hd * 4)
print("| kind | per layer per token | layers | per token | fixed (all layers) |\n|---|---|---|---|---|")
print(f"| core HCA (ratio 128): pool row fp16 | {hd*2/128:.1f} B | {len(hca)} | {core_hca_tok:.0f} B | {core_fix/2**20:.1f} MiB (ring {W-1} rows + pending x) |")
print(f"| core MLA latent {R}+{P} fp16 | {(R+P)*2} B | {nmla} | {core_mla_tok} B | 0 |")
print(f"| **core total** | | | **{core_hca_tok+core_mla_tok:.0f} B/token** = {(core_hca_tok+core_mla_tok)*1024/2**20:.2f} MiB / 1K | {core_fix/2**20:.0f} MiB |")
print(f"| MLX HCA pool fp32 | {hd*4/128:.1f} B | {len(hca)} | {mlx_hca_tok:.0f} B | {mlx_fix/2**20:.1f} MiB |")
print(f"| MLX MLA latent bf16 | {(R+P)*2} B | {nmla} | {core_mla_tok} B | 0 |")
print(f"| **MLX total** | | | **{mlx_hca_tok+core_mla_tok:.0f} B/token** | {mlx_fix/2**20:.0f} MiB |\n")
pack = 101.3
for name, mem, other, per, fix in (("Strix box (GTT limit 120 GiB)", 120, 4.0, core_hca_tok + core_mla_tok, core_fix),
                                   ("Mac M5 Ultra (wired limit 243 GiB; core-path numbers)", 243, 12.0, core_hca_tok + core_mla_tok, core_fix),
                                   ("Mac M5 Ultra (MLX path numbers)", 243, 12.0, mlx_hca_tok + core_mla_tok, mlx_fix)):
    free = mem - pack - other
    print(f"{name}: pack {pack} GiB, scratch+runtime {other} GiB -> {free:.1f} GiB for caches")
    for n, ctx in ((1, 1 << 20), (2, 1 << 20), (4, 128 << 10), (4, 512 << 10), (8, 128 << 10), (8, 512 << 10)):
        need = n * (ctx * per + fix) / GiB
        print(f"  N{n} x {ctx>>10}K = {need:.1f} GiB  {'fits' if need <= free else 'NO'}")
    print(f"  max ctx, 1 session: {int((free*GiB - fix)/per)/1e6:.2f}M tokens; N4: {int((free*GiB - 4*fix)/per/4)/1e3:.0f}K each; N8: {int((free*GiB - 8*fix)/per/8)/1e3:.0f}K each\n")
