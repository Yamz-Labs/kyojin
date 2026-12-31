"""Pick the faster exllamav3 quantize_tiles kernel per (arch, K) without rebuilding the extension.
Measured bit-identical to base on sm_86 (K2, K3, 16384 tiles) and +16 % tiles/s for K3 on RTX 3090.
usage: from qt_kernel import patch; patch()   # before any quantize_tiles call
With KYO_QT_EXT_DIR=<dir holding qtfinal*.so> (built from patches/exllamav3_qt_k23.patch, see CONV_PLAN.md) patch()
also swaps ext.quantize_tiles / quantize_tiles_scratch for the patched build (K=2/3 +15 % / +27 %, dense kernel
for K=3 by default on sm_86, so the per-call EXL3_QT_KERNEL override is then not needed)."""
import os
import torch

OPT_SM86 = {3}   # K values where the default (base) is slower than opt on sm_86; K1/2/4/5/8 already opt


def patch():
    from exllamav3.modules.quant.exl3_lib import quantize as Q
    if getattr(Q, "_qt_patched", False):
        return
    d = os.environ.get("KYO_QT_EXT_DIR")
    if d:
        import importlib, sys
        sys.path.insert(0, d)
        m = importlib.import_module("qtfinal")
        Q.ext.quantize_tiles, Q.ext.quantize_tiles_scratch = m.quantize_tiles, m.quantize_tiles_scratch
        Q.get_temp_buffers.cache_clear()
        Q._qt_patched = True
        return
    orig = Q.quantize_tiles

    def qt(tiles, quant_args):
        K = quant_args["K"]
        prev = os.environ.get("EXL3_QT_KERNEL")
        use = (torch.cuda.get_device_capability(tiles.device) == (8, 6) and K in OPT_SM86 and prev is None)
        if use:
            os.environ["EXL3_QT_KERNEL"] = "opt"
        try:
            return orig(tiles, quant_args)
        finally:
            if use:
                del os.environ["EXL3_QT_KERNEL"]
    Q.quantize_tiles = qt
    Q._qt_patched = True
