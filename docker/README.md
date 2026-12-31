# Container images

Two images, one per GPU stack. The models are not inside: mount a pack on `/models`. Images are built locally; none is published.

| File | Stack | Build |
|---|---|---|
| `Dockerfile.cuda` | NVIDIA, CUDA 12.8 torch wheels (sm_80 / 86 / 89 / 90 / 120) | `docker build -f docker/Dockerfile.cuda -t kyojin:cuda .` |
| `Dockerfile` | AMD ROCm (gfx1151 by default; `--build-arg GPU_ARCH=... EXT_ARCHS=...`) | `docker build -f docker/Dockerfile -t kyojin:rocm .` |

On a Mac there is no image: `pip install "kyojin-core[mlx]"` (Metal is not reachable from a Linux container).

Both build in two stages and need neither BuildKit nor buildx (the legacy builder and podman work). The native extension layer copies only
the extension sources (`kyojin_core/ext/csrc`, `build.py`), so editing Python code, MLX code included, never recompiles it.

## Run (NVIDIA)

Standard, with the NVIDIA Container Toolkit installed on the host (`docker/compose.yaml` does the same with `devices: [{driver: nvidia}]`):

```sh
docker run --gpus all -v ./pack:/models -p 127.0.0.1:8080:8080 kyojin:cuda -c 32768
docker run --gpus device=0 ...             # one card
```

The server asks for no key. `127.0.0.1:` keeps it for this machine; write `-p 8080:8080` only on a network you trust.

Arguments after the image name are appended to `python -m kyojin_core.server --model /models --device cuda --host 0.0.0.0 --port 8080`
(a later flag wins). With the disk KV tier, give the stop time to write its checkpoints: `--stop-timeout 120`.

### Without the NVIDIA Container Toolkit

`--gpus` needs the toolkit (or a CDI spec); without it Docker answers `could not select device driver "" with capabilities: [[gpu]]`.
The image does not need it: it carries the CUDA runtime in the torch wheels and only lacks the host driver. Pass the device nodes and
bind-mount the host's driver libraries read-only, nothing is installed on the host:

```sh
LIB=/usr/lib/x86_64-linux-gnu                       # where the host driver lives (ldconfig -p | grep libcuda.so.1)
DRV=""
for f in libcuda.so.1 libnvidia-ml.so.1 libnvidia-ptxjitcompiler.so.1 libnvidia-nvvm.so.4; do
  DRV="$DRV -v $(readlink -f $LIB/$f):/usr/lib/hostdrv/$f:ro"
done
docker run --device /dev/nvidia0 --device /dev/nvidiactl --device /dev/nvidia-uvm --device /dev/nvidia-uvm-tools \
  $DRV -e LD_LIBRARY_PATH=/usr/lib/hostdrv \
  -v ./pack:/models -p 127.0.0.1:8080:8080 kyojin:cuda -c 32768
```

`/dev/nvidia0` is the first card (`/dev/nvidia1` the second, ...); only the passed cards are visible. The libraries must come from the
same driver as the kernel module (the `readlink -f` picks the versioned file). Check before loading a model:

```sh
docker run --rm --device /dev/nvidia0 --device /dev/nvidiactl --device /dev/nvidia-uvm $DRV -e LD_LIBRARY_PATH=/usr/lib/hostdrv \
  --entrypoint python kyojin:cuda \
  -c "import torch, kyojin_core.server; from kyojin_core import ext; ext.load_ext(); print(torch.cuda.get_device_name(0))"
```

## Run (ROCm)

```sh
docker run --device /dev/kfd --device /dev/dri --group-add video -v ./pack:/models -p 127.0.0.1:8080:8080 kyojin:rocm -c 32768
```

## Size on disk

The CUDA image is about 8.9 GB of layers (torch + CUDA wheels about 7.2 GB, native extension 1.3 GB). A daemon using the containerd image
store reports more in `docker image ls` (about 13.6 GB): it counts the unpacked layers and the compressed blobs it keeps.
