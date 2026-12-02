# TensorTears

**Load any model, in any shape, and make it fit your GPU — right inside ComfyUI.**

Downloaded a model as a Diffusers folder, a pile of shards, a GGUF, or an old FP8 file, and the stock loader refuses it? Want a big model to fit an 8–12 GB card without hunting for someone else's quantized upload? TensorTears does it in one node: pick the file, press Queue, get `MODEL`, `CLIP` and `VAE`.

- **One loader for everything** — single files, sharded folders, Diffusers pipelines, full checkpoints, GGUF.
- **Quantize on the fly** — INT8, FP8, 6-bit and 4-bit, or let **Fit my GPU** pick the best mix for your card.
- **LoRA on quantized models** — bake a LoRA into an INT8/FP8 model so it costs nothing per step.
- **Tells you what's wrong** — broken downloads, missing parts, wrong folder: explained on the node, with a fix.
- **No lock-in** — saved files use ComfyUI's own format and open in the stock loaders without this pack.

## Installation

Requires **ComfyUI 0.46 or newer**. An NVIDIA GPU is recommended for quantizing. No extra Python packages are needed.

**ComfyUI Manager:** search for **TensorTears** and click Install. Or with [comfy-cli](https://github.com/Comfy-Org/comfy-cli):

```bash
comfy node install comfyui-tensortears
```

**Manually:**

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/einhorn13/ComfyUI_TensorTears
```

Restart ComfyUI. The nodes appear in the **TensorTears** category.

## Quick start

1. Add **TensorTears Loader**.
2. Pick your model in `source`.
3. Leave `format` on `auto` to load it as is, or choose **Fit my GPU** to make it smaller.
4. Connect `MODEL`, `CLIP` and `VAE` as you would with the stock loaders, and run.

The first quantized run takes a little while (about 20–40 s for a typical model); after that the result comes from cache, even after a restart.

## Nodes

Every setting defaults to `auto`. There are no hidden panels: what the node did, and anything that went wrong, is written right on it.

### TensorTears Loader

The only node most people need.

| Setting | What it does |
|---|---|
| `source` | A model from `diffusion_models`, `checkpoints` or `diffusers` (folders and shards included). |
| `format` | How to store the weights — see [Formats](#formats). |
| `keep_layers` | Optional. Layers to leave in full precision if the report flags them. Rarely needed. |
| `model` (input) | Optional. Convert a model that is already in your graph, e.g. after a LoRA loader, instead of `source`. |

Outputs: `MODEL`, `CLIP`, `VAE` and a text `report`. `CLIP` and `VAE` come out when the source contains them (full checkpoints, Diffusers pipelines).

**LoRA tip:** connect *Load Diffusion Model → LoRA Loader → TensorTears Loader (`model` input)*. The LoRA is baked into the weights once and cached, so sampling runs at full speed afterwards. This works for full-precision and already quantized models; the node shows how much of the LoRA survived quantization.

### TensorTears Save

Saves whatever you connect, to the `tensortears` sub-folder of the right models folder. It never overwrites an existing file.

- `model` → a diffusion-model file
- `model` + `clip` and/or `vae` → one full checkpoint
- `clip` or `vae` alone → their own files (large text encoders such as T5-XXL, Qwen, Gemma or Llama can be quantized to save memory)

Settings: `format`, `filename`, `keep_layers`.

### TensorTears Inspect

Look before you load. Reads only file headers, so it is instant even for huge models. It tells you what the file is (model, checkpoint, text encoder, VAE, LoRA, ControlNet), which model family, its precision, which pipeline parts are missing, and whether the download is broken — with what to do about it.

Connect a `model` and choose a `lora` to see how many LoRA layers will actually apply to that model, and whether the LoRA will survive quantization.

### TensorTears Verify

Compares two models with one forward pass and tells you how far apart their outputs are — handy to check a quantized model against the original. No settings.

## Formats

| Format | Size vs BF16 | Quality | Use it when |
|---|---|---|---|
| `auto` | unchanged | unchanged | You only need the model to load. |
| **Fit my GPU** | as small as needed | best possible for your VRAM | You want it to fit and not think about it. |
| `INT8 ConvRot` | ~50% | very close to original | A safe default for saving memory. |
| `W6A8` | ~45% | good | INT8 does not fit. |
| `W4A8` | ~35% | noticeable loss | Every gigabyte counts. |
| `FP8 scaled` | ~50% | close to original | You need FP8 files for other tools. |
| `BF16 (dequantize)` | full | original | Turning a quantized model back into full precision. |

**Fit my GPU** measures each layer and chooses 4-bit, 6-bit, 8-bit or full precision per layer, so the model fits your card with room left for generation. Layers that would lose too much quality are kept at higher precision automatically.

Quantized results are cached in `ComfyUI/user/tensortears/cache` (up to 80 GB, oldest entries removed first). To keep a file in your models folder, use **TensorTears Save**.

## Supported models

Diffusers folders are converted for **FLUX.1, FLUX.2, FLUX.3, Stable Diffusion 3, Z-Image, LTX-Video / LTX-2, Wan 2.1 / 2.2, Qwen-Image, Qwen-Image 2.1, Krea 2**, plus SD 1.x and SDXL through ComfyUI's own rules. Sharded files of any model work too.

Tuned quantization for **FLUX.1/2/3, Qwen-Image, Krea 2, MiniMax H3, MOSS-Image, Fibo 2.0, Ideogram 4, HunyuanImage 2.1, Chroma, Wan 2.x, Z-Image, LTX-Video**. Other models still work with a general rule; the report says so.

GGUF files are converted to full precision and can be re-quantized. Old "scaled FP8" files are upgraded to the current format.

## Command line

The same engine works without ComfyUI's interface — useful for batch jobs:

```bash
python -m tensortears inspect <path>
python -m tensortears convert <source> <output.safetensors> --format int8_convrot --comfy <ComfyUI dir>
```

`--format` accepts `keep`, `fit`, `int8_convrot`, `w6a8`, `w4a8`, `fp8_scaled` or `bf16`.

## Contributing

Adding a model family or a format usually takes one small file in `tensortears/families` or `tensortears/formats`. `python -m tensortears recipe <quantized file>` reads the layer recipe off an existing quantized model to get you started.

## License

[MIT](LICENSE)
