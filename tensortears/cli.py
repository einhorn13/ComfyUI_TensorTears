"""Command line front end: `python -m tensortears inspect <path> [--comfy <ComfyUI dir>]`."""
from __future__ import annotations

import argparse
import sys

from .core import registry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tensortears", description="Model-format tools for ComfyUI.")
    sub = parser.add_subparsers(dest="command", required=True)
    ins = sub.add_parser("inspect", help="Describe a model file or Diffusers folder without loading it.")
    ins.add_argument("paths", nargs="+")
    ins.add_argument("--variant", help="Preferred Diffusers weight variant, e.g. fp16.")
    ins.add_argument("--comfy", help="ComfyUI directory; enables stock family detection.")
    conv = sub.add_parser("convert", help="Convert a model file or Diffusers folder to one safetensors file.")
    conv.add_argument("source")
    conv.add_argument("output")
    conv.add_argument("--format", default="keep", choices=["keep", *sorted(registry.codecs()), "bf16", "fit"],
                      help="keep = fix the layout only; bf16 = dequantize; fit = per layer W4A8 / W6A8 / INT8 "
                           "within this GPU's VRAM; otherwise a registered codec id.")
    conv.add_argument("--comfy", required=True, help="ComfyUI directory (its quantizer and key maps are used).")
    conv.add_argument("--family", default="", help="Force a family id.")
    conv.add_argument("--keep", default="", help="Comma-separated module globs to leave in full precision.")
    conv.add_argument("--variant", help="Preferred Diffusers weight variant, e.g. fp16.")
    rec = sub.add_parser("recipe", help="Read the quantization recipe off an existing quantized file.")
    rec.add_argument("path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "convert":
        sys.path.insert(0, args.comfy)
        from . import pipeline
        from .core.recipe import parse_patterns
        last = [0]

        def progress(done, total, key):
            if done == total or done - last[0] >= max(total // 20, 1):
                last[0] = done
                print(f"  {done}/{total}", flush=True)

        try:
            for line in pipeline.convert_file(args.source, args.output, args.format, parse_patterns(args.keep), args.variant,
                                             progress, family=args.family):
                print(line)
        except pipeline.LoadError as e:
            print("ERROR: " + str(e), file=sys.stderr)
            return 1
        return 0

    if args.command == "recipe":
        from .core.containers import read_safetensors
        from .core.recipe import derive
        from .core.roles import unet_prefix
        tensors, _, _ = read_safetensors(args.path)
        quant, kept = derive(tensors, unet_prefix(tensors))
        if not quant:
            print("No quantized layers found in this file.")
            return 1
        print("include = (" + ", ".join(f'"{p}"' for p, _ in quant) + ")")
        print()
        print("quantized:")
        for pattern, n in quant:
            print(f"  {n:5d}  {pattern}")
        print("kept in float (2-D weights only):")
        for pattern, n in kept:
            print(f"  {n:5d}  {pattern}")
        return 0

    if args.comfy:
        sys.path.insert(0, args.comfy)
    from .compat import comfy as stock
    from .core.probe import probe
    from .core.report import render

    failed = False
    for i, path in enumerate(args.paths):
        if i:
            print()
        p = probe(path, variant=args.variant)
        print(render(p, stock.located_in(path)))
        failed |= not p.ok
    return 1 if failed else 0
