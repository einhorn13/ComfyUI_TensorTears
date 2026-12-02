"""TensorTears Loader: point at a model in any supported shape, get working outputs."""
import contextlib

import comfy.utils
from comfy_api.latest import io, ui
from server import PromptServer

from ..tensortears import loading, pipeline, saving
from ..tensortears.pipeline import LoadError
from ..tensortears.compat import comfy as stock
from ..tensortears.core.recipe import parse_patterns
from ..tensortears.core.report import (FORMATS, GRAPH_FORMATS, advice_lines, format_help, problem_text,
                                       progress_texts)

LOADABLE = ("diffusers/", "diffusion_models/", "checkpoints/")
KEEP_LAYERS_HELP = ("Rarely needed. Module globs to leave in full precision when quantizing, comma-separated, "
                    "e.g. blocks.0.*, final_layer.*  (`*` also matches dots). "
                    "Use it for layers the report flags with a high error.")


@contextlib.contextmanager
def on_face(node_id):
    """Every failure of a TensorTears node lands on the node itself as problem + action; ComfyUI
    alone shows only a thin red bar. The exception still travels on to ComfyUI's error dialog."""
    try:
        yield
    except LoadError as e:                         # written for the person: the face gets the headline,
        stock.notify(node_id, problem_text(e, expected=True))
        raise RuntimeError(str(e)) from None       # the dialog gets the full report
    except Exception as e:
        text = problem_text(e)                     # None for a user interrupt
        if text:
            stock.notify(node_id, text)
        raise


def progress_reporter(node_id, verb: str):
    """progress(done, total, key) moves the bar and shows a count with the time left;
    progress(0, 0, text) names a phase that has no count (opening the file, loading the VAE)."""
    bar = {"pbar": None}
    text = progress_texts(verb)

    def progress(done, total, key=""):
        if not total:
            PromptServer.instance.send_progress_text(str(key), node_id)
            return
        if bar["pbar"] is None:
            bar["pbar"] = comfy.utils.ProgressBar(total, node_id=node_id)
        bar["pbar"].update_absolute(done, total)
        PromptServer.instance.send_progress_text(text(done, total), node_id)

    return progress


def advice(subject) -> list[str]:
    """GPU-aware lines from the pipeline, once it provides them."""
    device = getattr(stock, "device_info", None)
    return advice_lines(pipeline, subject, device() if callable(device) else None)


class TensorTearsLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TensorTearsLoader",
            display_name="TensorTears Loader",
            category="TensorTears",
            description="Pick a model in whatever shape you have it - ComfyUI file, full checkpoint or "
                        "Diffusers folder, sharded or not. The node works out what it is, fixes what stops "
                        "it from loading and says what it did. Every setting is 'auto' by default. "
                        "Set 'format' to also quantize; connect 'model' to convert a MODEL already in the graph. "
                        "A quantized result is kept in a disk cache and reused on the next run.",
            search_aliases=["diffusers loader", "load diffusion model", "universal loader", "shards",
                            "quantize", "int8", "convrot", "fp8", "w4a8", "w6a8", "low vram"],
            inputs=[
                io.Combo.Input("source", options=[s for s in stock.list_sources() if s.startswith(LOADABLE)],
                               tooltip="A file from models/diffusion_models or models/checkpoints, or a Diffusers "
                                       "folder from models/diffusers. Ignored while 'model' is connected."),
                io.Combo.Input("format", options=list(FORMATS), default="auto",
                               tooltip=format_help(FORMATS)),
                io.String.Input("keep_layers", default="", optional=True, tooltip=KEEP_LAYERS_HELP),
                io.Model.Input("model", optional=True,
                               tooltip="Optional: a MODEL already loaded in the graph (LoRAs applied). "
                                       "It is converted to 'format' instead of loading 'source'."),
            ],
            outputs=[
                io.Model.Output(display_name="MODEL"),
                io.Clip.Output(display_name="CLIP"),
                io.Vae.Output(display_name="VAE"),
                io.String.Output(display_name="report"),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def validate_inputs(cls, source):
        # Naming only `source` switches off the built-in "value not in list" check for it. A linked
        # MODEL is invisible here, so a stale file name must not block a node that will ignore it;
        # a missing file is reported when the node runs, on the node itself.
        return True

    @classmethod
    def fingerprint_inputs(cls, source, format="auto", keep_layers="", model=None):
        # `model` always arrives as None here; upstream changes are part of ComfyUI's own cache key
        try:
            stamp = stock.source_stamp(stock.resolve_source(source))
        except (OSError, FileNotFoundError):
            stamp = source
        return f"{stamp}|{format}|{keep_layers}"

    @classmethod
    def execute(cls, source, format="auto", keep_layers="", model=None) -> io.NodeOutput:
        node_id = cls.hidden.unique_id
        fmt = FORMATS[format]
        keep = parse_patterns(keep_layers)
        progress = progress_reporter(node_id, "Converting")
        with on_face(node_id):
            if model is not None:
                return cls._from_graph(model, format, keep, progress)
            try:
                path = stock.resolve_source(source)
            except FileNotFoundError as e:
                raise LoadError(str(e)) from None
            out = loading.load(path, fmt=fmt, progress=progress, keep=keep)
        clip = out.clip if out.clip is not None else stock.blocker("TensorTears Loader: no CLIP output. " + out.clip_reason)
        vae = out.vae if out.vae is not None else stock.blocker("TensorTears Loader: no VAE output. " + out.vae_reason)
        face = "\n".join([out.summary()] + advice(out.probe))
        return io.NodeOutput(out.model, clip, vae, out.report(), ui=ui.PreviewText(face))

    @classmethod
    def _from_graph(cls, model, format: str, keep, progress) -> io.NodeOutput:
        if format not in GRAPH_FORMATS:
            raise LoadError(f"'{format}' works on a model file, not on a MODEL from the graph. Disconnect 'model' "
                            "to use 'source', or set format to " + ", ".join(f"'{f}'" for f in GRAPH_FORMATS if f != "auto")
                            + ".")
        new, notes, _, lines = saving.convert_model(model, GRAPH_FORMATS[format], keep=keep, progress=progress)
        only_model = ("TensorTears Loader: this node was given a MODEL from the graph, which has no {0}. "
                      "Use the {0} from wherever that MODEL came from.")
        report = "\n".join(lines) + "\n\nLoader:\n" + "\n".join("  " + n for n in notes)
        return io.NodeOutput(new, stock.blocker(only_model.format("CLIP")), stock.blocker(only_model.format("VAE")),
                             report, ui=ui.PreviewText("\n".join(lines)))
