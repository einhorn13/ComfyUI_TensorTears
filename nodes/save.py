"""TensorTears Save: write MODEL / CLIP / VAE from the graph to files the stock loaders open."""
from comfy_api.latest import io, ui

from ..tensortears import saving
from ..tensortears.core.recipe import parse_patterns
from ..tensortears.core.report import GRAPH_FORMATS, format_help, save_summary
from .loader import KEEP_LAYERS_HELP, on_face, progress_reporter


class TensorTearsSave(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TensorTearsSave",
            display_name="TensorTears Save",
            category="TensorTears",
            description="Saves what you connect. MODEL alone: a diffusion-model file. MODEL with CLIP and/or VAE: "
                        "one full checkpoint. CLIP or VAE without a MODEL: their own files. LoRAs and merges are "
                        "baked in first and quantized after, one layer at a time. Files go to the 'tensortears' "
                        "sub-folder of the matching models folder.",
            search_aliases=["save model", "save checkpoint", "save vae", "save clip", "bake lora", "quantize model",
                            "int8", "convrot", "fp8", "w4a8", "w6a8"],
            inputs=[
                io.Model.Input("model", optional=True),
                io.Clip.Input("clip", optional=True),
                io.Vae.Input("vae", optional=True),
                io.Combo.Input("format", options=list(GRAPH_FORMATS), default="auto",
                               tooltip=format_help(GRAPH_FORMATS, auto="keep the precision the weights have now")
                               + " A CLIP saved alone is quantized too (LLM and T5 encoders); VAEs keep their precision."),
                io.String.Input("filename", default="",
                                tooltip="Without extension. Empty = named after the model. "
                                        "An existing file is never overwritten."),
                io.String.Input("keep_layers", default="", optional=True, tooltip=KEEP_LAYERS_HELP),
            ],
            outputs=[io.String.Output(display_name="path"), io.String.Output(display_name="report")],
            hidden=[io.Hidden.unique_id],
            is_output_node=True,
            not_idempotent=True,
        )

    @classmethod
    def execute(cls, format="auto", filename="", keep_layers="", model=None, clip=None, vae=None) -> io.NodeOutput:
        node_id = cls.hidden.unique_id
        with on_face(node_id):
            out = saving.save_parts(model, clip, vae, fmt=GRAPH_FORMATS[format], filename=filename,
                                    keep=parse_patterns(keep_layers),
                                    progress=progress_reporter(node_id, "Saving"))
        return io.NodeOutput(out.path, out.report(), ui=ui.PreviewText(save_summary(out.paths, out.notes)))
