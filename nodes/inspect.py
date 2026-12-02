"""TensorTears Inspect: say what a model file or Diffusers folder is, without loading it."""
from comfy_api.latest import io, ui

from ..tensortears.compat import comfy as stock
from ..tensortears.compat import lora as stock_lora
from ..tensortears.core import lora_check
from ..tensortears.core.probe import probe
from ..tensortears.core.report import render
from ..tensortears.pipeline import LoadError
from .loader import advice, on_face


class TensorTearsInspect(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TensorTearsInspect",
            display_name="TensorTears Inspect",
            category="TensorTears",
            description="Reads only file headers: role, model family, key layout, precision, "
                        "missing parts and file damage, with a concrete fix for each problem. "
                        "With a MODEL and a LoRA connected, it also says how many LoRA modules would apply "
                        "and whether the model's INT8/FP8 rounding would drown the LoRA.",
            search_aliases=["model info", "inspect model", "diffusers", "quant", "safetensors header", "lora check"],
            inputs=[
                io.Combo.Input("source", options=stock.list_sources(),
                               tooltip="A model file from any models folder, or a Diffusers folder from models/diffusers."),
                io.Model.Input("model", optional=True,
                               tooltip="Optional base model: check a LoRA against it before generating."),
                io.Combo.Input("lora", options=stock_lora.list_loras(), default=stock_lora.NONE, optional=True,
                               tooltip="LoRA to check against the connected model. With 'none', a LoRA chosen "
                                       "as source is checked instead."),
            ],
            outputs=[io.String.Output(display_name="report")],
            hidden=[io.Hidden.unique_id],
            is_output_node=True,
        )

    @classmethod
    def validate_inputs(cls, source):
        # Naming `source` here replaces the built-in "value not in list" check, so a file
        # that was moved after the workflow was saved gets a readable message instead.
        try:
            stock.resolve_source(source)
        except FileNotFoundError as e:
            return str(e)
        return True

    @classmethod
    def fingerprint_inputs(cls, source, lora=stock_lora.NONE, **kwargs):
        import os
        parts = []
        for resolve, name in ((stock.resolve_source, source), (stock_lora.lora_path, lora)):
            if name in (None, stock_lora.NONE):
                continue
            try:
                path = resolve(name)
                st = os.stat(path)
                parts.append(f"{path}|{st.st_size}|{st.st_mtime_ns}")
            except OSError:
                parts.append(name)
        return "||".join(parts)

    @classmethod
    def execute(cls, source, model=None, lora=stock_lora.NONE) -> io.NodeOutput:
        with on_face(cls.hidden.unique_id):
            try:
                path = stock.resolve_source(source)
            except FileNotFoundError as e:             # the message names the file and where to put it
                raise LoadError(str(e)) from None
            p = probe(path)
            text = "\n".join([render(p, stock.located_in(path))] + ["Advice:    " + a for a in advice(p)])
            section = cls._lora_section(p, path, model, lora)
            if section:
                text += "\n\n" + section
        return io.NodeOutput(text, ui=ui.PreviewText(text))

    @classmethod
    def _lora_section(cls, p, source_path: str, model, lora: str) -> str:
        lora = lora or stock_lora.NONE
        if model is None:
            if lora != stock_lora.NONE:
                return ("LoRA check: skipped - no MODEL connected.\n"
                        "           -> Connect the base model output to 'model' to see how many modules apply.")
            return ""
        if lora != stock_lora.NONE:
            try:
                lora_file = stock_lora.lora_path(lora)
            except FileNotFoundError as e:
                return f"LoRA check: {e}"
        elif p.main is not None and p.main.role == "lora":
            lora_file = source_path
        else:
            return ("LoRA check: skipped - no LoRA selected.\n"
                    "           -> Pick a file in 'lora', or choose a LoRA as 'source'.")
        try:
            check = stock_lora.check_lora(model, lora_file)
            text = lora_check.render(check)
            verdict = stock_lora.survival_line(check)
            if verdict and "Survival:" not in text:      # one short line; render may already carry it
                text += "\n" + verdict
            return text
        except Exception as e:  # unreadable file or stock API drift: report, do not fail the node
            return (f"LoRA check failed: {type(e).__name__}: {e}\n"
                    "           -> Make sure the file is a LoRA in safetensors format; re-download it if it is damaged.")
