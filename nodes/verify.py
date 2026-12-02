"""TensorTears Verify: one forward pass of the source and the converted model, compared (check L3)."""
import time

from comfy_api.latest import io, ui
from server import PromptServer

from ..tensortears.compat import forward
from ..tensortears.core.validate import compare
from ..tensortears.pipeline import LoadError
from .loader import on_face


class TensorTearsVerify(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TensorTearsVerify",
            display_name="TensorTears Verify",
            category="TensorTears",
            description="Runs the reference and the candidate model once each on the same fixed noise, "
                        "latent and conditioning, and reports how far their outputs are apart. Catches "
                        "broken conversions before a full generation. The models run one after the "
                        "other, so they never need to fit in VRAM together.",
            search_aliases=["compare models", "quantization error", "check conversion", "validate"],
            inputs=[
                io.Model.Input("reference", tooltip="The full-precision source model."),
                io.Model.Input("candidate", tooltip="The converted or quantized model made from it."),
                io.Conditioning.Input("conditioning", optional=True,
                                      tooltip="Optional text conditioning from this model's text encoder. "
                                              "Without it, random conditioning is used, with its width read "
                                              "off the model. Connect it if the check reports it cannot "
                                              "build inputs, or to test with a real prompt."),
            ],
            outputs=[io.String.Output(display_name="report")],
            hidden=[io.Hidden.unique_id],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, reference, candidate, conditioning=None, seed=0) -> io.NodeOutput:
        node_id = cls.hidden.unique_id

        def say(text: str) -> None:
            PromptServer.instance.send_progress_text(text, node_id)

        started = time.time()
        with on_face(node_id):
            try:
                say("Verify: running the reference model")
                inputs = forward.make_inputs(reference, seed, conditioning)
                ref_out, inputs = forward.forward_once(reference, inputs, seed)
                say("Verify: running the candidate model")
                cand_out, _ = forward.forward_once(candidate, inputs, seed)
                result = compare(ref_out, cand_out)
            except (forward.ForwardError, ValueError) as e:    # both say what to connect or change
                raise LoadError(str(e)) from None

        lines = ["TensorTears Verify (one forward pass, raw model output)",
                 f"Reference {type(reference.model).__name__}, candidate {type(candidate.model).__name__}.",
                 "Inputs: " + inputs.describe() + "".join("; " + n for n in inputs.notes) + "."]
        if reference is candidate:
            lines.append("Note: reference and candidate are the same MODEL output, so the result is trivially exact. "
                         "Connect the converted model to 'candidate'.")
        lines += result.lines()
        lines.append(f"Took {time.time() - started:.0f}s.")
        text = "\n".join(lines)
        return io.NodeOutput(text, ui=ui.PreviewText(text))
