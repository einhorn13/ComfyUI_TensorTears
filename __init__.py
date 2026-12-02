"""ComfyUI entry point for TensorTears. Node classes are imported only inside ComfyUI."""

WEB_DIRECTORY = "./web"


async def comfy_entrypoint():
    from .nodes import TensorTearsExtension
    return TensorTearsExtension()
