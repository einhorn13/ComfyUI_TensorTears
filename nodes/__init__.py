from typing_extensions import override

from comfy_api.latest import ComfyExtension, io

from .inspect import TensorTearsInspect
from .loader import TensorTearsLoader
from .save import TensorTearsSave
from .verify import TensorTearsVerify


class TensorTearsExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [TensorTearsLoader, TensorTearsSave, TensorTearsInspect, TensorTearsVerify]
