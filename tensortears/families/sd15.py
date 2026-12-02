from ._base import Family

PLUGIN = Family(
    id="sd15", label="Stable Diffusion 1.x / 2.x",
    stock_classes=("SD15*", "SD20*", "SD21*"),
    diffusers_classes=("UNet2DConditionModel",),
    native_keys=("input_blocks.0.0.weight", "input_blocks.1.1.transformer_blocks.0.attn1.to_q.weight"),
    diffusers_keys=("down_blocks.0.resnets.0.conv1.weight", "down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.weight"),
    stock_diffusers="converts", clip_type="STABLE_DIFFUSION",
    text_encoders="CLIP-L or OpenCLIP-H (inside the checkpoint)", vae="SD VAE (inside the checkpoint)",
)
