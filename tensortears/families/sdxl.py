from ._base import Family

PLUGIN = Family(
    id="sdxl", label="Stable Diffusion XL",
    stock_classes=("SDXL*", "SSD1B", "Segmind_Vega", "KOALA*", "Playground*"),
    diffusers_classes=("UNet2DConditionModel",),
    native_keys=("input_blocks.0.0.weight", "label_emb.0.0.weight", "input_blocks.4.1.transformer_blocks.1.attn1.to_q.weight"),
    diffusers_keys=("down_blocks.0.resnets.0.conv1.weight", "add_embedding.linear_1.weight"),
    stock_diffusers="converts", clip_type="STABLE_DIFFUSION",
    text_encoders="CLIP-L + CLIP-G (inside the checkpoint)", vae="SDXL VAE (inside the checkpoint)",
)
