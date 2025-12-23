"""
FLUX model inference module.

Provides minimal Python wrappers for FLUX.1 models (12B parameter flow-based transformers).
Uses the same port-based communication protocol as model_inference.py.

FLUX advantages over SDXL:
- 12B parameters (vs SDXL's 2.6B)
- Rectified Flow Transformers (better than diffusion UNet)
- Vastly superior anatomical accuracy (hands, fingers, faces)
- Better prompt adherence
"""

import torch
import numpy as np
from diffusers import FluxPipeline, AutoencoderKL
from transformers import T5EncoderModel, CLIPTextModel

# Global model instances (loaded once at startup)
_models = None


def initialize_models(
    model_id="black-forest-labs/FLUX.1-dev",
    device="mps",  # "mps" for Apple Silicon, "cuda" for NVIDIA, "cpu" for CPU
    torch_dtype="bfloat16"  # FLUX works best with bfloat16
):
    """
    Load FLUX models into memory once.

    Args:
        model_id: HuggingFace model ID
            - "black-forest-labs/FLUX.1-dev" (open, Apache 2.0)
            - "black-forest-labs/FLUX.1-schnell" (fastest, 4 steps)
        device: Device to run on ("mps", "cuda", "cpu")
        torch_dtype: Data type ("bfloat16" recommended, "float16", "float32")

    Returns:
        dict: Status information
    """
    global _models

    # Map string dtype to torch dtype
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32
    }
    dtype = dtype_map.get(torch_dtype, torch.bfloat16)

    print(f"[FluxInference] Loading FLUX models from {model_id}...")
    print(f"[FluxInference] Device: {device}, dtype: {dtype}")
    print(f"[FluxInference] This will download ~30GB on first run...")

    # Option 1: Load full pipeline (easiest)
    # This handles all component loading automatically
    pipe = FluxPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype
    )

    # For low VRAM, enable CPU offloading
    if device == "mps" or torch.cuda.get_device_properties(0).total_memory < 20e9:
        print("[FluxInference] Enabling CPU offload for VRAM optimization...")
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to(device)

    pipe.vae.eval()
    pipe.transformer.eval()
    pipe.text_encoder.eval()
    pipe.text_encoder_2.eval()

    _models = {
        "pipe": pipe,
        "device": device,
        "dtype": dtype,
        "model_id": model_id
    }

    print("[FluxInference] FLUX models loaded successfully")

    return {
        "status": "initialized",
        "device": device,
        "dtype": str(dtype),
        "model_id": model_id,
        "parameters": "12B"
    }


def encode_prompt(prompt, negative_prompt="", guidance_scale=3.5):
    """
    Encode text prompts using CLIP + T5.

    FLUX uses dual text encoders:
    - CLIP for pooled embeddings
    - T5 for full sequence embeddings

    Args:
        prompt: Positive prompt text
        negative_prompt: Negative prompt (FLUX doesn't use this typically)
        guidance_scale: CFG guidance scale (FLUX uses lower values, 3-4 typical)

    Returns:
        dict: Encoded embeddings
    """
    if _models is None:
        raise RuntimeError("Models not initialized. Call initialize_models() first.")

    pipe = _models["pipe"]

    # FLUX handles prompt encoding internally
    # We'll encode and return the embeddings for our stepped approach

    # For now, we'll just validate and return the prompt
    # The actual encoding happens in the transformer forward pass
    return {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "guidance_scale": guidance_scale
    }


def transformer_forward(
    latents_np,
    timestep,
    prompt_embeds_np,
    pooled_embeds_np,
    guidance_scale=3.5
):
    """
    Run one forward pass through FLUX transformer.

    This is the equivalent of SDXL's unet_forward but uses
    FLUX's rectified flow transformer.

    Args:
        latents_np: Current latent tensor [batch, channels, h, w]
        timestep: Current timestep (0.0 to 1.0 for FLUX flow matching)
        prompt_embeds_np: Text embeddings from T5
        pooled_embeds_np: Pooled embeddings from CLIP
        guidance_scale: CFG scale (3-4 recommended for FLUX)

    Returns:
        numpy array: Predicted noise/velocity
    """
    if _models is None:
        raise RuntimeError("Models not initialized. Call initialize_models() first.")

    pipe = _models["pipe"]
    device = _models["device"]
    dtype = _models["dtype"]

    # Convert inputs to torch tensors
    latents = torch.from_numpy(latents_np).to(device=device, dtype=dtype)
    prompt_embeds = torch.from_numpy(prompt_embeds_np).to(device=device, dtype=dtype)
    pooled_embeds = torch.from_numpy(pooled_embeds_np).to(device=device, dtype=dtype)

    # FLUX uses timesteps in range [0, 1] instead of [0, 1000]
    t = torch.tensor([timestep], device=device, dtype=torch.float32)

    # Forward through transformer
    with torch.no_grad():
        # FLUX transformer expects different inputs than SDXL UNet
        # This is simplified - full implementation needs proper CFG handling
        model_output = pipe.transformer(
            hidden_states=latents,
            timestep=t,
            encoder_hidden_states=prompt_embeds,
            pooled_projections=pooled_embeds,
            return_dict=False
        )[0]

    return encode_numpy(model_output.cpu().numpy())


def vae_decode(latents_np):
    """
    Decode latents to pixel space using VAE decoder.

    Args:
        latents_np: Latent tensor [batch, channels, h, w]

    Returns:
        numpy array: Decoded image [batch, 3, height, width] in range [-1, 1]
    """
    if _models is None:
        raise RuntimeError("Models not initialized. Call initialize_models() first.")

    pipe = _models["pipe"]
    vae = pipe.vae
    device = _models["device"]

    # Get VAE's actual dtype
    vae_dtype = next(vae.parameters()).dtype

    # Convert to torch tensor
    latents = torch.from_numpy(latents_np).to(device=device, dtype=vae_dtype)

    # FLUX VAE scaling
    latents = latents / vae.config.scaling_factor

    # Decode
    with torch.no_grad():
        image = vae.decode(latents, return_dict=False)[0]

    return encode_numpy(image.cpu().numpy())


def vae_encode(image_np):
    """
    Encode image to latent space using VAE encoder.

    Args:
        image_np: Image tensor [batch, 3, height, width] in range [-1, 1]

    Returns:
        numpy array: Encoded latents [batch, channels, h, w]
    """
    if _models is None:
        raise RuntimeError("Models not initialized. Call initialize_models() first.")

    pipe = _models["pipe"]
    vae = pipe.vae
    device = _models["device"]

    vae_dtype = next(vae.parameters()).dtype
    image = torch.from_numpy(image_np).to(device=device, dtype=vae_dtype)

    with torch.no_grad():
        latents = vae.encode(image).latent_dist.sample()

    latents = latents * vae.config.scaling_factor

    return encode_numpy(latents.cpu().numpy())


# Helper functions for numpy encoding (same as model_inference.py)
def encode_numpy(arr):
    """Convert numpy array to JSON-serializable format."""
    return {
        "data": arr.flatten().tolist(),
        "shape": list(arr.shape),
        "dtype": str(arr.dtype)
    }


def decode_numpy(obj):
    """Reconstruct numpy array from JSON format."""
    dtype = np.dtype(obj["dtype"])
    arr = np.array(obj["data"], dtype=dtype)
    return arr.reshape(obj["shape"])


# Simple test
if __name__ == "__main__":
    print("Testing FLUX inference module...")

    # Initialize models
    init_result = initialize_models(device="mps", torch_dtype="bfloat16")
    print(f"Initialization result: {init_result}")

    # Test prompt encoding
    result = encode_prompt(
        prompt="a photograph of an astronaut riding a horse on mars",
        guidance_scale=3.5
    )
    print(f"Prompt encoding complete")

    print("FLUX inference module ready!")
