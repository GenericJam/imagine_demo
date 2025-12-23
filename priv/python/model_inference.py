"""
Stateless model inference module for SDXL.

This module provides minimal Python wrappers around the heavy ML models
(CLIP, UNet, VAE) that are difficult to implement in pure Nx/Elixir.

All state management and orchestration is handled in Elixir.
This module only does model inference and returns numpy arrays.
"""

import torch
import numpy as np
from diffusers import AutoencoderKL, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

# Global model instances (loaded once at startup)
_models = None


def initialize_models(
    model_id="stabilityai/stable-diffusion-xl-base-1.0",
    device="mps",  # "mps" for Apple Silicon, "cuda" for NVIDIA, "cpu" for CPU
    torch_dtype="float16"
):
    """
    Load all SDXL models into memory once.

    Args:
        model_id: HuggingFace model ID
        device: Device to run on ("mps", "cuda", "cpu")
        torch_dtype: Data type ("float16" or "float32")

    Returns:
        dict: Status information
    """
    global _models

    dtype = torch.float16 if torch_dtype == "float16" else torch.float32

    print(f"[ModelInference] Loading SDXL models from {model_id}...")
    print(f"[ModelInference] Device: {device}, dtype: {dtype}")

    # Load models
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    tokenizer_2 = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer_2")

    text_encoder = CLIPTextModel.from_pretrained(
        model_id, subfolder="text_encoder", torch_dtype=dtype
    ).to(device)

    text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
        model_id, subfolder="text_encoder_2", torch_dtype=dtype
    ).to(device)

    unet = UNet2DConditionModel.from_pretrained(
        model_id, subfolder="unet", torch_dtype=dtype
    ).to(device)

    # VAE has float16 precision issues on MPS, use float32
    vae_dtype = torch.float32 if device == "mps" else dtype
    vae = AutoencoderKL.from_pretrained(
        model_id, subfolder="vae", torch_dtype=vae_dtype
    ).to(device)

    # Set to eval mode
    text_encoder.eval()
    text_encoder_2.eval()
    unet.eval()
    vae.eval()

    _models = {
        "tokenizer": tokenizer,
        "tokenizer_2": tokenizer_2,
        "text_encoder": text_encoder,
        "text_encoder_2": text_encoder_2,
        "unet": unet,
        "vae": vae,
        "device": device,
        "dtype": dtype
    }

    print("[ModelInference] Models loaded successfully")

    return {
        "status": "initialized",
        "device": device,
        "dtype": str(dtype),
        "model_id": model_id
    }


def encode_prompt(prompt, negative_prompt="", guidance_scale=7.5):
    """
    Encode text prompts into embeddings using CLIP.

    Args:
        prompt: Positive prompt text
        negative_prompt: Negative prompt text (default: "")
        guidance_scale: CFG guidance scale (default: 7.5)

    Returns:
        dict: Contains prompt_embeds and pooled_prompt_embeds as numpy arrays
    """
    if _models is None:
        raise RuntimeError("Models not initialized. Call initialize_models() first.")

    tokenizer = _models["tokenizer"]
    tokenizer_2 = _models["tokenizer_2"]
    text_encoder = _models["text_encoder"]
    text_encoder_2 = _models["text_encoder_2"]
    device = _models["device"]

    # Tokenize prompts
    text_inputs = tokenizer(
        prompt,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt"
    )

    text_inputs_2 = tokenizer_2(
        prompt,
        padding="max_length",
        max_length=tokenizer_2.model_max_length,
        truncation=True,
        return_tensors="pt"
    )

    # Encode with text encoders
    with torch.no_grad():
        prompt_embeds_1 = text_encoder(
            text_inputs.input_ids.to(device),
            output_hidden_states=True
        ).hidden_states[-2]

        prompt_embeds_2_out = text_encoder_2(
            text_inputs_2.input_ids.to(device),
            output_hidden_states=True
        )
        prompt_embeds_2 = prompt_embeds_2_out.hidden_states[-2]
        pooled_prompt_embeds = prompt_embeds_2_out.text_embeds

    # Concatenate embeddings
    prompt_embeds = torch.cat([prompt_embeds_1, prompt_embeds_2], dim=-1)

    # Handle negative prompt
    if negative_prompt:
        negative_inputs = tokenizer(
            negative_prompt,
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt"
        )

        negative_inputs_2 = tokenizer_2(
            negative_prompt,
            padding="max_length",
            max_length=tokenizer_2.model_max_length,
            truncation=True,
            return_tensors="pt"
        )

        with torch.no_grad():
            negative_embeds_1 = text_encoder(
                negative_inputs.input_ids.to(device),
                output_hidden_states=True
            ).hidden_states[-2]

            negative_embeds_2_out = text_encoder_2(
                negative_inputs_2.input_ids.to(device),
                output_hidden_states=True
            )
            negative_embeds_2 = negative_embeds_2_out.hidden_states[-2]
            negative_pooled_embeds = negative_embeds_2_out.text_embeds

        negative_embeds = torch.cat([negative_embeds_1, negative_embeds_2], dim=-1)
    else:
        # Use uncond (empty) embeddings
        negative_embeds = torch.zeros_like(prompt_embeds)
        negative_pooled_embeds = torch.zeros_like(pooled_prompt_embeds)

    # Return as numpy arrays for Nx conversion
    return {
        "prompt_embeds": prompt_embeds.cpu().numpy(),
        "negative_embeds": negative_embeds.cpu().numpy(),
        "pooled_prompt_embeds": pooled_prompt_embeds.cpu().numpy(),
        "negative_pooled_embeds": negative_pooled_embeds.cpu().numpy()
    }


def unet_forward(latents_np, timestep, prompt_embeds_np, pooled_embeds_np, guidance_scale=7.5):
    """
    Run one forward pass through the UNet (predicts noise).

    Args:
        latents_np: Current latent tensor as numpy array [batch, channels, h, w]
        timestep: Current timestep (integer)
        prompt_embeds_np: Text embeddings from encode_prompt (numpy)
        pooled_embeds_np: Pooled text embeddings (numpy)
        guidance_scale: CFG guidance scale

    Returns:
        numpy array: Predicted noise [batch, channels, h, w]
    """
    if _models is None:
        raise RuntimeError("Models not initialized. Call initialize_models() first.")

    unet = _models["unet"]
    device = _models["device"]
    dtype = _models["dtype"]

    # Convert numpy to torch tensors
    latents = torch.from_numpy(latents_np).to(device=device, dtype=dtype)
    prompt_embeds = torch.from_numpy(prompt_embeds_np).to(device=device, dtype=dtype)
    pooled_embeds = torch.from_numpy(pooled_embeds_np).to(device=device, dtype=dtype)

    # Create timestep tensor
    t = torch.tensor([timestep], device=device, dtype=torch.long)

    # Prepare added_cond_kwargs for SDXL
    added_cond_kwargs = {"text_embeds": pooled_embeds, "time_ids": get_time_ids(device, dtype)}

    # Run UNet forward pass
    with torch.no_grad():
        noise_pred = unet(
            latents,
            t,
            encoder_hidden_states=prompt_embeds,
            added_cond_kwargs=added_cond_kwargs,
            return_dict=False
        )[0]

    # Return as numpy array
    return noise_pred.cpu().numpy()


def unet_forward_cfg(
    latents_np,
    timestep,
    prompt_embeds_np,
    negative_embeds_np,
    pooled_embeds_np,
    negative_pooled_embeds_np,
    guidance_scale=7.5
):
    """
    Run UNet forward pass with classifier-free guidance.

    This batches the conditional and unconditional predictions together for efficiency.

    Args:
        latents_np: Current latent tensor as numpy array [batch, channels, h, w]
        timestep: Current timestep (integer)
        prompt_embeds_np: Conditional text embeddings (numpy)
        negative_embeds_np: Unconditional text embeddings (numpy)
        pooled_embeds_np: Conditional pooled embeddings (numpy)
        negative_pooled_embeds_np: Unconditional pooled embeddings (numpy)
        guidance_scale: CFG guidance scale

    Returns:
        numpy array: CFG-guided noise prediction [batch, channels, h, w]
    """
    if _models is None:
        raise RuntimeError("Models not initialized. Call initialize_models() first.")

    unet = _models["unet"]
    device = _models["device"]
    dtype = _models["dtype"]

    # Convert numpy to torch tensors
    latents = torch.from_numpy(latents_np).to(device=device, dtype=dtype)
    prompt_embeds = torch.from_numpy(prompt_embeds_np).to(device=device, dtype=dtype)
    negative_embeds = torch.from_numpy(negative_embeds_np).to(device=device, dtype=dtype)
    pooled_embeds = torch.from_numpy(pooled_embeds_np).to(device=device, dtype=dtype)
    negative_pooled_embeds = torch.from_numpy(negative_pooled_embeds_np).to(device=device, dtype=dtype)

    # Double latents for CFG (unconditional + conditional)
    latent_model_input = torch.cat([latents, latents], dim=0)

    # Concatenate embeddings (negative first, then positive)
    encoder_hidden_states = torch.cat([negative_embeds, prompt_embeds], dim=0)
    pooled_hidden_states = torch.cat([negative_pooled_embeds, pooled_embeds], dim=0)

    # Create timestep tensor
    t = torch.tensor([timestep], device=device, dtype=torch.long)

    # Prepare added_cond_kwargs for SDXL
    time_ids = get_time_ids(device, dtype)
    time_ids = torch.cat([time_ids, time_ids], dim=0)  # Double for CFG
    added_cond_kwargs = {"text_embeds": pooled_hidden_states, "time_ids": time_ids}

    # Run UNet forward pass
    with torch.no_grad():
        noise_pred = unet(
            latent_model_input,
            t,
            encoder_hidden_states=encoder_hidden_states,
            added_cond_kwargs=added_cond_kwargs,
            return_dict=False
        )[0]

    # Split predictions
    noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2)

    # Apply classifier-free guidance
    noise_pred_guided = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)

    # Return as numpy array
    return noise_pred_guided.cpu().numpy()


def vae_decode(latents_np):
    """
    Decode latents to pixel space using VAE decoder.

    Args:
        latents_np: Latent tensor as numpy array [batch, channels, h, w]

    Returns:
        numpy array: Decoded image [batch, 3, height, width] in range [-1, 1]
    """
    if _models is None:
        raise RuntimeError("Models not initialized. Call initialize_models() first.")

    vae = _models["vae"]
    device = _models["device"]

    # Use VAE's actual dtype (may be float32 even if other models are float16)
    vae_dtype = next(vae.parameters()).dtype

    # Convert numpy to torch tensor using VAE's dtype
    latents = torch.from_numpy(latents_np).to(device=device, dtype=vae_dtype)

    # Unscale latents (VAE expects scaled latents)
    latents = latents / vae.config.scaling_factor

    # Decode
    with torch.no_grad():
        image = vae.decode(latents, return_dict=False)[0]

    # Return as numpy array in range [-1, 1]
    return image.cpu().numpy()


def vae_encode(image_np):
    """
    Encode image to latent space using VAE encoder.

    Args:
        image_np: Image tensor as numpy array [batch, 3, height, width] in range [-1, 1]

    Returns:
        numpy array: Encoded latents [batch, channels, h, w]
    """
    if _models is None:
        raise RuntimeError("Models not initialized. Call initialize_models() first.")

    vae = _models["vae"]
    device = _models["device"]

    # Use VAE's actual dtype (may be float32 even if other models are float16)
    vae_dtype = next(vae.parameters()).dtype

    # Convert numpy to torch tensor using VAE's dtype
    image = torch.from_numpy(image_np).to(device=device, dtype=vae_dtype)

    # Encode
    with torch.no_grad():
        latents = vae.encode(image).latent_dist.sample()

    # Scale latents
    latents = latents * vae.config.scaling_factor

    # Return as numpy array
    return latents.cpu().numpy()


def get_time_ids(device, dtype, height=1024, width=1024):
    """
    Create time_ids tensor for SDXL conditioning.

    SDXL uses additional conditioning via time embeddings that include:
    - Original image size
    - Crop coordinates
    - Target image size

    Args:
        device: Torch device
        dtype: Torch dtype
        height: Target image height (default: 1024)
        width: Target image width (default: 1024)

    Returns:
        torch.Tensor: Time IDs [1, 6]
    """
    # Format: [original_height, original_width, crop_top, crop_left, target_height, target_width]
    time_ids = torch.tensor([[height, width, 0, 0, height, width]], device=device, dtype=dtype)
    return time_ids


# Simple test/example
if __name__ == "__main__":
    print("Testing model inference module...")

    # Initialize models
    init_result = initialize_models(device="mps", torch_dtype="float16")
    print(f"Initialization result: {init_result}")

    # Test prompt encoding
    result = encode_prompt(
        prompt="a photograph of an astronaut riding a horse",
        negative_prompt="blurry, low quality"
    )
    print(f"Prompt embeds shape: {result['prompt_embeds'].shape}")
    print(f"Negative embeds shape: {result['negative_embeds'].shape}")
    print(f"Pooled embeds shape: {result['pooled_prompt_embeds'].shape}")

    # Test UNet forward (with random latents)
    import numpy as np
    latents = np.random.randn(1, 4, 128, 128).astype(np.float32)
    noise_pred = unet_forward_cfg(
        latents,
        timestep=999,
        prompt_embeds_np=result['prompt_embeds'],
        negative_embeds_np=result['negative_embeds'],
        pooled_embeds_np=result['pooled_prompt_embeds'],
        negative_pooled_embeds_np=result['negative_pooled_embeds'],
        guidance_scale=7.5
    )
    print(f"Noise prediction shape: {noise_pred.shape}")

    # Test VAE decode
    decoded = vae_decode(latents)
    print(f"Decoded image shape: {decoded.shape}")

    print("All tests passed!")
