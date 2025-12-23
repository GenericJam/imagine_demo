#!/usr/bin/env python3
"""
SDXL Stepped Generator - Pythonx Integration
Provides step-by-step image generation with shared memory for Nx
"""
import uuid
import torch
import numpy as np
from diffusers import StableDiffusionXLPipeline
from PIL import Image as PILImage

# Global state
pipeline = None
device = None
sessions = {}  # {session_id: session_state}


class Session:
    """Holds state for a single stepped generation"""
    def __init__(self, session_id, prompt, negative, steps, guidance, width, height, seed):
        self.session_id = session_id
        self.prompt = prompt
        self.negative = negative
        self.steps = steps
        self.guidance = guidance
        self.width = width
        self.height = height
        self.seed = seed

        # State that evolves
        self.latents = None
        self.prompt_embeds = None
        self.negative_embeds = None
        self.pooled_prompt_embeds = None
        self.negative_pooled_embeds = None
        self.timesteps = None
        self.current_step = 0


def init_pipeline():
    """Initialize SDXL pipeline once at module load"""
    global pipeline, device

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[stepped_generator] Loading SDXL on {device}...")

    pipeline = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16 if device == "mps" else torch.float32,
        variant="fp16"
    )
    pipeline = pipeline.to(device)

    print("[stepped_generator] SDXL loaded successfully")
    return {"device": device, "ready": True}


def init_generation(prompt, negative="", steps=20, guidance=7.5, width=1024, height=1024, seed=None):
    """
    Initialize a stepped generation session
    Returns: session_id (string)
    """
    global sessions, pipeline

    if pipeline is None:
        raise RuntimeError("Pipeline not initialized. Call init_pipeline() first.")

    session_id = str(uuid.uuid4())
    session = Session(session_id, prompt, negative, steps, guidance, width, height, seed)

    # Encode prompts (expensive, do once)
    (
        session.prompt_embeds,
        session.negative_embeds,
        session.pooled_prompt_embeds,
        session.negative_pooled_embeds
    ) = pipeline.encode_prompt(
        prompt=prompt,
        prompt_2=prompt,
        device=device,
        num_images_per_prompt=1,
        do_classifier_free_guidance=True,
        negative_prompt=negative if negative else None,
        negative_prompt_2=negative if negative else None
    )

    # Set up scheduler
    pipeline.scheduler.set_timesteps(steps, device=device)
    session.timesteps = pipeline.scheduler.timesteps

    # Create initial latents (noise)
    latent_channels = pipeline.unet.config.in_channels
    latent_height = height // pipeline.vae_scale_factor
    latent_width = width // pipeline.vae_scale_factor

    generator = None
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(int(seed))

    session.latents = torch.randn(
        (1, latent_channels, latent_height, latent_width),
        generator=generator,
        device=device,
        dtype=torch.float16 if device == "mps" else torch.float32
    )

    # Scale initial noise
    session.latents = session.latents * pipeline.scheduler.init_noise_sigma

    sessions[session_id] = session

    print(f"[stepped_generator] Initialized session {session_id}: {steps} steps, {width}x{height}")

    return session_id


def step_once(session_id):
    """
    Execute one denoising step
    Returns: (shape, dtype, numpy_array) for shared memory with Nx
    """
    global sessions, pipeline

    if session_id not in sessions:
        raise ValueError(f"Session {session_id} not found")

    session = sessions[session_id]

    if session.current_step >= session.steps:
        raise RuntimeError(f"Session {session_id} already completed ({session.steps} steps)")

    # Get current timestep
    t = session.timesteps[session.current_step]

    # Expand latents for classifier free guidance
    latent_model_input = torch.cat([session.latents] * 2)
    latent_model_input = pipeline.scheduler.scale_model_input(latent_model_input, t)

    # Prepare timestep
    timestep = t.expand(latent_model_input.shape[0])

    # Predict noise
    added_cond_kwargs = {
        "text_embeds": torch.cat([session.negative_pooled_embeds, session.pooled_prompt_embeds]),
        "time_ids": pipeline._get_add_time_ids(
            (session.height, session.width),
            (0, 0),  # crops_coords_top_left
            (session.height, session.width),  # target_size
            dtype=session.prompt_embeds.dtype,
            text_encoder_projection_dim=pipeline.text_encoder_2.config.projection_dim
        ).to(device)
    }

    noise_pred = pipeline.unet(
        latent_model_input,
        timestep,
        encoder_hidden_states=torch.cat([session.negative_embeds, session.prompt_embeds]),
        added_cond_kwargs=added_cond_kwargs,
        return_dict=False
    )[0]

    # Perform guidance
    noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
    noise_pred = noise_pred_uncond + session.guidance * (noise_pred_text - noise_pred_uncond)

    # Compute previous noisy sample
    session.latents = pipeline.scheduler.step(noise_pred, t, session.latents, return_dict=False)[0]

    session.current_step += 1

    # Decode latents to image
    image_array = decode_latents(session.latents)

    print(f"[stepped_generator] Session {session_id}: step {session.current_step}/{session.steps} complete")

    # Return as numpy array for shared memory
    return (image_array.shape, str(image_array.dtype), image_array)


def decode_latents(latents):
    """Decode latents to numpy image array"""
    global pipeline, device

    # Save original state
    original_device = next(pipeline.vae.parameters()).device
    original_dtype = next(pipeline.vae.parameters()).dtype

    # Decode on CPU with float32 (more stable)
    with torch.no_grad():
        scaled_latents = (latents / pipeline.vae.config.scaling_factor).cpu().float()
        pipeline.vae.to("cpu").to(torch.float32)
        image = pipeline.vae.decode(scaled_latents).sample
        image = (image / 2 + 0.5).clamp(0, 1)

        # Restore VAE state
        pipeline.vae.to(original_device).to(original_dtype)

        # Convert to numpy (H, W, C) format
        image_np = image.cpu().permute(0, 2, 3, 1).numpy()[0]
        image_np = (image_np * 255).astype('uint8')

    return image_np


def get_session_info(session_id):
    """Get information about a session"""
    if session_id not in sessions:
        raise ValueError(f"Session {session_id} not found")

    session = sessions[session_id]
    return {
        "session_id": session_id,
        "prompt": session.prompt,
        "steps": session.steps,
        "current_step": session.current_step,
        "complete": session.current_step >= session.steps,
        "width": session.width,
        "height": session.height
    }


def finalize(session_id):
    """Clean up a session"""
    if session_id in sessions:
        del sessions[session_id]
        print(f"[stepped_generator] Finalized session {session_id}")
        return True
    return False


def list_sessions():
    """List all active sessions"""
    return list(sessions.keys())


# Auto-initialize on module load
if pipeline is None:
    init_pipeline()
