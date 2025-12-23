#!/usr/bin/env python3
"""
FLUX Stepped Generator - Pythonx Integration
Provides step-by-step FLUX image generation with shared memory for Nx

This module uses the FLUX.1-schnell model (4-step) for fast generation.
All timestamps are printed to stdout for benchmarking.
"""
import time
import uuid
import torch
import numpy as np
from diffusers import FluxPipeline
from PIL import Image as PILImage

# Global state
pipeline = None
device = None
sessions = {}  # {session_id: session_state}


class Session:
    """Holds state for a single stepped FLUX generation"""
    def __init__(self, session_id, prompt, steps, guidance, width, height, seed):
        self.session_id = session_id
        self.prompt = prompt
        self.steps = steps
        self.guidance = guidance
        self.width = width
        self.height = height
        self.seed = seed

        # State that evolves
        self.latents = None
        self.prompt_embeds = None
        self.pooled_prompt_embeds = None
        self.timesteps = None
        self.current_step = 0


def init_pipeline():
    """Initialize FLUX pipeline once at module load"""
    global pipeline, device

    t_start = time.time()
    print(f"[{time.time():.3f}] [flux_stepped_generator] Starting pipeline initialization...")

    # Determine device
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    print(f"[{time.time():.3f}] [flux_stepped_generator] Loading FLUX.1-schnell on {device}...")
    print(f"[{time.time():.3f}] [flux_stepped_generator] This may take 2-5 minutes on first run...")

    # Load FLUX.1-schnell (4-step, fastest)
    pipeline = FluxPipeline.from_pretrained(
        "black-forest-labs/FLUX.1-schnell",
        torch_dtype=torch.bfloat16
    )

    # Enable CPU offload for better VRAM management
    if device == "mps":
        print(f"[{time.time():.3f}] [flux_stepped_generator] Enabling CPU offload for MPS...")
        pipeline.enable_model_cpu_offload()
    else:
        pipeline = pipeline.to(device)

    # Set to eval mode
    pipeline.vae.eval()
    pipeline.transformer.eval()
    pipeline.text_encoder.eval()
    pipeline.text_encoder_2.eval()

    t_end = time.time()
    elapsed = t_end - t_start
    print(f"[{time.time():.3f}] [flux_stepped_generator] FLUX loaded successfully in {elapsed:.2f}s")

    return {"device": device, "ready": True, "load_time_seconds": elapsed}


def init_generation(prompt, steps=4, guidance=0.0, width=1024, height=1024, seed=None):
    """
    Initialize a stepped generation session

    Args:
        prompt: Text description
        steps: Number of denoising steps (FLUX.1-schnell works best with 4)
        guidance: Guidance scale (FLUX.1-schnell uses 0.0, dev uses 3.5)
        width: Image width (default: 1024)
        height: Image height (default: 1024)
        seed: Random seed (optional)

    Returns:
        session_id (string)
    """
    global sessions, pipeline

    t_start = time.time()
    print(f"[{time.time():.3f}] [flux_stepped_generator] init_generation START")

    if pipeline is None:
        raise RuntimeError("Pipeline not initialized. Call init_pipeline() first.")

    session_id = str(uuid.uuid4())
    session = Session(session_id, prompt, steps, guidance, width, height, seed)

    print(f"[{time.time():.3f}] [flux_stepped_generator] Session {session_id}: {steps} steps, {width}x{height}, seed={seed}")
    print(f"[{time.time():.3f}] [flux_stepped_generator] Prompt: {prompt}")

    # Encode prompts (expensive, do once)
    t_encode_start = time.time()
    print(f"[{time.time():.3f}] [flux_stepped_generator] Encoding prompt...")

    (
        session.prompt_embeds,
        session.pooled_prompt_embeds,
        _,  # text_ids
    ) = pipeline.encode_prompt(
        prompt=prompt,
        prompt_2=None,
        device=device,
        num_images_per_prompt=1,
        prompt_embeds=None,
        pooled_prompt_embeds=None,
        max_sequence_length=256,
    )

    t_encode_end = time.time()
    encode_elapsed = t_encode_end - t_encode_start
    print(f"[{time.time():.3f}] [flux_stepped_generator] Prompt encoded in {encode_elapsed:.2f}s")

    # Set up scheduler
    print(f"[{time.time():.3f}] [flux_stepped_generator] Setting up scheduler for {steps} timesteps...")
    pipeline.scheduler.set_timesteps(steps, device=device)
    session.timesteps = pipeline.scheduler.timesteps

    # Create initial latents (noise)
    latent_channels = pipeline.transformer.config.in_channels // 4  # FLUX packs latents
    latent_height = height // pipeline.vae_scale_factor // 2  # FLUX uses 2x2 packing
    latent_width = width // pipeline.vae_scale_factor // 2

    print(f"[{time.time():.3f}] [flux_stepped_generator] Generating initial latents: {latent_channels}x{latent_height}x{latent_width}")

    generator = None
    if seed is not None:
        generator = torch.Generator(device="cpu").manual_seed(int(seed))  # CPU generator for consistency

    session.latents = torch.randn(
        (1, latent_channels, latent_height, latent_width),
        generator=generator,
        device="cpu",  # Generate on CPU for seed consistency
        dtype=torch.float32
    ).to(device=device, dtype=torch.bfloat16)

    sessions[session_id] = session

    t_end = time.time()
    total_elapsed = t_end - t_start
    print(f"[{time.time():.3f}] [flux_stepped_generator] init_generation COMPLETE in {total_elapsed:.2f}s")

    return session_id


def step_once(session_id):
    """
    Execute one denoising step for FLUX

    Returns:
        (shape, dtype, numpy_array) for shared memory with Nx
    """
    global sessions, pipeline

    step_start = time.time()

    if session_id not in sessions:
        raise ValueError(f"Session {session_id} not found")

    session = sessions[session_id]

    if session.current_step >= session.steps:
        raise RuntimeError(f"Session {session_id} already completed ({session.steps} steps)")

    current_step_num = session.current_step + 1
    print(f"[{time.time():.3f}] [flux_stepped_generator] Session {session_id}: STEP {current_step_num}/{session.steps} START")

    # Get current timestep
    t = session.timesteps[session.current_step]
    print(f"[{time.time():.3f}] [flux_stepped_generator] Timestep: {float(t):.4f}")

    # Pack latents for transformer (FLUX uses 2x2 packing)
    t_pack_start = time.time()
    latent_image_ids = pipeline._prepare_latent_image_ids(
        session.latents.shape[0],
        session.latents.shape[2],
        session.latents.shape[3],
        device,
        torch.bfloat16
    )

    # Predict noise using transformer
    t_transformer_start = time.time()
    print(f"[{time.time():.3f}] [flux_stepped_generator] Running transformer forward...")

    with torch.no_grad():
        noise_pred = pipeline.transformer(
            hidden_states=session.latents,
            timestep=t / 1000.0,  # Normalize timestep
            guidance=torch.tensor([session.guidance], device=device),
            pooled_projections=session.pooled_prompt_embeds,
            encoder_hidden_states=session.prompt_embeds,
            txt_ids=pipeline._get_t5_prompt_embeds(
                session.prompt,
                num_images_per_prompt=1,
                device=device,
            )[2],
            img_ids=latent_image_ids,
            joint_attention_kwargs=None,
            return_dict=False,
        )[0]

    t_transformer_end = time.time()
    transformer_elapsed = t_transformer_end - t_transformer_start
    print(f"[{time.time():.3f}] [flux_stepped_generator] Transformer complete in {transformer_elapsed:.2f}s")

    # Apply scheduler step
    t_scheduler_start = time.time()
    print(f"[{time.time():.3f}] [flux_stepped_generator] Applying scheduler step...")

    session.latents = pipeline.scheduler.step(
        noise_pred,
        t,
        session.latents,
        return_dict=False
    )[0]

    t_scheduler_end = time.time()
    scheduler_elapsed = t_scheduler_end - t_scheduler_start
    print(f"[{time.time():.3f}] [flux_stepped_generator] Scheduler step complete in {scheduler_elapsed:.3f}s")

    session.current_step += 1

    # Decode latents to image (for preview)
    t_decode_start = time.time()
    print(f"[{time.time():.3f}] [flux_stepped_generator] Decoding latents to image...")

    image_array = decode_latents(session.latents)

    t_decode_end = time.time()
    decode_elapsed = t_decode_end - t_decode_start
    print(f"[{time.time():.3f}] [flux_stepped_generator] Decode complete in {decode_elapsed:.2f}s")

    step_end = time.time()
    step_total = step_end - step_start
    print(f"[{time.time():.3f}] [flux_stepped_generator] Session {session_id}: STEP {current_step_num}/{session.steps} COMPLETE in {step_total:.2f}s")

    # Return as numpy array for shared memory
    return (image_array.shape, str(image_array.dtype), image_array)


def decode_latents(latents):
    """Decode FLUX latents to numpy image array"""
    global pipeline

    with torch.no_grad():
        # Unpack latents (reverse of 2x2 packing)
        latents = pipeline._unpack_latents(
            latents,
            height=latents.shape[2] * 2 * pipeline.vae_scale_factor,
            width=latents.shape[3] * 2 * pipeline.vae_scale_factor,
            vae_scale_factor=pipeline.vae_scale_factor
        )

        # Decode
        latents = latents.to(torch.float32) / pipeline.vae.config.scaling_factor
        image = pipeline.vae.decode(latents, return_dict=False)[0]

        # Convert to [0, 1] range
        image = (image / 2 + 0.5).clamp(0, 1)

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
        print(f"[{time.time():.3f}] [flux_stepped_generator] Finalized session {session_id}")
        return True
    return False


def list_sessions():
    """List all active sessions"""
    return list(sessions.keys())


# Auto-initialize on module load
if pipeline is None:
    init_pipeline()
