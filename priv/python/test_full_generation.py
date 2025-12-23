#!/usr/bin/env python3
"""
Test full generation pipeline step by step to see where it breaks.
"""
import numpy as np
import torch
import model_inference

def main():
    print("=" * 70)
    print("Testing Full Generation Pipeline")
    print("=" * 70)

    # Initialize
    print("\n1. Initializing models...")
    model_inference.initialize_models(device="mps", torch_dtype="float16")

    # Encode prompt
    print("\n2. Encoding prompt...")
    prompt = "a red apple on a table"
    embeddings = model_inference.encode_prompt(prompt, "", guidance_scale=7.5)
    print(f"   ✓ Embeddings encoded")

    # Initialize latents
    print("\n3. Initializing latents (standard normal)...")
    latents = np.random.randn(1, 4, 128, 128).astype(np.float32)
    print(f"   Initial latents: min={latents.min():.4f}, max={latents.max():.4f}, mean={latents.mean():.4f}, std={latents.std():.4f}")

    # Simulate DDIM steps
    num_steps = 20
    timesteps = np.linspace(999, 0, num_steps, dtype=int)

    print(f"\n4. Running {num_steps} denoising steps...")
    for i, t in enumerate(timesteps):
        # Get noise prediction
        noise_pred = model_inference.unet_forward_cfg(
            latents,
            timestep=int(t),
            prompt_embeds_np=embeddings["prompt_embeds"],
            negative_embeds_np=embeddings["negative_embeds"],
            pooled_embeds_np=embeddings["pooled_prompt_embeds"],
            negative_pooled_embeds_np=embeddings["negative_pooled_embeds"],
            guidance_scale=7.5
        )

        # Simple DDIM step (this is a simplified version, Elixir should do proper DDIM)
        # For now just check if noise_pred is reasonable
        if i % 5 == 0:
            print(f"   Step {i:2d} (t={t:3d}): noise_pred min={noise_pred.min():.4f}, max={noise_pred.max():.4f}, mean={noise_pred.mean():.4f}")
            print(f"                 latents   min={latents.min():.4f}, max={latents.max():.4f}, mean={latents.mean():.4f}")

        # Very basic denoising step (NOT correct DDIM, just to see if things change)
        # Real DDIM math should be done in Elixir
        alpha_t = 1.0 - (t / 1000.0)
        latents = latents - 0.05 * noise_pred  # Simple update

    print(f"\n5. Final latents after denoising:")
    print(f"   min={latents.min():.4f}, max={latents.max():.4f}, mean={latents.mean():.4f}, std={latents.std():.4f}")

    # Decode
    print(f"\n6. Decoding to image...")
    image = model_inference.vae_decode(latents)
    print(f"   Decoded image: min={image.min():.4f}, max={image.max():.4f}, mean={image.mean():.4f}")
    print(f"   Shape: {image.shape}")

    # Check if image is just noise
    # A real image should have structure (not uniform distribution)
    image_flat = image.flatten()
    hist, _ = np.histogram(image_flat, bins=10, range=(-1, 1))
    print(f"\n7. Image histogram (should have peaks, not uniform):")
    print(f"   {hist}")

    print("\n" + "=" * 70)

if __name__ == "__main__":
    main()
