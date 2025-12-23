#!/usr/bin/env python3
"""
Debug script to test where NaN values are appearing in the diffusion pipeline.
"""
import numpy as np
import torch
import model_inference

def check_for_nans(arr, name):
    """Check if array contains NaN or Inf values."""
    if isinstance(arr, torch.Tensor):
        arr = arr.cpu().numpy()

    has_nan = np.isnan(arr).any()
    has_inf = np.isinf(arr).any()

    if has_nan or has_inf:
        print(f"❌ {name}: NaN={has_nan}, Inf={has_inf}")
        print(f"   Shape: {arr.shape}, dtype: {arr.dtype}")
        print(f"   Min: {np.nanmin(arr)}, Max: {np.nanmax(arr)}, Mean: {np.nanmean(arr)}")
        return True
    else:
        print(f"✓ {name}: OK (min={arr.min():.4f}, max={arr.max():.4f}, mean={arr.mean():.4f})")
        return False

def main():
    print("=" * 60)
    print("NaN Debug Test")
    print("=" * 60)

    # Step 1: Initialize models
    print("\n1. Initializing models...")
    result = model_inference.initialize_models(device="mps", torch_dtype="float16")
    print(f"   Result: {result}")

    # Step 2: Encode prompt
    print("\n2. Encoding prompt...")
    prompt = "a photograph of an astronaut riding a horse"
    negative = "blurry, low quality"
    embeddings = model_inference.encode_prompt(prompt, negative, guidance_scale=7.5)

    check_for_nans(embeddings["prompt_embeds"], "prompt_embeds")
    check_for_nans(embeddings["negative_embeds"], "negative_embeds")
    check_for_nans(embeddings["pooled_prompt_embeds"], "pooled_prompt_embeds")
    check_for_nans(embeddings["negative_pooled_embeds"], "negative_pooled_embeds")

    # Step 3: Create initial latents (standard normal)
    print("\n3. Creating initial latents...")
    latent_h, latent_w = 128, 128  # For 1024x1024 image
    latents = np.random.randn(1, 4, latent_h, latent_w).astype(np.float32)
    check_for_nans(latents, "initial_latents")

    # Step 4: Test UNet forward pass
    print("\n4. Testing UNet forward (timestep=999)...")
    noise_pred = model_inference.unet_forward_cfg(
        latents,
        timestep=999,
        prompt_embeds_np=embeddings["prompt_embeds"],
        negative_embeds_np=embeddings["negative_embeds"],
        pooled_embeds_np=embeddings["pooled_prompt_embeds"],
        negative_pooled_embeds_np=embeddings["negative_pooled_embeds"],
        guidance_scale=7.5
    )
    has_nan = check_for_nans(noise_pred, "noise_pred (t=999)")

    if has_nan:
        print("\n⚠️  NaN detected in UNet output! This is the problem.")
        print("   Possible causes:")
        print("   - Model weights have NaN values")
        print("   - Input latents are out of expected range")
        print("   - Timestep value is invalid")
        print("   - float16 precision issues")
        return

    # Step 5: Simulate one denoising step (simplified)
    print("\n5. Simulating denoising step...")
    # Simple update: latents = latents - 0.01 * noise_pred
    latents_updated = latents - 0.01 * noise_pred
    check_for_nans(latents_updated, "latents_after_step")

    # Step 6: Test VAE decode
    print("\n6. Testing VAE decode...")
    decoded = model_inference.vae_decode(latents)
    has_nan = check_for_nans(decoded, "decoded_image")

    if has_nan:
        print("\n⚠️  NaN detected in VAE decode! This might be the problem.")
        print("   Possible causes:")
        print("   - Latents are not properly scaled for VAE")
        print("   - VAE model has issues with float16")
        return

    print("\n" + "=" * 60)
    print("✅ All checks passed! No NaN values detected.")
    print("=" * 60)

if __name__ == "__main__":
    main()
