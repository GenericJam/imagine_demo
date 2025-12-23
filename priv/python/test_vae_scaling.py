#!/usr/bin/env python3
"""
Test VAE decoding with proper scaling.

The issue: random latents need to be scaled properly for VAE.
"""
import numpy as np
import torch
import model_inference

def test_vae_scaling():
    print("Testing VAE scaling...")

    # Initialize models
    model_inference.initialize_models(device="mps", torch_dtype="float16")

    # Test 1: Random latents (what we're currently doing)
    print("\n1. Testing with random latents (current approach)...")
    random_latents = np.random.randn(1, 4, 128, 128).astype(np.float32)
    print(f"   Latent stats: min={random_latents.min():.4f}, max={random_latents.max():.4f}, mean={random_latents.mean():.4f}, std={random_latents.std():.4f}")

    try:
        decoded = model_inference.vae_decode(random_latents)
        has_nan = np.isnan(decoded).any()
        print(f"   Result: {'NaN!' if has_nan else 'OK'}")
        if not has_nan:
            print(f"   Decoded stats: min={decoded.min():.4f}, max={decoded.max():.4f}")
    except Exception as e:
        print(f"   Error: {e}")

    # Test 2: Properly scaled latents for VAE
    # VAE expects latents in a specific range. Let's try scaling down significantly.
    print("\n2. Testing with scaled latents (scaled by 0.1)...")
    scaled_latents = random_latents * 0.1
    print(f"   Latent stats: min={scaled_latents.min():.4f}, max={scaled_latents.max():.4f}, mean={scaled_latents.mean():.4f}, std={scaled_latents.std():.4f}")

    try:
        decoded = model_inference.vae_decode(scaled_latents)
        has_nan = np.isnan(decoded).any()
        print(f"   Result: {'NaN!' if has_nan else 'OK'}")
        if not has_nan:
            print(f"   Decoded stats: min={decoded.min():.4f}, max={decoded.max():.4f}")
    except Exception as e:
        print(f"   Error: {e}")

    # Test 3: Very small latents
    print("\n3. Testing with tiny latents (scaled by 0.01)...")
    tiny_latents = random_latents * 0.01
    print(f"   Latent stats: min={tiny_latents.min():.4f}, max={tiny_latents.max():.4f}, mean={tiny_latents.mean():.4f}, std={tiny_latents.std():.4f}")

    try:
        decoded = model_inference.vae_decode(tiny_latents)
        has_nan = np.isnan(decoded).any()
        print(f"   Result: {'NaN!' if has_nan else 'OK'}")
        if not has_nan:
            print(f"   Decoded stats: min={decoded.min():.4f}, max={decoded.max():.4f}")
    except Exception as e:
        print(f"   Error: {e}")

    # Test 4: Zero latents (should produce grey image)
    print("\n4. Testing with zero latents...")
    zero_latents = np.zeros((1, 4, 128, 128), dtype=np.float32)

    try:
        decoded = model_inference.vae_decode(zero_latents)
        has_nan = np.isnan(decoded).any()
        print(f"   Result: {'NaN!' if has_nan else 'OK'}")
        if not has_nan:
            print(f"   Decoded stats: min={decoded.min():.4f}, max={decoded.max():.4f}")
    except Exception as e:
        print(f"   Error: {e}")

if __name__ == "__main__":
    test_vae_scaling()
