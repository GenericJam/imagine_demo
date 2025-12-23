#!/usr/bin/env python3
"""
Test if VAE decoding works with float32 instead of float16.
"""
import numpy as np
import model_inference

def test_dtypes():
    print("=" * 60)
    print("Testing VAE with different dtypes...")
    print("=" * 60)

    # Test with float32
    print("\n1. Testing with float32...")
    model_inference.initialize_models(device="mps", torch_dtype="float32")

    zero_latents = np.zeros((1, 4, 128, 128), dtype=np.float32)

    try:
        decoded = model_inference.vae_decode(zero_latents)
        has_nan = np.isnan(decoded).any()
        print(f"   Result: {'❌ NaN!' if has_nan else '✅ OK'}")
        if not has_nan:
            print(f"   Shape: {decoded.shape}")
            print(f"   Stats: min={decoded.min():.4f}, max={decoded.max():.4f}, mean={decoded.mean():.4f}")
    except Exception as e:
        print(f"   ❌ Error: {e}")

if __name__ == "__main__":
    test_dtypes()
