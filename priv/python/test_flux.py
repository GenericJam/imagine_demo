#!/usr/bin/env python3
"""
Test script for FLUX inference implementation.

This script verifies that flux_inference.py can successfully:
1. Load FLUX.1-dev models (12B parameters)
2. Encode text prompts using CLIP + T5
3. Run transformer inference with Flow Matching
4. Decode latents to images
5. Generate anatomically accurate results (hands/fingers)

Usage:
    python test_flux.py
"""

import sys
import os
import numpy as np
import torch
from PIL import Image

# Add current directory to path for flux_inference import
sys.path.insert(0, os.path.dirname(__file__))

import flux_inference


def test_flux_generation():
    """Test FLUX.1-dev generation with anatomical accuracy prompt."""

    print("=" * 70)
    print("FLUX.1-dev Test - Anatomical Accuracy Validation")
    print("=" * 70)

    # Initialize FLUX models
    print("\n[1/5] Initializing FLUX.1-dev models...")
    print("       This will download ~30GB on first run...")

    init_result = flux_inference.initialize_models(
        model_id="black-forest-labs/FLUX.1-dev",
        device="mps",  # Use "cuda" for NVIDIA GPUs
        torch_dtype="bfloat16"
    )

    print(f"       ✓ Models loaded: {init_result['model_id']}")
    print(f"       ✓ Parameters: {init_result['parameters']}")
    print(f"       ✓ Device: {init_result['device']}")
    print(f"       ✓ Dtype: {init_result['dtype']}")

    # Test anatomical accuracy with hand prompt
    prompt = "imagine logo" 
    negative_prompt = ""
    guidance_scale = 3.5  # FLUX uses lower CFG than SDXL
    num_steps = 28  # FLUX.1-dev default

    print(f"\n[2/5] Encoding prompt...")
    print(f"       Prompt: '{prompt}'")
    print(f"       Guidance: {guidance_scale}")
    print(f"       Steps: {num_steps}")

    # For full generation, we'd use the pipeline directly
    # This tests the components are loaded correctly
    pipe = flux_inference._models["pipe"]

    print(f"\n[3/5] Running FLUX.1-dev pipeline...")
    print(f"       Resolution: 1024x1024")
    print(f"       This will take 1-3 minutes on Apple Silicon...")

    # Generate image using pipeline
    with torch.no_grad():
        output = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            guidance_scale=guidance_scale,
            num_inference_steps=num_steps,
            height=1024,
            width=1024,
            generator=torch.Generator(device="cpu").manual_seed(42)
        )

    image = output.images[0]

    print(f"       ✓ Generation complete!")

    # Save output
    output_path = "/tmp/flux_test_hand.png"
    image.save(output_path)

    print(f"\n[4/5] Saving result...")
    print(f"       ✓ Saved to: {output_path}")

    # Print image stats
    img_array = np.array(image)
    print(f"\n[5/5] Image Statistics:")
    print(f"       Shape: {img_array.shape}")
    print(f"       Dtype: {img_array.dtype}")
    print(f"       Min: {img_array.min()}, Max: {img_array.max()}")
    print(f"       Mean: {img_array.mean():.1f}")

    print("\n" + "=" * 70)
    print("✓ FLUX Test Complete!")
    print("=" * 70)
    print(f"\nInspect the generated image for anatomical accuracy:")
    print(f"  {output_path}")
    print(f"\nExpected: Photorealistic grey alien. Hands have three long fingers with one finger that also serves as a thumb, ")
    print(f"          standing in front of flying saucer like the one described by Bob Lazar.")
    print()


def test_flux_schnell():
    """Test FLUX.1-schnell (4-step fast model)."""

    print("\n" + "=" * 70)
    print("FLUX.1-schnell Test - Fast Generation (4 steps)")
    print("=" * 70)

    print("\n[1/3] Initializing FLUX.1-schnell...")

    init_result = flux_inference.initialize_models(
        model_id="black-forest-labs/FLUX.1-schnell",
        device="mps",
        torch_dtype="bfloat16"
    )

    print(f"       ✓ Models loaded: {init_result['model_id']}")

    pipe = flux_inference._models["pipe"]

    print(f"\n[2/3] Running 4-step generation...")
    print(f"       Prompt: 'a cat astronaut, digital art'")

    with torch.no_grad():
        output = pipe(
            prompt="a cat astronaut, digital art",
            num_inference_steps=4,  # Schnell optimized for 4 steps
            guidance_scale=0.0,  # Schnell doesn't use CFG
            height=1024,
            width=1024,
            generator=torch.Generator(device="cpu").manual_seed(42)
        )

    output_path = "flux_test_grey.png"
    output.images[0].save(output_path)

    print(f"\n[3/3] ✓ Saved to: {output_path}")
    print(f"       (Should be much faster than dev model)")
    print()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Test FLUX inference")
    parser.add_argument(
        "--model",
        choices=["dev", "schnell", "both"],
        default="dev",
        help="Which model to test (default: dev)"
    )

    args = parser.parse_args()

    try:
        if args.model in ["dev", "both"]:
            test_flux_generation()

        if args.model in ["schnell", "both"]:
            test_flux_schnell()

    except KeyboardInterrupt:
        print("\n\nTest interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Test failed with error:")
        print(f"   {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
