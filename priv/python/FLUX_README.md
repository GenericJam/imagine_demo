# FLUX.1 Integration

This directory contains Python wrappers for FLUX.1 models - Black Forest Labs' state-of-the-art 12B parameter text-to-image models.

## Files

- **flux_inference.py**: Python module for FLUX model inference
  - Loads FLUX.1-dev or FLUX.1-schnell models
  - Provides functions for prompt encoding, transformer forward pass, VAE encode/decode
  - Uses same JSON-RPC protocol as `model_inference.py` (SDXL)

- **test_flux.py**: Test script to verify FLUX implementation
  - Tests anatomical accuracy (hands/fingers)
  - Compares FLUX.1-dev (28 steps) vs FLUX.1-schnell (4 steps)

## FLUX Variants

| Model | Parameters | Steps | Speed | Quality | License |
|-------|-----------|-------|-------|---------|---------|
| FLUX.1-dev | 12B | 28 | Slow | Excellent | Apache 2.0 |
| FLUX.1-schnell | 12B | 4 | Fast | Good | Apache 2.0 |
| FLUX.1-pro | 12B | Variable | Fast | Best | Commercial |

## Usage

### Test FLUX Installation

```bash
cd priv/python
python test_flux.py --model dev
```

This will:
1. Download ~30GB of models (first run only)
2. Generate a test image with anatomical accuracy prompt
3. Save result to `/tmp/flux_test_hand.png`

### Expected Performance

**Apple Silicon (M1/M2/M3):**
- FLUX.1-dev: ~2-3 minutes for 1024x1024 @ 28 steps
- FLUX.1-schnell: ~30-45 seconds for 1024x1024 @ 4 steps
- VRAM: ~16GB peak (uses CPU offloading)

**NVIDIA GPU (24GB VRAM):**
- FLUX.1-dev: ~1 minute for 1024x1024 @ 28 steps
- FLUX.1-schnell: ~15 seconds for 1024x1024 @ 4 steps

## Technical Details

### Architecture Differences from SDXL

| Component | SDXL | FLUX.1 |
|-----------|------|--------|
| **Model Type** | Diffusion UNet (2.6B) | Rectified Flow Transformer (12B) |
| **Text Encoders** | Dual CLIP (OpenAI + OpenCLIP) | CLIP + T5-XXL |
| **Timesteps** | 1000 → 0 (discrete) | 1.0 → 0.0 (continuous) |
| **Scheduler** | DDIM, Euler, DPM++ | Flow Matching Euler |
| **Guidance Scale** | 7-9 typical | 3-4 typical |
| **VAE** | SDXL VAE | FLUX VAE (16ch latents) |

### Flow Matching vs Diffusion

**Diffusion (SDXL):**
```
x_t = sqrt(alpha_t) * x_0 + sqrt(1 - alpha_t) * noise
Complex alpha/beta schedules, variance predictions
```

**Flow Matching (FLUX):**
```
x_t = (1 - t) * x_0 + t * noise
Simpler interpolation, velocity predictions
```

Flow matching is mathematically simpler and often produces better results.

### Elixir Integration

The Elixir side uses:
- `Genericjam.Diffusion.Schedulers.FluxEuler` - Pure Nx implementation of Flow Matching Euler scheduler
- Same GenServer/Port communication as SDXL
- Compatible with existing stepped generation architecture

## Quality Improvements

FLUX.1 significantly improves over SDXL in:

✅ **Anatomical Accuracy** - Hands, fingers, facial features are anatomically correct
✅ **Prompt Adherence** - Better understanding of complex prompts
✅ **Text in Images** - Can render readable text (FLUX.1-pro)
✅ **Fine Details** - Superior texture and detail quality
✅ **Realism** - More photorealistic results

## Testing Anatomical Accuracy

The test script uses a hand prompt specifically to validate FLUX's anatomical improvements:

```python
prompt = "a photograph of a woman's hand holding a red apple, photorealistic, detailed fingers"
```

**Expected:** 5 properly formed fingers without deformities
**SDXL typically:** Extra fingers, merged fingers, incorrect anatomy
**FLUX.1:** Anatomically correct hands in most cases

## Next Steps

1. ✅ Test `flux_inference.py` loads models correctly
2. ✅ Verify FluxEuler scheduler math
3. ⬜ Create `Generation.FLUX` module or update existing
4. ⬜ Generate first FLUX image via Elixir
5. ⬜ Add FLUX to SteppedServiceV2
6. ⬜ Create UI dropdown for model selection

## References

- [FLUX.1 on HuggingFace](https://huggingface.co/black-forest-labs/FLUX.1-dev)
- [Flow Matching Paper](https://arxiv.org/abs/2210.02747)
- [Diffusers FLUX Scheduler](https://github.com/huggingface/diffusers/blob/main/src/diffusers/schedulers/scheduling_flow_match_euler_discrete.py)
