#!/usr/bin/env python3
"""
Standalone FLUX.1-schnell generator for benchmarking.

Outputs timestamps to stdout for detailed performance tracking.
Final output includes IMAGE_PATH and TOTAL_TIME_MS for parsing by Elixir.
"""
import argparse
import time
import torch
from diffusers import FluxPipeline
from PIL import Image

# Global start time for relative timestamps
t_global_start = None

def log(msg):
    """Print timestamped log message with elapsed time"""
    global t_global_start
    if t_global_start is None:
        t_global_start = time.time()

    elapsed = time.time() - t_global_start
    print(f"[{elapsed:.3f}s] {msg}", flush=True)

def progress_callback(pipe, step_index, timestep, callback_kwargs):
    """Callback for step-by-step progress reporting"""
    global t_global_start
    elapsed = time.time() - t_global_start
    total_steps = pipe.scheduler.config.num_train_timesteps if hasattr(pipe.scheduler.config, 'num_train_timesteps') else 4
    log(f"STEP {step_index + 1}/4 - timestep: {timestep:.4f} - elapsed: {elapsed:.3f}s")
    return callback_kwargs

def main():
    global t_global_start

    parser = argparse.ArgumentParser(description='Generate image with FLUX.1-schnell')
    parser.add_argument('--prompt', required=True, help='Text prompt')
    parser.add_argument('--seed', type=int, required=True, help='Random seed')
    parser.add_argument('--output', default='/tmp/flux_python_{seed}_{timestamp}.png', help='Output path')
    args = parser.parse_args()

    t_start = time.time()
    t_global_start = t_start  # Initialize global start time

    log("========================================")
    log("FLUX.1-schnell Standalone Generator START")
    log("========================================")
    log(f"Prompt: {args.prompt}")
    log(f"Seed: {args.seed}")
    log("")

    # Determine device
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    log(f"Device: {device}")
    log("")

    # Load pipeline
    log("EVENT: load_pipeline_start")
    t_load_start = time.time()

    pipe = FluxPipeline.from_pretrained(
        "black-forest-labs/FLUX.1-schnell",
        torch_dtype=torch.bfloat16
    )

    t_pretrained_end = time.time()
    log(f"EVENT: model_downloaded - time: {t_pretrained_end - t_load_start:.3f}s")

    if device == "mps":
        log("EVENT: cpu_offload_start")
        pipe.enable_model_cpu_offload()
    else:
        log(f"EVENT: moving_to_{device}")
        pipe = pipe.to(device)

    t_load_end = time.time()
    log(f"EVENT: load_pipeline_complete - total_time: {t_load_end - t_load_start:.3f}s")
    log("")

    # Generate image
    log("EVENT: generation_start")
    log("Encoding prompt...")
    t_gen_start = time.time()

    generator = torch.Generator(device="cpu").manual_seed(args.seed)

    log("EVENT: prompt_encoding_start")

    # Use callback_on_step_end for detailed progress
    image = pipe(
        prompt=args.prompt,
        num_inference_steps=4,
        guidance_scale=0.0,  # FLUX.1-schnell doesn't use guidance
        generator=generator,
        height=1024,
        width=1024,
        callback_on_step_end=progress_callback,
        callback_on_step_end_tensor_inputs=["latents"]
    ).images[0]

    t_gen_end = time.time()
    log(f"EVENT: generation_complete - total_time: {t_gen_end - t_gen_start:.3f}s")
    log("")

    # Save image
    output_path = args.output.format(
        seed=args.seed,
        timestamp=int(time.time())
    )

    log("EVENT: save_image_start")
    t_save_start = time.time()
    image.save(output_path)
    t_save_end = time.time()
    log(f"EVENT: save_image_complete - path: {output_path} - time: {t_save_end - t_save_start:.3f}s")
    log("")

    t_end = time.time()
    total_ms = int((t_end - t_start) * 1000)

    log("========================================")
    log(f"FLUX.1-schnell Generation COMPLETE")
    log(f"Total time: {total_ms}ms ({total_ms/1000:.3f}s)")
    log("========================================")

    # Output parseable results for Elixir
    print(f"IMAGE_PATH: {output_path}", flush=True)
    print(f"TOTAL_TIME_MS: {total_ms}", flush=True)

if __name__ == "__main__":
    main()
