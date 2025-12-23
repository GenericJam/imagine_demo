#!/usr/bin/env python3
"""
SDXL Image Generator - Port Communication
Reads JSON commands from stdin, generates images, writes progress to stdout
"""
import sys
import json
import warnings
import torch
from diffusers import StableDiffusionXLPipeline, StableDiffusionXLImg2ImgPipeline
from pathlib import Path

warnings.filterwarnings("ignore", message=".*User provided device_type of 'cuda'.*")


def log(msg_type, data):
    """Send a JSON message to Elixir via stdout"""
    message = {"type": msg_type, "data": data}
    print(json.dumps(message), flush=True)


def init_pipeline():
    """Initialize SDXL pipelines once at startup"""
    try:
        log("info", "Detecting device...")
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        log("info", f"Using device: {device}")

        log("info", "Loading SDXL text2img model (this may take a while)...")
        txt2img_pipe = StableDiffusionXLPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            torch_dtype=torch.float16 if device == "mps" else torch.float32,
            variant="fp16"
        )
        txt2img_pipe = txt2img_pipe.to(device)

        log("info", "Loading SDXL img2img model (reusing components)...")
        # Reuse the same model components for img2img to save memory
        img2img_pipe = StableDiffusionXLImg2ImgPipeline(
            vae=txt2img_pipe.vae,
            text_encoder=txt2img_pipe.text_encoder,
            text_encoder_2=txt2img_pipe.text_encoder_2,
            tokenizer=txt2img_pipe.tokenizer,
            tokenizer_2=txt2img_pipe.tokenizer_2,
            unet=txt2img_pipe.unet,
            scheduler=txt2img_pipe.scheduler,
        )

        log("ready", {"device": device})
        return {"txt2img": txt2img_pipe, "img2img": img2img_pipe}
    except Exception as e:
        log("error", {"message": f"Failed to initialize: {str(e)}"})
        sys.exit(1)


def generate_images(pipelines, params):
    """Generate images with progress callbacks"""
    pipe = pipelines["txt2img"]
    try:
        prompt = params["prompt"]
        negative = params.get("negative", "")
        steps = params.get("steps", 20)
        guidance = params.get("guidance", 7.5)
        width = params.get("width", 1024)
        height = params.get("height", 1024)
        seed = params.get("seed")
        num_images = params.get("num_images", 1)
        interim_images = params.get("interim_images", 0)
        output_paths = params["output_paths"]
        interim_dir = params.get("interim_dir")

        interim_steps = set()
        if interim_images > 0 and interim_dir:
            interval = steps / interim_images
            for i in range(1, interim_images + 1):
                step_num = int(round(i * interval))
                interim_steps.add(step_num)
            log("info", f"Will capture interim images at steps: {sorted(interim_steps)}")

        generator = None
        if seed is not None:
            device = next(pipe.unet.parameters()).device
            generator = torch.Generator(device=device).manual_seed(int(seed))

        from PIL import Image as PILImage
        interim_canvases = {}

        def progress_callback(pipe_instance, step_index, timestep, callback_kwargs):
            nonlocal interim_canvases

            current = step_index + 1
            total = steps
            percent = int((current / total) * 100)

            log("progress", {
                "current": current,
                "total": total,
                "percent": percent
            })

            if current not in interim_steps:
                return callback_kwargs

            if not (interim_dir and interim_images > 0):
                return callback_kwargs

            try:
                latents = callback_kwargs.get('latents')

                if latents is not None:
                    original_device = next(pipe_instance.vae.parameters()).device
                    original_dtype = next(pipe_instance.vae.parameters()).dtype

                    import numpy as np
                    batch_size = latents.shape[0]

                    for img_idx in range(batch_size):
                        with torch.no_grad():
                            single_latent = latents[img_idx:img_idx+1]

                            scaled_latent = (single_latent / pipe_instance.vae.config.scaling_factor).cpu().float()
                            pipe_instance.vae.to("cpu").to(torch.float32)
                            image = pipe_instance.vae.decode(scaled_latent).sample
                            image = (image / 2 + 0.5).clamp(0, 1)

                            pipe_instance.vae.to(original_device).to(original_dtype)

                            image_np = image.cpu().permute(0, 2, 3, 1).numpy()[0]

                            has_nan = np.isnan(image_np).any()
                            has_inf = np.isinf(image_np).any()
                            std_val = image_np.std()

                            if not has_nan and not has_inf:
                                image_np = np.clip(image_np, 0, 1)
                                pil_image = PILImage.fromarray((image_np * 255).astype('uint8'))

                                if std_val > 0.01:
                                    interim_canvases[img_idx] = pil_image

                    for img_idx, canvas in interim_canvases.items():
                        interim_path = Path(interim_dir) / f"img{img_idx}_step_{current:03d}.png"
                        interim_path.parent.mkdir(parents=True, exist_ok=True)
                        canvas.save(interim_path)
                        log("interim", {"step": current, "path": str(interim_path), "image_idx": img_idx})

            except Exception as e:
                log("warning", {"message": f"Failed to save interim at step {current}: {str(e)}"})

            return callback_kwargs

        log("generating", {"num_images": num_images, "steps": steps})

        result = pipe(
            prompt=prompt,
            negative_prompt=negative if negative else None,
            num_inference_steps=steps,
            guidance_scale=guidance,
            width=width,
            height=height,
            num_images_per_prompt=num_images,
            generator=generator,
            callback_on_step_end=progress_callback,
            callback_on_step_end_tensor_inputs=["latents"] if interim_images > 0 else []
        )

        saved_paths = []
        for i, image in enumerate(result.images):
            output_path = Path(output_paths[i])
            output_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(output_path)
            saved_paths.append(str(output_path.absolute()))

        log("complete", {"paths": saved_paths})

    except Exception as e:
        log("error", {"message": f"Generation failed: {str(e)}"})

def generate_image_first_step(pipelines, params):
    """Generate image with progress callbacks"""
    pipe = pipelines["txt2img"]
    try:
        prompt = params["prompt"]
        negative = params.get("negative", "")
        steps = params.get("steps", 20)
        guidance = params.get("guidance", 7.5)
        width = params.get("width", 1024)
        height = params.get("height", 1024)
        seed = params.get("seed")
        num_images = params.get("num_images", 1)
        interim_images = params.get("interim_images", 0)
        output_paths = params["output_paths"]

        generator = None
        if seed is not None:
            device = next(pipe.unet.parameters()).device
            generator = torch.Generator(device=device).manual_seed(int(seed))
        
        result = pipe(
            prompt=prompt,
            negative_prompt=negative if negative else None,
            num_inference_steps=1,
            guidance_scale=guidance,
            width=width,
            height=height,
            num_images_per_prompt=num_images,
            generator=generator
        )

        saved_paths = []
        for i, image in enumerate(result.images):
            output_path = Path(output_paths[i])
            output_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(output_path)
            saved_paths.append(str(output_path.absolute()))

        log("complete", {"paths": saved_paths})

    except Exception as e:
        log("error", {"message": f"Generation failed: {str(e)}"})


def generate_img2img(pipelines, params):
    """Generate images using img2img with progress callbacks"""
    pipe = pipelines["img2img"]
    try:
        from PIL import Image as PILImage

        prompt = params["prompt"]
        init_image_path = params["init_image"]
        denoising_strength = params.get("denoising_strength", 0.75)
        negative = params.get("negative", "")
        steps = params.get("steps", 20)
        guidance = params.get("guidance", 7.5)
        width = params.get("width", 1024)
        height = params.get("height", 1024)
        seed = params.get("seed")
        num_images = params.get("num_images", 1)
        interim_images = params.get("interim_images", 0)
        output_paths = params["output_paths"]
        interim_dir = params.get("interim_dir")

        # Load and resize init image
        init_image = PILImage.open(init_image_path).convert("RGB")
        init_image = init_image.resize((width, height))

        # Calculate interim steps
        interim_steps = set()
        if interim_images > 0 and interim_dir:
            interval = steps / interim_images
            for i in range(1, interim_images + 1):
                step_num = int(round(i * interval))
                interim_steps.add(step_num)
            log("info", f"Will capture interim images at steps: {sorted(interim_steps)}")

        # Set up generator
        generator = None
        if seed is not None:
            device = next(pipe.unet.parameters()).device
            generator = torch.Generator(device=device).manual_seed(int(seed))

        # Persistent canvas for interim images
        interim_canvases = {}

        # Progress callback (reuse from generate_images)
        def progress_callback(pipe_instance, step_index, timestep, callback_kwargs):
            nonlocal interim_canvases

            current = step_index + 1
            total = steps
            percent = int((current / total) * 100)

            log("progress", {
                "current": current,
                "total": total,
                "percent": percent
            })

            if current not in interim_steps:
                return callback_kwargs

            if not (interim_dir and interim_images > 0):
                return callback_kwargs

            try:
                latents = callback_kwargs.get('latents')

                if latents is not None:
                    original_device = next(pipe_instance.vae.parameters()).device
                    original_dtype = next(pipe_instance.vae.parameters()).dtype

                    import numpy as np
                    batch_size = latents.shape[0]

                    for img_idx in range(batch_size):
                        with torch.no_grad():
                            single_latent = latents[img_idx:img_idx+1]

                            scaled_latent = (single_latent / pipe_instance.vae.config.scaling_factor).cpu().float()
                            pipe_instance.vae.to("cpu").to(torch.float32)
                            image = pipe_instance.vae.decode(scaled_latent).sample
                            image = (image / 2 + 0.5).clamp(0, 1)

                            pipe_instance.vae.to(original_device).to(original_dtype)

                            image_np = image.cpu().permute(0, 2, 3, 1).numpy()[0]

                            has_nan = np.isnan(image_np).any()
                            has_inf = np.isinf(image_np).any()
                            std_val = image_np.std()

                            if not has_nan and not has_inf:
                                image_np = np.clip(image_np, 0, 1)
                                pil_image = PILImage.fromarray((image_np * 255).astype('uint8'))

                                if std_val > 0.01:
                                    interim_canvases[img_idx] = pil_image

                    for img_idx, canvas in interim_canvases.items():
                        interim_path = Path(interim_dir) / f"img{img_idx}_step_{current:03d}.png"
                        interim_path.parent.mkdir(parents=True, exist_ok=True)
                        canvas.save(interim_path)
                        log("interim", {"step": current, "path": str(interim_path), "image_idx": img_idx})

            except Exception as e:
                log("warning", {"message": f"Failed to save interim at step {current}: {str(e)}"})

            return callback_kwargs

        log("generating", {"num_images": num_images, "steps": steps, "mode": "img2img"})

        # Run img2img pipeline
        result = pipe(
            prompt=prompt,
            image=init_image,
            strength=denoising_strength,
            negative_prompt=negative if negative else None,
            num_inference_steps=steps,
            guidance_scale=guidance,
            num_images_per_prompt=num_images,
            generator=generator,
            callback_on_step_end=progress_callback,
            callback_on_step_end_tensor_inputs=["latents"] if interim_images > 0 else []
        )

        # Save final images
        saved_paths = []
        for i, image in enumerate(result.images):
            output_path = Path(output_paths[i])
            output_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(output_path)
            saved_paths.append(str(output_path.absolute()))

        log("complete", {"paths": saved_paths})

    except Exception as e:
        log("error", {"message": f"img2img generation failed: {str(e)}"})


def main():
    """Main loop - initialize once, then process commands from stdin"""
    pipelines = init_pipeline()

    for line in sys.stdin:
        try:
            command = json.loads(line.strip())
            cmd_type = command.get("command")

            if cmd_type == "generate":
                generate_images(pipelines, command["params"])
            elif cmd_type == "img2img":
                generate_img2img(pipelines, command["params"])
            elif cmd_type == "shutdown":
                log("shutdown", {})
                break
            else:
                log("error", {"message": f"Unknown command: {cmd_type}"})

        except json.JSONDecodeError as e:
            log("error", {"message": f"Invalid JSON: {str(e)}"})
        except Exception as e:
            log("error", {"message": f"Command failed: {str(e)}"})


if __name__ == "__main__":
    main()
