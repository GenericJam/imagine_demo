#!/usr/bin/env python3
"""
Port-based interface for model inference.

This script communicates with Elixir via JSON over stdin/stdout.
It loads the models once and keeps them in memory, responding to inference requests.

Protocol:
- Length-prefixed binary protocol: [4-byte length] + [JSON bytes]
- Each command and response is prefixed with its length in bytes (big-endian)
- Commands:
  - {"cmd": "init", "device": "mps", "dtype": "float16"}
  - {"cmd": "encode_prompt", "prompt": "...", "negative_prompt": "...", "guidance_scale": 7.5}
  - {"cmd": "unet_forward_cfg", "latents": [...], "timestep": 999, ...}
  - {"cmd": "vae_decode", "latents": [...]}
  - {"cmd": "vae_encode", "image": [...]}
"""

import sys
import json
import numpy as np
import model_inference


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles NaN and Infinity values."""
    def encode(self, o):
        if isinstance(o, float):
            if np.isnan(o) or np.isinf(o):
                return "null"
        return super().encode(o)
    
    def iterencode(self, o, _one_shot=False):
        """Iterencode with NaN/Infinity handling."""
        for chunk in super().iterencode(o, _one_shot):
            yield chunk


def sanitize_for_json(obj):
    """Recursively replace NaN and Infinity with null."""
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize_for_json(item) for item in obj]
    elif isinstance(obj, float):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return obj
    elif isinstance(obj, np.ndarray):
        return sanitize_for_json(obj.tolist())
    else:
        return obj


def encode_numpy(arr):
    """Convert numpy array to JSON-serializable format."""
    return {
        "data": arr.flatten().tolist(),
        "shape": list(arr.shape),
        "dtype": str(arr.dtype)
    }


def decode_numpy(obj):
    """Reconstruct numpy array from JSON format."""
    dtype = np.dtype(obj["dtype"])
    arr = np.array(obj["data"], dtype=dtype)
    return arr.reshape(obj["shape"])


def handle_command(cmd_obj):
    """Handle a single command and return response."""
    cmd = cmd_obj.get("cmd")
    request_id = cmd_obj.get("request_id")

    try:
        if cmd == "init":
            device = cmd_obj.get("device", "mps")
            dtype = cmd_obj.get("dtype", "float16")
            result = model_inference.initialize_models(device=device, torch_dtype=dtype)
            return {"status": "ok", "result": result, "request_id": request_id}

        elif cmd == "encode_prompt":
            prompt = cmd_obj.get("prompt", "")
            negative = cmd_obj.get("negative_prompt", "")
            guidance = cmd_obj.get("guidance_scale", 7.5)

            result = model_inference.encode_prompt(prompt, negative, guidance)

            # Convert numpy arrays to JSON-serializable format
            return {
                "status": "ok",
                "result": {
                    "prompt_embeds": encode_numpy(result["prompt_embeds"]),
                    "negative_embeds": encode_numpy(result["negative_embeds"]),
                    "pooled_prompt_embeds": encode_numpy(result["pooled_prompt_embeds"]),
                    "negative_pooled_embeds": encode_numpy(result["negative_pooled_embeds"])
                },
                "request_id": request_id
            }

        elif cmd == "unet_forward_cfg":
            latents = decode_numpy(cmd_obj["latents"])
            timestep = cmd_obj["timestep"]
            prompt_embeds = decode_numpy(cmd_obj["prompt_embeds"])
            negative_embeds = decode_numpy(cmd_obj["negative_embeds"])
            pooled_embeds = decode_numpy(cmd_obj["pooled_embeds"])
            negative_pooled_embeds = decode_numpy(cmd_obj["negative_pooled_embeds"])
            guidance_scale = cmd_obj.get("guidance_scale", 7.5)

            noise_pred = model_inference.unet_forward_cfg(
                latents,
                timestep,
                prompt_embeds,
                negative_embeds,
                pooled_embeds,
                negative_pooled_embeds,
                guidance_scale
            )

            return {
                "status": "ok",
                "result": encode_numpy(noise_pred),
                "request_id": request_id
            }

        elif cmd == "vae_decode":
            latents = decode_numpy(cmd_obj["latents"])
            image = model_inference.vae_decode(latents)
            return {
                "status": "ok",
                "result": encode_numpy(image),
                "request_id": request_id
            }

        elif cmd == "vae_encode":
            image = decode_numpy(cmd_obj["image"])
            latents = model_inference.vae_encode(image)
            return {
                "status": "ok",
                "result": encode_numpy(latents),
                "request_id": request_id
            }

        else:
            return {"status": "error", "error": f"Unknown command: {cmd}", "request_id": request_id}

    except Exception as e:
        import traceback
        return {
            "status": "error",
            "error": str(e),
            "traceback": traceback.format_exc(),
            "request_id": request_id
        }


def send_message(msg_obj):
    """Send a message using length-prefixed protocol."""
    # Sanitize NaN/Infinity before JSON encoding
    clean_obj = sanitize_for_json(msg_obj)
    json_str = json.dumps(clean_obj)
    msg_bytes = json_str.encode('utf-8')
    msg_length = len(msg_bytes)
    
    # Send: [4-byte length (big-endian)] + [message bytes]
    sys.stdout.buffer.write(msg_length.to_bytes(4, byteorder='big'))
    sys.stdout.buffer.write(msg_bytes)
    sys.stdout.buffer.flush()


def read_message():
    """Read a message using length-prefixed protocol."""
    # Read 4-byte length prefix
    length_bytes = sys.stdin.buffer.read(4)
    if not length_bytes or len(length_bytes) < 4:
        return None
    
    msg_length = int.from_bytes(length_bytes, byteorder='big')
    if msg_length <= 0 or msg_length > 100 * 1024 * 1024:  # Max 100MB per message
        raise ValueError(f"Invalid message length: {msg_length}")
    
    # Read the message bytes
    msg_bytes = sys.stdin.buffer.read(msg_length)
    if len(msg_bytes) < msg_length:
        raise ValueError("Incomplete message received")
    
    return json.loads(msg_bytes.decode('utf-8'))


def main():
    """Main loop: read length-prefixed JSON commands from stdin, write responses to stdout."""
    print("Inference port ready", file=sys.stderr)

    while True:
        try:
            cmd_obj = read_message()
            if cmd_obj is None:
                break  # EOF
            
            response = handle_command(cmd_obj)
            send_message(response)
        except json.JSONDecodeError as e:
            error_response = {"status": "error", "error": f"Invalid JSON: {e}"}
            send_message(error_response)
        except Exception as e:
            import traceback
            error_response = {
                "status": "error",
                "error": str(e),
                "traceback": traceback.format_exc()
            }
            send_message(error_response)


if __name__ == "__main__":
    main()
