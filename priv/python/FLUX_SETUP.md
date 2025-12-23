# FLUX.1 Setup Instructions

## HuggingFace Authentication Required

FLUX.1-dev is a **gated model** and requires HuggingFace authentication.

### Step 1: Get HuggingFace Access Token

1. Create account at https://huggingface.co/join
2. Go to https://huggingface.co/settings/tokens
3. Click "New token"
4. Name it "FLUX-access" (or whatever you like)
5. Select "Read" permission
6. Copy the token (starts with `hf_...`)

### Step 2: Accept FLUX.1-dev License

1. Go to https://huggingface.co/black-forest-labs/FLUX.1-dev
2. Click "Agree and access repository"
3. Accept the Apache 2.0 license terms

### Step 3: Login via CLI

```bash
cd /Users/kevin/code/genericjam/priv/python
source venv/bin/activate
pip install huggingface-hub --upgrade
huggingface-cli login
# Paste your token when prompted
```

### Step 4: Test Installation

```bash
# Test with FLUX.1-dev (requires auth)
python test_flux.py --model dev

# OR test with FLUX.1-schnell (no auth required)
python test_flux.py --model schnell
```

## Alternative: Use FLUX.1-schnell (No Auth Required)

FLUX.1-schnell is completely open and requires no authentication:

```bash
python test_flux.py --model schnell
```

**Schnell advantages:**
- No authentication required
- 4 steps instead of 28 (7x faster)
- Same 12B architecture
- Still much better than SDXL

**Schnell tradeoffs:**
- Slightly lower quality than dev
- Less prompt adherence
- Optimized for speed over quality

## Model Comparison

| Feature | FLUX.1-schnell | FLUX.1-dev |
|---------|----------------|------------|
| **Auth Required** | ❌ No | ✅ Yes |
| **Steps** | 4 | 28 |
| **Speed (M1)** | ~30-45s | ~2-3min |
| **Quality** | Good | Excellent |
| **License** | Apache 2.0 | Apache 2.0 |
| **Use Case** | Fast iteration | Final quality |

## Recommended Workflow

1. **Development**: Use FLUX.1-schnell for fast iteration
2. **Production**: Use FLUX.1-dev for final quality
3. **UI**: Let users choose (dropdown: "Fast" vs "Quality")

## Storage Requirements

Both models download to `~/.cache/huggingface/`:

- **First time**: ~30GB download
- **Disk space**: ~30GB required
- **VRAM**: ~16GB peak (with CPU offload)

## Environment Variables (Optional)

```bash
# Store token in environment (alternative to CLI login)
export HUGGING_FACE_HUB_TOKEN="hf_..."

# Change cache location (if low on disk space)
export HF_HOME="/path/to/large/disk"
```

## Troubleshooting

### "401 Unauthorized"
- Make sure you've accepted the license at https://huggingface.co/black-forest-labs/FLUX.1-dev
- Run `huggingface-cli whoami` to verify login
- Try `huggingface-cli login --token YOUR_TOKEN`

### "Out of memory"
- The code automatically enables CPU offload for MPS (Apple Silicon)
- For NVIDIA GPUs with <20GB VRAM, it also enables CPU offload
- If still OOM, reduce resolution (try 512x512 instead of 1024x1024)

### "Model download stuck"
- Check internet connection
- HuggingFace Hub may be slow, wait 5-10 minutes
- Try `rm -rf ~/.cache/huggingface/hub/models--black-forest-labs--FLUX.1-dev` and retry

## Next Steps After Setup

Once authentication is working:

1. Generate first FLUX image: `python test_flux.py --model dev`
2. Verify anatomical accuracy in `/tmp/flux_test_hand.png`
3. Compare quality to SDXL outputs
4. Integrate FLUX into Elixir pipeline
5. Add UI model selection dropdown
