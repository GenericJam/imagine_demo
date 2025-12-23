# Imagine Demo App - Development Notes

## Overview

Phoenix LiveView application for testing the Imagine library. Each LiveView endpoint tests a specific feature or use case.

## Project Info

**Location:** `/Users/kevin/code/imagine_demo`
**Imagine Library:** Local dependency at `../imagine`
**Port:** Default Phoenix port (usually 4000)

## Dependencies

```elixir
{:imagine, path: "../imagine"}
{:tidewave, "~> 0.5", only: :dev}  # Debugging tool
```

## Structure

```
imagine_demo/
├── lib/
│   ├── imagine_demo_web/
│   │   ├── endpoint.ex                    # Has Tidewave plug
│   │   ├── router.ex                      # Routes to test endpoints
│   │   ├── controllers/
│   │   │   └── page_html/
│   │   │       └── home.html.heex        # Landing page with test links
│   │   └── live/
│   │       └── basic_generate_live.ex    # Test: Basic Imagine.generate/2
│   └── imagine_demo/
│       └── application.ex
└── mix.exs
```

## Test Endpoints

### Home Page (/)

Landing page that lists all available test endpoints with descriptions.

**Features:**
- Clean, simple design
- Links to each test endpoint
- Descriptions of what each test covers
- Info about Imagine library models

### Basic Generate (/test/basic-generate)

**Module:** `ImagineDemoWeb.BasicGenerateLive`

**Purpose:** Test the simplest possible usage of Imagine.generate/2

**What it tests:**
- Imagine.generate/2 API works
- Python subprocess starts correctly
- FLUX.1-schnell model loads (4 steps, fast)
- Basic generation completes without errors

**Features:**
- Prompt input form
- "Generate Image" button (disabled during generation)
- Real-time generation log with timestamps
- Error display (if generation fails)
- Success display showing image shape
- Comprehensive logging at each step

**Code Highlights:**

```elixir
def handle_event("generate", %{"prompt" => prompt}, socket) do
  socket = assign(socket, :prompt, prompt)
  send(self(), :start_generation)
  {:noreply, assign(socket, :generating, true)}
end

def handle_info(:start_generation, socket) do
  prompt = socket.assigns.prompt

  log(socket, "Starting generation...")
  log(socket, "Prompt: #{prompt}")
  log(socket, "Calling Imagine.generate/2...")

  socket =
    try do
      case Imagine.generate(prompt, model: :flux_schnell) do
        {:ok, image} ->
          log(socket, "✓ Generation successful!")
          log(socket, "Image shape: #{inspect(Nx.shape(image))}")

          socket
          |> assign(:image, image)
          |> assign(:generating, false)
          |> assign(:error, nil)

        {:error, reason} ->
          log(socket, "✗ Generation failed: #{inspect(reason)}")

          socket
          |> assign(:error, inspect(reason))
          |> assign(:generating, false)
      end
    rescue
      e ->
        log(socket, "✗ Exception: #{Exception.message(e)}")
        log(socket, Exception.format_stacktrace(__STACKTRACE__))

        socket
        |> assign(:error, Exception.message(e))
        |> assign(:generating, false)
    end

  {:noreply, socket}
end

defp log(socket, message) do
  Logger.info("[BasicGenerate] #{message}")
  timestamp = DateTime.utc_now() |> DateTime.to_string()
  entry = "#{timestamp} - #{message}"
  assign(socket, :logs, [entry | socket.assigns.logs])
end
```

**UI Components:**
- Blue info box explaining what the test does
- Prompt input (default: "a cat astronaut in space, digital art")
- Generate button with loading state
- Error box (red, shows on failure)
- Success box (green, shows on success)
- Log viewer (gray box, reverse chronological order)

**Default Test Prompt:**
```
"a cat astronaut in space, digital art"
```

**Expected Output:**
```
Image shape: {1, 3, 1024, 1024}
```

## Debugging with Tidewave

Tidewave is integrated into the demo app for real-time debugging.

### Setup

Tidewave plug is added in `lib/imagine_demo_web/endpoint.ex`:

```elixir
# Tidewave debugging tool (dev only)
plug Tidewave

# Code reloading can be explicitly enabled under the
# :code_reloader configuration of your endpoint.
if code_reloading? do
  # ...
end
```

### Usage

1. Start the server: `mix phx.server`
2. Visit http://localhost:4000/tidewave
3. Run a test (e.g., click "Generate Image" on /test/basic-generate)
4. Watch real-time logs in Tidewave interface

### What to Watch For

**Successful Flow:**
```
[info] [BasicGenerate] Starting generation...
[info] [BasicGenerate] Prompt: a cat astronaut in space, digital art
[info] [BasicGenerate] Calling Imagine.generate/2...
[info] [Inference.Server] Starting Python subprocess for flux_schnell...
[info] [Inference.Server] Found Python script at: /path/to/priv/python/model_server.py
[info] [Inference.Server] Starting Python with: python3 /path/to/model_server.py
[info] [Inference.Server] Python subprocess started, port: #Port<0.123>
[info] [Inference.Server] Initializing model flux_schnell on mps...
[debug] [Inference.Server] → Sending request: initialize_model (id: 1)
[debug] [Inference.Server] ← Received data: {"id": 1, "result": {...}}...
[debug] [Inference.Server] ← Response received (id: 1)
[info] [Inference.Server] Model flux_schnell initialized successfully
[info] [FluxText2Image] Encoding prompt: a cat astronaut in space, digital art
[debug] [Inference.Server] → Sending request: encode_prompt (id: 2)
[debug] [Inference.Server] ← Response received (id: 2)
[info] [FluxText2Image] Prompt encoded successfully
[info] [FluxText2Image] Generating random latents: {1, 16, 128, 128}
[info] [FluxText2Image] Step 1/4, timestep: 1.0
[debug] [FluxText2Image] Running transformer forward pass...
[debug] [Inference.Server] → Sending request: transformer_forward (id: 3)
[debug] [Inference.Server] ← Response received (id: 3)
[debug] [FluxText2Image] Transformer forward complete, applying scheduler step...
[info] [FluxText2Image] Step 2/4, timestep: 0.667
[debug] [FluxText2Image] Running transformer forward pass...
[debug] [Inference.Server] → Sending request: transformer_forward (id: 4)
[debug] [Inference.Server] ← Response received (id: 4)
[debug] [FluxText2Image] Transformer forward complete, applying scheduler step...
[info] [FluxText2Image] Step 3/4, timestep: 0.333
[debug] [FluxText2Image] Running transformer forward pass...
[debug] [Inference.Server] → Sending request: transformer_forward (id: 5)
[debug] [Inference.Server] ← Response received (id: 5)
[debug] [FluxText2Image] Transformer forward complete, applying scheduler step...
[info] [FluxText2Image] Step 4/4, timestep: 0.0
[debug] [FluxText2Image] Running transformer forward pass...
[debug] [Inference.Server] → Sending request: transformer_forward (id: 6)
[debug] [Inference.Server] ← Response received (id: 6)
[debug] [FluxText2Image] Transformer forward complete, applying scheduler step...
[info] [FluxText2Image] Decoding latents to image...
[debug] [Inference.Server] → Sending request: vae_decode (id: 7)
[debug] [Inference.Server] ← Response received (id: 7)
[info] [FluxText2Image] VAE decode complete, converting to uint8...
[info] [FluxText2Image] Image generated successfully! Shape: {1, 3, 1024, 1024}
[info] [BasicGenerate] ✓ Generation successful!
[info] [BasicGenerate] Image shape: {1, 3, 1024, 1024}
```

**Common Errors to Watch For:**

1. **Python script not found:**
```
[error] ** (RuntimeError) Python script not found: priv/python/model_server.py
```
Fix: Check that script exists in imagine library

2. **Python subprocess crash:**
```
[error] [Inference.Server] Python process exited with status 1
```
Fix: Check Python errors in logs (look for lines starting with `[Python]`)

3. **Timeout:**
```
[error] ** (exit) exited in: GenServer.call(...)
    ** (EXIT) time out
```
Fix: Model loading can take 2-5 minutes first time, may need to increase timeout

4. **JSON decode error:**
```
[error] [Inference.Server] Failed to decode JSON: ...
```
Fix: Python script may be printing non-JSON to stdout

5. **Model loading failure:**
```
[error] [Inference.Server] Model initialization failed: ...
```
Fix: Check FLUX.1 authentication (see ../imagine/FLUX_SETUP.md)

## Running the Demo

### First Time Setup

```bash
cd imagine_demo
mix deps.get
mix phx.server
```

### Regular Usage

```bash
# From imagine_demo directory
mix phx.server

# Visit http://localhost:4000
# Click "Basic Generate" test
# Enter prompt and click "Generate Image"
# Watch logs in terminal or Tidewave
```

### With Tidewave

```bash
mix phx.server

# In browser:
# Tab 1: http://localhost:4000/test/basic-generate
# Tab 2: http://localhost:4000/tidewave

# Generate image in Tab 1, watch logs in Tab 2
```

## Future Test Endpoints

These are planned but not yet implemented:

### Custom Size (/test/custom-size)
Test generating images at different resolutions:
- 512x512 (fast)
- 1024x1024 (default)
- 1024x1536 (portrait)
- 1536x1024 (landscape)

### Negative Prompt (/test/negative-prompt)
Test negative prompts for avoiding unwanted elements:
- Prompt: "a beautiful landscape"
- Negative: "buildings, people, cars"

### Seeded Generation (/test/seeded)
Test reproducible generation with seeds:
- Same prompt + same seed = same image
- Compare multiple seeds
- Show seed value used

### Progress Callbacks (/test/progress)
Test real-time progress updates:
- Progress bar
- Step counter
- Preview images (if available)
- Time estimation

### Batch Generation (/test/batch)
Test generating multiple images:
- Multiple prompts
- Same prompt, different seeds
- Queue management

### Model Comparison (/test/model-comparison)
Test different models on same prompt:
- FLUX.1-schnell (4 steps)
- FLUX.1-dev (28 steps)
- Side-by-side comparison

### Error Handling (/test/error-handling)
Test various error conditions:
- Invalid prompt (empty, too long)
- Invalid size
- Invalid model
- Timeout simulation
- Recovery from errors

## Tips for Adding New Tests

1. **Create new LiveView in lib/imagine_demo_web/live/**
```elixir
defmodule ImagineDemoWeb.MyTestLive do
  use ImagineDemoWeb, :live_view
  require Logger

  @impl true
  def mount(_params, _session, socket) do
    socket =
      socket
      |> assign(:test_state, :ready)
      |> assign(:logs, [])

    {:ok, socket}
  end

  # ... rest of implementation
end
```

2. **Add route in router.ex:**
```elixir
live "/test/my-test", MyTestLive
```

3. **Add link on home page:**
```heex
<a href="/test/my-test" class="block bg-white hover:bg-gray-50 rounded-lg p-4 border border-gray-200 transition">
  <h3 class="font-semibold text-lg mb-1">My Test</h3>
  <p class="text-sm text-gray-600">
    Tests: <code class="bg-gray-100 px-1 rounded">specific feature</code>
  </p>
  <p class="text-xs text-gray-500 mt-2">
    Tests: what this endpoint validates
  </p>
</a>
```

4. **Use logging helper:**
```elixir
defp log(socket, message) do
  Logger.info("[MyTest] #{message}")
  timestamp = DateTime.utc_now() |> DateTime.to_string()
  entry = "#{timestamp} - #{message}"
  assign(socket, :logs, [entry | socket.assigns.logs])
end
```

## Known Issues

**No image display yet:**
- Currently only shows image shape
- Need to implement image encoding for browser display
- Could use base64 PNG or serve as static file

**First generation slow:**
- Model downloads on first use (~20GB for FLUX.1)
- Model loading takes 2-5 minutes
- Subsequent generations much faster

**No progress during Python work:**
- Can't show progress while Python is processing
- Future: Implement streaming progress from Python

## Development Workflow

1. Make changes to Imagine library
2. Demo app picks up changes automatically (local dependency)
3. Restart Phoenix server if needed
4. Test via web interface
5. Watch Tidewave for detailed logs
6. Iterate!

## References

- Phoenix LiveView: https://hexdocs.pm/phoenix_live_view
- Tidewave: https://github.com/tidewave-ai/tidewave_phoenix
- Imagine library: See ../imagine/CLAUDE.md
