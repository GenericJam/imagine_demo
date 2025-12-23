defmodule ImagineDemoWeb.BasicGenerateLive do
  @moduledoc """
  Test: Basic Imagine.generate/2 call

  Tests the simplest possible usage:
    {:ok, image} = Imagine.generate("a cat astronaut")

  This will test:
  - Imagine API works
  - Python subprocess starts
  - Model loading works
  - Basic generation completes
  """

  use ImagineDemoWeb, :live_view
  require Logger

  @impl true
  def mount(_params, _session, socket) do
    socket =
      socket
      |> assign(:prompt, "a cat astronaut riding a horse in space, digital art")
      |> assign(:seed, 42)
      |> assign(:generating_hybrid, false)
      |> assign(:generating_python, false)
      |> assign(:hybrid_image_path, nil)
      |> assign(:hybrid_image_shape, nil)
      |> assign(:hybrid_time, nil)
      |> assign(:python_image_path, nil)
      |> assign(:python_time, nil)
      |> assign(:error, nil)
      |> assign(:logs, [])
      |> assign(:session_start_time, System.monotonic_time(:millisecond))

    {:ok, socket}
  end

  @impl true
  def handle_event("update_form", params, socket) do
    Logger.info("[BasicGenerate] update_form called with params: #{inspect(params)}")

    socket =
      socket
      |> assign(:prompt, Map.get(params, "prompt", socket.assigns.prompt))
      |> assign(:seed, parse_seed(Map.get(params, "seed", "#{socket.assigns.seed}")))

    Logger.info("[BasicGenerate] Updated - prompt: #{socket.assigns.prompt}, seed: #{socket.assigns.seed}")

    {:noreply, socket}
  end

  @impl true
  def handle_event("generate_hybrid", %{"prompt" => prompt, "seed" => seed_str}, socket) do
    seed = String.to_integer(seed_str)
    socket = socket |> assign(:prompt, prompt) |> assign(:seed, seed)

    send(self(), :start_hybrid_generation)

    {:noreply, assign(socket, :generating_hybrid, true)}
  end

  @impl true
  def handle_event("generate_python", %{"prompt" => prompt, "seed" => seed_str}, socket) do
    seed = String.to_integer(seed_str)
    socket = socket |> assign(:prompt, prompt) |> assign(:seed, seed)

    send(self(), :start_python_generation)

    {:noreply, assign(socket, :generating_python, true)}
  end

  @impl true
  def handle_event("generate_both", %{"prompt" => prompt, "seed" => seed_str}, socket) do
    seed = String.to_integer(seed_str)
    socket = socket |> assign(:prompt, prompt) |> assign(:seed, seed)

    send(self(), :start_hybrid_generation)
    send(self(), :start_python_generation)

    {:noreply, socket |> assign(:generating_hybrid, true) |> assign(:generating_python, true)}
  end

  @impl true
  def handle_info({:generation_progress, :hybrid, step, total, elapsed_ms}, socket) do
    socket = log(socket, "[HYBRID] Step #{step}/#{total} - #{format_duration(elapsed_ms)} elapsed")
    {:noreply, socket}
  end

  @impl true
  def handle_info({:generation_progress, :python, step, total, elapsed_ms}, socket) do
    socket = log(socket, "[PYTHON] Step #{step}/#{total} - #{format_duration(elapsed_ms)} elapsed")
    {:noreply, socket}
  end

  @impl true
  def handle_info({:python_progress, :step, step, total, elapsed}, socket) do
    socket = log(socket, "[PYTHON] Step #{step}/#{total} completed - #{elapsed}s elapsed")
    {:noreply, socket}
  end

  @impl true
  def handle_info({:python_progress, :event, event, elapsed}, socket) do
    # Format event name for better readability
    formatted_event = event
      |> String.replace("_", " ")
      |> String.split(" ")
      |> Enum.map(&String.capitalize/1)
      |> Enum.join(" ")

    socket = log(socket, "[PYTHON] #{formatted_event} - #{elapsed}s")
    {:noreply, socket}
  end

  # Catch-all to see what events are being fired
  @impl true
  def handle_event(event_name, params, socket) do
    Logger.warning("[BasicGenerate] UNHANDLED EVENT: #{event_name}")
    Logger.warning("[BasicGenerate] Params: #{inspect(params, pretty: true)}")
    {:noreply, socket}
  end

  @impl true
  def handle_info(:start_hybrid_generation, socket) do
    prompt = socket.assigns.prompt
    seed = socket.assigns.seed

    t_start = System.monotonic_time(:millisecond)

    socket = socket
    |> log("========================================")
    |> log("🚀 HYBRID (Elixir+Pythonx) BENCHMARK START")
    |> log("========================================")
    |> log("Prompt: #{prompt}")
    |> log("Seed: #{seed}")
    |> log("Model: FLUX.1-schnell (4 steps)")
    |> log("")

    socket =
      try do
        t_api_call = System.monotonic_time(:millisecond)
        socket = log(socket, "[#{format_elapsed(t_api_call, t_start)}] Calling Imagine.generate/2...")

        # Create callback that sends messages to self
        callback = fn step, total, _preview ->
          send(self(), {:generation_progress, :hybrid, step, total, System.monotonic_time(:millisecond) - t_start})
        end

        case Imagine.generate(prompt, model: :flux_schnell, seed: seed, steps: 4, callback: callback) do
          {:ok, image} ->
            t_complete = System.monotonic_time(:millisecond)
            total_ms = t_complete - t_start

            # Save to PNG
            image_path = save_nx_as_png(image, "hybrid", seed)

            socket
            |> log("")
            |> log("[HYBRID] ✓ GENERATION SUCCESSFUL - #{format_duration(total_ms)}")
            |> log("[HYBRID] Saved to: #{image_path}")
            |> assign(:hybrid_image_path, image_path)
            |> assign(:hybrid_image_shape, Nx.shape(image))
            |> assign(:hybrid_time, total_ms)
            |> assign(:generating_hybrid, false)

          {:error, reason} ->
            socket
            |> log("[HYBRID] ✗ Generation failed: #{inspect(reason)}")
            |> assign(:error, inspect(reason))
            |> assign(:generating_hybrid, false)
        end
      rescue
        e ->
          socket
          |> log("[HYBRID] ✗ Exception: #{Exception.message(e)}")
          |> log(Exception.format_stacktrace(__STACKTRACE__))
          |> assign(:error, Exception.message(e))
          |> assign(:generating_hybrid, false)
      end

    {:noreply, socket}
  end

  @impl true
  def handle_info(:start_python_generation, socket) do
    prompt = socket.assigns.prompt
    seed = socket.assigns.seed

    socket = socket
    |> log("========================================")
    |> log("🐍 PURE PYTHON (Port+FLUX) BENCHMARK START")
    |> log("========================================")
    |> log("Prompt: #{prompt}")
    |> log("Seed: #{seed}")
    |> log("Model: FLUX.1-schnell (4 steps)")
    |> log("")

    socket =
      try do
        socket = log(socket, "Calling Python FLUX generator via Port...")

        # Run Python generation (this will stream output to logs)
        # Pass self() as callback_pid to receive progress messages
        case ImagineDemo.FluxSteppedService.generate(prompt, seed, self()) do
          {:ok, result} ->
            # Copy image to static/generated for web serving
            web_path = copy_python_image_to_static(result.image_path, seed)

            socket
            |> log("")
            |> log("[PYTHON] ✓ GENERATION SUCCESSFUL - #{format_duration(result.time_ms)}")
            |> log("[PYTHON] Image saved to: #{result.image_path}")
            |> assign(:python_image_path, web_path)
            |> assign(:python_time, result.time_ms)
            |> assign(:generating_python, false)

          {:error, reason} ->
            socket
            |> log("[PYTHON] ✗ Generation failed: #{inspect(reason)}")
            |> assign(:error, inspect(reason))
            |> assign(:generating_python, false)
        end
      rescue
        e ->
          socket
          |> log("[PYTHON] ✗ Exception: #{Exception.message(e)}")
          |> log(Exception.format_stacktrace(__STACKTRACE__))
          |> assign(:error, Exception.message(e))
          |> assign(:generating_python, false)
      end

    {:noreply, socket}
  end

  defp copy_python_image_to_static(source_path, seed) do
    output_dir = Path.join([:code.priv_dir(:imagine_demo), "static", "generated"])
    timestamp = System.system_time(:millisecond)
    filename = "flux_python_#{seed}_#{timestamp}.png"
    dest_path = Path.join(output_dir, filename)

    # Copy the file
    File.cp!(source_path, dest_path)

    "/generated/" <> filename
  end

  defp save_nx_as_png(tensor, prefix, seed) do
    # Ensure output directory exists
    output_dir = Path.join([:code.priv_dir(:imagine_demo), "static", "generated"])
    File.mkdir_p!(output_dir)

    # Tensor is {1, 3, height, width} or {3, height, width} in range [0, 255] uint8
    # Convert to {height, width, 3} for Vix

    # Remove batch dimension if present
    tensor = if Nx.rank(tensor) == 4 do
      Nx.squeeze(tensor, axes: [0])
    else
      tensor
    end

    # Transpose from {3, height, width} to {height, width, 3}
    tensor = Nx.transpose(tensor, axes: [1, 2, 0])

    # Ensure uint8
    tensor = Nx.as_type(tensor, :u8)

    # Convert to binary
    binary = Nx.to_binary(tensor)

    # Get dimensions
    {height, width, _channels} = Nx.shape(tensor)

    # Generate filename
    timestamp = System.system_time(:millisecond)
    filename = "flux_#{prefix}_#{seed}_#{timestamp}.png"
    path = Path.join(output_dir, filename)

    # Save using Vix
    {:ok, img} = Vix.Vips.Image.new_from_binary(binary, width, height, 3, :VIPS_FORMAT_UCHAR)
    :ok = Vix.Vips.Image.write_to_file(img, path)

    web_path = "/generated/" <> filename
    web_path
  end

  defp format_elapsed(current_ms, start_ms) do
    elapsed = current_ms - start_ms
    format_duration(elapsed)
  end

  defp format_duration(ms) do
    seconds = ms / 1000.0
    :erlang.float_to_binary(seconds, [{:decimals, 3}]) <> "s"
  end

  defp parse_seed(seed_str) when is_binary(seed_str) do
    case Integer.parse(seed_str) do
      {seed, _} -> seed
      :error -> 42  # Default to 42 if invalid
    end
  end
  defp parse_seed(seed) when is_integer(seed), do: seed

  defp log(socket, message) do
    Logger.info("[BasicGenerate] #{message}")
    # Get time since socket was created for relative timestamps
    now_ms = System.monotonic_time(:millisecond)
    elapsed_ms = now_ms - socket.assigns.session_start_time
    entry = "[#{format_duration(elapsed_ms)}] #{message}"
    assign(socket, :logs, [entry | socket.assigns.logs])
  end

  @impl true
  def render(assigns) do
    ~H"""
    <div class="max-w-7xl mx-auto p-8">
      <h1 class="text-4xl font-bold mb-4">FLUX Benchmark: Hybrid vs Pure Python</h1>

      <div class="mb-6 p-4 bg-blue-50 rounded">
        <h2 class="font-semibold mb-2">What This Tests:</h2>
        <ul class="list-disc ml-6 space-y-1">
          <li><strong>Hybrid (Elixir+Pythonx):</strong> Imagine library using Nx for scheduling, Pythonx for model inference</li>
          <li><strong>Pure Python (Pythonx+FLUX):</strong> Python-only FLUX generation with stepped callbacks</li>
          <li>Both use FLUX.1-schnell (4 steps) on the same seed for reproducibility</li>
          <li>Timestamps at every step for detailed benchmarking</li>
        </ul>
      </div>

      <!-- Input Form -->
      <div class="mb-6 p-6 bg-white border rounded-lg shadow">
        <form phx-change="update_form">
          <div class="grid grid-cols-1 md:grid-cols-2 gap-4 mb-4">
            <div>
              <label class="block font-semibold mb-2">Prompt:</label>
              <input
                type="text"
                name="prompt"
                value={@prompt}
                class="w-full p-2 border rounded"
                disabled={@generating_hybrid || @generating_python}
              />
            </div>
            <div>
              <label class="block font-semibold mb-2">Seed (for reproducibility):</label>
              <input
                type="number"
                name="seed"
                value={@seed}
                class="w-full p-2 border rounded"
                disabled={@generating_hybrid || @generating_python}
              />
            </div>
          </div>
        </form>

        <div class="flex gap-4">
          <button
            phx-click="generate_hybrid"
            phx-value-prompt={@prompt}
            phx-value-seed={@seed}
            class="bg-green-600 text-white px-6 py-2 rounded hover:bg-green-700 disabled:bg-gray-400"
            disabled={@generating_hybrid || @generating_python}
          >
            <%= if @generating_hybrid, do: "Generating Hybrid...", else: "🚀 Generate Hybrid" %>
          </button>

          <button
            phx-click="generate_python"
            phx-value-prompt={@prompt}
            phx-value-seed={@seed}
            class="bg-purple-600 text-white px-6 py-2 rounded hover:bg-purple-700 disabled:bg-gray-400"
            disabled={@generating_hybrid || @generating_python}
          >
            <%= if @generating_python, do: "Generating Python...", else: "🐍 Generate Python" %>
          </button>

          <button
            phx-click="generate_both"
            phx-value-prompt={@prompt}
            phx-value-seed={@seed}
            class="bg-blue-600 text-white px-6 py-2 rounded hover:bg-blue-700 disabled:bg-gray-400"
            disabled={@generating_hybrid || @generating_python}
          >
            <%= if (@generating_hybrid || @generating_python), do: "Generating Both...", else: "⚡ Generate Both" %>
          </button>
        </div>
      </div>

      <%= if @error do %>
        <div class="mb-6 p-4 bg-red-50 border border-red-200 rounded">
          <h3 class="font-semibold text-red-800 mb-2">Error:</h3>
          <pre class="text-sm text-red-700 whitespace-pre-wrap"><%= @error %></pre>
        </div>
      <% end %>

      <!-- Results Grid -->
      <div class="grid grid-cols-1 md:grid-cols-2 gap-6 mb-6">
        <!-- Hybrid Results -->
        <div class="border rounded-lg overflow-hidden bg-white shadow">
          <div class="bg-green-600 text-white p-4">
            <h3 class="font-bold text-lg">🚀 Hybrid (Elixir+Pythonx)</h3>
            <%= if @hybrid_time do %>
              <p class="text-sm">Total Time: <%= format_duration(@hybrid_time) %></p>
            <% end %>
          </div>
          <div class="p-4">
            <%= if @hybrid_image_path do %>
              <img src={@hybrid_image_path} alt="Hybrid generated image" class="w-full rounded mb-2" />
              <p class="text-sm text-gray-600">
                Shape: <%= if @hybrid_image_shape, do: inspect(@hybrid_image_shape), else: "N/A" %>
              </p>
            <% else %>
              <div class="h-64 flex items-center justify-center bg-gray-100 rounded">
                <p class="text-gray-400">
                  <%= if @generating_hybrid, do: "Generating...", else: "No image yet" %>
                </p>
              </div>
            <% end %>
          </div>
        </div>

        <!-- Python Results -->
        <div class="border rounded-lg overflow-hidden bg-white shadow">
          <div class="bg-purple-600 text-white p-4">
            <h3 class="font-bold text-lg">🐍 Pure Python (Pythonx+FLUX)</h3>
            <%= if @python_time do %>
              <p class="text-sm">Total Time: <%= format_duration(@python_time) %></p>
            <% end %>
          </div>
          <div class="p-4">
            <%= if @python_image_path do %>
              <img src={@python_image_path} alt="Python generated image" class="w-full rounded mb-2" />
            <% else %>
              <div class="h-64 flex items-center justify-center bg-gray-100 rounded">
                <p class="text-gray-400">
                  <%= if @generating_python, do: "Generating...", else: "No image yet" %>
                </p>
              </div>
            <% end %>
          </div>
        </div>
      </div>

      <!-- Benchmark Results -->
      <%= if not is_nil(@hybrid_time) or not is_nil(@python_time) do %>
        <div class="mb-6 p-6 bg-gradient-to-r from-yellow-50 to-orange-50 border border-yellow-200 rounded-lg shadow">
          <h3 class="font-bold text-xl mb-4 text-gray-800">⚡ Latest Benchmark Results</h3>

          <div class="grid grid-cols-1 md:grid-cols-3 gap-6">
            <!-- Hybrid Results -->
            <div class="bg-white p-4 rounded-lg shadow-sm border-2 border-green-200">
              <div class="flex items-center gap-2 mb-2">
                <span class="text-2xl">🚀</span>
                <h4 class="font-semibold text-green-700">Hybrid (Elixir+Pythonx)</h4>
              </div>
              <%= if @hybrid_time do %>
                <p class="text-3xl font-bold text-green-600"><%= format_duration(@hybrid_time) %></p>
                <p class="text-xs text-gray-500 mt-1">
                  <%= Float.round(@hybrid_time / 1000, 2) %>s
                </p>
              <% else %>
                <p class="text-gray-400 italic">Not run yet</p>
              <% end %>
            </div>

            <!-- Python Results -->
            <div class="bg-white p-4 rounded-lg shadow-sm border-2 border-purple-200">
              <div class="flex items-center gap-2 mb-2">
                <span class="text-2xl">🐍</span>
                <h4 class="font-semibold text-purple-700">Pure Python</h4>
              </div>
              <%= if @python_time do %>
                <p class="text-3xl font-bold text-purple-600"><%= format_duration(@python_time) %></p>
                <p class="text-xs text-gray-500 mt-1">
                  <%= Float.round(@python_time / 1000, 2) %>s
                </p>
              <% else %>
                <p class="text-gray-400 italic">Not run yet</p>
              <% end %>
            </div>

            <!-- Comparison -->
            <%= if not is_nil(@hybrid_time) and not is_nil(@python_time) do %>
              <div class="bg-white p-4 rounded-lg shadow-sm border-2 border-blue-200">
                <div class="flex items-center gap-2 mb-2">
                  <span class="text-2xl">📊</span>
                  <h4 class="font-semibold text-blue-700">Comparison</h4>
                </div>
                <p class="text-3xl font-bold text-blue-600">
                  <%= format_duration(abs(@hybrid_time - @python_time)) %>
                </p>
                <p class={"text-sm font-semibold mt-2 #{if @hybrid_time < @python_time, do: "text-green-600", else: "text-purple-600"}"}>
                  <%= if @hybrid_time < @python_time, do: "✓ Hybrid faster", else: "✓ Python faster" %>
                </p>
                <p class="text-xs text-gray-500 mt-1">
                  <%= Float.round(abs(@hybrid_time - @python_time) / max(@hybrid_time, @python_time) * 100, 1) %>% difference
                </p>
              </div>
            <% else %>
              <div class="bg-white p-4 rounded-lg shadow-sm border-2 border-gray-200">
                <div class="flex items-center gap-2 mb-2">
                  <span class="text-2xl">📊</span>
                  <h4 class="font-semibold text-gray-600">Comparison</h4>
                </div>
                <p class="text-gray-400 italic text-sm">Run both to compare</p>
              </div>
            <% end %>
          </div>
        </div>
      <% end %>

      <!-- Generation Log -->
      <div class="bg-gray-50 p-4 rounded-lg border">
        <h3 class="font-semibold mb-2">Generation Log (with timestamps):</h3>
        <div class="bg-white p-3 rounded border max-h-96 overflow-y-auto">
          <%= if Enum.empty?(@logs) do %>
            <p class="text-gray-400 italic">No logs yet. Click a generate button to start.</p>
          <% else %>
            <div class="space-y-1 font-mono text-xs">
              <%= for log <- Enum.reverse(@logs) do %>
                <div class="border-b pb-1"><%= log %></div>
              <% end %>
            </div>
          <% end %>
        </div>
      </div>
    </div>
    """
  end
end
