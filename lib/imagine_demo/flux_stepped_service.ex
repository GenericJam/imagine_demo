defmodule ImagineDemo.FluxSteppedService do
  @moduledoc """
  GenServer that manages stepped FLUX image generation using simple Port execution.

  This service runs the Python FLUX script as a subprocess for benchmarking
  against the hybrid Elixir+Pythonx Imagine library.

  The Python script runs standalone and outputs the result image path and timing info.
  """
  use GenServer
  require Logger

  @output_dir Path.expand("priv/static/generated")
  @python_venv Path.expand("priv/python/venv/bin/python")
  @timeout_ms 10 * 60 * 1000  # 10 minutes for model loading

  def start_link(_opts) do
    GenServer.start_link(__MODULE__, [], name: __MODULE__)
  end

  @doc """
  Run a complete FLUX generation (all steps at once).

  ## Parameters
    - `prompt` (required): Text description
    - `seed` (required): Random seed for reproducibility
    - `callback_pid` (optional): PID to send progress messages to

  ## Returns
    - `{:ok, %{image_path: string, time_ms: integer}}` on success
    - `{:error, reason}` on failure
  """
  def generate(prompt, seed, callback_pid \\ nil) do
    GenServer.call(__MODULE__, {:generate, prompt, seed, callback_pid}, @timeout_ms)
  end

  @impl true
  def init(_) do
    Logger.info("[FluxSteppedService] Initializing...")

    unless File.dir?(@output_dir) do
      File.mkdir_p!(@output_dir)
    end

    {:ok, %{}}
  end

  @impl true
  def handle_call({:generate, prompt, seed, callback_pid}, _from, state) do
    Logger.info("[FluxSteppedService] Starting generation: seed=#{seed}")

    python_script = Path.join(:code.priv_dir(:imagine_demo), "python/flux_standalone.py")

    # Escape prompt for shell
    escaped_prompt = String.replace(prompt, "\"", "\\\"")

    cmd = "#{@python_venv} #{python_script} --seed #{seed} --prompt \"#{escaped_prompt}\""

    Logger.info("[FluxSteppedService] Running: #{cmd}")

    port = Port.open(
      {:spawn, cmd},
      [:binary, :exit_status, :stderr_to_stdout]
    )

    result = receive_output(port, "", callback_pid)

    {:reply, result, state}
  end

  defp receive_output(port, output \\ "", callback_pid \\ nil) do
    receive do
      {^port, {:data, data}} ->
        # Log Python output in real-time
        IO.puts(data)

        # Send progress messages to callback_pid if provided
        if callback_pid do
          send_progress_updates(callback_pid, data)
        end

        receive_output(port, output <> data, callback_pid)

      {^port, {:exit_status, 0}} ->
        # Parse output for image path and timing
        parse_output(output)

      {^port, {:exit_status, status}} ->
        Logger.error("[FluxSteppedService] Python exited with status #{status}")
        {:error, "Python process failed with status #{status}\n#{output}"}
    after
      @timeout_ms ->
        Port.close(port)
        {:error, "Timeout after #{@timeout_ms}ms"}
    end
  end

  defp send_progress_updates(pid, data) do
    # Parse each line and send relevant progress messages
    data
    |> String.split("\n")
    |> Enum.each(fn line ->
      cond do
        String.contains?(line, "STEP ") ->
          # Extract step info: "STEP 1/4 - timestep: 0.9375 - elapsed: 1.234s"
          case Regex.run(~r/STEP (\d+)\/(\d+).*elapsed: ([\d.]+)s/, line) do
            [_, step, total, elapsed] ->
              send(pid, {:python_progress, :step, String.to_integer(step), String.to_integer(total), elapsed})
            _ -> :ok
          end

        String.contains?(line, "EVENT:") ->
          # Extract event info: "[1.234s] EVENT: load_pipeline_start"
          case Regex.run(~r/\[([\d.]+)s\] EVENT: (.+)/, line) do
            [_, elapsed, event] ->
              send(pid, {:python_progress, :event, String.trim(event), elapsed})
            _ -> :ok
          end

        true ->
          :ok
      end
    end)
  end

  defp parse_output(output) do
    # Look for lines like:
    # IMAGE_PATH: /path/to/image.png
    # TOTAL_TIME_MS: 12345

    image_path = case Regex.run(~r/IMAGE_PATH: (.+)/, output) do
      [_, path] -> String.trim(path)
      _ -> nil
    end

    time_ms = case Regex.run(~r/TOTAL_TIME_MS: (\d+)/, output) do
      [_, time] -> String.to_integer(time)
      _ -> nil
    end

    if image_path && time_ms do
      {:ok, %{image_path: image_path, time_ms: time_ms, output: output}}
    else
      {:error, "Could not parse output:\n#{output}"}
    end
  end
end
