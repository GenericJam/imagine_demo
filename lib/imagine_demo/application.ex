defmodule ImagineDemo.Application do
  # See https://hexdocs.pm/elixir/Application.html
  # for more information on OTP Applications
  @moduledoc false

  use Application

  @impl true
  def start(_type, _args) do
    children = [
      ImagineDemoWeb.Telemetry,
      {DNSCluster, query: Application.get_env(:imagine_demo, :dns_cluster_query) || :ignore},
      {Phoenix.PubSub, name: ImagineDemo.PubSub},
      # Start FLUX stepped generation service (Port-based Python execution)
      ImagineDemo.FluxSteppedService,
      # Start to serve requests, typically the last entry
      ImagineDemoWeb.Endpoint
    ]

    # See https://hexdocs.pm/elixir/Supervisor.html
    # for other strategies and supported options
    opts = [strategy: :one_for_one, name: ImagineDemo.Supervisor]
    Supervisor.start_link(children, opts)
  end

  # Tell Phoenix to update the endpoint configuration
  # whenever the application is updated.
  @impl true
  def config_change(changed, _new, removed) do
    ImagineDemoWeb.Endpoint.config_change(changed, removed)
    :ok
  end
end
