"""
Tests for sdxl_generator.py

Run with: pytest test_sdxl_generator.py -v
"""
import json
import sys
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch, call
import pytest

# Import the module under test
import sdxl_generator


class TestLogFunction:
    """Test the log() function that sends JSON messages to stdout"""

    def test_log_formats_json_correctly(self, capsys):
        """Log should output JSON with type and data fields"""
        sdxl_generator.log("info", "test message")
        captured = capsys.readouterr()

        output = json.loads(captured.out.strip())
        assert output["type"] == "info"
        assert output["data"] == "test message"

    def test_log_with_dict_data(self, capsys):
        """Log should handle dictionary data"""
        data = {"foo": "bar", "count": 42}
        sdxl_generator.log("test", data)
        captured = capsys.readouterr()

        output = json.loads(captured.out.strip())
        assert output["type"] == "test"
        assert output["data"] == data

    def test_log_flushes_output(self, mocker):
        """Log should flush output immediately"""
        mock_print = mocker.patch('builtins.print')
        sdxl_generator.log("info", "test")

        mock_print.assert_called_once()
        call_kwargs = mock_print.call_args[1]
        assert call_kwargs.get('flush') is True


class TestInitPipeline:
    """Test pipeline initialization"""

    @patch('sdxl_generator.StableDiffusionXLPipeline')
    @patch('sdxl_generator.torch')
    def test_detects_mps_device(self, mock_torch, mock_pipeline_class, capsys):
        """Should detect MPS when available"""
        mock_torch.backends.mps.is_available.return_value = True
        mock_pipeline = MagicMock()
        mock_pipeline.to.return_value = mock_pipeline  # Chain .to() call
        mock_pipeline_class.from_pretrained.return_value = mock_pipeline

        result = sdxl_generator.init_pipeline()

        # Check that it logged device detection
        captured = capsys.readouterr()
        messages = [json.loads(line) for line in captured.out.strip().split('\n')]

        assert any(msg["type"] == "info" and "device" in msg["data"] for msg in messages)
        assert any(msg["type"] == "ready" for msg in messages)
        # Result should be the pipeline after .to() call
        assert result is not None

    @patch('sdxl_generator.StableDiffusionXLPipeline')
    @patch('sdxl_generator.torch')
    def test_falls_back_to_cpu(self, mock_torch, mock_pipeline_class, capsys):
        """Should fall back to CPU when MPS unavailable"""
        mock_torch.backends.mps.is_available.return_value = False
        mock_pipeline = MagicMock()
        mock_pipeline.to.return_value = mock_pipeline  # Chain .to() call
        mock_pipeline_class.from_pretrained.return_value = mock_pipeline

        result = sdxl_generator.init_pipeline()

        captured = capsys.readouterr()
        assert "cpu" in captured.out.lower()
        assert result is not None

    @patch('sdxl_generator.StableDiffusionXLPipeline')
    @patch('sdxl_generator.torch')
    def test_logs_error_on_failure(self, mock_torch, mock_pipeline_class, capsys):
        """Should log error and exit on initialization failure"""
        mock_torch.backends.mps.is_available.return_value = True
        mock_pipeline_class.from_pretrained.side_effect = Exception("Model not found")

        with pytest.raises(SystemExit):
            sdxl_generator.init_pipeline()

        captured = capsys.readouterr()
        messages = [json.loads(line) for line in captured.out.strip().split('\n')]

        error_msg = next((msg for msg in messages if msg["type"] == "error"), None)
        assert error_msg is not None
        assert "Model not found" in error_msg["data"]["message"]


class TestGenerateImages:
    """Test image generation function"""

    @patch('sdxl_generator.Path')
    def test_uses_provided_parameters(self, mock_path_class, mocker, capsys):
        """Should use all provided parameters"""
        # Mock the pipeline
        mock_pipe = MagicMock()
        mock_result = MagicMock()
        mock_image = MagicMock()
        mock_result.images = [mock_image]
        mock_pipe.return_value = mock_result

        # Mock unet.parameters to return an iterator
        mock_param = MagicMock()
        mock_param.device = 'mps'
        mock_pipe.unet.parameters.return_value = iter([mock_param])

        # Mock Path operations
        mock_path = MagicMock()
        mock_path.parent.mkdir = MagicMock()
        mock_path.absolute.return_value = Path("/test/output.png")
        mock_path_class.return_value = mock_path

        params = {
            "prompt": "test prompt",
            "negative": "test negative",
            "steps": 5,
            "guidance": 8.0,
            "width": 512,
            "height": 768,
            "seed": 42,
            "num_images": 1,
            "output_paths": ["/test/output.png"],
            "interim_dir": None
        }

        sdxl_generator.generate_images(mock_pipe, params)

        # Check that pipe was called with correct parameters
        mock_pipe.assert_called_once()
        call_kwargs = mock_pipe.call_args[1]
        assert call_kwargs["prompt"] == "test prompt"
        assert call_kwargs["negative_prompt"] == "test negative"
        assert call_kwargs["num_inference_steps"] == 5
        assert call_kwargs["guidance_scale"] == 8.0
        assert call_kwargs["width"] == 512
        assert call_kwargs["height"] == 768
        assert call_kwargs["num_images_per_prompt"] == 1

    @patch('sdxl_generator.Path')
    @patch('sdxl_generator.torch')
    def test_uses_seed_for_reproducibility(self, mock_torch, mock_path_class, capsys):
        """Should create generator with seed when provided"""
        mock_pipe = MagicMock()
        mock_result = MagicMock()
        mock_image = MagicMock()
        mock_result.images = [mock_image]
        mock_pipe.return_value = mock_result

        # Mock unet.parameters to return an iterator
        mock_param = MagicMock()
        mock_param.device = 'mps'
        mock_pipe.unet.parameters.return_value = iter([mock_param])

        mock_path = MagicMock()
        mock_path.parent.mkdir = MagicMock()
        mock_path.absolute.return_value = Path("/test/output.png")
        mock_path_class.return_value = mock_path

        mock_generator = MagicMock()
        mock_torch.Generator.return_value = mock_generator

        params = {
            "prompt": "test",
            "steps": 1,
            "seed": 12345,
            "num_images": 1,
            "output_paths": ["/test/output.png"],
            "interim_dir": None
        }

        sdxl_generator.generate_images(mock_pipe, params)

        # Should have created generator with seed
        mock_torch.Generator.assert_called_once()
        mock_generator.manual_seed.assert_called_once_with(12345)

    @patch('sdxl_generator.Path')
    def test_logs_completion(self, mock_path_class, capsys):
        """Should log completion with output paths"""
        mock_pipe = MagicMock()
        mock_result = MagicMock()
        mock_image = MagicMock()
        mock_result.images = [mock_image]
        mock_pipe.return_value = mock_result
        mock_pipe.unet.parameters.return_value = [MagicMock(device='mps')]

        output_path = "/test/output.png"
        mock_path = MagicMock()
        mock_path.parent.mkdir = MagicMock()
        mock_path.absolute.return_value = Path(output_path)
        mock_path_class.return_value = mock_path

        params = {
            "prompt": "test",
            "steps": 1,
            "num_images": 1,
            "output_paths": [output_path],
            "interim_dir": None
        }

        sdxl_generator.generate_images(mock_pipe, params)

        captured = capsys.readouterr()
        messages = [json.loads(line) for line in captured.out.strip().split('\n')]

        complete_msg = next((msg for msg in messages if msg["type"] == "complete"), None)
        assert complete_msg is not None
        assert output_path in complete_msg["data"]["paths"]

    @patch('sdxl_generator.Path')
    def test_logs_error_on_generation_failure(self, mock_path_class, capsys):
        """Should log error when generation fails"""
        mock_pipe = MagicMock()
        mock_pipe.side_effect = Exception("Generation failed")
        mock_pipe.unet.parameters.return_value = [MagicMock(device='mps')]

        params = {
            "prompt": "test",
            "steps": 1,
            "num_images": 1,
            "output_paths": ["/test/output.png"],
            "interim_dir": None
        }

        sdxl_generator.generate_images(mock_pipe, params)

        captured = capsys.readouterr()
        messages = [json.loads(line) for line in captured.out.strip().split('\n')]

        error_msg = next((msg for msg in messages if msg["type"] == "error"), None)
        assert error_msg is not None
        assert "Generation failed" in error_msg["data"]["message"]


class TestMainLoop:
    """Test the main command processing loop"""

    @patch('sdxl_generator.init_pipeline')
    def test_processes_generate_command(self, mock_init, mocker, capsys):
        """Should process generate command from stdin"""
        mock_pipe = MagicMock()
        mock_init.return_value = mock_pipe

        # Mock generate_images to avoid actual generation
        mock_generate = mocker.patch('sdxl_generator.generate_images')

        # Mock stdin with a generate command followed by shutdown
        command = {
            "command": "generate",
            "params": {
                "prompt": "test",
                "steps": 1,
                "num_images": 1,
                "output_paths": ["/test/out.png"]
            }
        }
        shutdown = {"command": "shutdown"}

        mock_stdin = StringIO(json.dumps(command) + "\n" + json.dumps(shutdown) + "\n")
        mocker.patch('sys.stdin', mock_stdin)

        sdxl_generator.main()

        # Should have called generate_images
        mock_generate.assert_called_once()
        assert mock_generate.call_args[0][0] == mock_pipe
        assert mock_generate.call_args[0][1]["prompt"] == "test"

    @patch('sdxl_generator.init_pipeline')
    def test_handles_shutdown_command(self, mock_init, mocker, capsys):
        """Should exit cleanly on shutdown command"""
        mock_pipe = MagicMock()
        mock_init.return_value = mock_pipe

        shutdown = {"command": "shutdown"}
        mock_stdin = StringIO(json.dumps(shutdown) + "\n")
        mocker.patch('sys.stdin', mock_stdin)

        sdxl_generator.main()

        captured = capsys.readouterr()
        messages = [json.loads(line) for line in captured.out.strip().split('\n') if line.strip()]

        shutdown_msg = next((msg for msg in messages if msg["type"] == "shutdown"), None)
        assert shutdown_msg is not None

    @patch('sdxl_generator.init_pipeline')
    def test_logs_error_on_unknown_command(self, mock_init, mocker, capsys):
        """Should log error for unknown commands"""
        mock_pipe = MagicMock()
        mock_init.return_value = mock_pipe

        unknown = {"command": "unknown_command"}
        shutdown = {"command": "shutdown"}
        mock_stdin = StringIO(json.dumps(unknown) + "\n" + json.dumps(shutdown) + "\n")
        mocker.patch('sys.stdin', mock_stdin)

        sdxl_generator.main()

        captured = capsys.readouterr()
        messages = [json.loads(line) for line in captured.out.strip().split('\n') if line.strip()]

        error_msg = next((msg for msg in messages if msg["type"] == "error" and "Unknown command" in msg["data"]["message"]), None)
        assert error_msg is not None
