from unittest import mock
from unittest.mock import patch

import pytest
import requests

from dspy.clients.lm_local import LocalProvider, wait_for_server


def _make_response(status_code):
    response = mock.Mock()
    response.status_code = status_code
    return response


@patch("dspy.clients.lm_local.threading.Thread")
@patch("dspy.clients.lm_local.subprocess.Popen")
@patch("dspy.clients.lm_local.get_free_port")
@patch("dspy.clients.lm_local.wait_for_server")
def test_command_with_spaces_in_path(mock_wait, mock_port, mock_popen, mock_thread):
    mock_port.return_value = 8000
    mock_process = mock.Mock()
    mock_process.pid = 12345
    mock_process.stdout.readline.return_value = ""
    mock_process.poll.return_value = 0
    mock_popen.return_value = mock_process

    lm = mock.Mock(spec=[])
    lm.model = "/path/to/my models/llama"
    lm.launch_kwargs = {}
    lm.kwargs = {}

    with mock.patch.dict("sys.modules", {"sglang": mock.Mock(), "sglang.utils": mock.Mock()}):
        LocalProvider.launch(lm, launch_kwargs={})

        assert mock_popen.called
        call_args = mock_popen.call_args
        command = call_args[0][0]

        assert isinstance(command, list)
        assert "--model-path" in command
        model_index = command.index("--model-path")
        assert command[model_index + 1] == "/path/to/my models/llama"


@patch("dspy.clients.lm_local.threading.Thread")
@patch("dspy.clients.lm_local.subprocess.Popen")
@patch("dspy.clients.lm_local.get_free_port")
@patch("dspy.clients.lm_local.wait_for_server")
def test_command_construction_prevents_injection(mock_wait, mock_port, mock_popen, mock_thread):
    mock_port.return_value = 8000
    mock_process = mock.Mock()
    mock_process.pid = 12345
    mock_process.stdout.readline.return_value = ""
    mock_process.poll.return_value = 0
    mock_popen.return_value = mock_process

    lm = mock.Mock(spec=[])
    lm.model = "model --trust-remote-code"
    lm.launch_kwargs = {}
    lm.kwargs = {}

    with mock.patch.dict("sys.modules", {"sglang": mock.Mock(), "sglang.utils": mock.Mock()}):
        LocalProvider.launch(lm, launch_kwargs={})

        assert mock_popen.called
        call_args = mock_popen.call_args
        command = call_args[0][0]

        assert isinstance(command, list)
        assert "--model-path" in command
        model_index = command.index("--model-path")
        assert command[model_index + 1] == "model --trust-remote-code"


@patch("dspy.clients.lm_local.threading.Thread")
@patch("dspy.clients.lm_local.subprocess.Popen")
@patch("dspy.clients.lm_local.get_free_port")
@patch("dspy.clients.lm_local.wait_for_server")
def test_command_is_list_not_string(mock_wait, mock_port, mock_popen, mock_thread):
    mock_port.return_value = 8000
    mock_process = mock.Mock()
    mock_process.pid = 12345
    mock_process.stdout.readline.return_value = ""
    mock_process.poll.return_value = 0
    mock_popen.return_value = mock_process

    lm = mock.Mock(spec=[])
    lm.model = "meta-llama/Llama-2-7b"
    lm.launch_kwargs = {}
    lm.kwargs = {}

    with mock.patch.dict("sys.modules", {"sglang": mock.Mock(), "sglang.utils": mock.Mock()}):
        LocalProvider.launch(lm, launch_kwargs={})

        assert mock_popen.called
        call_args = mock_popen.call_args
        command = call_args[0][0]

        assert isinstance(command, list)
        assert command[0] == "python"
        assert command[1] == "-m"
        assert command[2] == "sglang.launch_server"
        assert "--model-path" in command
        assert "--port" in command
        assert "--host" in command


# ---------------------------------------------------------------------------
# wait_for_server: polling / timeout / crash logic (previously mocked out in CI)
# ---------------------------------------------------------------------------


@patch("dspy.clients.lm_local.time.sleep")
@patch("dspy.clients.lm_local.time.time")
@patch("dspy.clients.lm_local.requests.get")
def test_wait_for_server_raises_timeout_when_connection_refused(mock_get, mock_time, mock_sleep):
    """Regression: when the server never binds and requests.get raises on every
    iteration, wait_for_server must still honor ``timeout`` and raise TimeoutError
    instead of looping forever (the original bug)."""
    mock_get.side_effect = requests.exceptions.ConnectionError("Connection refused")

    # Simulate a wall clock that advances by 2s per poll so we exceed the timeout
    # without sleeping in real time.
    elapsed = [0.0]

    def fake_time():
        elapsed[0] += 2.0
        return elapsed[0]

    mock_time.side_effect = fake_time

    with pytest.raises(TimeoutError, match="Server did not become ready"):
        wait_for_server("http://localhost:59999", timeout=3)

    # The server was actually being polled (retrying), not silently stuck.
    assert mock_get.call_count >= 1
    # A backoff sleep happened between retries.
    assert mock_sleep.called


@patch("dspy.clients.lm_local.time.sleep")
@patch("dspy.clients.lm_local.requests.get")
def test_wait_for_server_succeeds_after_retries(mock_get, mock_sleep):
    """Happy path: a few connection-refused retries followed by a 200 response
    must return normally, including the post-readiness startup sleep."""
    mock_get.side_effect = [
        requests.exceptions.ConnectionError("Connection refused"),
        requests.exceptions.ConnectionError("Connection refused"),
        _make_response(200),
    ]

    wait_for_server("http://localhost:1234", timeout=30)

    assert mock_get.call_count == 3
    # The 5s "ensure server is fully up" sleep must happen on success.
    mock_sleep.assert_any_call(5)


@patch("dspy.clients.lm_local.time.sleep")
@patch("dspy.clients.lm_local.requests.get")
def test_wait_for_server_passes_per_request_timeout(mock_get, mock_sleep):
    """Each HTTP poll must carry a bounded per-request timeout so a half-open
    connection cannot hang the readiness loop indefinitely."""
    mock_get.return_value = _make_response(200)

    wait_for_server("http://localhost:1234", timeout=10)

    mock_get.assert_called_once()
    _, kwargs = mock_get.call_args
    assert kwargs["timeout"] == 5


@patch("dspy.clients.lm_local.time.sleep")
@patch("dspy.clients.lm_local.requests.get")
def test_wait_for_server_raises_runtime_error_when_process_exited(mock_get, mock_sleep):
    """A spawned server process that already exited (e.g. OOM / bad model path /
    crash during init) must abort immediately instead of waiting out the timeout."""
    process = mock.Mock()
    process.poll.return_value = 1
    process.returncode = 1

    with pytest.raises(RuntimeError, match="Server process exited with code 1"):
        wait_for_server("http://localhost:1234", timeout=300, process=process)

    # Aborts immediately without polling the server or sleeping.
    mock_get.assert_not_called()
    mock_sleep.assert_not_called()


# ---------------------------------------------------------------------------
# LocalProvider.launch: cleanup behavior on readiness failure
# ---------------------------------------------------------------------------


@patch("dspy.clients.lm_local.threading.Thread")
@patch("dspy.clients.lm_local.subprocess.Popen")
@patch("dspy.clients.lm_local.get_free_port")
@patch("dspy.clients.lm_local.wait_for_server")
def test_launch_kills_process_and_reraises_on_timeout(mock_wait, mock_port, mock_popen, mock_thread):
    mock_port.return_value = 8000
    mock_process = mock.Mock()
    mock_process.pid = 12345
    mock_process.stdout.readline.return_value = ""
    mock_process.poll.return_value = None  # process still running
    mock_popen.return_value = mock_process
    mock_wait.side_effect = TimeoutError("Server did not become ready within timeout period")

    lm = mock.Mock(spec=[])
    lm.model = "meta-llama/Llama-2-7b"
    lm.launch_kwargs = {}
    lm.kwargs = {}

    with mock.patch.dict("sys.modules", {"sglang": mock.Mock(), "sglang.utils": mock.Mock()}):
        with pytest.raises(TimeoutError):
            LocalProvider.launch(lm, launch_kwargs={})

    # The spawned process is passed to wait_for_server so it can detect crashes.
    assert mock_wait.call_args.kwargs["process"] is mock_process
    # Still-running process is killed on timeout.
    mock_process.kill.assert_called_once()


@patch("dspy.clients.lm_local.threading.Thread")
@patch("dspy.clients.lm_local.subprocess.Popen")
@patch("dspy.clients.lm_local.get_free_port")
@patch("dspy.clients.lm_local.wait_for_server")
def test_launch_does_not_kill_crashed_process_but_reraises(mock_wait, mock_port, mock_popen, mock_thread):
    mock_port.return_value = 8000
    mock_process = mock.Mock()
    mock_process.pid = 12345
    mock_process.stdout.readline.return_value = ""
    mock_process.poll.return_value = 1  # process already exited (crash during init)
    mock_popen.return_value = mock_process
    mock_wait.side_effect = RuntimeError("Server process exited with code 1")

    lm = mock.Mock(spec=[])
    lm.model = "meta-llama/Llama-2-7b"
    lm.launch_kwargs = {}
    lm.kwargs = {}

    with mock.patch.dict("sys.modules", {"sglang": mock.Mock(), "sglang.utils": mock.Mock()}):
        with pytest.raises(RuntimeError, match="Server process exited"):
            LocalProvider.launch(lm, launch_kwargs={})

    # Already-dead process must not be killed.
    mock_process.kill.assert_not_called()
    assert mock_wait.call_args.kwargs["process"] is mock_process
