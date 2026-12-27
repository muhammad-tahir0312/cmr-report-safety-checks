"""A different GPU-loaded model must not mask CPU fallback of the requested model."""
import os
import shlex
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("processor,expected", [("100% CPU", 1), ("100% GPU", 0)])
def test_gpu_check_is_for_the_requested_model(tmp_path, processor, expected):
    command = tmp_path / "ollama"
    command.write_text("#!/bin/sh\ncat <<'EOF'\nNAME ID SIZE PROCESSOR CONTEXT UNTIL\n"
                       "other:8b abc 5GB 100% GPU 16384 Forever\n"
                       f"requested:14b def 12GB {processor} 16384 Forever\nEOF\n")
    command.chmod(0o755)
    source = (Path(__file__).resolve().parents[1] / "scripts/hpc/common.sh").read_text()
    function = source[source.index("ollama_load_gpu() {"):]
    script = ("set -eo pipefail\nollama_load() { :; }\nollama_down() { :; }\n"
              "ollama_up() { :; }\nOLL=" + shlex.quote(str(command)) + "\n" + function
              + '\nollama_load_gpu "$MODEL"\n')
    result = subprocess.run(["bash", "-c", script], env=dict(os.environ, MODEL="requested:14b"),
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == expected, result.stderr
    assert result.stderr.count("restarting ollama") == (3 if expected else 0)
