"""Exercise real PyTorch in a fresh process without leaking global settings."""
import os
import subprocess
import sys
import unittest


class DeterminismTests(unittest.TestCase):
    def test_cli_overrides_yaml_mode(self):
        from unittest.mock import patch
        from alfworld.continual.__main__ import main
        for yaml_mode, flag, expected in (("det", "--no-deterministic", False),
                                         ("nondet", "--deterministic", True)):
            path = f"configs/continual-valid-seen-task-blocked-ascent-buckets-relevant5-retry5-{yaml_mode}.yaml"
            with patch("sys.argv", ["continual", "--config", path, flag, "--seed", "42"]), \
                    patch("alfworld.continual.__main__.run", return_value={}) as execute:
                main()
                config = execute.call_args.args[0].validate()
                self.assertIs(config.deterministic, expected)
                self.assertEqual(config.stream.seed, 42)

    def test_allowed_nondeterminism_preserves_seeds_and_resets_flags(self):
        subprocess.run([sys.executable, "-c", """
import os
import random
import numpy as np
import torch
from alfworld.continual.config import Config
from alfworld.continual.runner import seed_all

config = Config()
seed_all(42, config)
config.deterministic = False
seed_all(42, config)
assert not torch.are_deterministic_algorithms_enabled()
assert not torch.is_deterministic_algorithms_warn_only_enabled()
assert torch.backends.cudnn.benchmark
assert not torch.backends.cudnn.deterministic
assert 'CUBLAS_WORKSPACE_CONFIG' not in os.environ
first = random.random(), np.random.random(), torch.rand(4)
seed_all(42, config)
second = random.random(), np.random.random(), torch.rand(4)
assert first[:2] == second[:2]
assert torch.equal(first[2], second[2])
config.deterministic = True
seed_all(42, config)
assert torch.are_deterministic_algorithms_enabled()
assert torch.backends.cudnn.deterministic
assert not torch.backends.cudnn.benchmark
assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
"""], check=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))

    def test_config_validation_and_resume_mode(self):
        import json
        from pathlib import Path
        from alfworld.continual.config import Config
        from alfworld.continual.runner import run
        from alfworld.continual.model import MockBackend
        from test_continual import FakeEnv, ProtocolTests

        for invalid in ("false", 0, 1, None):
            with self.assertRaisesRegex(ValueError, "deterministic must be a boolean"):
                Config(deterministic=invalid).validate()
        fixture = ProtocolTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        config = fixture.config
        config.stream.limit = 1
        run(config, backend_factory=MockBackend, env_factory=FakeEnv)
        path = Path(config.output_dir) / "config.json"
        saved = json.loads(path.read_text())
        saved.pop("deterministic")
        path.write_text(json.dumps(saved))
        run(config, resume=True, backend_factory=MockBackend, env_factory=FakeEnv)
        config.deterministic = False
        with self.assertRaisesRegex(ValueError, "Resume configuration differs"):
            run(config, resume=True, backend_factory=MockBackend, env_factory=FakeEnv)
        config.output_dir = str(fixture.root / "nondeterministic")
        run(config, backend_factory=MockBackend, env_factory=FakeEnv)
        run(config, resume=True, backend_factory=MockBackend, env_factory=FakeEnv)
        config.deterministic = True
        with self.assertRaisesRegex(ValueError, "Resume configuration differs"):
            run(config, resume=True, backend_factory=MockBackend, env_factory=FakeEnv)

    def test_seed_all_enforces_determinism_and_repeats_updates(self):
        subprocess.run([sys.executable, "-c", """
import os
import random
import numpy as np
import torch
from alfworld.continual.config import Config
from alfworld.continual.runner import seed_all

config = Config()
config.model.backend = 'hf'
seed_all(42, config)
assert torch.are_deterministic_algorithms_enabled()
assert not torch.is_deterministic_algorithms_warn_only_enabled()
assert not torch.backends.cudnn.benchmark
assert torch.backends.cudnn.deterministic
assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
devices = ['cpu'] + (['cuda:0'] if torch.cuda.is_available() else [])
for device in devices:
    def trial():
        seed_all(42, config)
        layer = torch.nn.Linear(32, 16, device=device)
        x = torch.randn(8, 32, device=device)
        optimizer = torch.optim.SGD(layer.parameters(), lr=0.01)
        layer(x).square().mean().backward()
        optimizer.step()
        return random.random(), np.random.random(), layer(x).detach()
    first, second = trial(), trial()
    assert first[:2] == second[:2]
    assert torch.equal(first[2], second[2]), device
print('Deterministic forward/backward/update passed:', devices)
"""], check=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
