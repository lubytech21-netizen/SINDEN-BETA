from pathlib import Path
from sinden_beta.config import SindenConfig, estimate_parameter_count

def test_config_loads_and_is_dense():
    cfg = SindenConfig.from_file(Path("configs/sinden_beta_546b.json"))
    assert cfg.architecture == "dense"
    assert cfg.num_hidden_layers == 127
    assert estimate_parameter_count(cfg) > 545_000_000_000
    assert estimate_parameter_count(cfg) < 547_000_000_000
