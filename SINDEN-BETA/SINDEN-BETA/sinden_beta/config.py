from dataclasses import dataclass
from pathlib import Path
import json

@dataclass(frozen=True)
class SindenConfig:
    model_name: str
    model_version: str
    model_family: str
    architecture: str
    target_parameters: int
    vocab_size: int
    max_sequence_length: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    intermediate_size: int
    activation: str = "swiglu"
    normalization: str = "rmsnorm"
    norm_epsilon: float = 1e-5
    rope_theta: float = 1_000_000.0
    tie_word_embeddings: bool = True
    bias: bool = False
    dropout: float = 0.0

    @classmethod
    def from_file(cls, path: str | Path) -> "SindenConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        fields = {k: raw[k] for k in cls.__dataclass_fields__ if k in raw}
        config = cls(**fields)
        config.validate()
        return config

    def validate(self) -> None:
        if self.architecture != "dense":
            raise ValueError("This implementation currently supports architecture='dense' only.")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads.")
        if self.num_attention_heads != self.num_key_value_heads:
            raise ValueError("Grouped-query attention is not implemented in this starter.")
        if self.intermediate_size <= 0 or self.num_hidden_layers <= 0:
            raise ValueError("Layer count and intermediate size must be positive.")
        if self.vocab_size <= 0 or self.max_sequence_length <= 0:
            raise ValueError("Vocabulary and context length must be positive.")
        if self.activation != "swiglu":
            raise ValueError("Only SwiGLU is implemented in this starter.")

def estimate_parameter_count(c: SindenConfig) -> int:
    # Embedding; attention Q/K/V/O; SwiGLU gate/up/down; two RMSNorms per block;
    # final RMSNorm. Output head is tied to token embeddings when configured.
    d, f, n, v = c.hidden_size, c.intermediate_size, c.num_hidden_layers, c.vocab_size
    embedding = v * d
    attention = 4 * d * d
    swiglu = 3 * d * f
    norms = 2 * d
    final_norm = d
    output = 0 if c.tie_word_embeddings else v * d
    return embedding + n * (attention + swiglu + norms) + final_norm + output
