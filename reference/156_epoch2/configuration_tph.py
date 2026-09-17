"""
TPH (Temporal Predicted Hierarchy) Configuration for HuggingFace.

Architecture verified from actual .pth inspection (2026-01-11):
- vocab_size: 1000
- hidden_dim: 256
- max_position_embeddings: 1024
- num_folder_layers: 5 (layers 0-4)
- speech_enabled: True (modules in layers 3, 4)
- temporal_weight_init: 0.3152 (learnable)
"""

from transformers import PretrainedConfig


class TPHConfig(PretrainedConfig):
    """
    Configuration class for TPH (Temporal Predicted Hierarchy) model.

    TPH uses a "folder-based" architecture instead of transformer attention:
    - Token embeddings convert tokens to hidden representations
    - Position embeddings encode sequence positions (raw Parameter, not nn.Embedding)
    - Folder layers process through connection_weights + LayerNorm
    - Speech modules (layers 3, 4) convert text to audio features

    Args:
        vocab_size (int): Size of token vocabulary. Default: 1000
        hidden_dim (int): Hidden dimension throughout model. Default: 256
        max_position_embeddings (int): Maximum sequence length. Default: 1024
        num_folder_layers (int): Number of folder layers. Default: 5
        speech_enabled (bool): Whether speech modules are active. Default: True
        speech_layers (list): Which layers contain speech modules. Default: [3, 4]
        temporal_weight_init (float): Initial value for temporal weights. Default: 0.3152
        layer_norm_eps (float): LayerNorm epsilon. Default: 1e-5

        # Speech module dimensions (from inspection)
        phoneme_features (int): Phoneme dimension. Default: 44
        acoustic_features (int): Acoustic/mel dimension. Default: 80
        waveform_dim (int): Waveform output dimension. Default: 1024
        emotion_features (int): Emotion folder dimension. Default: 8
        prosody_features (int): Prosody folder dimension. Default: 32
        rhythm_features (int): Rhythm folder dimension. Default: 16
    """

    model_type = "tph"

    def __init__(
        self,
        vocab_size: int = 1000,
        hidden_dim: int = 256,
        max_position_embeddings: int = 1024,
        num_folder_layers: int = 5,
        speech_enabled: bool = True,
        speech_layers: list = None,
        temporal_weight_init: float = 0.3152,
        layer_norm_eps: float = 1e-5,
        # Speech module dimensions
        phoneme_features: int = 44,
        acoustic_features: int = 80,
        waveform_dim: int = 1024,
        emotion_features: int = 8,
        prosody_features: int = 32,
        rhythm_features: int = 16,
        # Standard HF config
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        **kwargs
    ):
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.max_position_embeddings = max_position_embeddings
        self.num_folder_layers = num_folder_layers
        self.speech_enabled = speech_enabled
        self.speech_layers = speech_layers if speech_layers is not None else [3, 4]
        self.temporal_weight_init = temporal_weight_init
        self.layer_norm_eps = layer_norm_eps

        # Speech module dimensions
        self.phoneme_features = phoneme_features
        self.acoustic_features = acoustic_features
        self.waveform_dim = waveform_dim
        self.emotion_features = emotion_features
        self.prosody_features = prosody_features
        self.rhythm_features = rhythm_features

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs
        )

    @property
    def num_hidden_layers(self) -> int:
        """Alias for HuggingFace compatibility."""
        return self.num_folder_layers

    @property
    def hidden_size(self) -> int:
        """Alias for HuggingFace compatibility."""
        return self.hidden_dim


# Register model type with AutoConfig
from transformers import AutoConfig
AutoConfig.register("tph", TPHConfig)
