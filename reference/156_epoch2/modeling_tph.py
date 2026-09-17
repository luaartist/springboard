"""
TPH (Temporal Predicted Hierarchy) Model for HuggingFace.

Architecture matches exact state_dict structure from .pth inspection (2026-01-11).
Key naming conventions (CRITICAL for weight loading):
- token_embedding.weight (NOT input_projection)
- position_embedding (raw Parameter, NOT nn.Embedding with .weight)
- folder_layers.X.connection_weights (NOT folder_layer_X)
- folder_layers.X.layer_norm (present in ALL layers)
- folder_layers.3.speech_module.* (nested, NOT standalone)
- output_projection (NOT lm_head)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

try:
    from .configuration_tph import TPHConfig
except ImportError:
    from configuration_tph import TPHConfig


class TPHSpeechModule(nn.Module):
    """
    Speech module for text-to-audio conversion.

    Nested inside folder_layers.3 and folder_layers.4.
    State dict keys:
    - text_to_phoneme.weight/bias: (44, 256)
    - phoneme_to_acoustic.0/2/4.weight/bias: Sequential
    - acoustic_to_wave.0/2/4.weight/bias: Sequential
    - speech_folders.emotion_folder.weight/bias: (8, 256)
    - speech_folders.prosody_folder.weight/bias: (32, 256)
    - speech_folders.rhythm_folder.weight/bias: (16, 256)
    """

    def __init__(self, config: TPHConfig):
        super().__init__()

        # Text to phoneme: (hidden_dim) -> (phoneme_features)
        self.text_to_phoneme = nn.Linear(config.hidden_dim, config.phoneme_features)

        # Phoneme to acoustic: (44) -> (128) -> (256) -> (80)
        self.phoneme_to_acoustic = nn.Sequential(
            nn.Linear(config.phoneme_features, 128),  # .0
            nn.ReLU(),                                 # .1
            nn.Linear(128, config.hidden_dim),         # .2
            nn.ReLU(),                                 # .3
            nn.Linear(config.hidden_dim, config.acoustic_features),  # .4
        )

        # Acoustic to waveform: (80) -> (512) -> (1024) -> (1024)
        self.acoustic_to_wave = nn.Sequential(
            nn.Linear(config.acoustic_features, 512),  # .0
            nn.ReLU(),                                  # .1
            nn.Linear(512, config.waveform_dim),        # .2
            nn.ReLU(),                                  # .3
            nn.Linear(config.waveform_dim, config.waveform_dim),  # .4
        )

        # Speech folders (parallel processing branches)
        self.speech_folders = nn.ModuleDict({
            'emotion_folder': nn.Linear(config.hidden_dim, config.emotion_features),
            'prosody_folder': nn.Linear(config.hidden_dim, config.prosody_features),
            'rhythm_folder': nn.Linear(config.hidden_dim, config.rhythm_features),
        })

    def forward(self, hidden_states: torch.Tensor) -> dict:
        """
        Forward pass through speech module.

        Args:
            hidden_states: (batch, seq, hidden_dim)

        Returns:
            dict with phonemes, acoustics, waveform, and folder outputs
        """
        # Main speech pipeline
        phonemes = self.text_to_phoneme(hidden_states)
        acoustics = self.phoneme_to_acoustic(phonemes)
        waveform = self.acoustic_to_wave(acoustics)

        # Parallel speech folders
        emotion = self.speech_folders['emotion_folder'](hidden_states)
        prosody = self.speech_folders['prosody_folder'](hidden_states)
        rhythm = self.speech_folders['rhythm_folder'](hidden_states)

        return {
            'phonemes': phonemes,
            'acoustics': acoustics,
            'waveform': waveform,
            'emotion': emotion,
            'prosody': prosody,
            'rhythm': rhythm,
        }


class TPHFolderLayer(nn.Module):
    """
    Single folder layer with connection_weights + layer_norm.

    State dict keys:
    - connection_weights.weight/bias: (hidden_dim, hidden_dim)
    - layer_norm.weight/bias: (hidden_dim,)
    - speech_module.* (only if has_speech=True)
    """

    def __init__(self, config: TPHConfig, has_speech: bool = False):
        super().__init__()

        # Core connection: Linear transformation
        self.connection_weights = nn.Linear(config.hidden_dim, config.hidden_dim)

        # Layer normalization (present in ALL layers)
        self.layer_norm = nn.LayerNorm(config.hidden_dim, eps=config.layer_norm_eps)

        # Speech module (only layers 3 and 4)
        self.speech_module = TPHSpeechModule(config) if has_speech else None
        self.has_speech = has_speech

    def forward(
        self,
        hidden_states: torch.Tensor,
        return_speech: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, dict]]:
        """
        Forward pass through folder layer.

        Args:
            hidden_states: (batch, seq, hidden_dim)
            return_speech: Whether to return speech outputs

        Returns:
            hidden_states or (hidden_states, speech_outputs)
        """
        # Connection weights transformation
        hidden_states = self.connection_weights(hidden_states)

        # Layer normalization
        hidden_states = self.layer_norm(hidden_states)

        # ReLU activation
        hidden_states = F.relu(hidden_states)

        # Speech processing (if available and requested)
        speech_outputs = None
        if self.has_speech and return_speech and self.speech_module is not None:
            speech_outputs = self.speech_module(hidden_states)

        if return_speech and speech_outputs is not None:
            return hidden_states, speech_outputs
        return hidden_states


class TPHPreTrainedModel(PreTrainedModel):
    """Base class for TPH models with weight initialization."""

    config_class = TPHConfig
    base_model_prefix = "tph"
    supports_gradient_checkpointing = True

    def _init_weights(self, module: nn.Module):
        """Initialize weights with small random values."""
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)


class TPHModel(TPHPreTrainedModel):
    """
    Core TPH model without output projection head.

    State dict structure (verified from inspection):
    - token_embedding.weight: (vocab_size, hidden_dim)
    - position_embedding: (max_position_embeddings, hidden_dim) [RAW PARAMETER]
    - folder_layers.0-4.connection_weights.*
    - folder_layers.0-4.layer_norm.*
    - folder_layers.3-4.speech_module.*
    """

    def __init__(self, config: TPHConfig):
        super().__init__(config)
        self.config = config

        # Token embedding: nn.Embedding (has .weight suffix in state_dict)
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_dim)

        # Position embedding: RAW Parameter (NO .weight suffix in state_dict!)
        # CRITICAL: This is nn.Parameter, not nn.Embedding
        self.position_embedding = nn.Parameter(
            torch.zeros(config.max_position_embeddings, config.hidden_dim)
        )

        # Folder layers: ModuleList for proper indexing (folder_layers.0, .1, etc.)
        self.folder_layers = nn.ModuleList([
            TPHFolderLayer(
                config,
                has_speech=(i in config.speech_layers) if config.speech_enabled else False
            )
            for i in range(config.num_folder_layers)
        ])

        # Initialize weights
        self.post_init()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        return_speech: bool = False,
        **kwargs
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, dict]]:
        """
        Forward pass through TPH model.

        Args:
            input_ids: (batch, seq) token indices
            attention_mask: Optional mask (not used in folder architecture)
            position_ids: Optional position indices
            return_speech: Whether to return speech outputs

        Returns:
            hidden_states or (hidden_states, speech_dict)
        """
        batch_size, seq_length = input_ids.shape

        # Token embeddings
        hidden_states = self.token_embedding(input_ids)

        # Position embeddings (add to hidden states)
        if position_ids is None:
            position_ids = torch.arange(seq_length, device=input_ids.device)
        position_embeds = self.position_embedding[position_ids]
        hidden_states = hidden_states + position_embeds

        # Process through folder layers
        all_speech_outputs = {}
        for i, layer in enumerate(self.folder_layers):
            if return_speech and layer.has_speech:
                hidden_states, speech_out = layer(hidden_states, return_speech=True)
                all_speech_outputs[f'layer_{i}'] = speech_out
            else:
                hidden_states = layer(hidden_states)

        if return_speech and all_speech_outputs:
            return hidden_states, all_speech_outputs
        return hidden_states


class TPHForCausalLM(TPHPreTrainedModel):
    """
    TPH model with output projection for language modeling.

    Complete state dict structure:
    - token_embedding.weight: (1000, 256)
    - position_embedding: (1024, 256)
    - folder_layers.0-4.connection_weights.weight/bias
    - folder_layers.0-4.layer_norm.weight/bias
    - folder_layers.3-4.speech_module.*
    - output_projection.weight/bias: (1000, 256)
    """
    _tied_weights_keys = ["output_projection.weight", "token_embedding.weight"]

    def __init__(self, config: TPHConfig):
        super().__init__(config)
        self.config = config

        # Core TPH model (without head)
        # Note: We inline the components to match flat state_dict structure

        # Token embedding
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_dim)

        # Position embedding (raw Parameter, no .weight)
        self.position_embedding = nn.Parameter(
            torch.zeros(config.max_position_embeddings, config.hidden_dim)
        )

        # Folder layers
        self.folder_layers = nn.ModuleList([
            TPHFolderLayer(
                config,
                has_speech=(i in config.speech_layers) if config.speech_enabled else False
            )
            for i in range(config.num_folder_layers)
        ])

        # Output projection (NOT lm_head!)
        self.output_projection = nn.Linear(config.hidden_dim, config.vocab_size)

        # Temporal weights (learnable, initialized to 0.3152)
        # These are stored separately in the checkpoint, not as module parameters
        # We register them as a buffer for inspection but they're loaded from checkpoint
        num_temporal = 3605  # From inspection
        self.register_buffer(
            'temporal_weights',
            torch.full((num_temporal,), config.temporal_weight_init)
        )

        # Initialize weights
        self.post_init()

    def get_input_embeddings(self):
        return self.token_embedding

    def set_input_embeddings(self, value):
        self.token_embedding = value

    def get_output_embeddings(self):
        return self.output_projection

    def set_output_embeddings(self, value):
        self.output_projection = value

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_speech: bool = False,
        output_hidden_states: bool = False,
        return_dict: bool = True,
        **kwargs
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        """
        Forward pass for causal language modeling.

        Args:
            input_ids: (batch, seq) token indices
            attention_mask: Optional mask (not used)
            position_ids: Optional position indices
            labels: Optional labels for loss computation
            return_speech: Whether to return speech outputs
            output_hidden_states: Whether to return hidden states
            return_dict: Whether to return dict or tuple

        Returns:
            CausalLMOutputWithPast or tuple
        """
        batch_size, seq_length = input_ids.shape

        # Token embeddings
        hidden_states = self.token_embedding(input_ids)

        # Position embeddings
        if position_ids is None:
            position_ids = torch.arange(seq_length, device=input_ids.device)
        position_embeds = self.position_embedding[position_ids]
        hidden_states = hidden_states + position_embeds

        # Store hidden states if requested
        all_hidden_states = (hidden_states,) if output_hidden_states else None
        all_speech_outputs = {} if return_speech else None

        # Process through folder layers
        for i, layer in enumerate(self.folder_layers):
            if return_speech and layer.has_speech:
                hidden_states, speech_out = layer(hidden_states, return_speech=True)
                all_speech_outputs[f'layer_{i}'] = speech_out
            else:
                hidden_states = layer(hidden_states)

            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)

        # Output projection to vocabulary
        logits = self.output_projection(hidden_states)

        # Compute loss if labels provided
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1)
            )

        if not return_dict:
            output = (logits,)
            if output_hidden_states:
                output = output + (all_hidden_states,)
            return ((loss,) + output) if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=None,
            hidden_states=all_hidden_states,
            attentions=None,
        )

    @classmethod
    def from_pth(cls, pth_path: str, config: Optional[TPHConfig] = None):
        """
        Load model from original .pth checkpoint.

        This handles the state_dict mapping from original format.

        Args:
            pth_path: Path to .pth file
            config: Optional config (extracted from checkpoint if not provided)

        Returns:
            TPHForCausalLM instance with loaded weights
        """
        import torch

        checkpoint = torch.load(pth_path, map_location='cpu', weights_only=False)

        # Extract config from checkpoint
        if config is None:
            model_config = checkpoint.get('model_config', {})
            config = TPHConfig(
                vocab_size=model_config.get('vocab_size', 1000),
                hidden_dim=model_config.get('hidden_dim', 256),
                speech_enabled=model_config.get('speech_enabled', True),
            )

        # Create model
        model = cls(config)

        # Get state dict
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            # Filter out non-tensor keys
            state_dict = {k: v for k, v in checkpoint.items()
                         if isinstance(v, torch.Tensor)}

        # Load weights (strict=False to handle temporal_weights)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)

        # Handle temporal weights separately (stored as list in checkpoint)
        if 'temporal_weights' in checkpoint and isinstance(checkpoint['temporal_weights'], list):
            model.temporal_weights = torch.tensor(checkpoint['temporal_weights'])

        print(f"Loaded TPH model from {pth_path}")
        if missing:
            print(f"  Missing keys: {missing[:5]}{'...' if len(missing) > 5 else ''}")
        if unexpected:
            print(f"  Unexpected keys: {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")

        return model


# Register with AutoModel
from transformers import AutoModel, AutoModelForCausalLM
AutoModel.register(TPHConfig, TPHModel)
AutoModelForCausalLM.register(TPHConfig, TPHForCausalLM)
