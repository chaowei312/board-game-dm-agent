"""
Model definitions for emotion embedding training.

Architecture: Multi-Layer Expert Probe (MLEP)
- ASR encoder is COMPLETELY FROZEN (no LoRA, no fine-tuning)
- Extract hidden states from k layers of ASR encoder using HOOKS
- Each layer has a lightweight FFN expert → D/k output dim
- Concatenate all expert outputs → D total dimensions
- Final projection to 8 emotions

This preserves ASR model integrity while learning rich emotion representations.

Qwen3-ASR Architecture:
    Qwen3ASRForConditionalGeneration
    └── thinker: Qwen3ASRThinkerForConditionalGeneration
        ├── audio_tower: Qwen3ASRAudioEncoder (24 layers, d_model=1024) ← WE TAP HERE
        └── model: Qwen3ASRThinkerTextModel (28 layers, hidden=2048)
"""

from typing import Optional, Tuple, Dict, Any, List
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F


class HiddenStateCapture:
    """
    Hook-based capture of intermediate hidden states from ASR encoder layers.
    
    The Qwen3-ASR audio encoder doesn't natively return intermediate hidden states,
    so we use forward hooks to capture them.
    """
    
    def __init__(self):
        self.hidden_states: Dict[int, torch.Tensor] = {}
        self.hooks = []
    
    def register_hooks(self, layers: nn.ModuleList, layer_indices: List[int]):
        """Register forward hooks on specified encoder layers."""
        self.clear()
        
        for idx in layer_indices:
            if idx < len(layers):
                hook = layers[idx].register_forward_hook(
                    self._make_hook(idx)
                )
                self.hooks.append(hook)
    
    def _make_hook(self, layer_idx: int):
        """Create a hook function for a specific layer."""
        def hook(module, input, output):
            # Qwen3ASRAudioEncoderLayer returns (hidden_states,) tuple
            if isinstance(output, tuple):
                hidden = output[0]
            else:
                hidden = output
            self.hidden_states[layer_idx] = hidden.detach()
        return hook
    
    def get_hidden_states(self, layer_indices: List[int]) -> Tuple[torch.Tensor, ...]:
        """Return captured hidden states in order of layer_indices."""
        return tuple(self.hidden_states[idx] for idx in layer_indices if idx in self.hidden_states)
    
    def clear(self):
        """Clear captured states and remove hooks."""
        self.hidden_states.clear()
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
    
    def __del__(self):
        self.clear()


class LayerExpert(nn.Module):
    """
    Single-layer expert that processes one ASR encoder layer's output.
    
    Input: [batch, seq_len, hidden_dim]
    Output: [batch, output_dim]  (after pooling)
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        # Lightweight FFN: input_dim -> output_dim
        # Using bottleneck design for efficiency
        bottleneck_dim = max(output_dim, input_dim // 4)
        
        self.ffn = nn.Sequential(
            nn.Linear(input_dim, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_dim, output_dim),
        )
        
        # Learnable pooling weights (attention-based pooling)
        self.pool_query = nn.Parameter(torch.randn(1, 1, input_dim) * 0.02)
    
    def forward(self, layer_output: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            layer_output: [batch, seq_len, hidden_dim]
            attention_mask: [batch, seq_len] optional mask
            
        Returns:
            [batch, output_dim]
        """
        batch_size, seq_len, hidden_dim = layer_output.shape
        
        # Attention-based pooling
        # Query: learnable, Key/Value: layer outputs
        query = self.pool_query.expand(batch_size, -1, -1)  # [batch, 1, hidden_dim]
        
        # Attention scores
        scores = torch.bmm(query, layer_output.transpose(1, 2))  # [batch, 1, seq_len]
        scores = scores / (hidden_dim ** 0.5)
        
        if attention_mask is not None:
            scores = scores.masked_fill(~attention_mask.unsqueeze(1), float('-inf'))
        
        attn_weights = F.softmax(scores, dim=-1)  # [batch, 1, seq_len]
        
        # Weighted sum
        pooled = torch.bmm(attn_weights, layer_output).squeeze(1)  # [batch, hidden_dim]
        
        # FFN projection
        output = self.ffn(pooled)  # [batch, output_dim]
        
        return output


class MultiLayerExpertProbe(nn.Module):
    """
    Multi-Layer Expert Probe (MLEP) for emotion prediction.
    
    Extracts features from k selected layers of ASR encoder,
    processes each with a dedicated expert, concatenates,
    and maps to emotion space.
    
    Key design:
    - ASR is COMPLETELY FROZEN
    - Each layer expert outputs D/k dimensions
    - Concatenated output is D dimensions
    - Final projection to 8 emotions with SIGMOID (independent dimensions)
    
    Why sigmoid instead of softmax:
    - Emotions are NOT mutually exclusive (can be angry AND sad)
    - Multi-speaker mixing produces averaged labels, not one-hot
    - TTS takes independent emotion weights
    """
    
    def __init__(
        self,
        hidden_dim: int = 1024,
        layer_indices: List[int] = None,  # Which layers to tap
        num_layers: int = 24,  # Total ASR encoder layers
        expert_output_dim: int = 512,  # Total D, each expert outputs D/k
        num_emotions: int = 8,
        dropout: float = 0.1,
        output_activation: str = "sigmoid",  # "sigmoid" or "softmax"
    ):
        super().__init__()
        
        # Default: tap every 4th layer for efficiency
        if layer_indices is None:
            layer_indices = list(range(0, num_layers, 4))  # e.g., [0, 4, 8, 12, 16, 20]
        
        self.layer_indices = layer_indices
        self.num_experts = len(layer_indices)
        self.output_activation = output_activation
        
        # Each expert outputs expert_output_dim / num_experts
        self.per_expert_dim = expert_output_dim // self.num_experts
        
        # Create expert for each selected layer
        self.experts = nn.ModuleList([
            LayerExpert(
                input_dim=hidden_dim,
                output_dim=self.per_expert_dim,
                dropout=dropout,
            )
            for _ in range(self.num_experts)
        ])
        
        # Final projection: concatenated experts → emotions
        # Architecture: LayerNorm → Linear → GELU → Dropout → Linear → activation
        concat_dim = self.per_expert_dim * self.num_experts
        self.emotion_head = nn.Sequential(
            nn.LayerNorm(concat_dim),
            nn.Linear(concat_dim, concat_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(concat_dim // 2, num_emotions),
        )
        
        print(f"MLEP: {self.num_experts} experts, {self.per_expert_dim} dim each, "
              f"concat {concat_dim} -> {num_emotions} emotions ({output_activation})")
    
    def forward(
        self,
        all_hidden_states: Tuple[torch.Tensor, ...],
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            all_hidden_states: Tuple of [batch, seq_len, hidden_dim] from each encoder layer
            attention_mask: [batch, seq_len] optional
            
        Returns:
            [batch, num_emotions] emotion values
            - If sigmoid: each dim in [0, 1] independently
            - If softmax: dims sum to 1
        """
        expert_outputs = []
        
        # all_hidden_states is a tuple indexed 0..k-1 (NOT by layer number)
        # It contains hidden states in the same order as self.layer_indices
        for i, layer_idx in enumerate(self.layer_indices):
            layer_output = all_hidden_states[i]  # Use i, not layer_idx!
            expert_out = self.experts[i](layer_output, attention_mask)
            expert_outputs.append(expert_out)
        
        # Concatenate all expert outputs
        concat_features = torch.cat(expert_outputs, dim=-1)  # [batch, D]
        
        # Final emotion prediction
        logits = self.emotion_head(concat_features)
        
        # Output activation
        if self.output_activation == "sigmoid":
            # Independent emotions: each in [0, 1]
            output = torch.sigmoid(logits)
        else:
            # Mutually exclusive: sum to 1
            output = F.softmax(logits, dim=-1)
        
        return output


class ASRWithEmotionProbe(nn.Module):
    """
    ASR model with Multi-Layer Expert Probe for emotion.
    
    Architecture (research-backed layer selection):
        Raw Audio → Processor → Mel Spectrogram
                                      ↓
        ASR Audio Encoder (FROZEN) ──► Hooks capture hidden states
                                            ↓
                                    Layer 4  → Expert 0 → D/k  [early prosodic]
                                    Layer 8  → Expert 1 → D/k  [prosodic transition]
                                    Layer 12 → Expert 2 → D/k  [PEAK EMOTION ⭐]
                                    Layer 16 → Expert 3 → D/k  [prosodic-semantic]
                                    Layer 20 → Expert 4 → D/k  [high-level]
                                            ↓ concat
                                    [512-dim features]
                                            ↓
                                    Emotion Head → 8-dim sigmoid
    
    ASR transcription capability is FULLY PRESERVED.
    
    Key implementation details:
    - Uses forward hooks to capture intermediate hidden states
    - Qwen3-ASR audio encoder doesn't natively return hidden states
    - Input is mel spectrogram (via processor), not raw audio
    """
    
    def __init__(
        self,
        asr_model_path: str,
        layer_indices: List[int] = None,
        expert_output_dim: int = 512,
        num_emotions: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        # Load ASR model and get encoder config
        self.asr_model, self.processor, encoder_config = self._load_asr_model(asr_model_path)
        self.audio_encoder = self._get_audio_encoder()
        
        # FREEZE entire ASR model
        self._freeze_asr()
        
        # Get encoder config
        hidden_dim = encoder_config['hidden_size']
        num_layers = encoder_config['num_hidden_layers']
        
        # Default layer indices based on research:
        # - arXiv:2509.08454 (Whisper SER): "delayed specialization" - skip early layers
        # - arXiv:2104.03502 (Wav2Vec2 Emotion): weighted sum peaks at layers 8-16
        # - SUPERB benchmark: paralinguistic tasks favor layers 9-16 in 24-layer models
        #
        # For 24-layer encoder: [4, 8, 12, 16, 20]
        #   4  - Early prosodic (F0, energy) after acoustic preprocessing
        #   8  - Prosodic-phonetic transition zone
        #   12 - PEAK EMOTION (prosody, rhythm, stress) ⭐
        #   16 - Prosodic-semantic integration
        #   20 - High-level emotion-linguistic features
        if layer_indices is None:
            # Compute research-backed indices for any encoder depth
            # Focus on 15%-85% range, with denser sampling in middle (emotion peak)
            layer_indices = [
                max(1, num_layers // 6),        # ~17% - early prosodic
                num_layers // 3,                 # ~33% - prosodic transition
                num_layers // 2,                 # ~50% - PEAK EMOTION ⭐
                2 * num_layers // 3,            # ~67% - prosodic-semantic
                min(num_layers - 1, 5 * num_layers // 6),  # ~83% - high-level
            ]
            # For 24 layers: [4, 8, 12, 16, 20]
        
        self.layer_indices = layer_indices
        self.num_layers = num_layers
        
        # Hook-based hidden state capture
        self.hidden_capture = HiddenStateCapture()
        
        # Create multi-layer expert probe
        self.emotion_probe = MultiLayerExpertProbe(
            hidden_dim=hidden_dim,
            layer_indices=layer_indices,
            num_layers=num_layers,
            expert_output_dim=expert_output_dim,
            num_emotions=num_emotions,
            dropout=dropout,
            output_activation="sigmoid",  # Independent emotions
        )
        
        print(f"ASRWithEmotionProbe initialized:")
        print(f"  - Audio encoder: {num_layers} layers, hidden_dim={hidden_dim}")
        print(f"  - Tapping layers: {layer_indices}")
        print(f"  - Emotion probe: {self.emotion_probe.num_experts} experts -> {num_emotions} emotions")
    
    def _load_asr_model(self, model_path: str) -> Tuple[nn.Module, Any, dict]:
        """
        Load ASR model and return (model, processor, encoder_config).
        
        Handles both real Qwen3-ASR and placeholder for testing.
        """
        try:
            from transformers import AutoModel, AutoProcessor
            
            processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
            model = AutoModel.from_pretrained(
                model_path,
                trust_remote_code=True,
            )
            
            # Navigate to audio encoder config
            # Structure: config.thinker_config.audio_config
            config = model.config
            audio_config = None
            
            if hasattr(config, 'thinker_config'):
                thinker_config = config.thinker_config
                if hasattr(thinker_config, 'audio_config'):
                    audio_config = thinker_config.audio_config
            
            if audio_config is not None:
                encoder_config = {
                    'hidden_size': getattr(audio_config, 'd_model', 1024),
                    'num_hidden_layers': getattr(audio_config, 'encoder_layers', 24),
                }
            else:
                # Fallback for different config structures
                encoder_config = {
                    'hidden_size': getattr(config, 'd_model', 
                                   getattr(config, 'hidden_size', 1024)),
                    'num_hidden_layers': getattr(config, 'encoder_layers',
                                         getattr(config, 'num_hidden_layers', 24)),
                }
            
            print(f"Loaded Qwen3-ASR from {model_path}")
            print(f"  Audio encoder config: {encoder_config}")
            
            return model, processor, encoder_config
            
        except Exception as e:
            print(f"Warning: Could not load ASR model from {model_path}: {e}")
            print("Creating placeholder model for testing...")
            
            # Placeholder for testing without real model
            encoder_config = {'hidden_size': 1024, 'num_hidden_layers': 24}
            placeholder = PlaceholderASREncoder(
                hidden_dim=encoder_config['hidden_size'],
                num_layers=encoder_config['num_hidden_layers'],
            )
            return placeholder, None, encoder_config
    
    def _get_audio_encoder(self) -> nn.Module:
        """
        Navigate to the audio encoder within Qwen3-ASR.
        
        Structure: model.thinker.audio_tower
        """
        if hasattr(self.asr_model, 'thinker'):
            if hasattr(self.asr_model.thinker, 'audio_tower'):
                return self.asr_model.thinker.audio_tower
        
        # Fallback for different structures or placeholder
        if hasattr(self.asr_model, 'audio_tower'):
            return self.asr_model.audio_tower
        if hasattr(self.asr_model, 'encoder'):
            return self.asr_model.encoder
        
        # Placeholder model
        return self.asr_model
    
    def _get_encoder_layers(self) -> nn.ModuleList:
        """Get the ModuleList of encoder layers for hook registration."""
        if hasattr(self.audio_encoder, 'layers'):
            return self.audio_encoder.layers
        raise AttributeError("Cannot find encoder layers for hook registration")
    
    def _freeze_asr(self):
        """Freeze ALL ASR model parameters."""
        for param in self.asr_model.parameters():
            param.requires_grad = False
        
        # Verify
        trainable = sum(p.numel() for p in self.asr_model.parameters() if p.requires_grad)
        assert trainable == 0, "ASR model should have 0 trainable parameters!"
        print("[OK] ASR model completely frozen (0 trainable params)")
    
    def _register_hooks(self):
        """Register hooks to capture hidden states from encoder layers."""
        try:
            layers = self._get_encoder_layers()
            self.hidden_capture.register_hooks(layers, self.layer_indices)
        except AttributeError as e:
            print(f"Warning: Could not register hooks: {e}")
    
    def _preprocess_audio(self, audio: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Convert raw audio to mel spectrogram features.
        
        Args:
            audio: [batch, audio_length] raw audio at 16kHz
            
        Returns:
            Dictionary with 'input_features' (mel spectrogram) and 'feature_attention_mask'
        """
        if self.processor is None:
            # Placeholder - return fake mel features
            batch_size = audio.shape[0]
            # Approximate mel sequence length (audio encoder downsamples ~4x)
            mel_len = audio.shape[1] // 160  # 10ms per frame at 16kHz
            fake_mel = torch.randn(batch_size, 128, mel_len, device=audio.device)
            return {
                'input_features': fake_mel,
                'feature_attention_mask': torch.ones(batch_size, mel_len, device=audio.device),
            }
        
        # Use WhisperFeatureExtractor via processor
        # Move to CPU for feature extraction, then back to device
        audio_np = audio.cpu().numpy()
        
        features = self.processor.feature_extractor(
            audio_np,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True,
        )
        
        # Move to same device as input
        return {
            'input_features': features['input_features'].to(audio.device),
            'feature_attention_mask': features['attention_mask'].to(audio.device),
        }
    
    @contextmanager
    def _capture_hidden_states(self):
        """Context manager to register hooks, run forward, then clean up."""
        self._register_hooks()
        try:
            yield
        finally:
            pass  # Keep states until we retrieve them
    
    def get_hidden_states_from_mel(
        self,
        input_features: torch.Tensor,
        feature_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        """
        Run audio encoder and capture hidden states via hooks.
        
        Args:
            input_features: [batch, n_mels, time] mel spectrogram
            feature_lens: [batch] actual lengths before padding
            
        Returns:
            Tuple of hidden states from selected layers
        """
        # Register hooks
        self._register_hooks()
        
        with torch.no_grad():
            # Run audio encoder forward
            # This populates self.hidden_capture.hidden_states via hooks
            _ = self.audio_encoder(
                input_features=input_features,
                feature_lens=feature_lens,
            )
        
        # Retrieve captured hidden states
        hidden_states = self.hidden_capture.get_hidden_states(self.layer_indices)
        
        # Clear hooks for next forward pass
        self.hidden_capture.clear()
        
        return hidden_states
    
    def forward(
        self,
        audio: torch.Tensor = None,
        input_features: torch.Tensor = None,
        feature_attention_mask: torch.Tensor = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass - emotion prediction only (ASR preserved separately).
        
        Args:
            audio: [batch, audio_length] raw audio (will be converted to mel)
            input_features: [batch, n_mels, time] pre-computed mel spectrogram
            feature_attention_mask: [batch, time] attention mask for mel
            attention_mask: deprecated, use feature_attention_mask
            
        Returns:
            Dictionary with 'emotion' tensor [batch, num_emotions]
        """
        # Handle input: either raw audio or pre-computed mel
        if input_features is None:
            if audio is None:
                raise ValueError("Must provide either 'audio' or 'input_features'")
            # Convert raw audio to mel
            mel_dict = self._preprocess_audio(audio)
            input_features = mel_dict['input_features']
            feature_attention_mask = mel_dict['feature_attention_mask']
        
        # Compute feature lengths from attention mask
        if feature_attention_mask is not None:
            feature_lens = feature_attention_mask.sum(dim=-1).long()
        else:
            # Assume full length
            feature_lens = torch.tensor(
                [input_features.shape[-1]] * input_features.shape[0],
                device=input_features.device,
            )
        
        # Get hidden states from encoder layers (via hooks)
        hidden_states = self.get_hidden_states_from_mel(input_features, feature_lens)
        
        if len(hidden_states) == 0:
            raise RuntimeError("No hidden states captured! Check hook registration.")
        
        # Predict emotion through probe
        emotion = self.emotion_probe(hidden_states, attention_mask=None)
        
        return {"emotion": emotion}
    
    def transcribe(self, audio: torch.Tensor) -> str:
        """
        Run ASR transcription (unchanged, no emotion probe involved).
        
        Args:
            audio: [batch, audio_length] or [audio_length] raw audio
            
        Returns:
            Transcribed text
        """
        if self.processor is None:
            return "[Placeholder - no real ASR]"
        
        with torch.no_grad():
            # Prepare text prompt for ASR
            text = "<|audio|>"
            
            # Process audio and text
            audio_np = audio.cpu().numpy() if audio.dim() > 1 else audio.unsqueeze(0).cpu().numpy()
            inputs = self.processor(
                text=text,
                audio=audio_np[0] if audio_np.shape[0] == 1 else list(audio_np),
                return_tensors="pt",
                sampling_rate=16000,
            )
            inputs = {k: v.to(audio.device) for k, v in inputs.items()}
            
            generated_ids = self.asr_model.generate(**inputs)
            transcription = self.processor.batch_decode(generated_ids, skip_special_tokens=True)
            
            return transcription[0] if isinstance(transcription, list) else transcription
    
    def trainable_parameters(self):
        """Return iterator over trainable parameters (only emotion probe)."""
        return self.emotion_probe.parameters()
    
    def count_parameters(self) -> Dict[str, int]:
        """Count trainable and frozen parameters."""
        asr_params = sum(p.numel() for p in self.asr_model.parameters())
        asr_trainable = sum(p.numel() for p in self.asr_model.parameters() if p.requires_grad)
        probe_params = sum(p.numel() for p in self.emotion_probe.parameters())
        probe_trainable = sum(p.numel() for p in self.emotion_probe.parameters() if p.requires_grad)
        
        return {
            'asr_total': asr_params,
            'asr_trainable': asr_trainable,
            'probe_total': probe_params,
            'probe_trainable': probe_trainable,
            'total': asr_params + probe_params,
            'trainable': asr_trainable + probe_trainable,
        }
    
    def save_emotion_probe(self, path: str):
        """Save only the emotion probe weights."""
        torch.save({
            'emotion_probe': self.emotion_probe.state_dict(),
            'layer_indices': self.layer_indices,
            'config': {
                'num_experts': self.emotion_probe.num_experts,
                'per_expert_dim': self.emotion_probe.per_expert_dim,
                'num_layers': self.num_layers,
            }
        }, path)
        print(f"Saved emotion probe to {path}")
    
    def load_emotion_probe(self, path: str):
        """Load emotion probe weights."""
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        self.emotion_probe.load_state_dict(checkpoint['emotion_probe'])
        print(f"Loaded emotion probe from {path}")


class PlaceholderASREncoder(nn.Module):
    """
    Placeholder encoder for testing without actual ASR model.
    
    Mimics Qwen3ASRAudioEncoder interface:
    - Input: mel spectrogram [batch, n_mels, time] or raw audio [batch, audio_length]
    - Has .layers attribute for hook registration
    - Each layer outputs (hidden_states,) tuple like real encoder
    """
    
    def __init__(self, hidden_dim: int = 1024, num_layers: int = 24):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Simple conv to process mel/audio
        self.conv = nn.Sequential(
            nn.Conv1d(128, 256, kernel_size=3, stride=2, padding=1),  # Assume 128 mel bins
            nn.ReLU(),
            nn.Conv1d(256, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        
        # Fake transformer layers - each is a PlaceholderEncoderLayer
        self.layers = nn.ModuleList([
            PlaceholderEncoderLayer(hidden_dim) for _ in range(num_layers)
        ])
        
        # Output projection (like real encoder)
        self.ln_post = nn.LayerNorm(hidden_dim)
    
    def forward(
        self,
        input_features: torch.Tensor = None,
        feature_lens: torch.Tensor = None,
        audio: torch.Tensor = None,
    ):
        """
        Args:
            input_features: [batch, n_mels, time] mel spectrogram
            feature_lens: [batch] lengths
            audio: [batch, audio_length] raw audio (alternative input)
            
        Returns:
            SimpleNamespace with last_hidden_state (mimics BaseModelOutput)
        """
        from types import SimpleNamespace
        
        # Handle input
        if input_features is not None:
            x = input_features  # [batch, n_mels, time]
        elif audio is not None:
            # Fake mel extraction
            batch = audio.shape[0]
            time = audio.shape[1] // 160  # Approximate 10ms frames
            x = torch.randn(batch, 128, time, device=audio.device)
        else:
            raise ValueError("Must provide input_features or audio")
        
        # Conv stem
        x = self.conv(x)  # [batch, hidden_dim, seq_len]
        x = x.transpose(1, 2)  # [batch, seq_len, hidden_dim]
        
        # Run through layers (hooks will capture intermediate states)
        for layer in self.layers:
            x = layer(x)
        
        x = self.ln_post(x)
        
        return SimpleNamespace(last_hidden_state=x)


class PlaceholderEncoderLayer(nn.Module):
    """Single placeholder encoder layer that returns (hidden_states,) tuple."""
    
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm residual
        residual = x
        x = self.norm(x)
        x = self.ffn(x) + residual
        return x  # Hook will wrap this


# Backward compatibility alias
ASRWithEmotionHead = ASRWithEmotionProbe
