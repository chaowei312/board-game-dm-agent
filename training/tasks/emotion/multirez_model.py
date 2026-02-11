"""
Multi-Resolution Emotion Detection Model with LoRA adapters.

Processes audio at multiple temporal scales to capture both
transient (surprise, anger peaks) and sustained (calm, sad) emotions.

Architecture:
    Audio → emotion2vec+ encoder (frozen)
         → Window into [100ms, 500ms, full] chunks
         → Per-resolution LoRA adapter
         → Max-pool per resolution
         → Learnable per-emotion fusion
         → 8-dim emotion output
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import tempfile
import soundfile as sf
from pathlib import Path


@dataclass
class ResolutionConfig:
    """Configuration for a temporal resolution."""
    name: str
    window_ms: Optional[int]  # None = full utterance
    stride_ms: Optional[int]
    rank: int = 8
    alpha: float = 16.0


# Default resolution configurations
DEFAULT_RESOLUTIONS = [
    ResolutionConfig("transient", window_ms=100, stride_ms=50, rank=8, alpha=16),
    ResolutionConfig("mid", window_ms=500, stride_ms=250, rank=16, alpha=32),
    ResolutionConfig("stable", window_ms=None, stride_ms=None, rank=8, alpha=16),
]

# Our 8-dim emotion system
EMOTION_NAMES = [
    "happy", "angry", "sad", "afraid",
    "disgusted", "melancholic", "surprised", "calm"
]

# emotion2vec+ 9-class to our 8-dim mapping
E2V_TO_OUR = {
    "angry": 1,      # angry -> our angry (idx 1)
    "disgusted": 4,  # disgusted -> our disgusted (idx 4)
    "fearful": 3,    # fearful -> our afraid (idx 3)
    "happy": 0,      # happy -> our happy (idx 0)
    "neutral": 7,    # neutral -> our calm (idx 7)
    "sad": 2,        # sad -> our sad (idx 2)
    "surprised": 6,  # surprised -> our surprised (idx 6)
}


class MultiResolutionEmotionModel(nn.Module):
    """
    Multi-resolution emotion detection with specialized LoRA adapters.
    
    Key insight: Different emotions have different temporal signatures:
    - Transient (100ms): surprise, anger peaks
    - Mid (500ms): happy, sad expressions
    - Stable (full): calm, melancholic (sustained)
    
    By processing at multiple scales and learning per-emotion weights,
    we can detect minority emotions that get lost in full-utterance pooling.
    """
    
    def __init__(
        self,
        base_model_name: str = "iic/emotion2vec_plus_base",
        hidden_size: int = 768,
        num_emotions: int = 8,
        sample_rate: int = 16000,
        resolutions: Optional[List[ResolutionConfig]] = None,
        freeze_encoder: bool = True,
        device: str = "cuda",
    ):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_emotions = num_emotions
        self.sample_rate = sample_rate
        self.device_str = device
        self.freeze_encoder = freeze_encoder
        
        # Use default resolutions if not specified
        self.resolutions = resolutions or DEFAULT_RESOLUTIONS
        
        # Will be initialized lazily
        self._base_model = None
        self._base_model_name = base_model_name
        
        # Import LoRA components
        from .lora_layers import ResolutionAdapter, GatedResolutionFusion
        
        # Resolution-specific adapters
        self.adapters = nn.ModuleDict({
            res.name: ResolutionAdapter(
                hidden_size=hidden_size,
                output_dim=num_emotions,
                rank=res.rank,
                alpha=res.alpha,
                dropout=0.1,
            )
            for res in self.resolutions
        })
        
        # Learnable fusion
        self.fusion = GatedResolutionFusion(
            num_resolutions=len(self.resolutions),
            num_emotions=num_emotions,
            temperature=1.0,
        )
        
        # Temp directory for chunk files
        self._temp_dir = Path(tempfile.gettempdir()) / "multirez_chunks"
        self._temp_dir.mkdir(exist_ok=True)
    
    def _load_base_model(self):
        """Lazy load base emotion2vec+ model."""
        if self._base_model is None:
            from funasr import AutoModel
            self._base_model = AutoModel(
                model=self._base_model_name,
                device=self.device_str,
                hub="ms",
                disable_update=True,
            )
            print(f"Loaded base model: {self._base_model_name}")
    
    def _get_embedding(self, audio_path: str) -> torch.Tensor:
        """
        Extract embedding from emotion2vec+.
        
        Args:
            audio_path: Path to audio file
        
        Returns:
            embedding: [768] tensor
        """
        self._load_base_model()
        
        # Extract embedding using FunASR API
        result = self._base_model.generate(
            audio_path,
            granularity="utterance",
            extract_embedding=True,
        )
        
        # Result contains 'feats' with embeddings
        if isinstance(result, list) and len(result) > 0:
            if "feats" in result[0]:
                embedding = result[0]["feats"]
                if isinstance(embedding, torch.Tensor):
                    return embedding.squeeze()
                else:
                    return torch.tensor(embedding, dtype=torch.float32).squeeze()
        
        # Fallback: try to get from model directly
        raise ValueError(f"Could not extract embedding from {audio_path}")
    
    def _get_scores(self, audio_path: str) -> torch.Tensor:
        """
        Get emotion scores from base model.
        
        Args:
            audio_path: Path to audio file
        
        Returns:
            scores: [9] tensor of emotion probabilities
        """
        self._load_base_model()
        
        result = self._base_model.generate(
            audio_path,
            granularity="utterance",
            extract_embedding=False,
        )
        
        if isinstance(result, list) and len(result) > 0:
            scores = result[0].get("scores", [])
            return torch.tensor(scores, dtype=torch.float32)
        
        raise ValueError(f"Could not get scores from {audio_path}")
    
    def _map_9to8(self, scores_9: torch.Tensor, labels: Optional[List[str]] = None) -> torch.Tensor:
        """
        Map emotion2vec+ 9-class scores to our 8-dim system.
        
        Args:
            scores_9: [9] tensor from emotion2vec+
            labels: Optional label names (e.g., ['生气/angry', ...])
        
        Returns:
            scores_8: [8] tensor in our format
        """
        # Default label order from emotion2vec+
        default_order = ["angry", "disgusted", "fearful", "happy", "neutral", "other", "sad", "surprised", "unknown"]
        
        scores_8 = torch.zeros(8, dtype=scores_9.dtype, device=scores_9.device)
        
        for i, label in enumerate(default_order):
            if label in E2V_TO_OUR:
                our_idx = E2V_TO_OUR[label]
                scores_8[our_idx] = scores_9[i]
        
        # Special handling for melancholic = 0.7*sad + 0.3*neutral
        sad_idx = default_order.index("sad")
        neutral_idx = default_order.index("neutral")
        scores_8[5] = 0.7 * scores_9[sad_idx] + 0.3 * scores_9[neutral_idx]
        
        # calm includes neutral + other + unknown
        other_idx = default_order.index("other")
        unknown_idx = default_order.index("unknown")
        scores_8[7] = scores_9[neutral_idx] + scores_9[other_idx] + scores_9[unknown_idx]
        
        # Normalize
        total = scores_8.sum()
        if total > 0:
            scores_8 = scores_8 / total
        
        return scores_8
    
    def _window_audio(
        self,
        audio: torch.Tensor,
        window_ms: Optional[int],
        stride_ms: Optional[int],
    ) -> List[torch.Tensor]:
        """
        Split audio into overlapping windows.
        
        Args:
            audio: [T] waveform tensor
            window_ms: Window size in ms (None = full)
            stride_ms: Stride in ms
        
        Returns:
            List of [window_samples] tensors
        """
        if window_ms is None:
            return [audio]
        
        window_samples = int(window_ms / 1000 * self.sample_rate)
        stride_samples = int(stride_ms / 1000 * self.sample_rate)
        
        chunks = []
        for start in range(0, len(audio) - window_samples + 1, stride_samples):
            chunk = audio[start:start + window_samples]
            
            # Skip very quiet chunks
            if chunk.abs().max() < 0.01:
                continue
            
            chunks.append(chunk)
        
        # Handle edge case: audio shorter than window
        if len(chunks) == 0:
            chunks = [audio]
        
        return chunks
    
    def forward(
        self,
        audio: torch.Tensor,
        return_per_resolution: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """
        Forward pass with multi-resolution processing.
        
        Args:
            audio: [batch, T] or [T] waveform at 16kHz
            return_per_resolution: Whether to return per-resolution outputs
        
        Returns:
            emotions: [batch, 8] or [8] final emotion predictions
            per_resolution: Optional dict of per-resolution outputs
        """
        # Handle batched vs single input
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False
        
        batch_size = audio.shape[0]
        resolution_outputs = {}
        
        for res_cfg in self.resolutions:
            batch_predictions = []
            
            for b in range(batch_size):
                sample_audio = audio[b].cpu().numpy()
                
                # Window the audio
                audio_tensor = torch.tensor(sample_audio, dtype=torch.float32)
                chunks = self._window_audio(
                    audio_tensor,
                    res_cfg.window_ms,
                    res_cfg.stride_ms,
                )
                
                chunk_scores = []
                for i, chunk in enumerate(chunks):
                    # Save chunk to temp file
                    chunk_path = self._temp_dir / f"chunk_{b}_{res_cfg.name}_{i}.wav"
                    sf.write(str(chunk_path), chunk.numpy(), self.sample_rate)
                    
                    try:
                        # Get base model scores
                        scores_9 = self._get_scores(str(chunk_path))
                        scores_8 = self._map_9to8(scores_9)
                        
                        # Apply resolution adapter
                        # For now, use scores directly since we can't easily get embeddings
                        # In full implementation, would extract embeddings and adapt
                        chunk_scores.append(scores_8)
                    except Exception as e:
                        print(f"Warning: chunk {i} failed: {e}")
                        continue
                
                if not chunk_scores:
                    # Fallback to zeros
                    batch_predictions.append(torch.zeros(self.num_emotions))
                else:
                    # Max-pool across time windows
                    stacked = torch.stack(chunk_scores, dim=0)  # [num_chunks, 8]
                    max_pooled = stacked.max(dim=0)[0]  # [8]
                    batch_predictions.append(max_pooled)
            
            # Stack batch
            resolution_outputs[res_cfg.name] = torch.stack(batch_predictions, dim=0)  # [batch, 8]
        
        # Stack resolutions: [num_res, batch, 8]
        stacked_resolutions = torch.stack([
            resolution_outputs[res.name] for res in self.resolutions
        ], dim=0)
        
        # Apply learnable fusion
        final = self.fusion(stacked_resolutions)  # [batch, 8]
        
        # Apply sigmoid for independent emotion scores
        final = torch.sigmoid(final)
        
        if squeeze_output:
            final = final.squeeze(0)
            resolution_outputs = {k: v.squeeze(0) for k, v in resolution_outputs.items()}
        
        if return_per_resolution:
            return final, resolution_outputs
        return final, None
    
    def get_trainable_params(self) -> List[nn.Parameter]:
        """Return only trainable parameters (adapters + fusion)."""
        params = []
        for adapter in self.adapters.values():
            params.extend(adapter.parameters())
        params.extend(self.fusion.parameters())
        return params
    
    def get_resolution_weights(self) -> Dict[str, torch.Tensor]:
        """Get current resolution importance weights per emotion."""
        weights = self.fusion.get_resolution_importance()
        return {
            res.name: weights[i]
            for i, res in enumerate(self.resolutions)
        }


class MultiResolutionEmotionModelV2(nn.Module):
    """
    Version 2: Uses embedding-level fusion instead of score-level.
    
    This is closer to the research scientist's intended design,
    where LoRA adapts the embeddings before classification.
    """
    
    def __init__(
        self,
        base_model_name: str = "iic/emotion2vec_plus_base",
        hidden_size: int = 768,
        num_emotions: int = 8,
        sample_rate: int = 16000,
        resolutions: Optional[List[ResolutionConfig]] = None,
        device: str = "cuda",
    ):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_emotions = num_emotions
        self.sample_rate = sample_rate
        self.device_str = device
        
        self.resolutions = resolutions or DEFAULT_RESOLUTIONS
        
        self._base_model = None
        self._base_model_name = base_model_name
        
        from .lora_layers import LoRALayer, GatedResolutionFusion
        
        # Per-resolution LoRA on embeddings
        self.loras = nn.ModuleDict({
            res.name: LoRALayer(
                in_features=hidden_size,
                out_features=hidden_size,
                rank=res.rank,
                alpha=res.alpha,
                dropout=0.1,
            )
            for res in self.resolutions
        })
        
        # Per-resolution classification heads
        self.heads = nn.ModuleDict({
            res.name: nn.Sequential(
                nn.LayerNorm(hidden_size),
                nn.Linear(hidden_size, 256),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(256, num_emotions),
            )
            for res in self.resolutions
        })
        
        # Learnable fusion
        self.fusion = GatedResolutionFusion(
            num_resolutions=len(self.resolutions),
            num_emotions=num_emotions,
            temperature=1.0,
        )
        
        self._temp_dir = Path(tempfile.gettempdir()) / "multirez_v2_chunks"
        self._temp_dir.mkdir(exist_ok=True)
    
    def _load_base_model(self):
        """Lazy load base model."""
        if self._base_model is None:
            from funasr import AutoModel
            self._base_model = AutoModel(
                model=self._base_model_name,
                device=self.device_str,
                hub="ms",
                disable_update=True,
            )
    
    def _get_embedding(self, audio_path: str) -> torch.Tensor:
        """Extract 768-dim embedding from emotion2vec+."""
        self._load_base_model()
        
        result = self._base_model.generate(
            audio_path,
            granularity="utterance",
            extract_embedding=True,
        )
        
        if isinstance(result, list) and len(result) > 0:
            if "feats" in result[0]:
                feats = result[0]["feats"]
                if isinstance(feats, torch.Tensor):
                    return feats.squeeze()
                return torch.tensor(feats, dtype=torch.float32).squeeze()
        
        raise ValueError(f"Could not extract embedding from {audio_path}")
    
    def forward(
        self,
        audio: torch.Tensor,
        return_per_resolution: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """
        Embedding-level multi-resolution processing.
        
        Args:
            audio: [T] or [batch, T] waveform
            return_per_resolution: Return per-resolution outputs
        
        Returns:
            emotions: [8] or [batch, 8] probabilities
            per_resolution: Optional per-resolution dict
        """
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
            squeeze = True
        else:
            squeeze = False
        
        batch_size = audio.shape[0]
        device = next(self.parameters()).device
        
        resolution_outputs = {}
        
        for res_cfg in self.resolutions:
            batch_logits = []
            
            for b in range(batch_size):
                sample = audio[b].cpu().numpy()
                audio_tensor = torch.tensor(sample, dtype=torch.float32)
                
                # Window
                from .multirez_model import MultiResolutionEmotionModel
                window_samples = int(res_cfg.window_ms / 1000 * self.sample_rate) if res_cfg.window_ms else len(audio_tensor)
                stride_samples = int(res_cfg.stride_ms / 1000 * self.sample_rate) if res_cfg.stride_ms else window_samples
                
                chunks = []
                if res_cfg.window_ms is None:
                    chunks = [audio_tensor]
                else:
                    for start in range(0, len(audio_tensor) - window_samples + 1, stride_samples):
                        chunk = audio_tensor[start:start + window_samples]
                        if chunk.abs().max() >= 0.01:
                            chunks.append(chunk)
                    if not chunks:
                        chunks = [audio_tensor]
                
                chunk_logits = []
                for i, chunk in enumerate(chunks):
                    chunk_path = self._temp_dir / f"chunk_{b}_{res_cfg.name}_{i}.wav"
                    sf.write(str(chunk_path), chunk.numpy(), self.sample_rate)
                    
                    try:
                        # Get embedding
                        embedding = self._get_embedding(str(chunk_path))
                        embedding = embedding.to(device)
                        
                        # Apply LoRA adaptation
                        adapted = embedding + self.loras[res_cfg.name](embedding)
                        
                        # Classify
                        logits = self.heads[res_cfg.name](adapted)
                        chunk_logits.append(logits)
                    except Exception as e:
                        print(f"Warning: chunk {i} error: {e}")
                        continue
                
                if not chunk_logits:
                    batch_logits.append(torch.zeros(self.num_emotions, device=device))
                else:
                    # Max-pool across chunks
                    stacked = torch.stack(chunk_logits, dim=0)
                    max_pooled = stacked.max(dim=0)[0]
                    batch_logits.append(max_pooled)
            
            resolution_outputs[res_cfg.name] = torch.stack(batch_logits, dim=0)
        
        # Stack and fuse
        stacked = torch.stack([
            resolution_outputs[res.name] for res in self.resolutions
        ], dim=0)
        
        final_logits = self.fusion(stacked)
        final_probs = torch.sigmoid(final_logits)
        
        if squeeze:
            final_probs = final_probs.squeeze(0)
            resolution_outputs = {k: v.squeeze(0) for k, v in resolution_outputs.items()}
        
        if return_per_resolution:
            return final_probs, resolution_outputs
        return final_probs, None
    
    def get_trainable_params(self) -> List[nn.Parameter]:
        """Return trainable parameters."""
        params = []
        for lora in self.loras.values():
            params.extend(lora.parameters())
        for head in self.heads.values():
            params.extend(head.parameters())
        params.extend(self.fusion.parameters())
        return params

