"""
Player Emotion Detection using emotion2vec+.

Replaces the deprecated MLEP approach with a pre-trained SER model
from ModelScope (Alibaba DAMO Academy).

Supports:
- Single speaker detection
- Multi-speaker with VAD segmentation
- Windowed detection for heavy crosstalk
- Energy-weighted averaging for "table mood"
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
import numpy as np

try:
    import soundfile as sf
except ImportError:
    sf = None


@dataclass
class EmotionResult:
    """Result of emotion detection."""
    
    # 8-dim emotion vector (our system)
    # [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
    emotion_vector: List[float]
    
    # Dominant emotion
    dominant_emotion: str
    dominant_score: float
    
    # Metadata
    segment_count: int = 1
    method: str = "single"  # "single", "vad", "windowed"
    
    # Per-segment breakdown (optional, for debugging)
    segment_emotions: Optional[List[List[float]]] = None
    
    def __getitem__(self, key: Union[int, str]) -> float:
        """Access emotion by index or name."""
        if isinstance(key, int):
            return self.emotion_vector[key]
        return getattr(self, key, self.emotion_vector[EMOTION_NAMES.index(key)])


# Emotion names in our 8-dim system
EMOTION_NAMES = [
    "happy", "angry", "sad", "afraid", 
    "disgusted", "melancholic", "surprised", "calm"
]

# emotion2vec+ class names (9 classes)
EMOTION2VEC_CLASSES = [
    "angry", "disgusted", "fearful", "happy", 
    "neutral", "other", "sad", "surprised", "unknown"
]

# Mapping: emotion2vec+ index -> our index
# Our: [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
# E2V: [angry, disgusted, fearful, happy, neutral, other, sad, surprised, unknown]
E2V_TO_OUR_MAPPING = {
    0: 1,   # angry -> angry (our idx 1)
    1: 4,   # disgusted -> disgusted (our idx 4)
    2: 3,   # fearful -> afraid (our idx 3)
    3: 0,   # happy -> happy (our idx 0)
    4: 7,   # neutral -> calm (our idx 7)
    5: -1,  # other -> distribute to calm
    6: 2,   # sad -> sad (our idx 2)
    7: 6,   # surprised -> surprised (our idx 6)
    8: -1,  # unknown -> distribute to calm
}


class PlayerEmotionDetector:
    """
    Detect player emotions from audio using emotion2vec+.
    
    Supports multiple detection modes:
    - Single utterance (default)
    - VAD-based segmentation for multi-speaker
    - Windowed detection for heavy crosstalk
    
    Usage:
        detector = PlayerEmotionDetector()
        detector.load()
        
        # Single speaker
        result = detector.detect("audio.wav")
        
        # Multi-speaker with VAD
        result = detector.detect("audio.wav", mode="vad")
        
        # Windowed for crosstalk
        result = detector.detect("audio.wav", mode="windowed")
    """
    
    def __init__(
        self,
        model_size: str = "base",
        device: str = "cuda",
        use_vad: bool = True,
    ):
        """
        Args:
            model_size: "seed" (~0.5GB), "base" (~1.5GB), or "large" (~3GB)
            device: "cuda" or "cpu"
            use_vad: Whether to load VAD model for multi-speaker
        """
        self.model_size = model_size
        self.device = device
        self.use_vad = use_vad
        
        self._emotion_model = None
        self._vad_model = None
        self._loaded = False
    
    def load(self):
        """Load emotion2vec+ model (and optionally VAD)."""
        if self._loaded:
            return
        
        try:
            from funasr import AutoModel
        except ImportError:
            raise ImportError(
                "FunASR not installed. Run: pip install funasr modelscope"
            )
        
        print(f"Loading emotion2vec+ {self.model_size}...")
        self._emotion_model = AutoModel(
            model=f"iic/emotion2vec_plus_{self.model_size}",
            device=self.device,
            hub="ms",  # ModelScope for China, "hf" for overseas
            disable_update=True,
        )
        
        if self.use_vad:
            print("Loading VAD model...")
            self._vad_model = AutoModel(
                model="fsmn-vad",  # Correct short name for FunASR
                device=self.device,
                disable_update=True,
            )
        
        self._loaded = True
        print("Emotion detection ready.")
    
    def detect(
        self,
        audio: Union[str, Path, np.ndarray],
        sample_rate: int = 16000,
        mode: str = "auto",
    ) -> EmotionResult:
        """
        Detect emotion from audio.
        
        Args:
            audio: Audio file path or numpy array
            sample_rate: Sample rate (if audio is numpy array)
            mode: Detection mode
                - "auto": Use VAD if available, else single
                - "single": Direct emotion detection
                - "vad": VAD-based segmentation
                - "windowed": Sliding window detection
        
        Returns:
            EmotionResult with 8-dim emotion vector
        """
        if not self._loaded:
            self.load()
        
        # Determine mode
        if mode == "auto":
            mode = "vad" if self._vad_model else "single"
        
        # Dispatch to appropriate method
        if mode == "single":
            return self._detect_single(audio, sample_rate)
        elif mode == "vad":
            return self._detect_with_vad(audio, sample_rate)
        elif mode == "windowed":
            return self._detect_windowed(audio, sample_rate)
        else:
            raise ValueError(f"Unknown mode: {mode}")
    
    def _detect_single(
        self,
        audio: Union[str, Path, np.ndarray],
        sample_rate: int = 16000,
    ) -> EmotionResult:
        """Direct emotion detection on entire audio."""
        # Handle input
        if isinstance(audio, (str, Path)):
            audio_input = str(audio)
        else:
            # numpy array - save to temp file (FunASR expects file path)
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                sf.write(f.name, audio, sample_rate)
                audio_input = f.name
        
        # Run emotion detection
        result = self._emotion_model.generate(
            audio_input, 
            granularity="utterance",
            extract_embedding=False,
        )
        
        # Extract scores (9-class)
        e2v_scores = result[0]["scores"]
        
        # Map to our 8-dim system
        emotion_vector = self._map_9to8(e2v_scores)
        
        # Find dominant
        dominant_idx = int(np.argmax(emotion_vector))
        dominant_emotion = EMOTION_NAMES[dominant_idx]
        dominant_score = emotion_vector[dominant_idx]
        
        return EmotionResult(
            emotion_vector=emotion_vector,
            dominant_emotion=dominant_emotion,
            dominant_score=dominant_score,
            segment_count=1,
            method="single",
        )
    
    def _detect_with_vad(
        self,
        audio: Union[str, Path, np.ndarray],
        sample_rate: int = 16000,
    ) -> EmotionResult:
        """VAD-based segmentation for multi-speaker detection."""
        if self._vad_model is None:
            print("Warning: VAD not loaded, falling back to single mode")
            return self._detect_single(audio, sample_rate)
        
        # Load audio
        if isinstance(audio, (str, Path)):
            audio_data, sr = sf.read(str(audio))
            if sr != sample_rate:
                # Resample if needed
                from scipy import signal
                num_samples = int(len(audio_data) * sample_rate / sr)
                audio_data = signal.resample(audio_data, num_samples)
        else:
            audio_data = audio
        
        # Run VAD to get speech segments
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sf.write(f.name, audio_data, sample_rate)
            vad_result = self._vad_model.generate(f.name)
        
        # Parse VAD output: [[start_ms, end_ms], ...]
        segments = vad_result[0].get("value", [])
        
        if not segments:
            # No speech detected, return neutral
            return EmotionResult(
                emotion_vector=[0.0] * 7 + [1.0],  # calm
                dominant_emotion="calm",
                dominant_score=1.0,
                segment_count=0,
                method="vad",
            )
        
        # Detect emotion per segment
        segment_emotions = []
        segment_durations = []
        
        for start_ms, end_ms in segments:
            start_sample = int(start_ms * sample_rate / 1000)
            end_sample = int(end_ms * sample_rate / 1000)
            
            segment_audio = audio_data[start_sample:end_sample]
            
            # Skip very short segments
            if len(segment_audio) < sample_rate * 0.3:  # < 300ms
                continue
            
            # Save segment and detect
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                sf.write(f.name, segment_audio, sample_rate)
                result = self._emotion_model.generate(
                    f.name, 
                    granularity="utterance",
                    extract_embedding=False,
                )
            
            e2v_scores = result[0]["scores"]
            emotion_8dim = self._map_9to8(e2v_scores)
            
            segment_emotions.append(emotion_8dim)
            segment_durations.append(end_ms - start_ms)
        
        if not segment_emotions:
            return EmotionResult(
                emotion_vector=[0.0] * 7 + [1.0],
                dominant_emotion="calm",
                dominant_score=1.0,
                segment_count=0,
                method="vad",
            )
        
        # Duration-weighted average
        total_duration = sum(segment_durations)
        weights = [d / total_duration for d in segment_durations]
        
        avg_emotion = np.average(segment_emotions, axis=0, weights=weights).tolist()
        
        # Find dominant
        dominant_idx = int(np.argmax(avg_emotion))
        dominant_emotion = EMOTION_NAMES[dominant_idx]
        dominant_score = avg_emotion[dominant_idx]
        
        return EmotionResult(
            emotion_vector=avg_emotion,
            dominant_emotion=dominant_emotion,
            dominant_score=dominant_score,
            segment_count=len(segment_emotions),
            method="vad",
            segment_emotions=segment_emotions,
        )
    
    def _detect_windowed(
        self,
        audio: Union[str, Path, np.ndarray],
        sample_rate: int = 16000,
        window_ms: int = 2000,
        hop_ms: int = 1000,
        energy_threshold: float = 0.01,
    ) -> EmotionResult:
        """Sliding window detection for heavy crosstalk."""
        # Load audio
        if isinstance(audio, (str, Path)):
            audio_data, sr = sf.read(str(audio))
            if sr != sample_rate:
                from scipy import signal
                num_samples = int(len(audio_data) * sample_rate / sr)
                audio_data = signal.resample(audio_data, num_samples)
        else:
            audio_data = audio
        
        window_samples = int(window_ms * sample_rate / 1000)
        hop_samples = int(hop_ms * sample_rate / 1000)
        
        window_emotions = []
        window_energies = []
        
        import tempfile
        
        for start in range(0, len(audio_data) - window_samples, hop_samples):
            window = audio_data[start:start + window_samples]
            
            # Calculate energy
            energy = np.sqrt(np.mean(window ** 2))
            
            # Skip low-energy windows (silence)
            if energy < energy_threshold:
                continue
            
            # Detect emotion
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                sf.write(f.name, window, sample_rate)
                result = self._emotion_model.generate(
                    f.name,
                    granularity="utterance",
                    extract_embedding=False,
                )
            
            e2v_scores = result[0]["scores"]
            emotion_8dim = self._map_9to8(e2v_scores)
            
            window_emotions.append(emotion_8dim)
            window_energies.append(energy)
        
        if not window_emotions:
            return EmotionResult(
                emotion_vector=[0.0] * 7 + [1.0],
                dominant_emotion="calm",
                dominant_score=1.0,
                segment_count=0,
                method="windowed",
            )
        
        # Energy-weighted average
        total_energy = sum(window_energies)
        weights = [e / total_energy for e in window_energies]
        
        avg_emotion = np.average(window_emotions, axis=0, weights=weights).tolist()
        
        # Find dominant
        dominant_idx = int(np.argmax(avg_emotion))
        dominant_emotion = EMOTION_NAMES[dominant_idx]
        dominant_score = avg_emotion[dominant_idx]
        
        return EmotionResult(
            emotion_vector=avg_emotion,
            dominant_emotion=dominant_emotion,
            dominant_score=dominant_score,
            segment_count=len(window_emotions),
            method="windowed",
            segment_emotions=window_emotions,
        )
    
    def _map_9to8(self, e2v_scores: List[float]) -> List[float]:
        """
        Map emotion2vec+ 9-class to our 8-dim system.
        
        emotion2vec+: [angry, disgusted, fearful, happy, neutral, other, sad, surprised, unknown]
        Our system:   [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
        
        Special handling:
        - "other" and "unknown" -> distributed to "calm"
        - "melancholic" = 0.7*sad + 0.3*neutral
        """
        our_emotions = [0.0] * 8
        
        # Direct mappings
        our_emotions[0] = e2v_scores[3]  # happy <- happy
        our_emotions[1] = e2v_scores[0]  # angry <- angry
        our_emotions[2] = e2v_scores[6]  # sad <- sad
        our_emotions[3] = e2v_scores[2]  # afraid <- fearful
        our_emotions[4] = e2v_scores[1]  # disgusted <- disgusted
        our_emotions[6] = e2v_scores[7]  # surprised <- surprised
        
        # Melancholic = weighted combination of sad and neutral
        our_emotions[5] = 0.7 * e2v_scores[6] + 0.3 * e2v_scores[4]
        
        # Calm = neutral + other + unknown (normalized)
        calm_score = e2v_scores[4] + e2v_scores[5] + e2v_scores[8]
        our_emotions[7] = min(1.0, calm_score)  # Cap at 1.0
        
        # Normalize to sum to 1 (soft distribution)
        total = sum(our_emotions)
        if total > 0:
            our_emotions = [e / total for e in our_emotions]
        else:
            our_emotions[7] = 1.0  # Default to calm
        
        return our_emotions
    
    def get_emotion_context(self, result: EmotionResult) -> str:
        """
        Generate emotion context string for LLM prompt.
        
        Args:
            result: EmotionResult from detect()
            
        Returns:
            String describing player emotion state
        """
        dominant = result.dominant_emotion
        score = result.dominant_score
        
        # Threshold-based descriptions
        if score > 0.7:
            intensity = "very"
        elif score > 0.5:
            intensity = "somewhat"
        else:
            intensity = "slightly"
        
        # Special cases
        if result.segment_count > 1:
            prefix = f"The players seem {intensity}"
        else:
            prefix = f"The player seems {intensity}"
        
        # Emotion descriptions
        descriptions = {
            "happy": "happy and engaged",
            "angry": "frustrated or annoyed",
            "sad": "disappointed or dejected",
            "afraid": "nervous or concerned",
            "disgusted": "put off or uncomfortable",
            "melancholic": "reflective or somber",
            "surprised": "surprised or taken aback",
            "calm": "calm and focused",
        }
        
        return f"{prefix} {descriptions.get(dominant, dominant)}."
    
    def is_frustrated(
        self, 
        result: EmotionResult, 
        angry_threshold: float = 0.5,
        sad_threshold: float = 0.6,
    ) -> bool:
        """
        Check if player shows frustration (for PASS conditions).
        
        Returns True if:
        - angry > angry_threshold
        - sad > sad_threshold (giving up feeling)
        """
        return (
            result.emotion_vector[1] > angry_threshold or  # angry
            result.emotion_vector[2] > sad_threshold       # sad
        )


# Convenience function for quick detection
def detect_player_emotion(
    audio: Union[str, Path, np.ndarray],
    mode: str = "auto",
    model_size: str = "base",
) -> EmotionResult:
    """
    Quick function to detect player emotion.
    
    Args:
        audio: Audio file path or numpy array
        mode: "auto", "single", "vad", or "windowed"
        model_size: "seed", "base", or "large"
    
    Returns:
        EmotionResult with 8-dim emotion vector
    """
    detector = PlayerEmotionDetector(model_size=model_size)
    detector.load()
    return detector.detect(audio, mode=mode)
