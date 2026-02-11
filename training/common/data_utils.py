"""Data utilities for audio processing and mixing."""

import json
import random
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
from dataclasses import dataclass

import numpy as np
import torch
import soundfile as sf
from scipy import signal


@dataclass
class AudioSample:
    """Single audio sample with metadata."""
    audio: np.ndarray
    sample_rate: int
    emotion: List[float]  # 8-dim vector
    text: Optional[str] = None
    source: Optional[str] = None


def load_audio(
    path: Union[str, Path],
    target_sr: int = 16000,
    mono: bool = True
) -> Tuple[np.ndarray, int]:
    """
    Load audio file and resample.
    
    Uses soundfile + scipy (Windows-compatible, no torchaudio needed).
    
    Args:
        path: Path to audio file
        target_sr: Target sample rate
        mono: Convert to mono
        
    Returns:
        (audio_array, sample_rate)
    """
    # Load with soundfile
    waveform, sr = sf.read(str(path), dtype='float32')
    
    # Convert to mono if stereo
    if mono and len(waveform.shape) > 1 and waveform.shape[1] > 1:
        waveform = waveform.mean(axis=1)
    
    # Resample with scipy if needed
    if sr != target_sr:
        num_samples = int(len(waveform) * target_sr / sr)
        waveform = signal.resample(waveform, num_samples)
    
    return waveform.astype(np.float32), target_sr


def save_manifest(samples: List[Dict], path: Union[str, Path]) -> None:
    """Save manifest file in JSONL format."""
    with open(path, 'w') as f:
        for sample in samples:
            f.write(json.dumps(sample) + '\n')


def load_manifest(path: Union[str, Path]) -> List[Dict]:
    """Load manifest file in JSONL format."""
    samples = []
    with open(path, 'r') as f:
        for line in f:
            samples.append(json.loads(line.strip()))
    return samples


# Emotion mapping: [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
EMOTION_TO_INDEX = {
    "happy": 0, "joy": 0, "happiness": 0,
    "angry": 1, "anger": 1,
    "sad": 2, "sadness": 2,
    "afraid": 3, "fear": 3, "fearful": 3,
    "disgusted": 4, "disgust": 4,
    "melancholic": 5,
    "surprised": 6, "surprise": 6,
    "calm": 7, "neutral": 7,
}


def emotion_to_vector(emotion: Union[str, List[float], dict]) -> np.ndarray:
    """
    Convert emotion label to 8-dim vector (standalone function).
    
    TTS order: [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
    
    Args:
        emotion: Can be:
            - string label (e.g., "happy", "angry")
            - list of 8 floats
            - numpy array of 8 floats
    """
    if isinstance(emotion, np.ndarray):
        return emotion.astype(np.float32)
    
    if isinstance(emotion, list):
        return np.array(emotion, dtype=np.float32)
    
    # String label
    vector = np.zeros(8, dtype=np.float32)
    emotion_lower = str(emotion).lower()
    if emotion_lower in EMOTION_TO_INDEX:
        vector[EMOTION_TO_INDEX[emotion_lower]] = 1.0
    else:
        vector[7] = 1.0  # Default to calm/neutral
    return vector


class AudioMixer:
    """
    Mix multiple audio samples to simulate multi-speaker scenarios.
    
    Used for creating synthetic training data for emotion detection
    in noisy, multi-speaker environments.
    """
    
    def __init__(
        self,
        target_sr: int = 16000,
        max_speakers: int = 4,
        min_speakers: int = 1,
        max_offset_sec: float = 1.0,
        volume_range: Tuple[float, float] = (0.5, 1.0),
    ):
        self.target_sr = target_sr
        self.max_speakers = max_speakers
        self.min_speakers = min_speakers
        self.max_offset_samples = int(max_offset_sec * target_sr)
        self.volume_range = volume_range
    
    def mix_samples(
        self,
        samples: List[AudioSample],
        weight_by_energy: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Mix multiple audio samples.
        
        Args:
            samples: List of AudioSample objects
            weight_by_energy: Weight emotion by speaker energy
            
        Returns:
            (mixed_audio, averaged_emotion_vector)
        """
        if not samples:
            raise ValueError("Need at least one sample to mix")
        
        # Calculate max length with offsets
        max_len = max(len(s.audio) for s in samples) + self.max_offset_samples
        mixed = np.zeros(max_len, dtype=np.float32)
        
        emotions = []
        energies = []
        
        for sample in samples:
            # Random offset
            offset = random.randint(0, self.max_offset_samples)
            
            # Random volume
            volume = random.uniform(*self.volume_range)
            
            # Add to mix
            end = offset + len(sample.audio)
            mixed[offset:end] += sample.audio * volume
            
            # Track emotion and energy (use standalone function)
            emotion_vec = emotion_to_vector(sample.emotion)
            emotions.append(emotion_vec)
            energies.append(np.sqrt(np.mean(sample.audio ** 2)) * volume)
        
        # Normalize mixed audio
        max_val = np.max(np.abs(mixed))
        if max_val > 0:
            mixed = mixed / max_val * 0.95  # Leave headroom
        
        # Compute weighted average emotion
        emotions = np.stack(emotions)
        if weight_by_energy and sum(energies) > 0:
            weights = np.array(energies) / sum(energies)
            avg_emotion = np.average(emotions, axis=0, weights=weights)
        else:
            avg_emotion = np.mean(emotions, axis=0)
        
        # Normalize emotion to sum to 1
        if avg_emotion.sum() > 0:
            avg_emotion = avg_emotion / avg_emotion.sum()
        
        return mixed, avg_emotion
    
    def create_mixed_batch(
        self,
        dataset: List[AudioSample],
        batch_size: int = 32,
        mix_probability: float = 0.5
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Create a batch of potentially mixed samples.
        
        Args:
            dataset: List of single-speaker samples
            batch_size: Number of samples to generate
            mix_probability: Probability of mixing (vs single speaker)
            
        Returns:
            List of (audio, emotion_vector) tuples
        """
        batch = []
        
        for _ in range(batch_size):
            if random.random() < mix_probability:
                # Mix multiple speakers
                n_speakers = random.randint(self.min_speakers, self.max_speakers)
                samples = random.sample(dataset, min(n_speakers, len(dataset)))
                audio, emotion = self.mix_samples(samples)
            else:
                # Single speaker
                sample = random.choice(dataset)
                audio = sample.audio.copy()
                emotion = emotion_to_vector(sample.emotion)
            
            batch.append((audio, emotion))
        
        return batch


def pad_or_trim(audio: np.ndarray, target_length: int) -> np.ndarray:
    """Pad or trim audio to target length."""
    if len(audio) > target_length:
        return audio[:target_length]
    elif len(audio) < target_length:
        return np.pad(audio, (0, target_length - len(audio)))
    return audio


def collate_audio_batch(
    batch: List[Tuple[np.ndarray, np.ndarray]],
    max_length: Optional[int] = None
) -> Dict[str, torch.Tensor]:
    """
    Collate batch of audio samples.
    
    Args:
        batch: List of (audio, emotion) tuples
        max_length: Max audio length (pad/trim to this)
        
    Returns:
        Dictionary with 'audio' and 'emotion' tensors
    """
    audios, emotions = zip(*batch)
    
    # Find max length in batch
    if max_length is None:
        max_length = max(len(a) for a in audios)
    
    # Pad/trim and stack
    padded_audios = [pad_or_trim(a, max_length) for a in audios]
    
    return {
        "audio": torch.tensor(np.stack(padded_audios), dtype=torch.float32),
        "emotion": torch.tensor(np.stack(emotions), dtype=torch.float32),
        "lengths": torch.tensor([len(a) for a in audios], dtype=torch.long),
    }

