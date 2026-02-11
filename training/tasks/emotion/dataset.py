"""Dataset classes for emotion training."""

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from training.common.data_utils import (
    load_audio,
    load_manifest,
    AudioSample,
    AudioMixer,
    pad_or_trim,
    emotion_to_vector,
)


class EmotionDataset(Dataset):
    """
    Dataset for emotion recognition training.
    
    Supports:
    - Single-speaker samples from public datasets
    - On-the-fly multi-speaker mixing for robustness
    """
    
    def __init__(
        self,
        manifest_path: Union[str, Path],
        sample_rate: int = 16000,
        max_audio_length: int = 160000,  # 10 seconds at 16kHz
        use_mixing: bool = True,
        mix_probability: float = 0.5,
        max_speakers: int = 4,
        augment: bool = True,
    ):
        """
        Args:
            manifest_path: Path to JSONL manifest file
            sample_rate: Target sample rate
            max_audio_length: Maximum audio length in samples
            use_mixing: Enable multi-speaker mixing augmentation
            mix_probability: Probability of mixing (when use_mixing=True)
            max_speakers: Maximum speakers to mix
            augment: Enable basic augmentation (noise, volume)
        """
        self.manifest_path = Path(manifest_path)
        self.sample_rate = sample_rate
        self.max_audio_length = max_audio_length
        self.use_mixing = use_mixing
        self.mix_probability = mix_probability
        self.augment = augment
        
        # Load manifest
        self.samples = load_manifest(manifest_path)
        
        # Setup mixer
        if use_mixing:
            self.mixer = AudioMixer(
                target_sr=sample_rate,
                max_speakers=max_speakers,
                min_speakers=2,
            )
        else:
            self.mixer = None
        
        # Preload audio paths base directory
        self.base_dir = self.manifest_path.parent
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def _load_sample(self, idx: int) -> AudioSample:
        """Load a single sample."""
        item = self.samples[idx]
        
        # Resolve audio path
        audio_path = item["audio_path"]
        if not Path(audio_path).is_absolute():
            audio_path = self.base_dir / audio_path
        
        # Load audio
        audio, _ = load_audio(audio_path, target_sr=self.sample_rate)
        
        # Get emotion - prefer emotion_vector if available (pre-computed 8-dim)
        if "emotion_vector" in item:
            emotion = item["emotion_vector"]
        else:
            emotion = item.get("emotion", "neutral")
        
        return AudioSample(
            audio=audio,
            sample_rate=self.sample_rate,
            emotion=emotion,
            text=item.get("text"),
            source=item.get("source"),
        )
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single (potentially mixed) sample."""
        
        # Decide whether to mix
        if self.use_mixing and self.mixer and random.random() < self.mix_probability:
            # Multi-speaker mix
            n_speakers = random.randint(2, self.mixer.max_speakers)
            indices = random.sample(range(len(self.samples)), n_speakers)
            samples = [self._load_sample(i) for i in indices]
            
            audio, emotion = self.mixer.mix_samples(samples)
        else:
            # Single speaker
            sample = self._load_sample(idx)
            audio = sample.audio
            emotion = emotion_to_vector(sample.emotion)
        
        # Augmentation
        if self.augment:
            audio = self._augment(audio)
        
        # Pad or trim
        audio = pad_or_trim(audio, self.max_audio_length)
        
        return {
            "audio": torch.tensor(audio, dtype=torch.float32),
            "emotion": torch.tensor(emotion, dtype=torch.float32),
        }
    
    def _augment(self, audio: np.ndarray) -> np.ndarray:
        """Apply basic augmentation."""
        # Random volume
        volume = random.uniform(0.8, 1.2)
        audio = audio * volume
        
        # Random noise
        if random.random() < 0.3:
            noise_level = random.uniform(0.001, 0.01)
            noise = np.random.randn(*audio.shape) * noise_level
            audio = audio + noise
        
        # Clip
        audio = np.clip(audio, -1.0, 1.0)
        
        return audio


def create_dataloaders(
    train_manifest: str,
    val_manifest: str,
    batch_size: int = 32,
    num_workers: int = 4,
    use_mixing: bool = True,
    **dataset_kwargs
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation dataloaders.
    
    Args:
        train_manifest: Path to training manifest
        val_manifest: Path to validation manifest
        batch_size: Batch size
        num_workers: Number of dataloader workers
        use_mixing: Enable multi-speaker mixing for training (always False for val)
        **dataset_kwargs: Additional arguments for EmotionDataset
        
    Returns:
        (train_loader, val_loader)
    """
    # Remove use_mixing from kwargs if passed (we handle it explicitly)
    dataset_kwargs.pop('use_mixing', None)
    
    train_dataset = EmotionDataset(
        train_manifest,
        use_mixing=use_mixing,  # Respect config setting
        augment=True,
        **dataset_kwargs
    )
    
    val_dataset = EmotionDataset(
        val_manifest,
        use_mixing=False,  # NEVER mix for validation (need clean evaluation)
        augment=False,
        **dataset_kwargs
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return train_loader, val_loader


def prepare_manifest_from_ravdess(
    ravdess_dir: Union[str, Path],
    output_path: Union[str, Path],
) -> None:
    """
    Prepare manifest from RAVDESS dataset.
    
    RAVDESS filename format: 
    XX-XX-XX-XX-XX-XX-XX.wav
    - 01 = modality (01 = full-AV, 02 = video-only, 03 = audio-only)
    - 02 = vocal channel (01 = speech, 02 = song)
    - 03 = emotion (01 = neutral, 02 = calm, 03 = happy, 04 = sad, 
                    05 = angry, 06 = fearful, 07 = disgust, 08 = surprised)
    - 04 = emotional intensity (01 = normal, 02 = strong)
    - 05 = statement (01 = "Kids are talking by the door", 02 = "Dogs are sitting by the door")
    - 06 = repetition (01 = 1st, 02 = 2nd)
    - 07 = actor (01 to 24)
    """
    ravdess_dir = Path(ravdess_dir)
    
    # RAVDESS emotion mapping
    ravdess_emotions = {
        "01": "neutral",
        "02": "calm", 
        "03": "happy",
        "04": "sad",
        "05": "angry",
        "06": "fearful",
        "07": "disgust",
        "08": "surprised",
    }
    
    samples = []
    for audio_file in ravdess_dir.glob("**/*.wav"):
        parts = audio_file.stem.split("-")
        if len(parts) >= 3:
            emotion_code = parts[2]
            emotion = ravdess_emotions.get(emotion_code, "neutral")
            
            samples.append({
                "audio_path": str(audio_file),
                "emotion": emotion,
                "source": "ravdess",
                "actor": parts[6] if len(parts) > 6 else None,
            })
    
    # Shuffle and save
    random.shuffle(samples)
    
    with open(output_path, 'w') as f:
        for sample in samples:
            f.write(json.dumps(sample) + '\n')
    
    print(f"Created manifest with {len(samples)} samples: {output_path}")


def prepare_manifest_from_esd(
    esd_dir: Union[str, Path],
    output_path: Union[str, Path],
    language: str = "English",
) -> None:
    """
    Prepare manifest from ESD (Emotional Speech Database).
    
    ESD structure:
    - {speaker_id}/{emotion}/{wav_files}
    """
    esd_dir = Path(esd_dir)
    
    # ESD emotions
    esd_emotions = ["Angry", "Happy", "Neutral", "Sad", "Surprise"]
    
    samples = []
    for emotion in esd_emotions:
        emotion_dir = esd_dir / language / emotion
        if emotion_dir.exists():
            for audio_file in emotion_dir.glob("**/*.wav"):
                samples.append({
                    "audio_path": str(audio_file),
                    "emotion": emotion.lower(),
                    "source": "esd",
                    "language": language,
                })
    
    random.shuffle(samples)
    
    with open(output_path, 'w') as f:
        for sample in samples:
            f.write(json.dumps(sample) + '\n')
    
    print(f"Created manifest with {len(samples)} samples: {output_path}")

