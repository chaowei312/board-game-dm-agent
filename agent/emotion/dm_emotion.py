"""
DM Emotion Mapping
==================

Maps Qwen3 output MOOD/NPC tokens to IndexTTS-2 emotion indices.

Two modes:
1. Narrator Mode (DM → Players):
   - Limited emotion range (never angry)
   - calm, happy, sad, ominous, surprised
   
2. NPC Mode (DM → Character):
   - Full 8-emotion range
   - Allows angry, disgusted, etc. for villains
"""

from typing import Optional, Tuple, Dict
from dataclasses import dataclass
from pathlib import Path


# IndexTTS-2 emotion indices
# These map to the trained emotion vectors in the TTS model
TTS_EMOTION_INDICES = {
    "happy": 0,
    "angry": 1,
    "sad": 2,
    "afraid": 3,
    "disgusted": 4,
    "melancholic": 5,
    "surprised": 6,
    "calm": 7,
}

# Alternative mood names mapped to base emotions
MOOD_ALIASES = {
    "ominous": "afraid",      # Ominous narration uses 'afraid' voice
    "excited": "happy",       # Excited maps to happy
    "neutral": "calm",        # Neutral is calm
    "mysterious": "calm",     # Mysterious stays calm
    "dramatic": "surprised",  # Dramatic moments
    "somber": "sad",          # Somber is sad
    "cheerful": "happy",      # Cheerful is happy
    "tense": "afraid",        # Tension uses afraid voice
}


@dataclass
class VoiceConfig:
    """Configuration for TTS voice synthesis."""
    emotion_index: int          # TTS emotion vector index
    voice_reference: str        # Path to voice reference audio
    character_name: Optional[str] = None  # NPC name if character voice
    
    @property
    def is_narrator(self) -> bool:
        return self.character_name is None


class DMEmotionMapper:
    """
    Maps parsed MOOD/NPC tokens to TTS emotion configuration.
    
    Narrator Mode Moods (DM speaking to players):
    - calm: Default narration, explanations
    - happy: Encouragement, celebration
    - sad: Tragic story moments
    - ominous: Building tension, foreshadowing
    - surprised: Reacting to player choices
    - NEVER angry (would be hostile to players)
    
    NPC Mode (DM voicing a character):
    - Full 8-emotion range allowed
    - angry, disgusted available for villains
    - Each NPC can have custom voice reference
    
    Usage:
        mapper = DMEmotionMapper(
            narrator_voice="voices/dm_narrator.wav",
            npc_voices={"Villain": "voices/villain.wav"}
        )
        
        # Narrator mode
        config = mapper.map_narrator_mood("ominous")
        
        # NPC mode
        config = mapper.map_npc_emotion("angry", "Villain")
    """
    
    # Allowed narrator moods (subset of emotions)
    NARRATOR_MOODS = {"calm", "happy", "sad", "ominous", "surprised"}
    
    # Full emotion range for NPCs
    NPC_EMOTIONS = set(TTS_EMOTION_INDICES.keys())
    
    def __init__(
        self,
        narrator_voice: str = "voices/dm_narrator.wav",
        npc_voices: Optional[Dict[str, str]] = None,
        default_npc_voice: str = "voices/npc_default.wav",
    ):
        self.narrator_voice = narrator_voice
        self.npc_voices = npc_voices or {}
        self.default_npc_voice = default_npc_voice
    
    def map_narrator_mood(self, mood: str) -> VoiceConfig:
        """
        Map narrator mood to TTS configuration.
        
        Args:
            mood: Mood from MOOD token (calm, happy, sad, ominous, surprised)
            
        Returns:
            VoiceConfig for TTS synthesis
        """
        mood = mood.lower()
        
        # Check for aliases
        if mood in MOOD_ALIASES:
            mood = MOOD_ALIASES[mood]
        
        # Validate narrator mood (block angry)
        if mood == "angry":
            mood = "calm"  # Fallback for policy violation
        
        if mood not in self.NARRATOR_MOODS:
            # Map to nearest valid mood
            if mood in TTS_EMOTION_INDICES:
                # It's a valid TTS emotion but not a narrator mood
                # Map to closest narrator mood
                mood = self._map_to_narrator_mood(mood)
            else:
                mood = "calm"  # Default fallback
        
        # Get TTS index
        base_emotion = MOOD_ALIASES.get(mood, mood)
        emotion_index = TTS_EMOTION_INDICES.get(base_emotion, TTS_EMOTION_INDICES["calm"])
        
        return VoiceConfig(
            emotion_index=emotion_index,
            voice_reference=self.narrator_voice,
            character_name=None,
        )
    
    def _map_to_narrator_mood(self, emotion: str) -> str:
        """Map a TTS emotion to the closest narrator mood."""
        mapping = {
            "angry": "calm",       # Never angry as narrator
            "disgusted": "calm",   # Disgust not narrator-appropriate
            "afraid": "ominous",   # Fear becomes ominous
            "melancholic": "sad",  # Melancholy becomes sad
        }
        return mapping.get(emotion, "calm")
    
    def map_npc_emotion(self, emotion: str, npc_name: str) -> VoiceConfig:
        """
        Map NPC emotion to TTS configuration.
        
        Args:
            emotion: Emotion from NPC token
            npc_name: Name of the character
            
        Returns:
            VoiceConfig for TTS synthesis
        """
        emotion = emotion.lower()
        
        # Check for aliases
        if emotion in MOOD_ALIASES:
            emotion = MOOD_ALIASES[emotion]
        
        # NPCs have full emotion range
        if emotion not in TTS_EMOTION_INDICES:
            emotion = "calm"  # Fallback
        
        emotion_index = TTS_EMOTION_INDICES[emotion]
        
        # Get character-specific voice or default
        voice_reference = self.npc_voices.get(npc_name, self.default_npc_voice)
        
        return VoiceConfig(
            emotion_index=emotion_index,
            voice_reference=voice_reference,
            character_name=npc_name,
        )
    
    def map_from_parsed(
        self,
        mood: Optional[str],
        npc: Optional[Tuple[str, str]],
    ) -> VoiceConfig:
        """
        Map from ActionParser output to TTS configuration.
        
        Args:
            mood: MOOD token value (if narrator mode)
            npc: (emotion, name) tuple (if NPC mode)
            
        Returns:
            VoiceConfig for TTS synthesis
        """
        if npc is not None:
            emotion, name = npc
            return self.map_npc_emotion(emotion, name)
        elif mood is not None:
            return self.map_narrator_mood(mood)
        else:
            # Default to calm narrator
            return self.map_narrator_mood("calm")
    
    def register_npc_voice(self, npc_name: str, voice_path: str) -> None:
        """Register a voice reference for an NPC."""
        self.npc_voices[npc_name] = voice_path
    
    def load_npc_voices_from_story(self, npc_definitions: list) -> None:
        """
        Load NPC voice references from story definitions.
        
        Args:
            npc_definitions: List of NPC definition dicts with 'name' and 'voice_reference'
        """
        for npc in npc_definitions:
            if isinstance(npc, dict):
                name = npc.get("name")
                voice = npc.get("voice_reference")
                if name and voice and Path(voice).exists():
                    self.npc_voices[name] = voice


def get_emotion_description(emotion_index: int) -> str:
    """Get human-readable description for an emotion index."""
    descriptions = {
        0: "Happy - joyful, encouraging",
        1: "Angry - aggressive, confrontational",
        2: "Sad - melancholic, somber",
        3: "Afraid - tense, ominous",
        4: "Disgusted - repulsed, contemptuous",
        5: "Melancholic - wistful, nostalgic",
        6: "Surprised - astonished, dramatic",
        7: "Calm - neutral, measured",
    }
    return descriptions.get(emotion_index, "Unknown emotion")

