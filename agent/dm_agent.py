"""
DM Agent Orchestrator
=====================

Main entry point for the Dungeon Master Agent pipeline.
Coordinates all components: voice I/O, emotion detection, LLM generation,
RAG retrieval, and game state management.

Pipeline Flow:
    Audio → ASR → Player Emotion (MLEP)
                        ↓
    [player_text, emotion_vector, RAG context]
                        ↓
                   Qwen3 + LoRA
                        ↓
    [response_text, MOOD token, action token]
                        ↓
    TTS (with emotion) → Audio Output
                        ↓
    Section Manager → Game State Update
"""

from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field
from pathlib import Path
import asyncio
import time
import json

import torch

# Core components
from .core import (
    ContextManager,
    ActionParser,
    ParsedOutput,
    SectionManager,
    GameSection,
    ActionType,
)
from .core.llm_engine import LLMEngine, LLMConfig

# Emotion subsystem
from .emotion import (
    PlayerEmotionDetector,
    DMEmotionMapper,
    EmotionVector,
    VoiceConfig,
)

# Voice I/O
from .voice.speech_to_text import SpeechToText
from .voice.text_to_speech import TextToSpeech

# RAG
from .rag.retriever import Retriever, RetrievalResult
from .rag.access_control import AccessController


@dataclass
class DMConfig:
    """Configuration for the DM Agent."""
    # Model paths
    llm_model: str = "Qwen/Qwen3-4B"
    llm_lora_checkpoint: Optional[str] = None
    asr_model_path: str = "models/checkpoints/asr/Qwen3-ASR-1.7B"
    tts_model_path: str = "models/checkpoints/tts/IndexTTS-2"
    emotion_model_size: str = "base"  # Options: "seed", "base", "large"
    
    # Component toggles
    tts_enabled: bool = True
    asr_enabled: bool = True
    rag_enabled: bool = True
    emotion_enabled: bool = True
    
    # RAG settings
    vector_store_path: str = "data/vector_store"
    rag_top_k: int = 5
    
    # Context settings
    max_summary_tokens: int = 1024
    max_active_tokens: int = 512
    max_active_turns: int = 10
    
    # Generation settings
    max_new_tokens: int = 512
    temperature: float = 0.7
    
    # Voice settings
    narrator_voice: str = "voices/dm_narrator.wav"
    default_npc_voice: str = "voices/npc_default.wav"
    
    # Emotion thresholds
    angry_threshold: float = 0.7
    angry_turns_for_pass: int = 3
    emotion_detection_threshold: float = 0.3
    
    # Paths
    audio_output_dir: str = "data/audio_output"
    
    # Device
    device: str = "cuda"


@dataclass
class DMResponse:
    """Response from the DM Agent."""
    text: str                               # Clean response text
    audio_path: Optional[str] = None        # Path to synthesized audio
    emotion: str = "calm"                   # DM emotion used
    action: ActionType = ActionType.CONTINUE  # Action taken
    action_param: Optional[str] = None      # Action parameter
    game_state_changed: bool = False        # Whether state transition occurred
    current_section: str = ""               # Current section ID
    hint_given: Optional[int] = None        # Hint level if hint was given
    player_emotion: Optional[Dict[str, float]] = None  # Detected player emotion
    processing_time_ms: float = 0           # End-to-end latency
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "text": self.text,
            "audio_path": self.audio_path,
            "emotion": self.emotion,
            "action": self.action.value,
            "action_param": self.action_param,
            "game_state_changed": self.game_state_changed,
            "current_section": self.current_section,
            "hint_given": self.hint_given,
            "player_emotion": self.player_emotion,
            "processing_time_ms": self.processing_time_ms,
        }


@dataclass
class FrustrationTracker:
    """Tracks player frustration for <PASS> conditions."""
    angry_turns: int = 0
    puzzle_start_time: Dict[str, float] = field(default_factory=dict)
    
    def record_turn(self, emotion: Optional[EmotionVector], threshold: float = 0.7) -> None:
        """Record a turn's emotion state."""
        if emotion and emotion.angry > threshold:
            self.angry_turns += 1
        else:
            self.angry_turns = 0  # Reset on non-angry turn
    
    def start_puzzle(self, puzzle_id: str) -> None:
        """Start timing a puzzle attempt."""
        self.puzzle_start_time[puzzle_id] = time.time()
    
    def get_puzzle_time_minutes(self, puzzle_id: str) -> float:
        """Get time spent on a puzzle in minutes."""
        start = self.puzzle_start_time.get(puzzle_id, time.time())
        return (time.time() - start) / 60


class DMAgent:
    """
    Unified Dungeon Master Agent.
    
    Orchestrates all components for voice-interactive game mastering:
    - ASR for voice input transcription
    - MLEP probe for player emotion detection
    - Qwen3 + LoRA for response generation
    - TTS for emotional voice output
    - RAG for context retrieval with access control
    - Section Manager for game state tracking
    
    Usage:
        agent = DMAgent(DMConfig())
        await agent.initialize()
        agent.load_story("path/to/story.yaml")
        
        # Process player turns
        response = await agent.process_turn(audio_input=audio_tensor)
        # or
        response = await agent.process_turn(text_input="I examine the door")
    """
    
    def __init__(self, config: Optional[DMConfig] = None):
        self.config = config or DMConfig()
        
        # Components (initialized in initialize())
        self._llm: Optional[LLMEngine] = None
        self._tts: Optional[TextToSpeech] = None
        self._asr: Optional[SpeechToText] = None
        self._retriever: Optional[Retriever] = None
        self._emotion_detector: Optional[PlayerEmotionDetector] = None
        
        # Core components
        self._context_manager: Optional[ContextManager] = None
        self._action_parser: Optional[ActionParser] = None
        self._section_manager: Optional[SectionManager] = None
        self._dm_emotion_mapper: Optional[DMEmotionMapper] = None
        self._access_controller: Optional[AccessController] = None
        
        # State tracking
        self._frustration_tracker = FrustrationTracker()
        self._initialized = False
        self._story_loaded = False
    
    async def initialize(self) -> None:
        """Initialize all components based on config."""
        if self._initialized:
            return
        
        # Initialize core components
        self._context_manager = ContextManager(
            max_summary_tokens=self.config.max_summary_tokens,
            max_active_tokens=self.config.max_active_tokens,
            max_active_turns=self.config.max_active_turns,
        )
        
        self._action_parser = ActionParser()
        self._section_manager = SectionManager()
        self._access_controller = AccessController()
        
        self._dm_emotion_mapper = DMEmotionMapper(
            narrator_voice=self.config.narrator_voice,
            default_npc_voice=self.config.default_npc_voice,
        )
        
        # Initialize models
        await self._init_llm()
        
        if self.config.asr_enabled:
            await self._init_asr()
        
        if self.config.tts_enabled:
            await self._init_tts()
        
        if self.config.emotion_enabled:
            await self._init_emotion_detector()
        
        if self.config.rag_enabled:
            await self._init_rag()
        
        self._initialized = True
    
    async def _init_llm(self) -> None:
        """Initialize LLM engine."""
        self._llm = LLMEngine(LLMConfig(
            base_model=self.config.llm_model,
            lora_checkpoint=self.config.llm_lora_checkpoint,
            device=self.config.device,
            max_new_tokens=self.config.max_new_tokens,
            temperature=self.config.temperature,
        ))
        # Load in thread to not block
        await asyncio.get_event_loop().run_in_executor(None, self._llm.load)
    
    async def _init_asr(self) -> None:
        """Initialize ASR."""
        self._asr = SpeechToText(
            model_path=self.config.asr_model_path,
            device=self.config.device,
        )
        await asyncio.get_event_loop().run_in_executor(None, self._asr.load)
    
    async def _init_tts(self) -> None:
        """Initialize TTS."""
        self._tts = TextToSpeech(
            model_path=self.config.tts_model_path,
            device=self.config.device,
            output_dir=self.config.audio_output_dir,
        )
        await asyncio.get_event_loop().run_in_executor(None, self._tts.load)
    
    async def _init_emotion_detector(self) -> None:
        """Initialize emotion detector (emotion2vec+ base)."""
        self._emotion_detector = PlayerEmotionDetector(
            model_size=self.config.emotion_model_size,
            device=self.config.device,
        )
        await asyncio.get_event_loop().run_in_executor(None, self._emotion_detector.load)
    
    async def _init_rag(self) -> None:
        """Initialize RAG retriever."""
        from .rag.embedder import Embedder
        
        embedder = Embedder()
        self._retriever = Retriever(
            vector_store_path=self.config.vector_store_path,
            embedder=embedder,
            top_k=self.config.rag_top_k,
        )
        await asyncio.get_event_loop().run_in_executor(None, self._retriever.load)
    
    def load_story(self, story_path: str) -> None:
        """
        Load a game story from YAML file.
        
        Args:
            story_path: Path to story YAML file
        """
        self._ensure_initialized()
        
        # Load story into section manager
        self._section_manager.load_story(story_path)
        
        # Initialize context with first section
        section = self._section_manager.get_current_section()
        self._context_manager.update_prefill(
            section_id=section.id,
            section_description=section.description,
            objectives=[o.description for o in section.objectives],
            npcs=[{"name": n.name, "personality": n.personality} for n in section.npcs],
            visible_context=section.visible_context,
            constraints=section.constraints,
        )
        
        # Update access control
        self._access_controller.update_state(
            current_section=section.id,
            visited_sections=self._section_manager.get_allowed_sections(),
        )
        
        # Register NPC knowledge
        for npc in section.npcs:
            self._access_controller.register_npc_knowledge(
                npc.id, npc.knowledge_access
            )
        
        # Load NPC voices
        npc_defs = [
            {"name": n.name, "voice_reference": n.voice_reference}
            for n in section.npcs if n.voice_reference
        ]
        self._dm_emotion_mapper.load_npc_voices_from_story(npc_defs)
        
        self._story_loaded = True
    
    async def process_turn(
        self,
        audio_input: Optional[torch.Tensor] = None,
        text_input: Optional[str] = None,
    ) -> DMResponse:
        """
        Process one turn of player-DM interaction.
        
        Args:
            audio_input: Audio tensor [audio_length] at 16kHz
            text_input: Text input (used if no audio)
            
        Returns:
            DMResponse with text, audio, action, and state info
        """
        self._ensure_initialized()
        self._ensure_story_loaded()
        
        start_time = time.time()
        
        # 1. Process input
        player_text, player_emotion = await self._process_input(audio_input, text_input)
        
        if not player_text:
            return DMResponse(
                text="I didn't catch that. Could you repeat?",
                processing_time_ms=(time.time() - start_time) * 1000,
            )
        
        # 2. Track frustration
        self._frustration_tracker.record_turn(
            player_emotion, self.config.angry_threshold
        )
        
        # 3. Retrieve context
        rag_context = await self._retrieve_context(player_text)
        
        # 4. Build prompt and generate
        prompt = self._context_manager.build_prompt(
            player_input=player_text,
            player_emotion=player_emotion.to_dict() if player_emotion else None,
            rag_context=rag_context,
        )
        
        raw_response = await asyncio.get_event_loop().run_in_executor(
            None, self._llm.generate, prompt
        )
        
        # 5. Parse output
        parsed = self._action_parser.parse(raw_response)
        
        # 6. Post-process actions
        game_state_changed, hint_given = await self._process_action(parsed)
        
        # 7. Update context
        self._context_manager.append_turn(
            role="player",
            content=player_text,
            emotion=player_emotion.to_dict() if player_emotion else None,
        )
        self._context_manager.append_turn(
            role="dm",
            content=parsed.text,
            action=parsed.action.value,
        )
        
        # 8. Synthesize speech
        audio_path = None
        voice_config = self._dm_emotion_mapper.map_from_parsed(parsed.mood, parsed.npc)
        
        if self.config.tts_enabled and self._tts:
            audio_path = await self._synthesize_speech(parsed.text, voice_config)
        
        # Build response
        response = DMResponse(
            text=parsed.text,
            audio_path=audio_path,
            emotion=parsed.mood or (parsed.npc[0] if parsed.npc else "calm"),
            action=parsed.action,
            action_param=parsed.action_param,
            game_state_changed=game_state_changed,
            current_section=self._section_manager.get_current_section().id,
            hint_given=hint_given,
            player_emotion=player_emotion.to_dict() if player_emotion else None,
            processing_time_ms=(time.time() - start_time) * 1000,
        )
        
        return response
    
    async def _process_input(
        self,
        audio: Optional[torch.Tensor],
        text: Optional[str],
    ) -> tuple[Optional[str], Optional[EmotionVector]]:
        """Process player input to get text and emotion."""
        player_text = text
        player_emotion = None
        
        if audio is not None:
            # Transcribe audio
            if self._asr:
                player_text = await self._asr.transcribe_from_tensor(audio)
            
            # Detect emotion
            if self._emotion_detector:
                player_emotion = self._emotion_detector.detect(audio)
        
        return player_text, player_emotion
    
    async def _retrieve_context(self, query: str) -> str:
        """Retrieve relevant context with access control."""
        if not self._retriever:
            return ""
        
        results = await self._retriever.retrieve(query)
        
        # Filter through access control
        filtered = self._access_controller.filter_results(results)
        
        if not filtered:
            return ""
        
        # Format context
        context_parts = []
        for result in filtered[:5]:
            context_parts.append(f"- {result.text}")
        
        return "\n".join(context_parts)
    
    async def _process_action(self, parsed: ParsedOutput) -> tuple[bool, Optional[int]]:
        """Process action tokens and update game state."""
        game_state_changed = False
        hint_given = None
        
        if parsed.action == ActionType.END_SECTION:
            if self._section_manager.can_end_section():
                new_section = self._section_manager.transition_to_next()
                if new_section:
                    self._on_section_transition(new_section)
                    game_state_changed = True
        
        elif parsed.action == ActionType.HINT:
            hint_given = parsed.hint_level
            if hint_given:
                puzzles = self._section_manager.get_puzzle_for_section()
                if puzzles:
                    self._context_manager.record_hint_given(puzzles[0].id, hint_given)
        
        elif parsed.action == ActionType.ROLL:
            skill = parsed.roll_skill
            if skill:
                self._section_manager.request_roll(skill)
        
        elif parsed.action == ActionType.COMBAT:
            self._section_manager.start_combat()
            game_state_changed = True
        
        elif parsed.action == ActionType.PASS:
            # Validate PASS conditions
            if self._can_reveal_solution():
                game_state_changed = True
        
        # Check objective triggers
        triggered = self._section_manager.check_objective_triggers(parsed.text)
        if triggered:
            for obj_id in triggered:
                self._context_manager.mark_objective_complete(obj_id)
        
        return game_state_changed, hint_given
    
    def _can_reveal_solution(self) -> bool:
        """Check if <PASS> conditions are met."""
        # Condition 1: High frustration
        if self._frustration_tracker.angry_turns >= self.config.angry_turns_for_pass:
            return True
        
        # Condition 2: All hints exhausted
        puzzles = self._section_manager.get_puzzle_for_section()
        if puzzles:
            puzzle = puzzles[0]
            if self._section_manager.can_reveal_solution(puzzle.id):
                return True
        
        return False
    
    def _on_section_transition(self, new_section: GameSection) -> None:
        """Handle section transition."""
        self._context_manager.on_section_transition(
            new_section_id=new_section.id,
            new_section_description=new_section.description,
            new_objectives=[o.description for o in new_section.objectives],
            new_npcs=[{"name": n.name, "personality": n.personality} for n in new_section.npcs],
            new_visible_context=new_section.visible_context,
        )
        
        self._access_controller.update_state(
            current_section=new_section.id,
            visited_sections=self._section_manager.get_allowed_sections(),
        )
    
    async def _synthesize_speech(
        self,
        text: str,
        voice_config: VoiceConfig,
    ) -> Optional[str]:
        """Synthesize speech with emotion."""
        try:
            return await self._tts.synthesize(
                text=text,
                voice_reference=voice_config.voice_reference,
                emotion=voice_config.emotion_index,
            )
        except Exception as e:
            print(f"TTS synthesis failed: {e}")
            return None
    
    # State management
    
    def get_game_state(self) -> Dict[str, Any]:
        """Get current game state snapshot."""
        self._ensure_initialized()
        
        state = self._section_manager.get_game_state()
        section = self._section_manager.get_current_section()
        
        return {
            "current_section": {
                "id": section.id,
                "name": section.name,
                "objectives": [
                    {"id": o.id, "description": o.description, "status": o.status.value}
                    for o in section.objectives
                ],
            },
            "visited_sections": list(state.visited_sections),
            "player_inventory": state.player_inventory,
            "npc_relationships": state.npc_relationships,
            "hints_given": state.hints_given,
            "combat_active": state.combat_active,
        }
    
    def save_session(self, path: str) -> None:
        """Save current session for resume."""
        self._ensure_initialized()
        
        session_data = {
            "section_manager": self._section_manager.get_game_state().__dict__,
            "context": self._context_manager.to_dict(),
            "frustration": {
                "angry_turns": self._frustration_tracker.angry_turns,
                "puzzle_times": self._frustration_tracker.puzzle_start_time,
            },
        }
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(session_data, f, indent=2, default=str)
    
    def load_session(self, path: str) -> None:
        """Resume from saved session."""
        self._ensure_initialized()
        
        with open(path, 'r', encoding='utf-8') as f:
            session_data = json.load(f)
        
        # Restore context
        self._context_manager = ContextManager.from_dict(
            session_data["context"],
            max_summary_tokens=self.config.max_summary_tokens,
            max_active_tokens=self.config.max_active_tokens,
        )
        
        # Restore frustration
        frust = session_data.get("frustration", {})
        self._frustration_tracker.angry_turns = frust.get("angry_turns", 0)
        self._frustration_tracker.puzzle_start_time = frust.get("puzzle_times", {})
    
    def reset(self) -> None:
        """Reset agent for new game."""
        if self._context_manager:
            self._context_manager.reset()
        if self._section_manager:
            self._section_manager._state = None
        self._frustration_tracker = FrustrationTracker()
        self._story_loaded = False
    
    def _ensure_initialized(self) -> None:
        """Ensure agent is initialized."""
        if not self._initialized:
            raise RuntimeError("Agent not initialized. Call initialize() first.")
    
    def _ensure_story_loaded(self) -> None:
        """Ensure a story is loaded."""
        if not self._story_loaded:
            raise RuntimeError("No story loaded. Call load_story() first.")
