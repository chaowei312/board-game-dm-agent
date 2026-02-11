"""
Context Manager
===============

Manages the 3-layer context architecture for LLM prompting:
- Prefill: Section description, objectives, NPCs, constraints
- Summary: Compressed conversation history, key decisions
- Active: Recent dialogue turns, current player message

Designed for KV-cache efficiency with clear refresh policies.
"""

from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from collections import deque
import json


@dataclass
class ConversationTurn:
    """A single turn in the conversation."""
    role: str  # "player" or "dm"
    content: str
    emotion: Optional[Dict[str, float]] = None  # Player emotion if available
    action: Optional[str] = None  # DM action token if any
    timestamp: Optional[float] = None


@dataclass
class ContextLayers:
    """The three context layers for LLM prompting."""
    prefill: str     # Section description, objectives, NPCs, constraints
    summary: str     # Compressed conversation history, key decisions
    active: str      # Recent dialogue turns, current player message
    
    def total_length(self) -> int:
        """Approximate token count (rough estimate: 4 chars per token)."""
        total_chars = len(self.prefill) + len(self.summary) + len(self.active)
        return total_chars // 4


@dataclass
class PersistentState:
    """Game state that persists across section transitions."""
    player_inventory: List[str] = field(default_factory=list)
    npc_relationships: Dict[str, str] = field(default_factory=dict)  # npc_id -> relationship_status
    completed_objectives: List[str] = field(default_factory=list)
    story_flags: Dict[str, Any] = field(default_factory=dict)
    hints_given: Dict[str, int] = field(default_factory=dict)  # puzzle_id -> hint_level


class ContextManager:
    """
    Manages KV-cache-aware context for efficient LLM inference.
    
    Refresh Policy:
    - Prefill: On section transition (new section content)
    - Summary: Rolling update (compress old active turns)
    - Active: Every turn (append new, evict old to summary)
    
    Usage:
        ctx_mgr = ContextManager(max_summary_tokens=1024, max_active_tokens=512)
        ctx_mgr.update_prefill(section)
        
        # Each turn:
        ctx_mgr.append_turn("player", player_message, player_emotion)
        prompt = ctx_mgr.build_prompt(player_input, rag_context)
        # ... get LLM response ...
        ctx_mgr.append_turn("dm", dm_response, action=parsed_action)
    """
    
    def __init__(
        self,
        max_summary_tokens: int = 1024,
        max_active_tokens: int = 512,
        max_active_turns: int = 10,
        system_prompt: Optional[str] = None,
    ):
        self.max_summary_tokens = max_summary_tokens
        self.max_active_tokens = max_active_tokens
        self.max_active_turns = max_active_turns
        
        # Default system prompt for DM behavior
        self.system_prompt = system_prompt or self._default_system_prompt()
        
        # Context layers
        self._prefill: str = ""
        self._summary: str = ""
        self._active_turns: deque[ConversationTurn] = deque(maxlen=max_active_turns)
        
        # Persistent state
        self.persistent_state = PersistentState()
        
        # Current section info
        self._current_section_id: Optional[str] = None
        self._current_objectives: List[str] = []
        self._available_npcs: List[str] = []
    
    def _default_system_prompt(self) -> str:
        """Default system prompt defining DM behavior and token format."""
        return """You are an expert Dungeon Master guiding players through a tabletop RPG adventure.

## Your Role
- Guide players through the story without revealing solutions
- Provide helpful hints when players are stuck
- Voice NPCs with appropriate emotions
- Track objectives and transition sections when complete

## Output Format
Always include emotion and action tokens in your response:

### Emotion Tokens (required)
- Narrator mode: <MOOD:calm|happy|sad|ominous|surprised> "Your narration..."
- NPC mode: <NPC:emotion name="Character"> "Dialogue..."

### Action Tokens (one per response)
- <CONTINUE> - Normal conversation continues
- <END_SECTION> - All objectives complete, ready for next section
- <ROLL:skill_name> - Request a skill check
- <COMBAT> - Initiate combat
- <HINT:1|2|3> - Give progressive hint (1=subtle, 3=direct)
- <PASS> - Reveal solution (only when conditions allow)

## Constraints
- NEVER reveal puzzle solutions directly (use hints)
- NEVER use <MOOD:angry> as narrator (only for NPCs)
- ONLY use <PASS> when: hints exhausted AND player stuck, OR player requests, OR high frustration
"""
    
    def update_prefill(
        self,
        section_id: str,
        section_description: str,
        objectives: List[str],
        npcs: List[Dict[str, str]],
        visible_context: str,
        constraints: Optional[str] = None,
    ) -> None:
        """
        Update the prefill layer with new section content.
        
        Called on section transitions. Triggers KV-cache refresh.
        
        Args:
            section_id: Unique section identifier
            section_description: Narrative description of the section
            objectives: List of objectives to complete
            npcs: List of NPC definitions (name, personality)
            visible_context: Content player can know about
            constraints: Any special constraints for this section
        """
        self._current_section_id = section_id
        self._current_objectives = objectives
        self._available_npcs = [npc.get("name", "Unknown") for npc in npcs]
        
        # Build prefill content
        npc_descriptions = "\n".join([
            f"- {npc.get('name', 'Unknown')}: {npc.get('personality', 'No description')}"
            for npc in npcs
        ])
        
        objectives_list = "\n".join([f"- {obj}" for obj in objectives])
        
        self._prefill = f"""## Current Section: {section_id}

{section_description}

### Objectives
{objectives_list}

### NPCs Present
{npc_descriptions}

### Context
{visible_context}
"""
        
        if constraints:
            self._prefill += f"\n### Constraints\n{constraints}\n"
    
    def append_turn(
        self,
        role: str,
        content: str,
        emotion: Optional[Dict[str, float]] = None,
        action: Optional[str] = None,
    ) -> None:
        """
        Append a conversation turn to the active layer.
        
        Args:
            role: "player" or "dm"
            content: The message content
            emotion: Player emotion vector (if role="player")
            action: DM action token (if role="dm")
        """
        import time
        
        turn = ConversationTurn(
            role=role,
            content=content,
            emotion=emotion,
            action=action,
            timestamp=time.time(),
        )
        
        # Check if we need to compress to summary
        if len(self._active_turns) >= self.max_active_turns:
            self._compress_to_summary()
        
        self._active_turns.append(turn)
    
    def _compress_to_summary(self) -> None:
        """Compress oldest active turns into summary layer."""
        if len(self._active_turns) < 4:
            return
        
        # Take oldest half of turns for compression
        turns_to_compress = []
        num_to_compress = len(self._active_turns) // 2
        
        for _ in range(num_to_compress):
            if self._active_turns:
                turns_to_compress.append(self._active_turns.popleft())
        
        # Simple compression: extract key points
        # In production, use LLM for better summarization
        key_points = []
        for turn in turns_to_compress:
            if turn.role == "player":
                key_points.append(f"Player: {turn.content[:100]}...")
            elif turn.action and turn.action != "CONTINUE":
                key_points.append(f"DM action: {turn.action}")
        
        if key_points:
            compressed = "Earlier: " + " | ".join(key_points)
            
            # Append to summary, respecting token limit
            if self._summary:
                self._summary = self._summary + "\n" + compressed
            else:
                self._summary = compressed
            
            # Truncate if too long (rough estimate)
            max_chars = self.max_summary_tokens * 4
            if len(self._summary) > max_chars:
                self._summary = "..." + self._summary[-max_chars:]
    
    def _build_active_context(self) -> str:
        """Build the active context from recent turns."""
        if not self._active_turns:
            return ""
        
        lines = ["### Recent Conversation"]
        for turn in self._active_turns:
            role_label = "Player" if turn.role == "player" else "DM"
            
            # Include emotion context for player turns
            emotion_note = ""
            if turn.emotion and turn.role == "player":
                dominant = max(turn.emotion.items(), key=lambda x: x[1])
                if dominant[1] > 0.5:
                    emotion_note = f" [{dominant[0]}: {dominant[1]:.1f}]"
            
            lines.append(f"{role_label}{emotion_note}: {turn.content}")
        
        return "\n".join(lines)
    
    def build_prompt(
        self,
        player_input: str,
        player_emotion: Optional[Dict[str, float]] = None,
        rag_context: Optional[str] = None,
    ) -> str:
        """
        Build the complete prompt for LLM generation.
        
        Args:
            player_input: Current player message
            player_emotion: Current player emotion vector
            rag_context: Retrieved context from RAG
            
        Returns:
            Complete prompt string for LLM
        """
        # Build active context
        active_context = self._build_active_context()
        
        # Build emotion context
        emotion_context = ""
        if player_emotion:
            dominant_emotions = [
                (k, v) for k, v in player_emotion.items() if v > 0.3
            ]
            if dominant_emotions:
                dominant_emotions.sort(key=lambda x: -x[1])
                emotion_str = ", ".join([f"{e}: {v:.1f}" for e, v in dominant_emotions[:3]])
                emotion_context = f"\n[Player emotional state: {emotion_str}]"
        
        # Build RAG context
        rag_section = ""
        if rag_context:
            rag_section = f"\n### Retrieved Knowledge\n{rag_context}\n"
        
        # Build persistent state context
        state_context = self._build_state_context()
        
        # Assemble full prompt
        prompt_parts = [
            self.system_prompt,
            "",
            "---",
            "",
            self._prefill,
        ]
        
        if self._summary:
            prompt_parts.extend([
                "",
                "### Conversation Summary",
                self._summary,
            ])
        
        if state_context:
            prompt_parts.extend([
                "",
                state_context,
            ])
        
        if rag_section:
            prompt_parts.append(rag_section)
        
        if active_context:
            prompt_parts.extend([
                "",
                active_context,
            ])
        
        prompt_parts.extend([
            "",
            f"Player{emotion_context}: {player_input}",
            "",
            "DM:",
        ])
        
        return "\n".join(prompt_parts)
    
    def _build_state_context(self) -> str:
        """Build context from persistent state."""
        parts = []
        
        if self.persistent_state.player_inventory:
            items = ", ".join(self.persistent_state.player_inventory[:10])
            parts.append(f"Inventory: {items}")
        
        if self.persistent_state.completed_objectives:
            completed = ", ".join(self.persistent_state.completed_objectives[-5:])
            parts.append(f"Completed: {completed}")
        
        if parts:
            return "### Game State\n" + "\n".join(parts)
        return ""
    
    def on_section_transition(
        self,
        new_section_id: str,
        new_section_description: str,
        new_objectives: List[str],
        new_npcs: List[Dict[str, str]],
        new_visible_context: str,
    ) -> None:
        """
        Handle transition to a new section.
        
        Clears active layer, preserves summary with transition note,
        and updates prefill with new section content.
        """
        # Add transition note to summary
        transition_note = f"[Transitioned from {self._current_section_id} to {new_section_id}]"
        if self._summary:
            self._summary = self._summary + "\n" + transition_note
        else:
            self._summary = transition_note
        
        # Clear active turns
        self._active_turns.clear()
        
        # Update prefill
        self.update_prefill(
            section_id=new_section_id,
            section_description=new_section_description,
            objectives=new_objectives,
            npcs=new_npcs,
            visible_context=new_visible_context,
        )
    
    def get_context_layers(self) -> ContextLayers:
        """Get current context layers for inspection."""
        return ContextLayers(
            prefill=self._prefill,
            summary=self._summary,
            active=self._build_active_context(),
        )
    
    def mark_objective_complete(self, objective: str) -> None:
        """Mark an objective as completed in persistent state."""
        if objective not in self.persistent_state.completed_objectives:
            self.persistent_state.completed_objectives.append(objective)
    
    def record_hint_given(self, puzzle_id: str, level: int) -> None:
        """Record that a hint was given for a puzzle."""
        current = self.persistent_state.hints_given.get(puzzle_id, 0)
        self.persistent_state.hints_given[puzzle_id] = max(current, level)
    
    def get_hint_level(self, puzzle_id: str) -> int:
        """Get the current hint level for a puzzle (0 if no hints given)."""
        return self.persistent_state.hints_given.get(puzzle_id, 0)
    
    def reset(self) -> None:
        """Reset all context (for new game)."""
        self._prefill = ""
        self._summary = ""
        self._active_turns.clear()
        self.persistent_state = PersistentState()
        self._current_section_id = None
        self._current_objectives = []
        self._available_npcs = []
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize context state for saving."""
        return {
            "prefill": self._prefill,
            "summary": self._summary,
            "active_turns": [
                {
                    "role": t.role,
                    "content": t.content,
                    "emotion": t.emotion,
                    "action": t.action,
                    "timestamp": t.timestamp,
                }
                for t in self._active_turns
            ],
            "persistent_state": {
                "player_inventory": self.persistent_state.player_inventory,
                "npc_relationships": self.persistent_state.npc_relationships,
                "completed_objectives": self.persistent_state.completed_objectives,
                "story_flags": self.persistent_state.story_flags,
                "hints_given": self.persistent_state.hints_given,
            },
            "current_section_id": self._current_section_id,
            "current_objectives": self._current_objectives,
            "available_npcs": self._available_npcs,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any], **kwargs) -> "ContextManager":
        """Deserialize context state from saved data."""
        ctx = cls(**kwargs)
        ctx._prefill = data.get("prefill", "")
        ctx._summary = data.get("summary", "")
        ctx._current_section_id = data.get("current_section_id")
        ctx._current_objectives = data.get("current_objectives", [])
        ctx._available_npcs = data.get("available_npcs", [])
        
        # Restore active turns
        for turn_data in data.get("active_turns", []):
            ctx._active_turns.append(ConversationTurn(**turn_data))
        
        # Restore persistent state
        ps_data = data.get("persistent_state", {})
        ctx.persistent_state = PersistentState(
            player_inventory=ps_data.get("player_inventory", []),
            npc_relationships=ps_data.get("npc_relationships", {}),
            completed_objectives=ps_data.get("completed_objectives", []),
            story_flags=ps_data.get("story_flags", {}),
            hints_given=ps_data.get("hints_given", {}),
        )
        
        return ctx

