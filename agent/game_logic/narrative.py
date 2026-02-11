"""
Narrative Engine
================

Generates dynamic narrative content and manages story state.
"""

from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field
from enum import Enum


class NarrativeTone(Enum):
    """Tone for narrative generation."""
    DRAMATIC = "dramatic"
    HUMOROUS = "humorous"
    MYSTERIOUS = "mysterious"
    EPIC = "epic"
    DARK = "dark"
    LIGHTHEARTED = "lighthearted"


@dataclass
class SceneContext:
    """Current scene context for narrative generation."""
    location: str
    atmosphere: str
    npcs_present: List[str] = field(default_factory=list)
    active_quests: List[str] = field(default_factory=list)
    recent_events: List[str] = field(default_factory=list)
    tone: NarrativeTone = NarrativeTone.DRAMATIC


@dataclass
class NarrativeEvent:
    """A narrative event in the story."""
    description: str
    timestamp: str
    location: str
    participants: List[str]
    consequences: Dict[str, Any] = field(default_factory=dict)


class NarrativeEngine:
    """
    Generates and manages narrative content.
    
    Features:
    - Scene description generation
    - NPC dialogue management
    - Story state tracking
    - Dynamic event generation
    """
    
    def __init__(self, llm=None):
        self.llm = llm
        self.current_scene: Optional[SceneContext] = None
        self.story_history: List[NarrativeEvent] = []
        self.world_state: Dict[str, Any] = {}
        
    def set_scene(
        self,
        location: str,
        atmosphere: str,
        tone: NarrativeTone = NarrativeTone.DRAMATIC
    ) -> SceneContext:
        """
        Set the current scene context.
        
        Args:
            location: Scene location description
            atmosphere: Mood/atmosphere description
            tone: Narrative tone to use
            
        Returns:
            The created SceneContext
        """
        self.current_scene = SceneContext(
            location=location,
            atmosphere=atmosphere,
            tone=tone
        )
        return self.current_scene
    
    async def describe_scene(self) -> str:
        """
        Generate a description of the current scene.
        
        Returns:
            Narrative description of the scene
        """
        if not self.current_scene:
            return "No scene has been set."
        
        # TODO: Use LLM to generate scene description
        # For now, return a template
        return f"""
You find yourselves in {self.current_scene.location}.
{self.current_scene.atmosphere}

{"NPCs present: " + ", ".join(self.current_scene.npcs_present) if self.current_scene.npcs_present else ""}
""".strip()
    
    async def generate_npc_dialogue(
        self,
        npc_name: str,
        npc_personality: str,
        player_message: str
    ) -> str:
        """
        Generate NPC dialogue response.
        
        Args:
            npc_name: Name of the NPC
            npc_personality: Brief personality description
            player_message: What the player said
            
        Returns:
            NPC's response
        """
        # TODO: Use LLM with character prompt
        prompt = f"""
You are {npc_name}, a character with the following personality: {npc_personality}

Current scene: {self.current_scene.location if self.current_scene else "Unknown"}

The player says: "{player_message}"

Respond in character as {npc_name}:
"""
        
        # TODO: Pass to LLM
        return f"{npc_name} responds thoughtfully..."
    
    def add_event(
        self,
        description: str,
        location: str,
        participants: List[str],
        consequences: Optional[Dict[str, Any]] = None
    ) -> NarrativeEvent:
        """
        Record a narrative event.
        
        Args:
            description: What happened
            location: Where it happened
            participants: Who was involved
            consequences: Game state changes
            
        Returns:
            The created NarrativeEvent
        """
        from datetime import datetime
        
        event = NarrativeEvent(
            description=description,
            timestamp=datetime.now().isoformat(),
            location=location,
            participants=participants,
            consequences=consequences or {}
        )
        
        self.story_history.append(event)
        
        # Update current scene's recent events
        if self.current_scene:
            self.current_scene.recent_events.append(description)
            # Keep only last 5 events
            self.current_scene.recent_events = self.current_scene.recent_events[-5:]
        
        return event
    
    def get_story_summary(self, num_events: int = 10) -> str:
        """
        Get a summary of recent story events.
        
        Args:
            num_events: Number of recent events to include
            
        Returns:
            Summary of the story so far
        """
        recent = self.story_history[-num_events:]
        
        if not recent:
            return "The adventure has just begun..."
        
        lines = ["Recent events:"]
        for event in recent:
            lines.append(f"- {event.description} (at {event.location})")
        
        return "\n".join(lines)

