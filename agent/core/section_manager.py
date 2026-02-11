"""
Section Manager
===============

Manages game state and section transitions for story progression.

Key Responsibilities:
- Load story structure from YAML
- Track objective completion
- Handle <END_SECTION> transitions
- Maintain persistent state (inventory, relationships)
- Provide hint progression for puzzles
"""

from typing import List, Dict, Optional, Set, Any, Tuple
from dataclasses import dataclass, field
from pathlib import Path
from enum import Enum
import yaml


class ObjectiveStatus(Enum):
    """Status of an objective."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class NPCDefinition:
    """Definition of an NPC in the game."""
    id: str
    name: str
    personality: str
    voice_reference: Optional[str] = None
    knowledge_access: List[str] = field(default_factory=list)  # Section IDs NPC knows about
    emotions_allowed: List[str] = field(default_factory=lambda: [
        "happy", "angry", "sad", "afraid", "disgusted", "melancholic", "surprised", "calm"
    ])


@dataclass
class Objective:
    """An objective within a section."""
    id: str
    description: str
    required: bool = True
    status: ObjectiveStatus = ObjectiveStatus.PENDING
    completion_trigger: Optional[str] = None  # Optional keyword/phrase that completes this


@dataclass
class Puzzle:
    """A puzzle with hidden solution and hints."""
    id: str
    section_id: str
    visible_context: str
    solution: str  # HIDDEN from player
    hints: List[Tuple[int, str]]  # (level, hint_text)
    
    def get_hint(self, level: int) -> Optional[str]:
        """Get hint at specified level."""
        for hint_level, hint_text in self.hints:
            if hint_level == level:
                return hint_text
        return None
    
    def max_hint_level(self) -> int:
        """Get the maximum available hint level."""
        return max((h[0] for h in self.hints), default=0)


@dataclass
class GameSection:
    """A section/chapter of the game story."""
    id: str
    name: str
    description: str
    objectives: List[Objective]
    npcs: List[NPCDefinition]
    visible_context: str
    hidden_content: str = ""  # Content hidden until section is reached
    next_section: Optional[str] = None
    constraints: Optional[str] = None
    puzzles: List[Puzzle] = field(default_factory=list)
    
    @property
    def completed_objectives(self) -> List[Objective]:
        """Get list of completed objectives."""
        return [o for o in self.objectives if o.status == ObjectiveStatus.COMPLETED]
    
    @property
    def pending_objectives(self) -> List[Objective]:
        """Get list of pending/in-progress objectives."""
        return [o for o in self.objectives 
                if o.status in (ObjectiveStatus.PENDING, ObjectiveStatus.IN_PROGRESS)]
    
    @property
    def required_objectives_complete(self) -> bool:
        """Check if all required objectives are complete."""
        return all(
            o.status == ObjectiveStatus.COMPLETED 
            for o in self.objectives if o.required
        )
    
    def can_end(self) -> bool:
        """Check if section can be ended."""
        return self.required_objectives_complete


@dataclass
class GameState:
    """Current state of the game."""
    current_section_id: str
    visited_sections: Set[str]
    player_inventory: List[str]
    npc_relationships: Dict[str, str]
    story_flags: Dict[str, Any]
    hints_given: Dict[str, int]  # puzzle_id -> max hint level given
    combat_active: bool = False
    pending_roll: Optional[str] = None  # skill name if roll requested


@dataclass
class GameStory:
    """Complete game story definition."""
    metadata: Dict[str, str]
    sections: Dict[str, GameSection]
    puzzles: Dict[str, Puzzle]
    npcs: Dict[str, NPCDefinition]
    starting_section: str


class SectionManager:
    """
    Manages game state and section transitions.
    
    Usage:
        manager = SectionManager()
        manager.load_story("path/to/story.yaml")
        
        section = manager.get_current_section()
        manager.mark_objective_complete("meet_npc")
        
        if manager.can_end_section():
            new_section = manager.transition_to_next()
    """
    
    def __init__(self):
        self._story: Optional[GameStory] = None
        self._state: Optional[GameState] = None
    
    @property
    def is_loaded(self) -> bool:
        """Check if a story is loaded."""
        return self._story is not None and self._state is not None
    
    def load_story(self, yaml_path: str) -> GameStory:
        """
        Load a game story from YAML file.
        
        Args:
            yaml_path: Path to the story YAML file
            
        Returns:
            Loaded GameStory object
        """
        path = Path(yaml_path)
        if not path.exists():
            raise FileNotFoundError(f"Story file not found: {yaml_path}")
        
        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        
        self._story = self._parse_story(data)
        self._initialize_state()
        
        return self._story
    
    def _parse_story(self, data: Dict) -> GameStory:
        """Parse YAML data into GameStory object."""
        metadata = data.get("metadata", {})
        
        # Parse NPCs
        npcs = {}
        for npc_data in data.get("npcs", []):
            npc = NPCDefinition(
                id=npc_data["id"],
                name=npc_data["name"],
                personality=npc_data.get("personality", ""),
                voice_reference=npc_data.get("voice_reference"),
                knowledge_access=npc_data.get("knowledge_access", []),
                emotions_allowed=npc_data.get("emotions_allowed", [
                    "happy", "angry", "sad", "afraid",
                    "disgusted", "melancholic", "surprised", "calm"
                ]),
            )
            npcs[npc.id] = npc
        
        # Parse puzzles
        puzzles = {}
        for puzzle_data in data.get("puzzles", []):
            hints = [
                (h["level"], h["text"])
                for h in puzzle_data.get("hints", [])
            ]
            puzzle = Puzzle(
                id=puzzle_data["id"],
                section_id=puzzle_data["section"],
                visible_context=puzzle_data["visible_context"],
                solution=puzzle_data["solution"],
                hints=hints,
            )
            puzzles[puzzle.id] = puzzle
        
        # Parse sections
        sections = {}
        starting_section = None
        
        for section_data in data.get("sections", []):
            section_id = section_data["id"]
            
            # Parse objectives
            objectives = [
                Objective(
                    id=obj["id"],
                    description=obj["description"],
                    required=obj.get("required", True),
                    completion_trigger=obj.get("completion_trigger"),
                )
                for obj in section_data.get("objectives", [])
            ]
            
            # Get NPCs for this section
            section_npcs = [
                npcs[npc_ref["id"]] if isinstance(npc_ref, dict) else npcs.get(npc_ref)
                for npc_ref in section_data.get("npcs", [])
                if (isinstance(npc_ref, dict) and npc_ref["id"] in npcs) or npc_ref in npcs
            ]
            section_npcs = [n for n in section_npcs if n is not None]
            
            # Get puzzles for this section
            section_puzzles = [
                p for p in puzzles.values() if p.section_id == section_id
            ]
            
            section = GameSection(
                id=section_id,
                name=section_data["name"],
                description=section_data["description"],
                objectives=objectives,
                npcs=section_npcs,
                visible_context=section_data.get("visible_context", ""),
                hidden_content=section_data.get("hidden_content", ""),
                next_section=section_data.get("next_section"),
                constraints=section_data.get("constraints"),
                puzzles=section_puzzles,
            )
            sections[section_id] = section
            
            if starting_section is None:
                starting_section = section_id
        
        # Allow explicit starting section
        starting_section = metadata.get("starting_section", starting_section)
        
        return GameStory(
            metadata=metadata,
            sections=sections,
            puzzles=puzzles,
            npcs=npcs,
            starting_section=starting_section,
        )
    
    def _initialize_state(self) -> None:
        """Initialize game state for a new game."""
        if self._story is None:
            raise RuntimeError("No story loaded")
        
        self._state = GameState(
            current_section_id=self._story.starting_section,
            visited_sections={self._story.starting_section},
            player_inventory=[],
            npc_relationships={},
            story_flags={},
            hints_given={},
            combat_active=False,
            pending_roll=None,
        )
    
    def get_current_section(self) -> GameSection:
        """Get the current game section."""
        self._ensure_loaded()
        return self._story.sections[self._state.current_section_id]
    
    def get_section(self, section_id: str) -> Optional[GameSection]:
        """Get a section by ID."""
        self._ensure_loaded()
        return self._story.sections.get(section_id)
    
    def mark_objective_complete(self, objective_id: str) -> bool:
        """
        Mark an objective as completed.
        
        Args:
            objective_id: ID of the objective to complete
            
        Returns:
            True if objective was found and marked, False otherwise
        """
        self._ensure_loaded()
        section = self.get_current_section()
        
        for obj in section.objectives:
            if obj.id == objective_id:
                obj.status = ObjectiveStatus.COMPLETED
                return True
        
        return False
    
    def mark_objective_in_progress(self, objective_id: str) -> bool:
        """Mark an objective as in progress."""
        self._ensure_loaded()
        section = self.get_current_section()
        
        for obj in section.objectives:
            if obj.id == objective_id and obj.status == ObjectiveStatus.PENDING:
                obj.status = ObjectiveStatus.IN_PROGRESS
                return True
        
        return False
    
    def check_objective_triggers(self, text: str) -> List[str]:
        """
        Check if text triggers any objective completions.
        
        Args:
            text: Text to check for triggers
            
        Returns:
            List of completed objective IDs
        """
        self._ensure_loaded()
        section = self.get_current_section()
        completed = []
        
        text_lower = text.lower()
        for obj in section.pending_objectives:
            if obj.completion_trigger and obj.completion_trigger.lower() in text_lower:
                obj.status = ObjectiveStatus.COMPLETED
                completed.append(obj.id)
        
        return completed
    
    def can_end_section(self) -> bool:
        """Check if the current section can be ended."""
        self._ensure_loaded()
        return self.get_current_section().can_end()
    
    def transition_to_next(self) -> Optional[GameSection]:
        """
        Transition to the next section.
        
        Returns:
            New section if transition successful, None if no next section
            
        Raises:
            RuntimeError: If section cannot be ended yet
        """
        self._ensure_loaded()
        current = self.get_current_section()
        
        if not current.can_end():
            raise RuntimeError(
                f"Cannot end section '{current.id}': "
                f"required objectives not complete"
            )
        
        if current.next_section is None:
            return None  # Game complete
        
        next_section = self._story.sections.get(current.next_section)
        if next_section is None:
            raise RuntimeError(f"Next section '{current.next_section}' not found")
        
        # Update state
        self._state.current_section_id = next_section.id
        self._state.visited_sections.add(next_section.id)
        
        return next_section
    
    def get_hint(self, puzzle_id: str, level: int) -> Optional[str]:
        """
        Get a hint for a puzzle at specified level.
        
        Args:
            puzzle_id: ID of the puzzle
            level: Hint level (1, 2, or 3)
            
        Returns:
            Hint text if available, None otherwise
        """
        self._ensure_loaded()
        puzzle = self._story.puzzles.get(puzzle_id)
        
        if puzzle is None:
            return None
        
        # Record hint given
        current_level = self._state.hints_given.get(puzzle_id, 0)
        if level > current_level:
            self._state.hints_given[puzzle_id] = level
        
        return puzzle.get_hint(level)
    
    def get_puzzle_for_section(self, section_id: Optional[str] = None) -> List[Puzzle]:
        """Get all puzzles for a section."""
        self._ensure_loaded()
        section_id = section_id or self._state.current_section_id
        return [p for p in self._story.puzzles.values() if p.section_id == section_id]
    
    def can_reveal_solution(self, puzzle_id: str) -> bool:
        """
        Check if solution can be revealed (<PASS> conditions met).
        
        Conditions:
        - All hints exhausted AND player still stuck
        - Player explicitly requested
        - High frustration detected (handled by caller)
        - Time threshold exceeded (handled by caller)
        """
        self._ensure_loaded()
        puzzle = self._story.puzzles.get(puzzle_id)
        
        if puzzle is None:
            return False
        
        # Check if all hints have been given
        hints_given = self._state.hints_given.get(puzzle_id, 0)
        max_hints = puzzle.max_hint_level()
        
        return hints_given >= max_hints
    
    def get_visible_context(self) -> str:
        """Get visible context for current section (for RAG)."""
        self._ensure_loaded()
        section = self.get_current_section()
        
        parts = [section.visible_context]
        
        # Add visible puzzle context
        for puzzle in section.puzzles:
            parts.append(puzzle.visible_context)
        
        return "\n\n".join(parts)
    
    def get_allowed_sections(self) -> Set[str]:
        """Get section IDs that can be accessed (for RAG filtering)."""
        self._ensure_loaded()
        return self._state.visited_sections.copy()
    
    def get_npc(self, npc_id: str) -> Optional[NPCDefinition]:
        """Get NPC definition by ID."""
        self._ensure_loaded()
        return self._story.npcs.get(npc_id)
    
    def get_npc_by_name(self, name: str) -> Optional[NPCDefinition]:
        """Get NPC definition by name."""
        self._ensure_loaded()
        name_lower = name.lower()
        for npc in self._story.npcs.values():
            if npc.name.lower() == name_lower:
                return npc
        return None
    
    # Combat and rolls
    
    def request_roll(self, skill: str) -> None:
        """Request a skill roll from the player."""
        self._ensure_loaded()
        self._state.pending_roll = skill
    
    def resolve_roll(self, result: int, skill: str, dc: int = 10) -> bool:
        """
        Resolve a pending roll.
        
        Args:
            result: Roll result (after modifiers)
            skill: Skill that was rolled
            dc: Difficulty class
            
        Returns:
            True if roll succeeded
        """
        self._ensure_loaded()
        self._state.pending_roll = None
        return result >= dc
    
    def start_combat(self) -> None:
        """Enter combat mode."""
        self._ensure_loaded()
        self._state.combat_active = True
    
    def end_combat(self) -> None:
        """Exit combat mode."""
        self._ensure_loaded()
        self._state.combat_active = False
    
    # State management
    
    def add_to_inventory(self, item: str) -> None:
        """Add item to player inventory."""
        self._ensure_loaded()
        if item not in self._state.player_inventory:
            self._state.player_inventory.append(item)
    
    def remove_from_inventory(self, item: str) -> bool:
        """Remove item from player inventory."""
        self._ensure_loaded()
        if item in self._state.player_inventory:
            self._state.player_inventory.remove(item)
            return True
        return False
    
    def set_story_flag(self, key: str, value: Any) -> None:
        """Set a story flag."""
        self._ensure_loaded()
        self._state.story_flags[key] = value
    
    def get_story_flag(self, key: str, default: Any = None) -> Any:
        """Get a story flag."""
        self._ensure_loaded()
        return self._state.story_flags.get(key, default)
    
    def update_npc_relationship(self, npc_id: str, status: str) -> None:
        """Update relationship with an NPC."""
        self._ensure_loaded()
        self._state.npc_relationships[npc_id] = status
    
    def get_game_state(self) -> GameState:
        """Get current game state."""
        self._ensure_loaded()
        return self._state
    
    # Serialization
    
    def save_state(self, path: str) -> None:
        """Save current game state to file."""
        self._ensure_loaded()
        
        state_dict = {
            "current_section_id": self._state.current_section_id,
            "visited_sections": list(self._state.visited_sections),
            "player_inventory": self._state.player_inventory,
            "npc_relationships": self._state.npc_relationships,
            "story_flags": self._state.story_flags,
            "hints_given": self._state.hints_given,
            "combat_active": self._state.combat_active,
            "pending_roll": self._state.pending_roll,
            "objective_statuses": self._get_all_objective_statuses(),
        }
        
        with open(path, 'w', encoding='utf-8') as f:
            yaml.dump(state_dict, f)
    
    def load_state(self, path: str) -> None:
        """Load game state from file."""
        self._ensure_loaded()
        
        with open(path, 'r', encoding='utf-8') as f:
            state_dict = yaml.safe_load(f)
        
        self._state = GameState(
            current_section_id=state_dict["current_section_id"],
            visited_sections=set(state_dict["visited_sections"]),
            player_inventory=state_dict["player_inventory"],
            npc_relationships=state_dict["npc_relationships"],
            story_flags=state_dict["story_flags"],
            hints_given=state_dict["hints_given"],
            combat_active=state_dict.get("combat_active", False),
            pending_roll=state_dict.get("pending_roll"),
        )
        
        # Restore objective statuses
        self._restore_objective_statuses(state_dict.get("objective_statuses", {}))
    
    def _get_all_objective_statuses(self) -> Dict[str, Dict[str, str]]:
        """Get all objective statuses for saving."""
        statuses = {}
        for section_id, section in self._story.sections.items():
            statuses[section_id] = {
                obj.id: obj.status.value for obj in section.objectives
            }
        return statuses
    
    def _restore_objective_statuses(self, statuses: Dict[str, Dict[str, str]]) -> None:
        """Restore objective statuses from saved data."""
        for section_id, obj_statuses in statuses.items():
            section = self._story.sections.get(section_id)
            if section:
                for obj in section.objectives:
                    if obj.id in obj_statuses:
                        obj.status = ObjectiveStatus(obj_statuses[obj.id])
    
    def _ensure_loaded(self) -> None:
        """Ensure a story is loaded."""
        if not self.is_loaded:
            raise RuntimeError("No story loaded. Call load_story() first.")

