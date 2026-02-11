"""
Story Loader
============

Parses YAML story definitions into game structures.
Validates story files and provides helpful error messages.
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass
class StoryMetadata:
    """Metadata about the story."""
    title: str
    game_system: str
    author: str = "Unknown"
    version: str = "1.0"
    description: str = ""
    starting_section: Optional[str] = None


@dataclass
class ValidationResult:
    """Result of story validation."""
    valid: bool
    errors: List[str]
    warnings: List[str]


class StoryLoader:
    """
    Loads and validates game stories from YAML files.
    
    Expected YAML structure:
    ```yaml
    metadata:
      title: "Story Title"
      game_system: "dnd5e"
      author: "Author Name"
      version: "1.0"
      starting_section: "intro"  # optional
    
    sections:
      - id: "intro"
        name: "Section Name"
        description: "Narrative description..."
        objectives:
          - id: "objective_1"
            description: "What player must do"
            required: true
        npcs:
          - id: "npc_1"
        visible_context: "What player can see..."
        hidden_content: "Secret info..."  # optional
        next_section: "next_id"  # optional
    
    puzzles:
      - id: "puzzle_1"
        section: "intro"
        visible_context: "The puzzle description..."
        solution: "The secret answer"
        hints:
          - level: 1
            text: "Subtle hint"
          - level: 2
            text: "Medium hint"
          - level: 3
            text: "Direct hint"
    
    npcs:
      - id: "npc_1"
        name: "Character Name"
        personality: "Description of personality"
        voice_reference: "path/to/voice.wav"  # optional
        knowledge_access: ["intro", "section_2"]  # optional
        emotions_allowed: ["calm", "angry"]  # optional
    ```
    
    Usage:
        loader = StoryLoader()
        story_data = loader.load("path/to/story.yaml")
        
        # Validate before using
        result = loader.validate(story_data)
        if not result.valid:
            print(result.errors)
    """
    
    REQUIRED_SECTION_FIELDS = {"id", "name", "description"}
    REQUIRED_OBJECTIVE_FIELDS = {"id", "description"}
    REQUIRED_PUZZLE_FIELDS = {"id", "section", "visible_context", "solution"}
    REQUIRED_NPC_FIELDS = {"id", "name"}
    
    def load(self, yaml_path: str) -> Dict[str, Any]:
        """
        Load a story from YAML file.
        
        Args:
            yaml_path: Path to the YAML file
            
        Returns:
            Parsed story data dictionary
            
        Raises:
            FileNotFoundError: If file doesn't exist
            yaml.YAMLError: If YAML is invalid
        """
        path = Path(yaml_path)
        if not path.exists():
            raise FileNotFoundError(f"Story file not found: {yaml_path}")
        
        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        
        return data
    
    def validate(self, story_data: Dict[str, Any]) -> ValidationResult:
        """
        Validate a loaded story structure.
        
        Args:
            story_data: Parsed YAML data
            
        Returns:
            ValidationResult with errors and warnings
        """
        errors = []
        warnings = []
        
        # Check metadata
        metadata_errors = self._validate_metadata(story_data.get("metadata", {}))
        errors.extend(metadata_errors)
        
        # Check sections
        sections = story_data.get("sections", [])
        if not sections:
            errors.append("Story has no sections defined")
        else:
            section_ids = set()
            for i, section in enumerate(sections):
                section_errors, section_warnings = self._validate_section(section, i)
                errors.extend(section_errors)
                warnings.extend(section_warnings)
                if "id" in section:
                    section_ids.add(section["id"])
            
            # Check next_section references
            for section in sections:
                next_id = section.get("next_section")
                if next_id and next_id not in section_ids:
                    errors.append(f"Section '{section.get('id')}' references unknown next_section: {next_id}")
        
        # Check puzzles
        puzzles = story_data.get("puzzles", [])
        for i, puzzle in enumerate(puzzles):
            puzzle_errors, puzzle_warnings = self._validate_puzzle(puzzle, i, section_ids)
            errors.extend(puzzle_errors)
            warnings.extend(puzzle_warnings)
        
        # Check NPCs
        npc_ids = set()
        npcs = story_data.get("npcs", [])
        for i, npc in enumerate(npcs):
            npc_errors, npc_warnings = self._validate_npc(npc, i, section_ids)
            errors.extend(npc_errors)
            warnings.extend(npc_warnings)
            if "id" in npc:
                npc_ids.add(npc["id"])
        
        # Check NPC references in sections
        for section in sections:
            for npc_ref in section.get("npcs", []):
                npc_id = npc_ref.get("id") if isinstance(npc_ref, dict) else npc_ref
                if npc_id not in npc_ids:
                    warnings.append(f"Section '{section.get('id')}' references unknown NPC: {npc_id}")
        
        return ValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
        )
    
    def _validate_metadata(self, metadata: Dict) -> List[str]:
        """Validate metadata section."""
        errors = []
        
        if not metadata.get("title"):
            errors.append("Metadata missing required field: title")
        
        if not metadata.get("game_system"):
            errors.append("Metadata missing required field: game_system")
        
        return errors
    
    def _validate_section(
        self, section: Dict, index: int
    ) -> Tuple[List[str], List[str]]:
        """Validate a single section."""
        errors = []
        warnings = []
        
        # Check required fields
        missing = self.REQUIRED_SECTION_FIELDS - set(section.keys())
        for field in missing:
            errors.append(f"Section {index} missing required field: {field}")
        
        section_id = section.get("id", f"index_{index}")
        
        # Check objectives
        objectives = section.get("objectives", [])
        if not objectives:
            warnings.append(f"Section '{section_id}' has no objectives")
        
        for i, obj in enumerate(objectives):
            obj_missing = self.REQUIRED_OBJECTIVE_FIELDS - set(obj.keys())
            for field in obj_missing:
                errors.append(f"Section '{section_id}' objective {i} missing field: {field}")
        
        # Check visible_context
        if not section.get("visible_context"):
            warnings.append(f"Section '{section_id}' has no visible_context")
        
        return errors, warnings
    
    def _validate_puzzle(
        self, puzzle: Dict, index: int, section_ids: set
    ) -> Tuple[List[str], List[str]]:
        """Validate a single puzzle."""
        errors = []
        warnings = []
        
        # Check required fields
        missing = self.REQUIRED_PUZZLE_FIELDS - set(puzzle.keys())
        for field in missing:
            errors.append(f"Puzzle {index} missing required field: {field}")
        
        puzzle_id = puzzle.get("id", f"puzzle_{index}")
        
        # Check section reference
        section_ref = puzzle.get("section")
        if section_ref and section_ref not in section_ids:
            errors.append(f"Puzzle '{puzzle_id}' references unknown section: {section_ref}")
        
        # Check hints
        hints = puzzle.get("hints", [])
        if not hints:
            warnings.append(f"Puzzle '{puzzle_id}' has no hints defined")
        else:
            hint_levels = set()
            for hint in hints:
                level = hint.get("level")
                if level is None:
                    errors.append(f"Puzzle '{puzzle_id}' has hint without level")
                elif level in hint_levels:
                    warnings.append(f"Puzzle '{puzzle_id}' has duplicate hint level: {level}")
                else:
                    hint_levels.add(level)
                
                if not hint.get("text"):
                    errors.append(f"Puzzle '{puzzle_id}' has hint without text")
        
        return errors, warnings
    
    def _validate_npc(
        self, npc: Dict, index: int, section_ids: set
    ) -> Tuple[List[str], List[str]]:
        """Validate a single NPC."""
        errors = []
        warnings = []
        
        # Check required fields
        missing = self.REQUIRED_NPC_FIELDS - set(npc.keys())
        for field in missing:
            errors.append(f"NPC {index} missing required field: {field}")
        
        npc_id = npc.get("id", f"npc_{index}")
        
        # Check knowledge_access references
        for section_ref in npc.get("knowledge_access", []):
            if section_ref not in section_ids:
                warnings.append(f"NPC '{npc_id}' knowledge_access references unknown section: {section_ref}")
        
        # Check voice_reference path
        voice_ref = npc.get("voice_reference")
        if voice_ref:
            voice_path = Path(voice_ref)
            if not voice_path.exists() and not voice_path.is_absolute():
                warnings.append(f"NPC '{npc_id}' voice_reference not found: {voice_ref}")
        
        # Check emotions_allowed
        valid_emotions = {
            "happy", "angry", "sad", "afraid",
            "disgusted", "melancholic", "surprised", "calm"
        }
        for emotion in npc.get("emotions_allowed", []):
            if emotion not in valid_emotions:
                warnings.append(f"NPC '{npc_id}' has unknown emotion: {emotion}")
        
        return errors, warnings
    
    def get_metadata(self, story_data: Dict[str, Any]) -> StoryMetadata:
        """Extract metadata from story data."""
        meta = story_data.get("metadata", {})
        return StoryMetadata(
            title=meta.get("title", "Untitled"),
            game_system=meta.get("game_system", "generic"),
            author=meta.get("author", "Unknown"),
            version=meta.get("version", "1.0"),
            description=meta.get("description", ""),
            starting_section=meta.get("starting_section"),
        )


def create_story_template() -> str:
    """Generate a template YAML story file."""
    return """# Story Template
# ==============

metadata:
  title: "Your Story Title"
  game_system: "dnd5e"  # Options: dnd5e, pathfinder2e, generic
  author: "Your Name"
  version: "1.0"
  description: "A brief description of your adventure"
  starting_section: "intro"

sections:
  - id: "intro"
    name: "Introduction"
    description: |
      The party finds themselves at the beginning of a grand adventure...
    objectives:
      - id: "meet_quest_giver"
        description: "Meet the quest giver"
        required: true
      - id: "accept_quest"
        description: "Accept the quest"
        required: true
    npcs:
      - id: "quest_giver"
    visible_context: |
      A tavern filled with the murmur of conversations and the clink of glasses.
      In the corner, a hooded figure beckons you closer.
    next_section: "chapter_1"

  - id: "chapter_1"
    name: "The Journey Begins"
    description: |
      With the quest accepted, the party sets out...
    objectives:
      - id: "reach_destination"
        description: "Reach the ancient ruins"
        required: true
    npcs: []
    visible_context: |
      The road stretches before you, winding through forest and field.
    next_section: null  # End of story

puzzles:
  - id: "tavern_riddle"
    section: "intro"
    visible_context: |
      The quest giver speaks in riddles: "What has keys but no locks,
      space but no room, and you can enter but can't go inside?"
    solution: "A keyboard"
    hints:
      - level: 1
        text: "Think about something you use every day..."
      - level: 2
        text: "It's something with buttons you press..."
      - level: 3
        text: "You're typing on one right now!"

npcs:
  - id: "quest_giver"
    name: "Mysterious Stranger"
    personality: "Enigmatic, speaks in riddles, knows more than they let on"
    voice_reference: "voices/mysterious.wav"
    knowledge_access:
      - "intro"
      - "chapter_1"
    emotions_allowed:
      - "calm"
      - "mysterious"
      - "surprised"
"""

