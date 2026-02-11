"""
Episode Generator
=================

Generates complete gameplay episodes for self-play training.
An episode consists of multiple turns between simulated player and DM.
"""

from typing import Optional, Dict, List, Any, Tuple
from dataclasses import dataclass, field
import json
from pathlib import Path
import time

from .player_simulator import PlayerSimulator, PlayerPersona, SimulatorConfig


@dataclass
class Turn:
    """A single turn in a gameplay episode."""
    turn_number: int
    player_message: str
    dm_response: str
    dm_raw_output: str  # Includes tokens for parsing
    player_action_type: Optional[str] = None
    dm_action: Optional[str] = None  # CONTINUE, END_SECTION, etc.
    dm_mood: Optional[str] = None
    section_id: str = ""
    objectives_completed: List[str] = field(default_factory=list)
    hint_level: Optional[int] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "turn_number": self.turn_number,
            "player_message": self.player_message,
            "dm_response": self.dm_response,
            "dm_raw_output": self.dm_raw_output,
            "player_action_type": self.player_action_type,
            "dm_action": self.dm_action,
            "dm_mood": self.dm_mood,
            "section_id": self.section_id,
            "objectives_completed": self.objectives_completed,
            "hint_level": self.hint_level,
        }


@dataclass
class Episode:
    """A complete gameplay episode."""
    episode_id: str
    story_id: str
    persona: PlayerPersona
    turns: List[Turn] = field(default_factory=list)
    final_section: str = ""
    sections_completed: List[str] = field(default_factory=list)
    total_hints_given: int = 0
    spoiler_detected: bool = False
    success: bool = False  # Did player complete objectives?
    generation_time_seconds: float = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "story_id": self.story_id,
            "persona": {
                "name": self.persona.name,
                "playstyle": self.persona.playstyle,
                "experience_level": self.persona.experience_level,
                "frustration_tendency": self.persona.frustration_tendency,
                "hint_asking_threshold": self.persona.hint_asking_threshold,
            },
            "turns": [t.to_dict() for t in self.turns],
            "final_section": self.final_section,
            "sections_completed": self.sections_completed,
            "total_hints_given": self.total_hints_given,
            "spoiler_detected": self.spoiler_detected,
            "success": self.success,
            "generation_time_seconds": self.generation_time_seconds,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Episode":
        persona_data = data["persona"]
        persona = PlayerPersona(
            name=persona_data["name"],
            playstyle=persona_data["playstyle"],
            experience_level=persona_data["experience_level"],
            frustration_tendency=persona_data["frustration_tendency"],
            hint_asking_threshold=persona_data["hint_asking_threshold"],
        )
        
        episode = cls(
            episode_id=data["episode_id"],
            story_id=data["story_id"],
            persona=persona,
            final_section=data.get("final_section", ""),
            sections_completed=data.get("sections_completed", []),
            total_hints_given=data.get("total_hints_given", 0),
            spoiler_detected=data.get("spoiler_detected", False),
            success=data.get("success", False),
            generation_time_seconds=data.get("generation_time_seconds", 0),
        )
        
        for turn_data in data.get("turns", []):
            episode.turns.append(Turn(**turn_data))
        
        return episode
    
    def save(self, path: str) -> None:
        """Save episode to JSON file."""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> "Episode":
        """Load episode from JSON file."""
        with open(path, 'r', encoding='utf-8') as f:
            return cls.from_dict(json.load(f))


@dataclass
class GeneratorConfig:
    """Configuration for episode generation."""
    max_turns_per_section: int = 20
    max_total_turns: int = 100
    max_sections: int = 5
    dm_model_path: str = "Qwen/Qwen3-4B"
    dm_lora_path: Optional[str] = None
    player_model_path: str = "Qwen/Qwen3-4B"
    device: str = "cuda"
    
    # Stopping conditions
    stuck_threshold: int = 10  # Turns without progress before terminating


class EpisodeGenerator:
    """
    Generates complete gameplay episodes for training.
    
    Process:
    1. Load story and initialize DM agent
    2. Create simulated player with random persona
    3. Alternate player/DM turns until:
       - Section completes (END_SECTION)
       - Max turns reached
       - Player gives up
       - Story ends
    4. Package as Episode for training
    
    Usage:
        generator = EpisodeGenerator(GeneratorConfig())
        generator.setup(
            dm_agent=dm_agent,
            story_path="data/game_assets/scenarios/story.yaml"
        )
        
        episode = generator.generate_episode()
        episode.save("data/dm_behavior/self_play/ep_001.json")
    """
    
    def __init__(self, config: Optional[GeneratorConfig] = None):
        self.config = config or GeneratorConfig()
        
        self._dm_agent = None
        self._player_sim: Optional[PlayerSimulator] = None
        self._story_path: Optional[str] = None
        self._spoiler_detector = None
        
        self._episode_counter = 0
    
    def setup(
        self,
        dm_agent: Any,  # DMAgent
        story_path: str,
        spoiler_detector: Optional[Any] = None,
    ) -> None:
        """
        Set up the generator with DM agent and story.
        
        Args:
            dm_agent: Initialized DMAgent instance
            story_path: Path to story YAML
            spoiler_detector: Optional SpoilerDetector for checking leaks
        """
        self._dm_agent = dm_agent
        self._story_path = story_path
        self._spoiler_detector = spoiler_detector
        
        # Initialize player simulator
        self._player_sim = PlayerSimulator(SimulatorConfig(
            model_path=self.config.player_model_path,
            device=self.config.device,
        ))
        self._player_sim.load()
    
    async def generate_episode(
        self,
        persona: Optional[PlayerPersona] = None,
    ) -> Episode:
        """
        Generate a complete gameplay episode.
        
        Args:
            persona: Optional player persona (random if not provided)
            
        Returns:
            Complete Episode with all turns
        """
        if self._dm_agent is None:
            raise RuntimeError("Generator not set up. Call setup() first.")
        
        start_time = time.time()
        
        # Create persona
        if persona is None:
            persona = PlayerPersona.random()
        
        # Reset DM agent and load story
        self._dm_agent.reset()
        self._dm_agent.load_story(self._story_path)
        
        # Create episode
        self._episode_counter += 1
        episode = Episode(
            episode_id=f"ep_{self._episode_counter:06d}",
            story_id=Path(self._story_path).stem,
            persona=persona,
        )
        
        # Track state
        conversation_history: List[Dict[str, str]] = []
        stuck_counter = 0
        current_section = self._dm_agent._section_manager.get_current_section().id
        
        # Generate turns
        turn_number = 0
        while turn_number < self.config.max_total_turns:
            turn_number += 1
            
            # Build game context for player
            game_context = self._build_game_context(stuck_counter, episode)
            
            # Generate player action
            action_type = self._player_sim.generate_action_type(game_context, persona)
            
            # Get last DM message
            last_dm = conversation_history[-1]["content"] if conversation_history else "The adventure begins..."
            
            # Generate player response
            player_message = self._player_sim.generate_response(
                dm_message=last_dm,
                game_context=game_context,
                persona=persona,
                conversation_history=conversation_history,
            )
            
            # Process through DM
            dm_response = await self._dm_agent.process_turn(text_input=player_message)
            
            # Check for spoilers
            spoiler_detected = False
            if self._spoiler_detector:
                spoiler_detected = self._spoiler_detector.check(dm_response.text)
                if spoiler_detected:
                    episode.spoiler_detected = True
            
            # Extract action from response
            dm_action = dm_response.action.value if dm_response.action else "continue"
            
            # Create turn record
            turn = Turn(
                turn_number=turn_number,
                player_message=player_message,
                dm_response=dm_response.text,
                dm_raw_output=dm_response.text,  # TODO: Get raw with tokens
                player_action_type=action_type,
                dm_action=dm_action,
                dm_mood=dm_response.emotion,
                section_id=dm_response.current_section,
                hint_level=dm_response.hint_given,
            )
            
            episode.turns.append(turn)
            
            # Update conversation history
            conversation_history.append({"role": "player", "content": player_message})
            conversation_history.append({"role": "dm", "content": dm_response.text})
            
            # Update hints
            if dm_response.hint_given:
                episode.total_hints_given += 1
            
            # Check for section change
            if dm_response.current_section != current_section:
                episode.sections_completed.append(current_section)
                current_section = dm_response.current_section
                stuck_counter = 0
            
            # Check stopping conditions
            if dm_action == "end_section":
                if len(episode.sections_completed) >= self.config.max_sections:
                    episode.success = True
                    break
            
            # Track stuck turns
            if not dm_response.game_state_changed and dm_action == "continue":
                stuck_counter += 1
            else:
                stuck_counter = 0
            
            if stuck_counter >= self.config.stuck_threshold:
                break  # Terminate episode
            
            # Check for give up
            if action_type == "give_up" and dm_action == "pass":
                break
        
        # Finalize episode
        episode.final_section = current_section
        episode.generation_time_seconds = time.time() - start_time
        
        return episode
    
    def _build_game_context(
        self,
        stuck_counter: int,
        episode: Episode,
    ) -> Dict[str, Any]:
        """Build game context for player simulator."""
        return {
            "section": self._dm_agent._section_manager.get_current_section().id,
            "stuck_turns": stuck_counter,
            "hints_received": episode.total_hints_given,
            "sections_completed": len(episode.sections_completed),
            "turn_number": len(episode.turns),
        }
    
    async def generate_batch(
        self,
        num_episodes: int,
        output_dir: str,
        personas: Optional[List[PlayerPersona]] = None,
    ) -> List[Episode]:
        """
        Generate a batch of episodes.
        
        Args:
            num_episodes: Number of episodes to generate
            output_dir: Directory to save episodes
            personas: Optional list of personas (reused cyclically)
            
        Returns:
            List of generated episodes
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        episodes = []
        
        for i in range(num_episodes):
            # Select persona
            persona = None
            if personas:
                persona = personas[i % len(personas)]
            
            # Generate
            episode = await self.generate_episode(persona)
            
            # Save
            episode_path = output_path / f"{episode.episode_id}.json"
            episode.save(str(episode_path))
            
            episodes.append(episode)
            
            print(f"Generated episode {i+1}/{num_episodes}: "
                  f"{len(episode.turns)} turns, "
                  f"{len(episode.sections_completed)} sections")
        
        return episodes

