"""
Player Simulator
================

Frozen copy of Qwen3 that roleplays as a player for self-play training.
Generates realistic player responses including:
- Questions about the game world
- Puzzle solving attempts
- Role-playing interactions
- Emotional reactions (frustration, excitement, confusion)
"""

from typing import Optional, Dict, List, Any
from dataclasses import dataclass
import random

import torch


@dataclass
class PlayerPersona:
    """Defines a player personality for simulation."""
    name: str
    playstyle: str  # "curious", "aggressive", "cautious", "roleplay-heavy"
    experience_level: str  # "beginner", "intermediate", "veteran"
    frustration_tendency: float  # 0-1, how easily frustrated
    hint_asking_threshold: int  # Turns before asking for hints
    
    @classmethod
    def random(cls) -> "PlayerPersona":
        """Generate a random player persona."""
        playstyles = ["curious", "aggressive", "cautious", "roleplay-heavy"]
        levels = ["beginner", "intermediate", "veteran"]
        
        return cls(
            name=f"Player_{random.randint(1000, 9999)}",
            playstyle=random.choice(playstyles),
            experience_level=random.choice(levels),
            frustration_tendency=random.uniform(0.2, 0.8),
            hint_asking_threshold=random.randint(2, 5),
        )


@dataclass
class SimulatorConfig:
    """Configuration for the player simulator."""
    model_path: str = "Qwen/Qwen3-4B"
    device: str = "cuda"
    max_new_tokens: int = 256
    temperature: float = 0.9  # Slightly higher for player variety
    top_p: float = 0.95


class PlayerSimulator:
    """
    Simulates a player for self-play training data generation.
    
    Uses a frozen Qwen3 model to generate realistic player responses.
    The model is prompted to behave as a player with a specific persona.
    
    Usage:
        simulator = PlayerSimulator(SimulatorConfig())
        simulator.load()
        
        persona = PlayerPersona.random()
        response = simulator.generate_response(
            dm_message="The door is locked with ancient runes.",
            game_context={"section": "temple_entrance", "stuck_turns": 2},
            persona=persona,
        )
    """
    
    # Player action types for structured generation
    ACTION_TYPES = [
        "examine",      # Look at something closely
        "interact",     # Try to interact with object/NPC
        "ask_npc",      # Ask NPC a question
        "attempt_solve", # Try to solve puzzle
        "ask_hint",     # Request a hint
        "roleplay",     # In-character dialogue
        "move",         # Move to new location
        "use_item",     # Use an inventory item
        "skill_check",  # Attempt a skill
        "give_up",      # Express frustration/give up
    ]
    
    def __init__(self, config: Optional[SimulatorConfig] = None):
        self.config = config or SimulatorConfig()
        self._model = None
        self._tokenizer = None
        self._loaded = False
    
    def load(self) -> None:
        """Load the frozen model for simulation."""
        if self._loaded:
            return
        
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.config.model_path,
                trust_remote_code=True,
            )
            
            self._model = AutoModelForCausalLM.from_pretrained(
                self.config.model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
            )
            
            # FREEZE the model - no training
            for param in self._model.parameters():
                param.requires_grad = False
            
            self._model.eval()
            self._loaded = True
            
        except ImportError:
            print("Warning: Using mock player simulator")
            self._loaded = True
    
    def generate_response(
        self,
        dm_message: str,
        game_context: Dict[str, Any],
        persona: PlayerPersona,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """
        Generate a player response to the DM's message.
        
        Args:
            dm_message: The DM's latest message
            game_context: Current game state context
            persona: Player persona to simulate
            conversation_history: Previous turns in conversation
            
        Returns:
            Simulated player response
        """
        if not self._loaded:
            self.load()
        
        prompt = self._build_player_prompt(
            dm_message, game_context, persona, conversation_history
        )
        
        if self._model is None:
            return self._mock_response(game_context, persona)
        
        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        ).to(self._model.device)
        
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                do_sample=True,
                pad_token_id=self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
            )
        
        input_length = inputs["input_ids"].shape[1]
        response = self._tokenizer.decode(
            outputs[0][input_length:],
            skip_special_tokens=True,
        )
        
        return self._clean_response(response)
    
    def _build_player_prompt(
        self,
        dm_message: str,
        game_context: Dict[str, Any],
        persona: PlayerPersona,
        conversation_history: Optional[List[Dict[str, str]]],
    ) -> str:
        """Build the prompt for player simulation."""
        
        # Persona description
        persona_desc = self._describe_persona(persona)
        
        # Context description
        context_desc = self._describe_context(game_context)
        
        # Emotional state based on context
        emotional_state = self._determine_emotional_state(game_context, persona)
        
        # Build prompt
        prompt = f"""You are roleplaying as a player in a tabletop RPG.

## Your Character
{persona_desc}

## Current Situation
{context_desc}

## Your Emotional State
{emotional_state}

## Instructions
Respond naturally as the player would. You can:
- Ask questions about the environment
- Try to solve puzzles
- Talk to NPCs
- Express frustration if stuck
- Ask for hints if you've been stuck for a while
- Roleplay your character

Keep responses concise (1-3 sentences). Stay in character.

"""
        
        # Add conversation history
        if conversation_history:
            prompt += "## Recent Conversation\n"
            for turn in conversation_history[-5:]:
                role = turn.get("role", "unknown")
                content = turn.get("content", "")
                prompt += f"{role.upper()}: {content}\n"
            prompt += "\n"
        
        prompt += f"DM: {dm_message}\n\nPLAYER:"
        
        return prompt
    
    def _describe_persona(self, persona: PlayerPersona) -> str:
        """Generate persona description."""
        playstyle_desc = {
            "curious": "You like to explore and examine everything carefully.",
            "aggressive": "You prefer direct action and bold approaches.",
            "cautious": "You think carefully before acting and avoid unnecessary risks.",
            "roleplay-heavy": "You enjoy acting in character and dramatic moments.",
        }
        
        level_desc = {
            "beginner": "You're new to tabletop RPGs and sometimes need guidance.",
            "intermediate": "You know the basics but still learning advanced tactics.",
            "veteran": "You're experienced and think strategically.",
        }
        
        return f"""- Playstyle: {playstyle_desc.get(persona.playstyle, 'balanced')}
- Experience: {level_desc.get(persona.experience_level, 'average')}
- Tendency: {"Gets frustrated easily" if persona.frustration_tendency > 0.5 else "Stays patient"}"""
    
    def _describe_context(self, context: Dict[str, Any]) -> str:
        """Generate context description."""
        parts = []
        
        if "section" in context:
            parts.append(f"Current scene: {context['section']}")
        
        if "stuck_turns" in context:
            turns = context["stuck_turns"]
            if turns > 0:
                parts.append(f"You've been stuck on this puzzle for {turns} turns")
        
        if "hints_received" in context:
            hints = context["hints_received"]
            if hints > 0:
                parts.append(f"You've received {hints} hint(s)")
        
        if "recent_actions" in context:
            actions = context["recent_actions"][-3:]
            if actions:
                parts.append(f"Your recent actions: {', '.join(actions)}")
        
        return "\n".join(parts) if parts else "You're starting a new scene."
    
    def _determine_emotional_state(
        self, context: Dict[str, Any], persona: PlayerPersona
    ) -> str:
        """Determine player's emotional state based on context."""
        stuck_turns = context.get("stuck_turns", 0)
        hints_received = context.get("hints_received", 0)
        
        # Calculate frustration level
        frustration = stuck_turns * 0.2 * persona.frustration_tendency
        frustration = min(1.0, frustration)
        
        if frustration > 0.7:
            return "You're getting frustrated. Consider asking for a hint or trying a different approach."
        elif frustration > 0.4:
            return "You're a bit stuck but still engaged. Think about what you might be missing."
        elif stuck_turns >= persona.hint_asking_threshold:
            return "You've been trying for a while. It might be time to ask for a hint."
        else:
            return "You're engaged and curious about what happens next."
    
    def _mock_response(self, context: Dict[str, Any], persona: PlayerPersona) -> str:
        """Generate a mock response without the model."""
        stuck_turns = context.get("stuck_turns", 0)
        
        if stuck_turns >= persona.hint_asking_threshold:
            responses = [
                "Can you give me a hint?",
                "I'm stuck. Any suggestions?",
                "What am I missing here?",
            ]
        elif stuck_turns > 0:
            responses = [
                "Let me try examining it more closely.",
                "What happens if I touch it?",
                "Are there any markings I can see?",
                "I'll try a different approach.",
            ]
        else:
            responses = [
                "I look around the room.",
                "What do I see?",
                "I approach carefully.",
                "Interesting... tell me more.",
            ]
        
        return random.choice(responses)
    
    def _clean_response(self, response: str) -> str:
        """Clean up generated response."""
        # Remove any role prefixes
        for prefix in ["PLAYER:", "Player:", "DM:", "Dm:"]:
            if response.startswith(prefix):
                response = response[len(prefix):]
        
        # Take only first sentence/thought
        for sep in ["\n", "DM:", "Player:"]:
            if sep in response:
                response = response.split(sep)[0]
        
        return response.strip()
    
    def generate_action_type(
        self, context: Dict[str, Any], persona: PlayerPersona
    ) -> str:
        """
        Generate a likely action type for structured gameplay.
        
        Returns one of the ACTION_TYPES based on context and persona.
        """
        stuck_turns = context.get("stuck_turns", 0)
        
        # Weighted action selection based on state
        weights = {
            "examine": 20,
            "interact": 15,
            "ask_npc": 10,
            "attempt_solve": 15,
            "ask_hint": 5 + stuck_turns * 5,  # More likely when stuck
            "roleplay": 10 if persona.playstyle == "roleplay-heavy" else 5,
            "move": 10,
            "use_item": 5,
            "skill_check": 5,
            "give_up": stuck_turns * 2 * persona.frustration_tendency,
        }
        
        # Normalize and sample
        total = sum(weights.values())
        r = random.random() * total
        
        cumulative = 0
        for action, weight in weights.items():
            cumulative += weight
            if r <= cumulative:
                return action
        
        return "examine"

