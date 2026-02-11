"""
Combat Manager
==============

Handles combat encounters, initiative, and turn order.
"""

from typing import List, Dict, Optional
from dataclasses import dataclass, field
from .dice import DiceRoller


@dataclass
class Combatant:
    """A participant in combat."""
    name: str
    initiative: int = 0
    hp: int = 10
    max_hp: int = 10
    ac: int = 10
    is_player: bool = False
    conditions: List[str] = field(default_factory=list)
    
    @property
    def is_alive(self) -> bool:
        return self.hp > 0


class CombatManager:
    """
    Manages combat encounters.
    
    Features:
    - Initiative tracking
    - Turn order management
    - HP/damage tracking
    - Condition tracking
    """
    
    def __init__(self):
        self.combatants: List[Combatant] = []
        self.current_turn: int = 0
        self.round: int = 1
        self.dice = DiceRoller()
        self.combat_active: bool = False
        
    def add_combatant(
        self,
        name: str,
        initiative_mod: int = 0,
        hp: int = 10,
        ac: int = 10,
        is_player: bool = False
    ) -> Combatant:
        """Add a combatant to the encounter."""
        initiative = self.dice.roll("1d20").total + initiative_mod
        
        combatant = Combatant(
            name=name,
            initiative=initiative,
            hp=hp,
            max_hp=hp,
            ac=ac,
            is_player=is_player
        )
        self.combatants.append(combatant)
        self._sort_initiative()
        return combatant
    
    def start_combat(self) -> str:
        """Start the combat encounter."""
        self.combat_active = True
        self.round = 1
        self.current_turn = 0
        self._sort_initiative()
        
        order = "\n".join(
            f"  {i+1}. {c.name} (Initiative: {c.initiative})"
            for i, c in enumerate(self.combatants)
        )
        return f"Combat begins!\n\nInitiative Order:\n{order}\n\n{self.combatants[0].name}'s turn!"
    
    def next_turn(self) -> str:
        """Advance to the next turn."""
        self.current_turn += 1
        
        if self.current_turn >= len(self.combatants):
            self.current_turn = 0
            self.round += 1
        
        current = self.get_current_combatant()
        
        # Skip dead combatants
        while not current.is_alive:
            self.current_turn += 1
            if self.current_turn >= len(self.combatants):
                self.current_turn = 0
                self.round += 1
            current = self.get_current_combatant()
        
        return f"Round {self.round} - {current.name}'s turn!"
    
    def get_current_combatant(self) -> Combatant:
        """Get the current combatant."""
        return self.combatants[self.current_turn]
    
    def attack(
        self,
        attacker_name: str,
        target_name: str,
        attack_mod: int = 0,
        damage_dice: str = "1d6"
    ) -> str:
        """
        Resolve an attack.
        
        Args:
            attacker_name: Name of attacker
            target_name: Name of target
            attack_mod: Attack roll modifier
            damage_dice: Damage dice expression
            
        Returns:
            Description of attack result
        """
        target = self._find_combatant(target_name)
        if not target:
            return f"Target '{target_name}' not found."
        
        # Attack roll
        attack_roll = self.dice.roll("1d20")
        total_attack = attack_roll.total + attack_mod
        
        result_parts = [f"{attacker_name} attacks {target_name}!"]
        result_parts.append(f"Attack roll: {attack_roll.rolls[0]} + {attack_mod} = {total_attack}")
        
        if attack_roll.critical:
            # Critical hit
            damage = self.dice.roll(damage_dice)
            crit_damage = self.dice.roll(damage_dice)
            total_damage = damage.total + crit_damage.total
            target.hp -= total_damage
            result_parts.append(f"CRITICAL HIT! Damage: {total_damage}")
        elif attack_roll.fumble:
            result_parts.append("Critical miss!")
        elif total_attack >= target.ac:
            # Hit
            damage = self.dice.roll(damage_dice)
            target.hp -= damage.total
            result_parts.append(f"Hit! Damage: {damage.total}")
        else:
            result_parts.append(f"Miss! (AC: {target.ac})")
        
        result_parts.append(f"{target.name}: {target.hp}/{target.max_hp} HP")
        
        if not target.is_alive:
            result_parts.append(f"{target.name} is defeated!")
        
        return "\n".join(result_parts)
    
    def _find_combatant(self, name: str) -> Optional[Combatant]:
        """Find a combatant by name."""
        for c in self.combatants:
            if c.name.lower() == name.lower():
                return c
        return None
    
    def _sort_initiative(self) -> None:
        """Sort combatants by initiative (descending)."""
        self.combatants.sort(key=lambda c: c.initiative, reverse=True)
    
    def get_status(self) -> str:
        """Get current combat status."""
        lines = [f"Round {self.round}", ""]
        
        for i, c in enumerate(self.combatants):
            marker = "→ " if i == self.current_turn else "  "
            status = "💀" if not c.is_alive else f"{c.hp}/{c.max_hp} HP"
            lines.append(f"{marker}{c.name}: {status}")
        
        return "\n".join(lines)

