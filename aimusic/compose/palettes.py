from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence, Tuple


@dataclass(frozen=True)
class Instrument:
    """Instrument definition within a musical arrangement palette."""
    name: str
    gm_program: int  # 0-127 (or None for percussion)
    low: int         # Register lower bound (MIDI note)
    high: int        # Register upper bound (MIDI note)
    allowed_roles: tuple[str, ...]
    entry_priority: int = 0  # Lower number = earlier entry in arrangement builds


@dataclass(frozen=True)
class Palette:
    name: str
    instruments: tuple[Instrument, ...]

    def get_instrument(self, name: str) -> Instrument | None:
        for inst in self.instruments:
            if inst.name == name:
                return inst
        return None


PRESETS: dict[str, Palette] = {
    "rock": Palette(
        name="rock",
        instruments=(
            Instrument("drums", 0, 35, 81, ("groove", "fill"), entry_priority=1),
            Instrument("bass", 34, 28, 55, ("groove", "riff"), entry_priority=2),
            Instrument("comping", 27, 48, 76, ("groove", "stab", "arp"), entry_priority=3),
            Instrument("lead", 30, 64, 96, ("solo", "riff"), entry_priority=4),
            Instrument("counter", 29, 55, 84, ("counter", "riff"), entry_priority=5),
            Instrument("pad", 17, 40, 72, ("pad", "pulse"), entry_priority=6),
            Instrument("brass", 62, 55, 84, ("stab", "accent"), entry_priority=7),
        ),
    ),
    "chamber": Palette(
        name="chamber",
        instruments=(
            Instrument("drums", 0, 35, 81, ("pulse", "fill"), entry_priority=5),
            Instrument("bass", 43, 28, 55, ("groove", "pad"), entry_priority=1),
            Instrument("comping", 1, 48, 76, ("groove", "arp", "pulse"), entry_priority=2),
            Instrument("lead", 41, 64, 96, ("solo", "riff"), entry_priority=3),
            Instrument("counter", 74, 55, 84, ("counter",), entry_priority=4),
            Instrument("pad", 49, 40, 72, ("pad",), entry_priority=6),
            Instrument("brass", 61, 55, 84, ("stab", "accent"), entry_priority=7),
        ),
    ),
    "electronic": Palette(
        name="electronic",
        instruments=(
            Instrument("drums", 0, 35, 81, ("groove", "fill"), entry_priority=1),
            Instrument("bass", 39, 28, 55, ("groove", "riff"), entry_priority=2),
            Instrument("comping", 81, 48, 76, ("stab", "arp", "groove"), entry_priority=3),
            Instrument("lead", 82, 64, 96, ("solo",), entry_priority=4),
            Instrument("counter", 81, 55, 84, ("counter", "arp"), entry_priority=5),
            Instrument("pad", 89, 40, 72, ("pad", "pulse"), entry_priority=6),
            Instrument("brass", 63, 55, 84, ("stab", "accent"), entry_priority=7),
        ),
    ),
    "jazz": Palette(
        name="jazz",
        instruments=(
            Instrument("drums", 0, 35, 81, ("groove", "fill"), entry_priority=1),
            Instrument("bass", 33, 28, 55, ("groove", "walking"), entry_priority=2),
            Instrument("comping", 5, 48, 76, ("groove", "stab", "pulse"), entry_priority=3),
            Instrument("lead", 66, 64, 96, ("solo",), entry_priority=4),
            Instrument("counter", 57, 55, 84, ("counter", "riff"), entry_priority=5),
            Instrument("pad", 90, 40, 72, ("pad",), entry_priority=6),
            Instrument("brass", 57, 55, 84, ("stab", "accent"), entry_priority=7),
        ),
    ),
}


def resolve_palette(preset: str, groove_family: str = "straight", seed: int = 42) -> Palette:
    """Resolve preset string into a Palette, with smart 'auto' selection."""
    if preset in PRESETS:
        return PRESETS[preset]
    if preset == "auto":
        if groove_family == "swing":
            return PRESETS["jazz"]
        if groove_family == "syncopated":
            return PRESETS["electronic"] if seed % 2 == 0 else PRESETS["rock"]
        return PRESETS["rock"] if seed % 2 == 0 else PRESETS["chamber"]
    return PRESETS["rock"]
