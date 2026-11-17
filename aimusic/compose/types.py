from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, Sequence, Tuple

from aimusic.core.core_types import NoteEvent
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import Vocabularies


@dataclass(frozen=True)
class ChordSpan:
    """Homogeneous chord segment within a bar."""
    start_beat: int
    length: int
    root_pc: int
    quality: str
    role: str  # 'hold' | 'prep' | 'change' | 'cad'


@dataclass(frozen=True)
class LeadBar:
    """Summary of structural, harmonic, and tension context for one musical bar."""
    index: int
    section: str
    beats: int
    meter: str
    chords: tuple[ChordSpan, ...]
    tension: float
    track_tension: tuple[tuple[str, float], ...]
    boundary_lvl: int
    groove: str
    scale_pcs: tuple[int, ...]
    edo: int
    cadence: Optional[str] = None  # None | 'half' | 'authentic' | 'deceptive'
    motif_cue: Optional[str] = None


@dataclass(frozen=True)
class PhraseWindow:
    """Context spanning a multi-bar musical phrase."""
    bars: tuple[LeadBar, ...]
    phrase_index: int
    next_bar: Optional[LeadBar]
    ticks_per_beat: int
    subbeats: int = 4
    start_beat: int = 0

    @property
    def total_beats(self) -> int:
        return sum(bar.beats for bar in self.bars)


@dataclass(frozen=True)
class PhraseStepResult:
    """Result of generating one phrase for one track."""
    events: tuple[NoteEvent, ...]
    next_state: Any
    next_key: RNGKey


@dataclass(frozen=True)
class BassState:
    prev_pitch: Optional[int] = None
    last_style: str = "root"


@dataclass(frozen=True)
class VoicingState:
    prev_voicing: tuple[int, ...] = ()
    last_style: str = "block"


@dataclass(frozen=True)
class MelodyState:
    prev_pitch: Optional[int] = None
    motif_step: int = 0
    contour_direction: int = 1


@dataclass(frozen=True)
class CounterState:
    prev_pitch: Optional[int] = None


@dataclass(frozen=True)
class DrumPhraseState:
    prev_pattern: tuple[int, ...] = ()
    fill_cooldown: int = 0


@dataclass(frozen=True)
class PadState:
    prev_voicing: tuple[int, ...] = ()
    is_holding: bool = False
    hold_until_tick: int = 0


@dataclass(frozen=True)
class ComposerConfig:
    """Parameters governing the phrase-level layered composer."""
    preset: str = "rock"  # 'rock' | 'chamber' | 'electronic' | 'jazz' | 'auto'
    temperature: float = 1.0  # 0.3 - 1.5
    novelty: float = 0.5  # 0.0 - 1.0
    layers: int = 6  # max simultaneous active tracks
    phrase_bars: int = 4  # 2 or 4
    drafts: int = 4  # Best-of-N drafts
    humanize: float = 0.6  # 0.0 - 1.0 (0.0 = tick-exact)
    map_path: bool = False
    subbeats: int = 4


class PhraseGenerator(Protocol):
    """Protocol for pure phrase-level track generators."""
    def __call__(
        self,
        window: PhraseWindow,
        plan_slice: Any,
        *,
        state: Any,
        key: RNGKey,
        cfg: ComposerConfig,
        vocabularies: Vocabularies,
        edo: int,
        ticks_per_beat: int,
    ) -> PhraseStepResult:
        ...
