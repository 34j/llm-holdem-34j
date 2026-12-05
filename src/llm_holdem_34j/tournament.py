"""Tournament blind structures, clock pacing, and rolling opponent HUD stats."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class TournamentStructure:
    """Definition of a timed escalating-blind No-Limit Hold'em tournament."""

    id: str
    name: str
    initial_stack_chips: int
    level_duration_sec: int
    blind_schedule: tuple[int, ...]

    def bb_at(self, elapsed_sec: float) -> int:
        """Return the big blind chip value at ``elapsed_sec``."""
        return self.blind_schedule[self.level_index(elapsed_sec)]

    def level_index(self, elapsed_sec: float) -> int:
        """Return zero-based blind level index clamped to schedule length."""
        idx = max(0, int(elapsed_sec // self.level_duration_sec))
        return min(idx, len(self.blind_schedule) - 1)

    def seconds_to_next_level(self, elapsed_sec: float) -> int:
        """Return seconds remaining until the next blind increase (0 at max level)."""
        if self.level_index(elapsed_sec) >= len(self.blind_schedule) - 1:
            return 0
        rem = self.level_duration_sec - (elapsed_sec % self.level_duration_sec)
        return max(0, round(rem))


TOURNAMENT_STRUCTURES: dict[str, TournamentStructure] = {
    "turbo_4k_5m": TournamentStructure(
        id="turbo_4k_5m",
        name="Turbo 4k (5 min levels)",
        initial_stack_chips=4_000,
        level_duration_sec=300,
        blind_schedule=(
            200,
            400,
            600,
            1_000,
            2_000,
            3_000,
            5_000,
            7_000,
            10_000,
            13_000,
            16_000,
            40_000,
        ),
    ),
    "deep_30k_3m": TournamentStructure(
        id="deep_30k_3m",
        name="Deep 30k (3 min levels)",
        initial_stack_chips=30_000,
        level_duration_sec=180,
        blind_schedule=(
            200,
            280,
            400,
            560,
            780,
            1_100,
            1_640,
            2_500,
            3_800,
            5_700,
            8_600,
            13_000,
            19_600,
            29_500,
            44_300,
            60_000,
        ),
    ),
}


@dataclass(slots=True)
class TournamentClock:
    """Tracks elapsed tournament time using action-based timing and pace multiplier.

    Timing model (at 1.0x pace):
    - New hand setup / deal: 15s
    - Preflop fold or opening bet/raise: 2s
    - Preflop call or re-raise (3-bet+): 4s
    - Postflop (flop/turn/river) any action: 10s
    Scaled by ``pace`` (0.5x = faster, 1.0x = normal, 2.0x = slower).
    """

    structure: TournamentStructure
    pace: float = 1.0
    elapsed_sec: float = 0.0

    def on_new_hand(self) -> None:
        """Advance clock for new-hand deal/reset (15s * pace)."""
        self.elapsed_sec += 15.0 * self.pace

    def on_action(self, street_idx: int, action_kind: str, *, is_reraise: bool = False) -> None:
        """Advance clock for a single player decision."""
        if street_idx == 0:
            is_slow = action_kind == "c" or (action_kind in {"r", "a"} and is_reraise)
            base_sec = 4.0 if is_slow else 2.0
        else:
            base_sec = 10.0
        self.elapsed_sec += base_sec * self.pace

    @property
    def current_bb(self) -> int:
        """Current big blind in chips."""
        return self.structure.bb_at(self.elapsed_sec)

    @property
    def level(self) -> int:
        """1-based current blind level."""
        return self.structure.level_index(self.elapsed_sec) + 1

    @property
    def next_upgrade_sec(self) -> int:
        """Seconds remaining until next blind escalation."""
        return self.structure.seconds_to_next_level(self.elapsed_sec)

    def prompt_tag(self) -> str:
        """Compact tournament state tag for SpinGPT prompts."""
        return f"tourn:L{self.level},next={self.next_upgrade_sec}s,bb={self.current_bb}"


@dataclass(slots=True)
class OpponentStats:
    """Rolling per-opponent HUD statistics tracked across hands."""

    hands: int = 0
    vpip_hands: int = 0
    pfr_hands: int = 0
    shove_hands: int = 0
    _seen_hand_id: int = -1
    _vpip_this_hand: bool = False
    _pfr_this_hand: bool = False
    _shove_this_hand: bool = False

    def record_action(self, hand_id: int, street_idx: int, action_kind: str) -> None:
        """Update rolling VPIP, PFR, and all-in shove percentages."""
        if hand_id != self._seen_hand_id:
            self._seen_hand_id = hand_id
            self.hands += 1
            self._vpip_this_hand = False
            self._pfr_this_hand = False
            self._shove_this_hand = False

        if street_idx == 0 and action_kind in {"c", "b", "r", "a"} and not self._vpip_this_hand:
            self._vpip_this_hand = True
            self.vpip_hands += 1
        if street_idx == 0 and action_kind in {"b", "r", "a"} and not self._pfr_this_hand:
            self._pfr_this_hand = True
            self.pfr_hands += 1
        if action_kind == "a" and not self._shove_this_hand:
            self._shove_this_hand = True
            self.shove_hands += 1

    @property
    def vpip_pct(self) -> int:
        """Voluntarily put money in pot percentage (0-100)."""
        return round(100 * self.vpip_hands / self.hands) if self.hands > 0 else 0

    @property
    def pfr_pct(self) -> int:
        """Preflop raise percentage (0-100)."""
        return round(100 * self.pfr_hands / self.hands) if self.hands > 0 else 0

    @property
    def shove_pct(self) -> int:
        """All-in shove frequency percentage (0-100)."""
        return round(100 * self.shove_hands / self.hands) if self.hands > 0 else 0

    def to_compact(self, pos: str) -> str:
        """Format compact HUD token for SpinGPT prompt."""
        return f"{pos}(v{self.vpip_pct},p{self.pfr_pct},a{self.shove_pct},n{self.hands})"

    def to_dict(self) -> dict[str, int]:
        """Serialize stats for UI display."""
        return {
            "hands": self.hands,
            "vpip": self.vpip_pct,
            "pfr": self.pfr_pct,
            "shove": self.shove_pct,
        }


@dataclass(slots=True)
class SessionHUD:
    """Tracks OpponentStats by player identifier across a multi-hand session."""

    stats: dict[str, OpponentStats] = field(default_factory=dict)

    def get(self, player_id: str) -> OpponentStats:
        """Get or create OpponentStats for ``player_id``."""
        if player_id not in self.stats:
            self.stats[player_id] = OpponentStats()
        return self.stats[player_id]

    def record(self, player_id: str, hand_id: int, street_idx: int, action_kind: str) -> None:
        """Record an action for ``player_id``."""
        self.get(player_id).record_action(hand_id, street_idx, action_kind)
