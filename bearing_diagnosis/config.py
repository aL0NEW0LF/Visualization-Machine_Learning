"""Dataset facts and project paths shared by every module."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FEATURES_DIR = ROOT / "data" / "features"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
IMAGES_DIR = ROOT / "docs" / "images"

# Order matters: it is the output order of the saved models.
CLASSES = ("outer_race", "inner_race", "ball", "healthy")
HEALTHY = "healthy"

INDICATORS = (
    "max", "min", "mean", "var", "std",
    "rms", "skewness", "kurtosis", "crest_factor", "form_factor",
)

# Every sequence is left-padded with zeros to this many snapshots.
SEQUENCE_LENGTH = 10_000


@dataclass(frozen=True)
class Bearing:
    """One bearing of the test rig, labelled with its condition at the end of the run."""

    test: int
    number: int
    label: str = HEALTHY
    # First snapshot of the failure phase, read off the indicator plots.
    fault_onset: int | None = None

    @property
    def name(self) -> str:
        return f"T{self.test}-B{self.number}"

    @property
    def group(self) -> str:
        """Test 1 has two accelerometers per bearing, tests 2 and 3 have one."""
        return "dual_axis" if self.test == 1 else "single_axis"


BEARINGS = (
    Bearing(1, 1),
    Bearing(1, 2),
    Bearing(1, 3, "inner_race", fault_onset=1824),
    Bearing(1, 4, "ball", fault_onset=1467),
    Bearing(2, 1, "outer_race", fault_onset=702),
    Bearing(2, 2),
    Bearing(2, 3),
    Bearing(2, 4),
    Bearing(3, 1),
    Bearing(3, 2),
    Bearing(3, 3, "outer_race", fault_onset=6170),
    Bearing(3, 4),
)

GROUPS = ("single_axis", "dual_axis")


def bearings_in(group: str) -> list[Bearing]:
    return [b for b in BEARINGS if b.group == group]
