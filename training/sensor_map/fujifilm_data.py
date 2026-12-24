"""The Fujifilm camera table of ``docs/39`` section 3: the three measured bodies and every X and GFX body in scope.

Single source of truth for ``training.sensor_map.fujifilm`` (profile files), ``build_registry``
(``maker_defaults`` and ``named_bodies`` of ``data/cameras/registry.json``, the one list of supported
Fujifilm bodies) and ``docs/03``. Fujifilm bodies are found by make and by the model string the camera
writes; matching ignores case, white space and a leading ``FinePix`` (``ym_profiles``).

This module is kept apart from ``registry_data`` on purpose: that file is part of
``provenance.fit_sources_sha256`` of the Sony profiles, which must not change.

The sensor-family list was chosen once by comparing published colour matrices (``docs/39`` section 3);
only the choice is recorded here, no matrix.
"""

from __future__ import annotations

from dataclasses import dataclass

from training.sensor_map.registry_data import Profile

MAKE = "FUJIFILM"
X_DEFAULT = "fujifilm-x-t3"
GFX_DEFAULT = "fujifilm-gfx-100"


@dataclass(frozen=True)
class FujifilmProfile(Profile):
    """One measured Fujifilm body (curves from rawtoaces-data)."""

    @property
    def curves_name(self) -> str:
        return f"Fujifilm {self.model}"

    @property
    def curves_file(self) -> str:
        return f"Fujifilm_{self.model.replace(' ', '_')}_380_780_5.json"

    @property
    def spectral_curves(self) -> str:
        return f"fujifilm/{self.curves_file}"


PROFILES: tuple[FujifilmProfile, ...] = (
    FujifilmProfile("fujifilm-x-t3", "X-T3", "X-T3", "Fujifilm X-T3"),
    FujifilmProfile("fujifilm-x-t4", "X-T4", "X-T4", "Fujifilm X-T4"),
    FujifilmProfile("fujifilm-gfx-100", "GFX 100", "GFX 100", "Fujifilm GFX 100"),
)
PROFILE_BY_ID = {p.id: p for p in PROFILES}


@dataclass(frozen=True)
class NamedBody:
    """A body found by make and model string."""

    model: str      # as the camera writes it; "X half" has no public file, so it is unconfirmed
    profile: str
    match: str      # "exact" | "sensor_family" | "default"
    open: str | None = None  # set while it is not decided that the file can be read

    @property
    def body(self) -> str:
        return f"Fujifilm {self.model}"


def _default(model: str, open_note: str | None = None) -> NamedBody:
    gfx = model.startswith("GFX")
    return NamedBody(model, GFX_DEFAULT if gfx else X_DEFAULT, "default", open_note)


def _family(model: str, profile: str) -> NamedBody:
    return NamedBody(model, profile, "sensor_family")


_OPEN = "open: RF-02 decides whether this camera's raw files can be read"

BODIES: tuple[NamedBody, ...] = (
    NamedBody("X-T3", "fujifilm-x-t3", "exact"),
    NamedBody("X-T4", "fujifilm-x-t4", "exact"),
    NamedBody("GFX 100", "fujifilm-gfx-100", "exact"),
    *(_family(m, "fujifilm-x-t3") for m in ("X-T30", "X-T30 II", "X-Pro3", "X-S10", "X-E4", "X100V")),
    _family("GFX100S", "fujifilm-gfx-100"),
    *(_default(m) for m in (
        "X-Pro1", "X-Pro2",
        "X-T1", "X-T2", "X-T5", "X-T10", "X-T20", "X-T30 III", "X-T50", "X-T100", "X-T200",
        "X-E1", "X-E2", "X-E2S", "X-E3", "X-E5",
        "X-H1", "X-H2", "X-H2S",
        "X-S20", "X-M1", "X-M5",
        "X-A1", "X-A2", "X-A3", "X-A5", "X-A7", "X-A10", "X-A20",
        "X100S", "X100T", "X100F", "X100VI", "X70", "XF10",
        "X20", "X30", "XQ1", "XQ2", "X half",
        "GFX 50S", "GFX 50R", "GFX50S II", "GFX100 II", "GFX100S II", "GFX100RF",
    )),
    *(_default(m, _OPEN) for m in ("X10", "X-S1", "XF1")),
)
