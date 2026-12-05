"""The add-on hook: Fingerino Premium, when it is installed.

At start-up Fingerino imports ``fingerino_premium`` if it can. An add-on is a
module with:

    ADDON_API = 1                   # the version of this contract it was built for
    def addon(host: Host) -> object # returns something with a ``features``
                                    # attribute: an iterable of feature ids

The add-on is told what it is allowed to do through ``host.entitled(feature)``,
which Fingerino answers from the licence (licence.py); the add-on never
checks keys itself. Anything that goes wrong (not installed, built for another
contract, raises while loading) leaves Fingerino as the free version, which
must always work fully on its own. A plain import rather than a Python entry
point, because a PyInstaller build carries no package metadata to find entry
points by.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

API = 1
MODULE = "fingerino_premium"


@dataclass(frozen=True)
class Host:
    """What Fingerino offers an add-on."""
    version: str
    entitled: Callable[[str], bool]


@dataclass
class Addon:
    """The outcome of looking for the add-on."""
    installed: bool = False
    version: str = ""
    features: frozenset[str] = field(default_factory=frozenset)
    note: str = ""                  # shown in Settings when it couldn't be used
    impl: object = None             # whatever addon() returned

    @property
    def loaded(self) -> bool:
        return self.impl is not None


def load(host: Host, module: str = MODULE) -> Addon:
    try:
        mod = importlib.import_module(module)
    except ImportError as exc:
        # Missing is normal; a module that is there but fails to import isn't.
        if exc.name == module:
            return Addon()
        return Addon(True, note=f"Fingerino Premium couldn't start ({exc}).")
    except Exception as exc:
        return Addon(True, note=f"Fingerino Premium couldn't start ({exc}).")
    version = str(getattr(mod, "__version__", ""))
    wanted = getattr(mod, "ADDON_API", None)
    if wanted != API:
        newer = isinstance(wanted, int) and wanted > API
        return Addon(True, version, note=(
            "This Fingerino Premium needs a newer Fingerino. Update Fingerino."
            if newer else "This Fingerino Premium is too old for this Fingerino. "
            "Update Fingerino Premium."))
    try:
        impl = mod.addon(host)
        features = frozenset(str(f) for f in getattr(impl, "features", ()))
    except Exception as exc:
        return Addon(True, version, note=f"Fingerino Premium couldn't start ({exc}).")
    return Addon(True, version, features, impl=impl)


# ---------------------------------------------------------------------------
# Optional hooks
# ---------------------------------------------------------------------------
# An add-on may offer any of these on the object addon() returned. None of
# them changes the contract (API stays 1): an add-on without them, or an
# older Fingerino that never calls them, behaves exactly as before.
#
#   on_frame(frame: Frame) -> Iterable[str]
#       Called on the tracking thread for every camera frame, after the
#       gesture engine. Returns the sign ids the add-on has taken over on this
#       frame: Fingerino then neither fires their bound action nor shows them
#       as pending. Must return quickly; slow work belongs on its own thread.
#   tray_items() -> Iterable[tuple[str, Callable[[], None]]]
#       Extra entries for the tray menu, as (label, callback), read once when
#       the tray is built. Callbacks run on the UI thread.
#   close() -> None
#       Fingerino is quitting: stop threads, microphones and connections.


@dataclass(frozen=True)
class Frame:
    """What an add-on's on_frame sees: never an image, only hand joints."""
    hands: list               # per hand, 21 (x, y, z) points, normalized 0..1
    handedness: list          # "Left" / "Right" per hand, may be empty
    now: float                # time.perf_counter() of this frame
    signs: tuple[str, ...]    # signs the engine completed on this frame
    pending_sign: str | None  # a sign being held towards firing
    active: bool              # False while paused, recording, or in "Try it"


class FrameHook:
    """Calls an add-on's on_frame safely: if it ever raises, it is switched
    off for the rest of the session and tracking carries on as the free app."""

    def __init__(self, fn: Callable[[Frame], Iterable[str] | None]) -> None:
        self._fn: Callable[[Frame], Iterable[str] | None] | None = fn
        self.error = ""

    def __call__(self, frame: Frame) -> frozenset[str]:
        if self._fn is None:
            return frozenset()
        try:
            claimed = self._fn(frame)
            return frozenset(str(s) for s in (claimed or ()))
        except Exception as exc:
            self._fn = None
            self.error = f"Fingerino Premium stopped watching gestures ({exc})."
            return frozenset()


def frame_hook(found: Addon) -> FrameHook | None:
    fn = getattr(found.impl, "on_frame", None)
    return FrameHook(fn) if callable(fn) else None


def tray_items(found: Addon) -> list[tuple[str, Callable[[], None]]]:
    fn = getattr(found.impl, "tray_items", None)
    if not callable(fn):
        return []
    try:
        return [(str(label), cb) for label, cb in fn() if callable(cb)]
    except Exception:
        return []


def close(found: Addon) -> None:
    fn = getattr(found.impl, "close", None)
    if callable(fn):
        try:
            fn()
        except Exception as exc:
            print(f"[fingerino] add-on close failed: {exc}")
