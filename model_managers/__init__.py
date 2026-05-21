"""Model manager package.

Keep package import lightweight: utility modules such as the READ agent should
not load TensorFlow/OpenCV just because they live under ``model_managers``.
"""

__all__ = ["GazeCorrector"]


def __getattr__(name: str):
    if name == "GazeCorrector":
        from model_managers.gaze_corrector_v1 import GazeCorrector

        return GazeCorrector
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
