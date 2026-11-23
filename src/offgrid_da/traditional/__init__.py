"""Traditional DA baselines (static 3D-Var and LETKF) for OffGrid-DA v1 comparison.

All methods operate on the full 82-channel physical state on the canonical
121x240 grid (latitude 90..-90, longitude 0..358.5). See
outputs/traditional_da_v1/protocol/PROTOCOL.md for the frozen comparison protocol.
"""
from .obsops import SurfaceObsOperator
from .spherical import SphericalCorrelation
from .background_error import BackgroundErrorModel
from .var3d import ThreeDVar
from .letkf import LETKF

__all__ = ["SurfaceObsOperator", "SphericalCorrelation", "BackgroundErrorModel",
           "ThreeDVar", "LETKF"]
