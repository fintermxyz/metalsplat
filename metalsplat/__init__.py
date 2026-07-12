"""metalsplat — Metal-accelerated 3D Gaussian Splatting pipeline (MLX backend).

Pipeline stages:
    images -> (COLMAP SfM) -> cameras+points -> train (MLX/Metal) -> export .ply/.splat -> web viewer
"""

from .gaussians import GaussianModel
from .camera import Camera

__version__ = "0.1.0"
__all__ = ["GaussianModel", "Camera"]
