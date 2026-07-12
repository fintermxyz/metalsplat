"""Metal-accelerated Structure-from-Motion (a COLMAP replacement, MLX backend).

Stages:
    images -> SuperPoint features (MLX CNN) -> descriptor matching (MLX matmul)
    -> two-view essential + RANSAC -> incremental registration + triangulation
    -> autodiff bundle adjustment (MLX) -> cameras + sparse points

Everything heavy runs on the GPU via MLX/Metal. The output matches what the
trainer expects, so it drops in where COLMAP was.
"""

from .superpoint import SuperPoint

__all__ = ["SuperPoint"]
