"""Neural representation, dynamics, and conditional flow-matching architectures for WarpPhysics."""

from warpphysics.models.vae import (
    PredictionAwareSpatialVAE,
    ResBlock2D,
    SpatialClothAE,
    SpatialClothVAE,
    build_control_vector,
    compute_active_units,
    count_parameters,
)
from warpphysics.models.dynamics import (
    CausalControlEncoder,
    LatentDynamicsTransformer,
    build_dynamics_conditioning,
    build_spatial_conditioning,
)
from warpphysics.models.flow import (
    ConditionalFlowMatchingTransformer,
)
from warpphysics.models.residual_models import (
    DedicatedResidualLatentTransformer,
    FullSpaceResidualCNN,
    build_spatial_conditioning_fullres,
)

__all__ = [
    "ResBlock2D",
    "SpatialClothAE",
    "SpatialClothVAE",
    "PredictionAwareSpatialVAE",
    "build_control_vector",
    "compute_active_units",
    "count_parameters",
    "CausalControlEncoder",
    "LatentDynamicsTransformer",
    "build_dynamics_conditioning",
    "build_spatial_conditioning",
    "ConditionalFlowMatchingTransformer",
    "FullSpaceResidualCNN",
    "DedicatedResidualLatentTransformer",
    "build_spatial_conditioning_fullres",
]
