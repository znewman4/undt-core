"""Ultrasonic forward models: simulate FMC data for a given defect.

Analytical / ray models (from ultrasonic-forward-model ``src/models``):

* M0   ``point_reflector``          - point reflector, timing only.
* M0+  ``point_reflector_physics``  - M0 physics ladder: spreading, directivity, attenuation.
* M1   ``boundary_circle``          - equal-weight geometric circular boundary.
* M2   ``elastic_sdh``              - exact elastic side-drilled-hole scattering -> LL FMC.
* ``plate_ray``                     - back-wall echoes and scatterer paths via the back wall.
* ``calibration``                   - fit pulse shape and reference amplitude to a measured echo.

Stand-ins for a BristolFE library (from rul-pipeline ``synthetic``):

* ``toy``          - toy ray-based crack FMC library ``{a_i, F(a_i)}``.
* ``measurement``  - noisy synthetic measurements drawn from a library.

Plate models (``plate_ray``) and calibration are imported as submodules, not re-exported here.
"""

from .boundary_circle import (
    CircularReflector,
    circular_boundary_points,
    simulate_circular_reflector_fmc,
)
from .elastic_sdh import ElasticSDHFMCResult, ElasticSideDrilledHole, simulate_elastic_sdh_fmc
from .measurement import (
    SyntheticMeasurement,
    add_measurement_noise,
    bandlimited_noise,
    measurement_from_library,
    noise_sigma,
)
from .point_reflector import (
    PointReflector,
    reflector_coordinate,
    simulate_point_reflector_ascan,
    simulate_point_reflector_fmc,
)
from .point_reflector_physics import (
    FrequencyDomainFMCResult,
    LadderStep,
    PropagationPhysics,
    physics_ladder,
    simulate_ladder_step,
    simulate_point_reflector_fmc_fd,
    simulate_point_reflector_fmc_td,
)
from .toy import C_L_STEEL, linear_array_positions, toneburst, toy_fmc_library, toy_fmc_truth

__all__ = [
    "C_L_STEEL",
    "CircularReflector",
    "ElasticSDHFMCResult",
    "ElasticSideDrilledHole",
    "FrequencyDomainFMCResult",
    "LadderStep",
    "PointReflector",
    "PropagationPhysics",
    "SyntheticMeasurement",
    "add_measurement_noise",
    "bandlimited_noise",
    "circular_boundary_points",
    "linear_array_positions",
    "measurement_from_library",
    "noise_sigma",
    "physics_ladder",
    "reflector_coordinate",
    "simulate_circular_reflector_fmc",
    "simulate_elastic_sdh_fmc",
    "simulate_ladder_step",
    "simulate_point_reflector_ascan",
    "simulate_point_reflector_fmc",
    "simulate_point_reflector_fmc_fd",
    "simulate_point_reflector_fmc_td",
    "toneburst",
    "toy_fmc_library",
    "toy_fmc_truth",
]
