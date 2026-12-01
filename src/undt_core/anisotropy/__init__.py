"""Anisotropic propagation for welds: TI Christoffel velocities, weld grain maps, graph ray tracing
(Nowers et al. 2014, 2016). See docs/anisotropy_raytracing.md."""
from .christoffel import RayVelocity, TIStiffness, group_velocity, phase_velocity

__all__ = ["RayVelocity", "TIStiffness", "group_velocity", "phase_velocity"]
