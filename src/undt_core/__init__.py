"""undt_core: reusable ultrasonic NDT engines shared by every experiment repository.

Sub-packages (import what you need; nothing heavy is imported here):

    undt_core.array          array configuration (element coordinates)
    undt_core.signal.pulse   band-limited pulses and spectra
    undt_core.propagation    travel times, ray geometry, directivity, spreading, attenuation
    undt_core.forward        forward models (point / circle / elastic SDH / plate ray / toy library)
    undt_core.scattering     analytical scattering kernels (elastic SDH, plane strain)
    undt_core.imaging        TFM (delay-and-sum) and 2D S-matrix extraction + HWHM sizing
    undt_core.inversion      Bayesian grid inversion, likelihoods / error models, observations
    undt_core.io             BristolFE forward libraries, BRAIN exp_data loaders, repeat scans
    undt_core.external       where BristolFE, BRAIN and ARIM live (never copied into here)
    undt_core.utils          validation and log-weight helpers

Coordinates are (x, z) in metres with z = depth; SI units throughout.
"""

__version__ = "0.1.0"
