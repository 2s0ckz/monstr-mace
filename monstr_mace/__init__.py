"""monstr_mace: MACE reconstruction of Bragg-edge strain tomography with a hard mechanics constraint.

The modules, in the order the pipeline uses them:
  data            the measured spectra and summed counts of the FeCube scans
  ct_support      the cube's support from an MBIR attenuation CT
  projectors      the parallel-beam projectors (PixelProjector, SlabProjector, RaySubset)
  fused_projector the kept rays' projector as Triton kernels (FusedProjector)
  objective       the objective: deviance plus priors (TomoObjective)
  problem         the setup: data, calibration, density and support (setup)
  staggered       the staggered grid's difference operators
  stencil         those operators as single Triton kernels
  constraint      the mechanics constraint and its projection (Constraints)
  mace            the solver (MaceVCD)
  plotting        central slices of a result
"""
__version__ = "0.1.0"
