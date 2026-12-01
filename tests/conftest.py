"""Shared fixtures: a small synthetic three-scan geometry on the GPU (no measured data needed)."""
import numpy as np
import pytest
import torch

from monstr_mace import data as sd
from monstr_mace.utils import cap_gpu_memory

N = 12                                     # voxels per side of the test volume
VIEWS = 5                                  # views per scan


def pytest_collection_modifyitems(config, items):
    if not torch.cuda.is_available():
        skip = pytest.mark.skip(reason="needs a CUDA GPU")
        for item in items:
            item.add_marker(skip)


@pytest.fixture(scope="session", autouse=True)
def _gpu_cap():
    cap_gpu_memory()


def make_projectors(n, views=VIEWS, seed=0):
    """(PixelProjector, kept-ray indices, RaySubset on a SlabProjector, FusedProjector) on a synthetic geometry: three
    scans (Z, X, Y) of `views` views each on an n x n detector of regular, centred positions.  Every third ray is left
    out, as the fit leaves out the holder rows and the rays that miss the crop."""
    from monstr_mace.fused_projector import FusedProjector
    from monstr_mace.projectors import PixelProjector, RaySubset, SlabProjector
    rng = np.random.default_rng(seed)
    c = np.arange(n) - (n - 1) / 2
    rows = np.repeat(c[:, None], n, 1)
    scans = {}
    for S in sd.SCANS:
        ang = np.sort(rng.uniform(0, np.pi, views))
        cols = np.repeat(np.repeat(c[None, :], n, 0)[None], views, 0) + rng.uniform(-0.3, 0.3, (views, 1, 1))
        scans[S] = dict(ang=ang, rows=rows, cols=cols)
    pix = PixelProjector(n, scans, sd.CONVENTION, "cuda")
    P = pix.V * pix.rays_per_view
    idx = torch.as_tensor(np.flatnonzero(np.arange(P) % 3 != 1), device="cuda")
    slab = RaySubset(SlabProjector(pix, idx), idx)
    return pix, idx, slab, FusedProjector(RaySubset(SlabProjector(pix, idx), idx))


@pytest.fixture(scope="session")
def projectors():
    return make_projectors(N)
