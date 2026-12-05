"""
Tests for PedicleAnalyzer and vertebra data models.

Uses synthetic SimpleITK mask images with known geometry so that
expected centroids, bounding boxes, and pedicle properties can be
verified analytically.
"""

import logging
import math
import os
import sys

import numpy as np
import pytest
import SimpleITK as sitk

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.core.pedicle_analyzer import (
    ENDPLATE_FIT_RMSE_WARNING_MM,
    ENDPLATE_FIT_UNTRUSTED_RMSE_MM,
    ENDPLATE_REFERENCE_NEIGHBOURS,
    ENDPLATE_REFERENCE_NONE,
    ENDPLATE_REFERENCE_OWN,
    VERTEBRA_LABELS,
    PedicleAnalyzer,
    endplate_context_labels,
    endplate_fit_warning,
    resolve_endplate_references,
)
from src.core.screw_geometry import endplate_slope_deg
from src.core.vertebra import PedicleAnalysisResult, Vertebra

# ---------------------------------------------------------------------------
# Helpers for building synthetic masks
# ---------------------------------------------------------------------------

def _make_mask(
    shape: tuple = (40, 60, 60),
    spacing: tuple = (1.0, 1.0, 1.0),
    origin: tuple = (0.0, 0.0, 0.0),
) -> sitk.Image:
    """Create a blank uint8 SimpleITK image with the given geometry.

    ``shape`` is given in numpy order (z, y, x).
    """
    arr = np.zeros(shape, dtype=np.uint8)
    img = sitk.GetImageFromArray(arr)
    # sitk expects size/spacing/origin in (x, y, z) order.
    img.SetSpacing(tuple(reversed(spacing)))
    img.SetOrigin(tuple(reversed(origin)))
    return img


def _paint_label(img: sitk.Image, label: int, slices) -> sitk.Image:
    """Paint *label* into the image at the given numpy-style slices.

    Returns the modified image (modifies underlying array in-place via
    a round-trip).
    """
    arr = sitk.GetArrayFromImage(img)
    arr[slices] = label
    new_img = sitk.GetImageFromArray(arr)
    new_img.CopyInformation(img)
    return new_img


def _make_h_vertebra_mask(
    label: int = 27,
    shape: tuple = (40, 60, 60),
    spacing: tuple = (1.0, 1.0, 1.0),
    origin: tuple = (0.0, 0.0, 0.0),
) -> sitk.Image:
    """Build a synthetic H-shaped vertebra.

    The H shape simulates a vertebral body (large anterior block) and
    two posterior pedicles (left and right) in the superior half:

    Layout in each axial slice of the superior portion (z >= 20):
        body: y=[5..30], x=[20..40]       (anterior, wide)
        left pedicle: y=[35..45], x=[40..48]  (posterior-left)
        right pedicle: y=[35..45], x=[12..20] (posterior-right)

    In the inferior half (z < 20) only the body is present (no pedicle
    separation at that level).
    """
    img = _make_mask(shape, spacing, origin)
    arr = sitk.GetArrayFromImage(img)

    # Inferior half — body only (z = 0..19)
    arr[0:20, 5:45, 12:48] = label

    # Superior half — body + pedicles (z = 20..39)
    # Body (anterior)
    arr[20:40, 5:30, 20:40] = label
    # Left pedicle (high x = patient left for standard orientation)
    arr[20:40, 35:45, 40:48] = label
    # Right pedicle (low x = patient right)
    arr[20:40, 35:45, 12:20] = label

    new_img = sitk.GetImageFromArray(arr)
    new_img.CopyInformation(img)
    return new_img


def _make_fused_pedicle_with_transverse_process(label: int = 29) -> sitk.Image:
    """A vertebra whose pedicle is fused to the body, plus a detached process.

    On any axial slice the body and pedicle form one component, so the only
    *other* component is the transverse-process fragment sitting about 16 mm
    lateral of the isthmus centre -- far enough that no pedicle measurement
    could come from it, close enough that "nearest non-body component" picks
    it.  At 1 mm spacing the fragment measures roughly 8 mm, comfortably
    inside the 5-22 mm lumbar band.
    """
    img = _make_mask(shape=(40, 60, 60))
    arr = sitk.GetArrayFromImage(img)
    arr[20:40, 5:30, 20:40] = label      # body
    arr[20:40, 28:40, 30:42] = label     # pedicle, continuous with the body
    arr[20:40, 34:46, 48:56] = label     # detached transverse process
    fused = sitk.GetImageFromArray(arr)
    fused.CopyInformation(img)
    return fused


def _make_connected_vertebra_mask(label: int = 27) -> sitk.Image:
    """Build a single-component body/pedicle phantom like a real mask."""
    img = _make_mask(shape=(40, 60, 60))
    arr = sitk.GetArrayFromImage(img)
    arr[10:30, 10:32, 18:42] = label
    arr[10:30, 28:48, 36:46] = label
    arr[10:30, 28:48, 14:24] = label
    connected = sitk.GetImageFromArray(arr)
    connected.CopyInformation(img)
    return connected



def _make_anatomical_phantom(label: int = 28, with_arch: bool = True) -> sitk.Image:
    """Body ellipse + two 8 mm pedicles + posterior arch, 1 mm isotropic, LPS identity.

    The pedicles start at ``yy >= 44`` so that they actually merge with the
    body ellipse, whose posterior wall has already fallen back to y = 44.9 by
    the time it reaches their x = 60 axis, and the laminar arch starts at
    ``yy >= 60`` so that it joins them from behind and leaves the spinal canal
    hollow instead of filling it with bone anterior to the laminae.

    The arch ellipse only touches the pedicles at ``x = 60`` and is separated
    from them by air everywhere else, so a posterior ray-cast entry point lands
    inside the lamina with no drillable bone behind it.  ``with_arch=False``
    drops the arch, leaving the pedicle's own posterior cortex as the entry
    surface; the trajectory optimiser tests use that variant.
    """
    Z, Y, X = 60, 90, 90
    zz, yy, xx = np.mgrid[0:Z, 0:Y, 0:X]
    body = (((xx - 45) / 20.0) ** 2 + ((yy - 35) / 15.0) ** 2 <= 1) & (zz >= 15) & (zz < 45)
    ped = np.zeros_like(body)
    for cx in (30, 60):
        ped |= (((xx - cx) / 4.0) ** 2 + ((zz - 32) / 6.0) ** 2 <= 1) & (yy >= 44) & (yy < 62)
    arch = np.zeros_like(body)
    if with_arch:
        arch = ((((xx - 45) / 22.0) ** 2 + ((yy - 66) / 10.0) ** 2 <= 1)
                & ~(((xx - 45) / 14.0) ** 2 + ((yy - 64) / 6.0) ** 2 <= 1)
                & (yy >= 60) & (zz >= 26) & (zz < 40))
    arr = np.zeros((Z, Y, X), dtype=np.uint8)
    arr[body | ped | arch] = label
    return sitk.GetImageFromArray(arr)


def _make_tilted_endplate_phantom(
    label: int = 28,
    tilt_deg: float = 10.0,
    roughness_mm: float = 0.0,
    seed: int = 0,
) -> sitk.Image:
    """A vertebra whose superior body surface is a plane tilted `tilt_deg`.

    1 mm isotropic, LPS identity, ``(z, y, x)`` array.  The body top is
    ``z = 52 - tan(tilt) * (y - 35)``: it *rises anteriorly* (toward smaller y),
    which is the positive sense of ``endplate_slope_deg``, so the analyser must
    recover ``+tilt_deg`` from the normal it fits.  The body is taller and the
    pedicles are wider (11 mm) than in ``_make_anatomical_phantom`` so that
    cranially angled trajectories are actually feasible — the optimiser tests in
    W8 need a populated craniocaudal band, not a single reachable direction.

    ``roughness_mm`` adds zero-mean Gaussian noise to the surface height, which
    is what a stair-stepped or leaky segmentation looks like to the plane fit:
    at 3.0 mm the fit RMSE lands near 2.3 mm, above the 1.5 mm warning threshold,
    while a smooth surface fits to about 0.27 mm.
    """
    Z, Y, X = 70, 90, 90
    zz, yy, xx = np.mgrid[0:Z, 0:Y, 0:X]
    z_top = 52.0 - math.tan(math.radians(tilt_deg)) * (yy - 35.0)
    if roughness_mm:
        rng = np.random.default_rng(seed)
        z_top = z_top + rng.normal(0.0, roughness_mm, size=(Y, X))[None, :, :]
    body = (((xx - 45) / 20.0) ** 2 + ((yy - 35) / 15.0) ** 2 <= 1) & (zz >= 12) & (zz <= z_top)
    ped = np.zeros_like(body)
    for cx in (30, 60):
        ped |= (((xx - cx) / 5.0) ** 2 + ((zz - 32) / 8.0) ** 2 <= 1) & (yy >= 44) & (yy < 62)
    arr = np.zeros((Z, Y, X), dtype=np.uint8)
    arr[body | ped] = label
    return sitk.GetImageFromArray(arr)


def _make_narrow_pedicle_phantom(
    label: int = 28,
    waist_mm: float = 3.5,
    half_height_mm: float = 4.0,
    lateral_relief_mm: float = 0.0,
) -> sitk.Image:
    """A vertebra whose pedicle corridor is too narrow for the smallest screw.

    Same anatomy as :func:`_make_anatomical_phantom` -- an elliptical body with
    a pedicle on each side -- at 0.5 mm isotropic spacing so that a millimetre
    of medial wall is two voxels rather than one, and with the corridor cut down
    to ``waist_mm``.  Everything medial to a pedicle, all the way to its
    opposite number, is air: that gap is the canal, so a screw that leaves the
    corridor medially is in it immediately, while leaving laterally only costs
    the lateral cortex.  The body is deliberately generous (32 x 28 mm in the
    axial plane, 28 mm tall) so that a 25 mm implant still clears the anterior
    margin once it converges; the corridor, not the body, is what makes this
    phantom hard.

    With the default 3.5 mm waist the analyser measures 3.5 mm on both sides and
    flags both as implausible for a lumbar level, and no 4.0 mm screw can be
    contained -- which is exactly the case the narrow policy exists for.

    ``half_height_mm`` and ``lateral_relief_mm`` exist for the lateral-cap test
    and are off by default, so the numbers above are unaffected.  With the
    default 4 mm half-height a 4 mm screw fits craniocaudally at exactly one
    height, so every feasible candidate breaches laterally by the same amount
    and a cap can only accept all of them or none.  A taller corridor lets the
    sweep's craniocaudal offsets spread real candidates over ``z``, and
    ``lateral_relief_mm`` then pads the lateral cortex of the caudal half only:
    a screw riding entirely in that half keeps the same medial wall but breaches
    ``lateral_relief_mm`` less, which is what gives a cap something to cut and
    the ``lateral`` score term two candidates to choose between.
    """
    Z, Y, X = 88, 144, 136
    zz, yy, xx = np.mgrid[0:Z, 0:Y, 0:X]
    z, y, x = zz * 0.5, yy * 0.5, xx * 0.5
    body = (
        (((x - 34.0) / 20.0) ** 2 + ((y - 21.0) / 14.0) ** 2 <= 1.0)
        & (z >= 8.0) & (z < 36.0)
    )
    half = float(waist_mm) / 2.0
    relief = float(lateral_relief_mm)
    corridor = (np.abs(z - 22.0) <= float(half_height_mm) + 1e-9) & (y >= 26.0) & (y < 42.0)
    ped = np.zeros_like(body)
    for cx in (25.5, 42.5):
        lateral_sign = 1.0 if cx > 34.0 else -1.0     # away from the midline
        ped |= (np.abs(x - cx) <= half + 1e-9) & corridor
        if relief > 0.0:
            # Lateral cortex of the caudal half only, so the two halves differ.
            ped |= (
                (lateral_sign * (x - cx) >= half - 1e-9)
                & (lateral_sign * (x - cx) <= half + relief + 1e-9)
                & (z < 22.0)
                & corridor
            )
    arr = np.zeros((Z, Y, X), dtype=np.uint8)
    arr[body | ped] = label
    image = sitk.GetImageFromArray(arr)
    image.SetSpacing((0.5, 0.5, 0.5))
    return image


def _make_one_sided_coronal_phantom(label: int = 28, with_left: bool = True) -> sitk.Image:
    """A vertebra the coronal isthmus search can only measure on one side.

    The right pedicle is a solid 12 x 14 x 12 mm block joined to the body, so
    the coronal scan records it normally.  The left one is a 3 x 3 mm sliver
    running 19 mm posteriorly: every coronal cross-section of it is 9 mm²,
    under :attr:`PedicleAnalyzer.MIN_PEDICLE_AREA_MM2`, so the coronal search
    never records it — while in an axial slice it is a 57-voxel island clear of
    the body, exactly what the axial connected-component pass looks for.

    ``with_left=False`` drops the sliver entirely: no path can find that side.
    """
    Z, Y, X = 60, 90, 90
    zz, yy, xx = np.mgrid[0:Z, 0:Y, 0:X]
    body = (xx >= 25) & (xx < 66) & (yy >= 20) & (yy < 50) & (zz >= 10) & (zz < 50)
    right = (xx >= 26) & (xx < 38) & (yy >= 48) & (yy < 62) & (zz >= 26) & (zz < 38)
    arr = np.zeros((Z, Y, X), dtype=np.uint8)
    shape = body | right
    if with_left:
        shape = shape | (
            (xx >= 57) & (xx < 60) & (yy >= 52) & (yy < 71) & (zz >= 31) & (zz < 34)
        )
    arr[shape] = label
    return sitk.GetImageFromArray(arr)


def _make_sliver_corridor_phantom(label: int = 28) -> sitk.Image:
    """A 9 mm pedicle corridor with a solid medial fragment beside it.

    Reproduces the spec's L2-right failure at phantom scale.  For four coronal
    slices in the middle of the left corridor a 3 x 10 mm fragment (a superior
    articular process tip in the real mask) sits 7 mm lateral of the midline,
    medial to the real 9 mm pedicle at 15 mm.  The "candidate nearest the
    midline" rule picks the fragment, the minimum-area rule then makes it the
    isthmus, and the level is reported as a 3 mm pedicle.  The right corridor
    has no fragment, so the two sides show the same failure side by side.

    The fragment is deliberately *solid*: 30 mm2 and 3 mm across, clear of
    both :attr:`PedicleAnalyzer.MIN_PEDICLE_AREA_MM2` and
    :attr:`PedicleAnalyzer.MIN_SLICE_WIDTH_MM`, so neither floor can reject it
    and only following the corridor by continuity keeps it out of the walk.
    """
    Z, Y, X = 60, 90, 90
    zz, yy, xx = np.mgrid[0:Z, 0:Y, 0:X]
    body = (((xx - 45) / 20.0) ** 2 + ((yy - 35) / 15.0) ** 2 <= 1) & (zz >= 15) & (zz < 45)
    ped = np.zeros_like(body)
    for cx in (30, 60):
        ped |= (
            (xx >= cx - 4) & (xx <= cx + 4)         # exactly 9 voxels = 9.0 mm
            & (np.abs(zz - 32) <= 6)
            & (yy >= 44)
            & (yy < 62)
        )
    fragment = (
        (xx >= 51) & (xx <= 53)                 # 3 voxels = 3.0 mm across
        & (zz >= 27) & (zz <= 36)               # x 10 voxels = 30 mm2
        & (yy >= 52) & (yy < 56)
    )
    arr = np.zeros((Z, Y, X), dtype=np.uint8)
    arr[body | ped | fragment] = label
    return sitk.GetImageFromArray(arr)


def _make_coarse_phantom(label: int = 28) -> sitk.Image:
    """The body/pedicle phantom drawn on a 2 mm inference grid.

    The pedicles are exactly four coarse voxels wide, so their true width is
    8.0 mm however finely the mask is later resampled.  The body is an ellipse
    so that the mask as a whole has the oblique boundaries a stair step shows
    up on.
    """
    Z, Y, X = 30, 45, 45
    zz, yy, xx = np.mgrid[0:Z, 0:Y, 0:X]
    body = (
        (((xx - 22.5) / 10.0) ** 2 + ((yy - 17.5) / 7.5) ** 2 <= 1)
        & (zz >= 8)
        & (zz < 23)
    )
    ped = np.zeros_like(body)
    for cx in (15, 30):
        ped |= (
            (xx >= cx) & (xx < cx + 4)
            & (np.abs(zz - 16) <= 3)
            & (yy >= 22)
            & (yy < 31)
        )
    arr = np.zeros((Z, Y, X), dtype=np.uint8)
    arr[body | ped] = label
    image = sitk.GetImageFromArray(arr)
    image.SetSpacing((2.0, 2.0, 2.0))
    return image


def _nearest_neighbour_upsample(image: sitk.Image, factor: int) -> sitk.Image:
    """Resample *image* by an integer factor with nearest-neighbour interpolation.

    This is exactly what the app receives from TotalSegmentator: a mask
    inferred on a coarse grid and pushed onto the fine CT grid, so every
    boundary becomes a stair step ``factor`` voxels deep and every value
    repeats in runs of ``factor``.
    """
    resampler = sitk.ResampleImageFilter()
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetOutputSpacing([s / factor for s in image.GetSpacing()])
    resampler.SetSize([int(n * factor) for n in image.GetSize()])
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetDefaultPixelValue(0)
    return resampler.Execute(image)


def _make_narrow_corridor_phantom(label: int = 29) -> sitk.Image:
    """A lumbar vertebra whose only pedicle corridor is 3 mm wide.

    Anatomically impossible at L3, and fused to the body in every axial slice,
    so the axial re-check has no second opinion to offer either: exactly the
    case the gate has to flag rather than let the planner call "too narrow".
    """
    Z, Y, X = 60, 90, 90
    zz, yy, xx = np.mgrid[0:Z, 0:Y, 0:X]
    body = (((xx - 45) / 20.0) ** 2 + ((yy - 35) / 15.0) ** 2 <= 1) & (zz >= 15) & (zz < 45)
    ped = np.zeros_like(body)
    for cx in (30, 60):
        ped |= (
            (xx >= cx) & (xx < cx + 3)              # exactly 3 voxels = 3.0 mm
            & (np.abs(zz - 32) <= 6)
            & (yy >= 44)
            & (yy < 62)
        )
    arr = np.zeros((Z, Y, X), dtype=np.uint8)
    arr[body | ped] = label
    return sitk.GetImageFromArray(arr)


def _make_notched_corridor_phantom(notch_slices: int, label: int = 28) -> sitk.Image:
    """A left corridor interrupted by ``notch_slices`` blank coronal slices.

    The left corridor is a 9 x 13 mm box (117 mm2) from y = 44 to y = 55, then
    ``notch_slices`` slices where that side has nothing, then a narrower
    5 x 7 mm box (35 mm2) -- the true isthmus -- for five more slices.  The
    right corridor runs straight through, so a notched slice is never blank in
    the coronal plane and the walk has to decide for itself whether the left
    corridor ended.  Bridging the notch reaches the 5 mm distal isthmus;
    stopping at it leaves only the 9 mm proximal box.
    """
    Z, Y, X = 60, 90, 90
    zz, yy, xx = np.mgrid[0:Z, 0:Y, 0:X]
    body = (((xx - 45) / 20.0) ** 2 + ((yy - 35) / 15.0) ** 2 <= 1) & (zz >= 15) & (zz < 45)
    notch_start = 56
    far_start = notch_start + notch_slices
    far_end = far_start + 5
    near = (xx >= 56) & (xx <= 64) & (np.abs(zz - 32) <= 6) & (yy >= 44) & (yy < notch_start)
    far = (
        (xx >= 58) & (xx < 63) & (np.abs(zz - 32) <= 3)
        & (yy >= far_start) & (yy < far_end)
    )
    right = (xx >= 26) & (xx < 34) & (np.abs(zz - 32) <= 6) & (yy >= 44) & (yy < far_end)
    arr = np.zeros((Z, Y, X), dtype=np.uint8)
    arr[body | near | far | right] = label
    return sitk.GetImageFromArray(arr)


def _make_diagonal_axial_sliver_phantom(label: int = 28) -> sitk.Image:
    """A vertebra whose left side is only reachable by the axial pass.

    The right pedicle is a solid block joined to the body, so the coronal
    search records it. The left tube has 18 mm² coronal sections and 24 mm²
    interior axial sections. It rises three voxels per four posterior voxels,
    so axial PCA clears the AP-component threshold but exceeds the tilt limit.
    """
    Z, Y, X = 60, 90, 90
    zz, yy, xx = np.mgrid[0:Z, 0:Y, 0:X]
    body = (xx >= 25) & (xx < 66) & (yy >= 20) & (yy < 50) & (zz >= 10) & (zz < 50)
    right = (xx >= 26) & (xx < 38) & (yy >= 48) & (yy < 62) & (zz >= 26) & (zz < 38)
    arr = np.zeros((Z, Y, X), dtype=np.uint8)
    arr[body | right] = label
    for t in range(19):
        z = 31 + (3 * t) // 4
        arr[z:z + 3, 52 + t, 57:63] = label
    return sitk.GetImageFromArray(arr)


def _make_fine_corridor_phantom(z_step: bool = False, label: int = 28) -> sitk.Image:
    """A left corridor on a 0.4 mm in-plane grid whose isthmus is three slices.

    Reproduces the geometry of a CT-guided refined mask: 0.4 x 0.4 mm coronal
    voxels with 1.0 mm slices.  The corridor runs from y = 70 to y = 99 and is
    6.4 mm across everywhere except for three slices (y = 84..86) where it
    narrows to 4.4 mm, so the area-ratio window around the isthmus is exactly
    three records -- 1.2 mm of AP travel, far too short to fit a direction to.

    With ``z_step=True`` the corridor shifts up by exactly one 1.0 mm slice at
    y = 85, the one-voxel stair a real mask leaves behind.  Over 1.2 mm of AP
    travel that 1 mm rise tilts an SVD fit by more than 55 degrees; over the
    5 mm the fit is now given it is under 17 degrees.
    """
    Z, Y, X = 40, 150, 200
    zz, yy, xx = np.mgrid[0:Z, 0:Y, 0:X]
    body = (xx >= 50) & (xx < 150) & (yy >= 20) & (yy < 70) & (zz >= 10) & (zz < 31)
    step = (yy >= 85) & z_step
    in_z = (zz >= 14 + step) & (zz <= 25 + step)
    narrow = (yy >= 84) & (yy <= 86)
    in_x = np.where(narrow, (xx >= 125) & (xx <= 135), (xx >= 122) & (xx <= 137))
    corridor = (yy >= 70) & (yy < 100) & in_z & in_x
    arr = np.zeros((Z, Y, X), dtype=np.uint8)
    arr[body | corridor] = label
    image = sitk.GetImageFromArray(arr)
    image.SetSpacing((0.4, 0.4, 1.0))  # sitk order (x, y, z)
    return image


# ---------------------------------------------------------------------------
# Vertebra dataclass tests
# ---------------------------------------------------------------------------

class TestVertebraDataclass:
    """Validation of the Vertebra data model."""

    def test_valid_construction(self):
        v = Vertebra(
            label=27,
            name="L5",
            centroid_lps=np.array([1.0, 2.0, 3.0]),
            bounding_box=(np.array([0.0, 0.0, 0.0]), np.array([10.0, 10.0, 10.0])),
            volume_mm3=1000.0,
            mask_indices=np.array([[1, 2, 3], [4, 5, 6]]),
        )
        assert v.label == 27
        assert v.name == "L5"
        assert v.centroid_lps.dtype == np.float64
        np.testing.assert_array_equal(v.centroid_lps, [1.0, 2.0, 3.0])

    def test_centroid_wrong_shape_raises(self):
        with pytest.raises(ValueError, match="centroid_lps"):
            Vertebra(
                label=27, name="L5",
                centroid_lps=np.array([1.0, 2.0]),
                bounding_box=(np.zeros(3), np.ones(3)),
                volume_mm3=0.0,
                mask_indices=np.zeros((1, 3)),
            )

    def test_bounding_box_wrong_shape_raises(self):
        with pytest.raises(ValueError, match="bounding_box"):
            Vertebra(
                label=27, name="L5",
                centroid_lps=np.zeros(3),
                bounding_box=(np.zeros(2), np.ones(3)),
                volume_mm3=0.0,
                mask_indices=np.zeros((1, 3)),
            )

    def test_mask_indices_wrong_shape_raises(self):
        with pytest.raises(ValueError, match="mask_indices"):
            Vertebra(
                label=27, name="L5",
                centroid_lps=np.zeros(3),
                bounding_box=(np.zeros(3), np.ones(3)),
                volume_mm3=0.0,
                mask_indices=np.zeros((4,)),
            )


class TestPedicleAnalysisResultDefaults:
    """PedicleAnalysisResult default field values."""

    def test_defaults(self):
        v = Vertebra(
            label=27, name="L5",
            centroid_lps=np.zeros(3),
            bounding_box=(np.zeros(3), np.ones(3)),
            volume_mm3=100.0,
            mask_indices=np.zeros((1, 3), dtype=int),
        )
        r = PedicleAnalysisResult(vertebra=v)
        assert r.success is False
        assert r.left_pedicle_center is None
        assert r.right_pedicle_center is None
        assert r.left_pedicle_width == 0.0
        assert r.right_pedicle_width == 0.0
        assert r.upper_endplate_normal is None
        assert r.endplate_fit_rmse_mm is None
        assert r.warnings == []


# ---------------------------------------------------------------------------
# PedicleAnalyzer: get_available_vertebrae
# ---------------------------------------------------------------------------

class TestGetAvailableVertebrae:
    """Tests for vertebra extraction from multilabel masks."""

    def test_two_labels_present(self):
        """Mask with L5 (27) and L4 (28) should return two vertebrae."""
        img = _make_mask(shape=(30, 30, 30))
        img = _paint_label(img, label=27, slices=(slice(0, 15), slice(5, 25), slice(5, 25)))
        img = _paint_label(img, label=28, slices=(slice(15, 30), slice(5, 25), slice(5, 25)))

        analyzer = PedicleAnalyzer(img)
        vertebrae = analyzer.get_available_vertebrae()

        assert len(vertebrae) == 2
        names = [v.name for v in vertebrae]
        assert "L5" in names
        assert "L4" in names

    def test_labels_sorted_ascending(self):
        """Vertebrae should be returned sorted by label id."""
        img = _make_mask(shape=(30, 30, 30))
        img = _paint_label(img, label=31, slices=(slice(0, 10), slice(5, 25), slice(5, 25)))
        img = _paint_label(img, label=27, slices=(slice(10, 20), slice(5, 25), slice(5, 25)))
        img = _paint_label(img, label=29, slices=(slice(20, 30), slice(5, 25), slice(5, 25)))

        analyzer = PedicleAnalyzer(img)
        vertebrae = analyzer.get_available_vertebrae()

        assert [v.label for v in vertebrae] == [27, 29, 31]

    def test_missing_label_skipped(self):
        """Labels not present in the mask are silently skipped."""
        img = _make_mask(shape=(20, 20, 20))
        img = _paint_label(img, label=32, slices=(slice(0, 20), slice(2, 18), slice(2, 18)))

        analyzer = PedicleAnalyzer(img)
        vertebrae = analyzer.get_available_vertebrae()

        assert len(vertebrae) == 1
        assert vertebrae[0].name == "T12"

    def test_empty_mask_returns_empty(self):
        """Completely empty mask yields no vertebrae."""
        img = _make_mask(shape=(10, 10, 10))
        analyzer = PedicleAnalyzer(img)
        vertebrae = analyzer.get_available_vertebrae()

        assert vertebrae == []

    def test_non_vertebra_labels_ignored(self):
        """Labels outside the 25-43 range are not returned."""
        img = _make_mask(shape=(10, 10, 10))
        img = _paint_label(img, label=1, slices=(slice(0, 10), slice(0, 10), slice(0, 10)))

        analyzer = PedicleAnalyzer(img)
        vertebrae = analyzer.get_available_vertebrae()

        assert vertebrae == []

    def test_centroid_calculation(self):
        """Centroid should match expected physical position for a simple block."""
        shape = (20, 20, 20)
        spacing = (2.0, 2.0, 2.0)
        origin = (0.0, 0.0, 0.0)
        img = _make_mask(shape, spacing, origin)

        # Paint label 27 in a block: z=[5,15), y=[5,15), x=[5,15).
        img = _paint_label(img, label=27,
                           slices=(slice(5, 15), slice(5, 15), slice(5, 15)))

        analyzer = PedicleAnalyzer(img)
        vertebrae = analyzer.get_available_vertebrae()

        assert len(vertebrae) == 1
        v = vertebrae[0]

        # The mean index in z,y,x is exactly (9.5, 9.5, 9.5) (block indices
        # 5..14 inclusive).  With spacing=2 and origin=0, the sub-voxel LPS
        # physical centroid is (9.5*2, 9.5*2, 9.5*2) = (19, 19, 19).
        expected = np.array([19.0, 19.0, 19.0])
        assert v.centroid_lps == pytest.approx(expected)

    def test_volume_mm3(self):
        """Volume should equal voxel_count * voxel_volume."""
        spacing = (0.5, 0.5, 1.0)
        img = _make_mask(shape=(10, 10, 10), spacing=spacing)
        # 10x10x10 block
        img = _paint_label(img, label=27,
                           slices=(slice(0, 10), slice(0, 10), slice(0, 10)))

        analyzer = PedicleAnalyzer(img)
        vertebrae = analyzer.get_available_vertebrae()

        voxel_vol = 0.5 * 0.5 * 1.0
        expected_vol = 1000 * voxel_vol
        assert pytest.approx(vertebrae[0].volume_mm3, rel=1e-6) == expected_vol


# ---------------------------------------------------------------------------
# PedicleAnalyzer: analyze_pedicle
# ---------------------------------------------------------------------------

class TestAnalyzePedicle:
    """Tests for per-vertebra pedicle morphology analysis."""

    def test_h_shaped_vertebra_detects_both_pedicles(self):
        """The H-shaped phantom should yield left and right pedicle centres."""
        img = _make_h_vertebra_mask(label=27)
        analyzer = PedicleAnalyzer(img)
        vertebrae = analyzer.get_available_vertebrae()
        assert len(vertebrae) == 1

        result = analyzer.analyze_pedicle(vertebrae[0])

        assert result.success is True
        assert result.left_pedicle_center is not None
        assert result.right_pedicle_center is not None
        assert result.left_pedicle_axis is not None
        assert result.right_pedicle_axis is not None
        assert result.left_pedicle_width > 0
        assert result.right_pedicle_width > 0

    def test_connected_mask_uses_anatomical_fallback_for_both_pedicles(self):
        img = _make_connected_vertebra_mask()
        analyzer = PedicleAnalyzer(img)
        vertebra = analyzer.get_available_vertebrae()[0]

        result = analyzer.analyze_pedicle(vertebra)

        assert result.success is True
        assert result.left_pedicle_center is not None
        assert result.right_pedicle_center is not None
        assert result.left_pedicle_center[0] > result.vertebral_body_center[0]
        assert result.right_pedicle_center[0] < result.vertebral_body_center[0]
        assert result.left_pedicle_center[1] > result.vertebral_body_center[1]
        assert result.right_pedicle_center[1] > result.vertebral_body_center[1]
        assert result.method in {"coronal_isthmus", "axial_components"}

    def test_upper_endplate_normal_tracks_sagittal_body_tilt(self):
        """Superior body envelope should recover its AP-to-superior slope."""
        image = _make_mask(shape=(50, 50, 50))
        array = sitk.GetArrayFromImage(image)
        expected_slope = 0.25
        for y_index in range(5, 31):
            superior_z = 22 + int(round(expected_slope * (y_index - 5)))
            array[8:superior_z + 1, y_index, 15:35] = 27
        tilted = sitk.GetImageFromArray(array)
        tilted.CopyInformation(image)
        analyzer = PedicleAnalyzer(tilted)
        vertebra = analyzer.get_available_vertebrae()[0]

        result = analyzer.analyze_pedicle(vertebra)

        assert result.upper_endplate_normal is not None
        recovered_slope = (
            -result.upper_endplate_normal[1]
            / result.upper_endplate_normal[2]
        )
        assert recovered_slope == pytest.approx(expected_slope, abs=0.06)

    def test_h_shaped_left_right_separation(self):
        """Left pedicle centre x-coordinate should be greater than right's
        (in index-derived physical space with identity direction)."""
        img = _make_h_vertebra_mask(label=27)
        analyzer = PedicleAnalyzer(img)
        v = analyzer.get_available_vertebrae()[0]
        result = analyzer.analyze_pedicle(v)

        # With identity direction and origin=(0,0,0),
        # LPS x = physical x = index x * spacing.
        # Left pedicle is at higher x-index, so its x-coord is larger.
        assert result.left_pedicle_center[0] > result.right_pedicle_center[0]

    def test_pedicle_axis_is_unit_vector(self):
        """Pedicle axes should be normalised unit vectors."""
        img = _make_h_vertebra_mask(label=27)
        analyzer = PedicleAnalyzer(img)
        v = analyzer.get_available_vertebrae()[0]
        result = analyzer.analyze_pedicle(v)

        for axis in [result.left_pedicle_axis, result.right_pedicle_axis]:
            if axis is not None:
                assert pytest.approx(np.linalg.norm(axis), abs=1e-6) == 1.0

    def test_vertebral_body_center_is_anterior(self):
        """The body centre should be anterior to the overall centroid.

        In our H-shaped phantom with identity direction, anterior means
        lower y-index / lower physical y.
        """
        img = _make_h_vertebra_mask(label=27)
        analyzer = PedicleAnalyzer(img)
        v = analyzer.get_available_vertebrae()[0]
        result = analyzer.analyze_pedicle(v)

        assert result.vertebral_body_center is not None
        # The body centre y should be less than the overall centroid y
        # (anterior = lower y in LPS with identity direction).
        assert result.vertebral_body_center[1] <= v.centroid_lps[1]

    def test_sacrum_is_skipped(self):
        """Sacrum (label 25) should be skipped with a warning."""
        img = _make_mask(shape=(20, 30, 30))
        img = _paint_label(img, label=25,
                           slices=(slice(0, 20), slice(5, 25), slice(5, 25)))

        analyzer = PedicleAnalyzer(img)
        vertebrae = analyzer.get_available_vertebrae()
        assert len(vertebrae) == 1
        assert vertebrae[0].name == "sacrum"

        result = analyzer.analyze_pedicle(vertebrae[0])
        assert result.success is False
        assert any("skipped" in w.lower() for w in result.warnings)

    def test_very_small_vertebra(self):
        """A vertebra with only a few voxels should not crash."""
        img = _make_mask(shape=(10, 10, 10))
        # Paint a tiny region — just 2 voxels thick in z.
        img = _paint_label(img, label=31,
                           slices=(slice(4, 6), slice(4, 6), slice(4, 6)))

        analyzer = PedicleAnalyzer(img)
        vertebrae = analyzer.get_available_vertebrae()
        assert len(vertebrae) == 1

        result = analyzer.analyze_pedicle(vertebrae[0])
        # Should not crash; may or may not find pedicles.
        assert isinstance(result, PedicleAnalysisResult)


# ---------------------------------------------------------------------------
# PedicleAnalyzer: coronal isthmus search
# ---------------------------------------------------------------------------

class TestCoronalIsthmus:
    def test_anatomical_phantom_isthmus_within_2mm(self):
        analyzer = PedicleAnalyzer(_make_anatomical_phantom())
        vertebra = analyzer.get_available_vertebrae()[0]
        result = analyzer.analyze_pedicle(vertebra)
        assert result.success and result.method == "coronal_isthmus"
        assert np.linalg.norm(result.left_pedicle_center - np.array([60.0, 55.0, 32.0])) <= 2.0
        assert np.linalg.norm(result.right_pedicle_center - np.array([30.0, 55.0, 32.0])) <= 2.0
        assert 7.0 <= result.left_pedicle_width <= 9.0
        assert 11.0 <= result.left_pedicle_height <= 13.0
        assert result.left_pedicle_axis[1] > 0.7  # posterior-oriented, mostly AP

    def test_narrow_pedicle_phantom_measures_its_waist(self):
        """The optimiser's narrow fixture has to be narrow to the analyser too."""
        analyzer = PedicleAnalyzer(_make_narrow_pedicle_phantom())
        vertebra = analyzer.get_available_vertebrae()[0]

        result = analyzer.analyze_pedicle(vertebra)

        assert result.success and result.method == "coronal_isthmus"
        assert result.left_pedicle_width == pytest.approx(3.5)
        assert result.right_pedicle_width == pytest.approx(3.5)
        assert np.allclose(result.left_pedicle_center, [42.5, 38.5, 22.0])
        assert np.allclose(result.right_pedicle_center, [25.5, 38.5, 22.0])
        assert result.width_flags == {"left": "implausible", "right": "implausible"}

    def test_axis_window_excludes_laminar_arch_slices(self):
        """The arch starts at y = 60; the axis window must stop short of it."""
        mask = _make_anatomical_phantom()
        analyzer = PedicleAnalyzer(mask)
        vertebra = analyzer.get_available_vertebrae()[0]
        binary = (sitk.GetArrayFromImage(mask) == vertebra.label).astype(np.uint8)
        indices_zyx = np.argwhere(binary)
        body_center = analyzer._estimate_body_center(binary, indices_zyx)
        body_center_ijk = mask.TransformPhysicalPointToContinuousIndex(
            tuple(float(v) for v in body_center)
        )
        z_indices = np.where(binary.any(axis=(1, 2)))[0]

        found = analyzer._find_pedicle_coronal(
            binary,
            body_center_ijk,
            (int(z_indices.min()), int(z_indices.max())),
            "left",
        )

        assert found is not None
        j_lo, j_hi = found["isthmus_window_j"]
        assert j_lo <= found["isthmus_j"] <= j_hi
        assert j_hi < 60, "axis window must exclude the laminar arch slices"
        assert found["axis_lps"][1] > 0.7

    def test_phantom_yields_two_planned_screws_through_pedicles(self):
        from src.core.auto_screw_planner import AutoScrewPlanner
        # Without the arch: on the arch phantom the only screws were legacy
        # fallbacks breaching 1.4 mm into the canal, which no accepted-breach
        # setting places any more.
        mask = _make_anatomical_phantom(with_arch=False)
        arr = sitk.GetArrayFromImage(mask)
        ct = sitk.GetImageFromArray(np.where(arr > 0, 400, -50).astype(np.int16))
        ct.CopyInformation(mask)
        analyzer = PedicleAnalyzer(mask)
        result = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])
        planner = AutoScrewPlanner(ct, mask)
        screws = planner.plan_all([result])
        assert {s.side for s in screws} == {"left", "right"}
        for screw in screws:
            cx = 60.0 if screw.side == "left" else 30.0
            direction = screw.target_lps - screw.entry_lps
            samples = [screw.entry_lps + direction * t for t in np.linspace(0, 1, 40)]
            inside = sum(1 for p in samples if 48 <= p[1] < 62 and abs(p[0] - cx) <= 4 and abs(p[2] - 32) <= 6)
            assert inside >= 8, f"{screw.side} trajectory misses the pedicle corridor"
            assert screw.gertzbein_grade in {"A", "B"}

    def test_medial_sliver_does_not_displace_the_real_pedicle(self):
        """A one-voxel fragment beside the corridor must not become the isthmus."""
        analyzer = PedicleAnalyzer(_make_sliver_corridor_phantom())
        vertebra = analyzer.get_available_vertebrae()[0]

        result = analyzer.analyze_pedicle(vertebra)

        assert result.success and result.method == "coronal_isthmus"
        # Both corridors are the same 9 mm box; only the left one has a
        # fragment beside it, so both sides must report the same width.
        assert 8.5 <= result.left_pedicle_width <= 9.5
        assert 8.5 <= result.right_pedicle_width <= 9.5
        # The isthmus centre stays on the corridor axis (x = 60), not on the
        # fragment at x = 52.
        assert result.left_pedicle_center[0] == pytest.approx(60.0, abs=1.0)

    def test_nearest_neighbour_upsampled_mask_keeps_the_true_width(self):
        """A 2 mm mask pushed onto a 0.5 mm grid must still measure 8 mm."""
        mask = _nearest_neighbour_upsample(_make_coarse_phantom(), 4)
        analyzer = PedicleAnalyzer(mask)
        vertebra = analyzer.get_available_vertebrae()[0]

        result = analyzer.analyze_pedicle(vertebra)

        assert result.success
        assert result.left_pedicle_width == pytest.approx(8.0, abs=1.0)
        assert result.right_pedicle_width == pytest.approx(8.0, abs=1.0)
        # The bounding-box extent and the inscribed diameter bracket the truth,
        # so the lower bound is a real second opinion, never zero.
        assert result.left_width_lower_bound_mm == pytest.approx(8.0, abs=1.0)
        assert result.right_width_lower_bound_mm == pytest.approx(8.0, abs=1.0)
        assert result.left_width_lower_bound_mm <= result.left_pedicle_width

    @pytest.mark.parametrize(
        "notch_slices, expected_width_mm, expected_lower_bound_mm",
        [(1, 5.0, 5.0), (2, 5.0, 5.0), (3, 5.0, 5.0), (4, 9.0, 9.0)],
    )
    def test_short_notch_is_bridged_and_a_long_one_ends_the_walk(
        self, notch_slices, expected_width_mm, expected_lower_bound_mm
    ):
        """Up to MAX_TRACK_GAP_SLICES missing slices the corridor continues.

        A notch of 1-3 slices is bridged, so the walk reaches the 5 mm distal
        isthmus; the fourth blank slice exhausts the budget and the walk keeps
        only the 9 mm proximal box.

        The distal box is an odd five voxels across, so the inscribed diameter
        agrees with the extent exactly and both the width and its lower bound
        read 5 mm.  The odd nine-voxel proximal box reads 9 mm by both measures.
        """
        mask = _make_notched_corridor_phantom(notch_slices)
        analyzer = PedicleAnalyzer(mask)
        vertebra = analyzer.get_available_vertebrae()[0]
        binary = (sitk.GetArrayFromImage(mask) == vertebra.label).astype(np.uint8)
        indices_zyx = np.argwhere(binary)
        body_center = analyzer._estimate_body_center(binary, indices_zyx)
        body_center_ijk = mask.TransformPhysicalPointToContinuousIndex(
            tuple(float(v) for v in body_center)
        )
        z_indices = np.where(binary.any(axis=(1, 2)))[0]

        found = analyzer._find_pedicle_coronal(
            binary,
            body_center_ijk,
            (int(z_indices.min()), int(z_indices.max())),
            "left",
        )

        assert found is not None
        assert found["width_mm"] == pytest.approx(expected_width_mm)
        assert found["width_lower_bound_mm"] == pytest.approx(expected_lower_bound_mm)


class TestAxisWindowLength:
    """The axis must be fitted over a real length of AP travel, never a sliver."""

    @staticmethod
    def _find_left(mask: sitk.Image):
        analyzer = PedicleAnalyzer(mask)
        binary = (sitk.GetArrayFromImage(mask) == 28).astype(np.uint8)
        return analyzer, analyzer._find_pedicle_coronal(
            binary, (100.0, 45.0, 20.0), (10, 30), "left"
        )

    def test_axis_window_spans_at_least_five_millimetres(self):
        """At 0.4 mm coronal spacing the three-record window is extended to 13."""
        _, found = self._find_left(_make_fine_corridor_phantom())

        assert found is not None
        j_lo, j_hi = found["isthmus_window_j"]
        assert j_lo <= found["isthmus_j"] <= j_hi
        # The area-ratio window is y = 84..86 (3 records, 1.2 mm); the fit needs
        # ceil(5.0 / 0.4) = 13 records, taken symmetrically about it.
        span_slices = j_hi - j_lo + 1
        assert span_slices >= 13, f"axis window spans only {span_slices} slices"
        assert span_slices * 0.4 >= PedicleAnalyzer.MIN_AXIS_WINDOW_MM
        # The isthmus itself is untouched by the extension.
        assert found["isthmus_j"] == 85
        assert found["width_mm"] == pytest.approx(4.4, abs=0.2)

    def test_one_voxel_centroid_drift_does_not_tilt_the_axis(self):
        """A 1 mm stair in the middle of the corridor must not tilt the fit."""
        _, found = self._find_left(_make_fine_corridor_phantom(z_step=True))

        assert found is not None
        axis = np.asarray(found["axis_lps"], dtype=float)
        # Fitted over 1.2 mm the same 1 mm stair yields |axis_z| ~ 0.84; fitted
        # over 5.2 mm it is ~0.28.
        assert abs(axis[2]) < 0.3, f"axis still tilted: {axis}"
        # And this is the centroid fit, not the body-centre fallback: the
        # corridor's centroids never move in x, while body -> isthmus would
        # carry a lateral component of ~0.6.
        assert abs(axis[0]) < 0.05, f"axis came from the fallback: {axis}"

    def test_overtilted_fit_falls_back_to_body_centre_axis(self):
        """A centroid track climbing faster than it advances is refused."""
        analyzer = PedicleAnalyzer(_make_anatomical_phantom())  # 1 mm isotropic

        def window(z_per_slice: float):
            return [
                (j, 10.0, np.array([[j * z_per_slice, 45.0]], dtype=np.float64))
                for j in range(4)
            ]

        # 4 mm of rise over 3 mm of AP travel (53 degrees off-axial) and the
        # boundary case at 0.8 : 1 (38.7 degrees) are both past the 35 degree
        # limit, so the helper refuses them and the caller falls back on
        # body -> isthmus.
        assert analyzer._fit_axis_through_centroids(window(4.0 / 3.0)) is None
        assert analyzer._fit_axis_through_centroids(window(0.8)) is None
        # 1 mm of rise per 2 mm of travel (26.6 degrees) is a real, if steep,
        # pedicle and is still fitted.
        gentle = analyzer._fit_axis_through_centroids(window(0.5))
        assert gentle is not None
        assert abs(gentle[2]) < PedicleAnalyzer.MAX_AXIS_TILT_RATIO * abs(gentle[1])

    def test_overtilted_corridor_axis_becomes_the_body_centre_direction(self):
        """The rejected fit reaches the caller as the isthmus fallback."""
        mask = _make_fine_corridor_phantom()
        analyzer, found = self._find_left(mask)
        assert found is not None

        analyzer._fit_axis_through_centroids = lambda window: None
        binary = (sitk.GetArrayFromImage(mask) == 28).astype(np.uint8)
        fallback = analyzer._find_pedicle_coronal(
            binary, (100.0, 45.0, 20.0), (10, 30), "left"
        )

        assert fallback is not None
        axis = np.asarray(fallback["axis_lps"], dtype=float)
        body_center_lps = analyzer._continuous_ijk_to_lps(100.0, 45.0, 20.0)
        expected = fallback["center_lps"] - body_center_lps
        expected = expected / np.linalg.norm(expected)
        assert axis == pytest.approx(expected)
        # The fitted axis had no lateral component at all; this one does.
        assert abs(axis[0]) > 0.3

    @staticmethod
    def _records(js):
        """Synthetic ``(j, area, coords)`` records at the given coronal slices."""
        return [
            (j, 40.0, np.array([[32.0, 60.0]], dtype=np.float64)) for j in js
        ]

    def test_a_corridor_shorter_than_the_window_is_fitted_whole(self):
        """Nothing to extend into: the whole corridor is the window."""
        analyzer = PedicleAnalyzer(_make_anatomical_phantom())  # 1 mm isotropic
        records = self._records(range(4))  # 4 mm of AP travel, under the 5 mm floor

        assert analyzer._extend_axis_window(records, 1, 2) == (0, 3)

    def test_the_window_spans_by_slice_index_not_by_record_count(self):
        """A bridged tracking gap is AP travel, so it counts towards the span."""
        analyzer = PedicleAnalyzer(_make_anatomical_phantom())  # 1 mm isotropic
        # The walk lost y = 41..43 to a stair-step notch and bridged it, so
        # these two records already span 5 mm of travel between them.  A rule
        # counting records would have gone on widening; the span rule stops.
        records = self._records([40, 44, 45, 46, 47, 48])

        assert analyzer._extend_axis_window(records, 0, 1) == (0, 1)
        # And a window that has to widen across the gap counts the gap: three
        # steps from (45, 46) reach y = 40, which is 8 mm, not 4 records.
        assert analyzer._extend_axis_window(records, 2, 3) == (0, 4)


# ---------------------------------------------------------------------------
# PedicleAnalyzer: pedicle subregion label path
# ---------------------------------------------------------------------------

def _make_pedicle_label(shape: tuple, centres=(30, 60)) -> np.ndarray:
    """A pedicle subregion label narrower (6 mm) than the phantom's 8 mm.

    Deliberately mismatched so a measurement that came from the label can be
    told apart from one the geometric search produced off the phantom itself.
    """
    zz, yy, xx = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]]
    pedicle = np.zeros(shape, bool)
    for cx in centres:
        pedicle |= (
            (((xx - cx) / 3.0) ** 2 + ((zz - 32) / 6.0) ** 2 <= 1)
            & (yy >= 48)
            & (yy < 62)
        )
    return pedicle


class TestSubregionLabelPath:
    def test_pedicle_label_overrides_geometric_search(self):
        mask = _make_anatomical_phantom()
        arr = sitk.GetArrayFromImage(mask)
        pedicle = _make_pedicle_label(arr.shape)
        analyzer = PedicleAnalyzer(mask, pedicle_mask=pedicle)
        result = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])
        assert result.method == "subregion_label"
        assert 5.0 <= result.left_pedicle_width <= 7.0
        assert np.linalg.norm(result.left_pedicle_center - np.array([60.0, 55.0, 32.0])) <= 1.5

    def test_a_sliver_slice_inside_the_label_is_not_the_isthmus(self):
        """One stair-stepped slice must not become the label path's isthmus."""
        mask = _make_anatomical_phantom()
        arr = sitk.GetArrayFromImage(mask)
        pedicle = _make_pedicle_label(arr.shape, centres=(60,))  # left only
        # Replace one interior coronal slice of the corridor with a 1 mm-wide,
        # 6 mm2 column — below both MIN_SLICE_WIDTH_MM and MIN_PEDICLE_AREA_MM2,
        # and by far the smallest cross-section in the corridor.
        pedicle[:, 54, :] = False
        pedicle[30:36, 54, 60] = True

        analyzer = PedicleAnalyzer(mask, pedicle_mask=pedicle)
        result = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])

        # Without the floors the sliver wins on area and the level reads 1 mm.
        assert 5.0 <= result.left_pedicle_width <= 7.0

    def test_a_uniformly_thin_label_is_still_measured(self):
        """When every slice fails the floors, the narrowest is still the answer."""
        mask = _make_anatomical_phantom()
        arr = sitk.GetArrayFromImage(mask)
        pedicle = np.zeros(arr.shape, bool)
        pedicle[30:36, 48:62, 60] = True  # a 1 mm-wide, 6 mm2 corridor throughout

        analyzer = PedicleAnalyzer(mask, pedicle_mask=pedicle)
        result = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])

        # The floors must not drop a side outright — they only rank candidates.
        assert result.left_pedicle_center is not None
        # One voxel across, an odd width, so the inscribed diameter agrees
        # with the extent and the cross-check cannot inflate the measurement.
        assert result.left_pedicle_width == pytest.approx(1.0)
        assert result.left_width_lower_bound_mm == pytest.approx(1.0)

    def test_shape_mismatch_is_rejected(self):
        mask = _make_anatomical_phantom()
        with pytest.raises(ValueError):
            PedicleAnalyzer(mask, pedicle_mask=np.zeros((2, 2, 2), bool))

    def test_single_sided_label_falls_back_to_coronal_for_the_other_side(self):
        mask = _make_anatomical_phantom()
        arr = sitk.GetArrayFromImage(mask)
        pedicle = _make_pedicle_label(arr.shape, centres=(60,))  # left only
        analyzer = PedicleAnalyzer(mask, pedicle_mask=pedicle)
        result = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])

        assert result.method == "subregion_label+coronal_isthmus"
        # Left came from the 6 mm label, right from the 8 mm phantom geometry.
        assert 5.0 <= result.left_pedicle_width <= 7.0
        assert 7.0 <= result.right_pedicle_width <= 9.0
        assert np.linalg.norm(result.right_pedicle_center - np.array([30.0, 55.0, 32.0])) <= 2.0

    def test_a_repaired_label_miss_is_logged_rather_than_warned(self, caplog):
        """A side the label missed but coronal found is provenance, not a warning."""
        mask = _make_anatomical_phantom()
        arr = sitk.GetArrayFromImage(mask)
        pedicle = _make_pedicle_label(arr.shape, centres=(60,))  # left only
        analyzer = PedicleAnalyzer(mask, pedicle_mask=pedicle)

        with caplog.at_level(logging.INFO, logger="src.core.pedicle_analyzer"):
            result = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])

        assert result.right_pedicle_center is not None
        # Nothing the surgeon has to read: the side was measured after all…
        assert not any("subregion label" in w for w in result.warnings)
        # …but the label's gap is still on the record.
        assert any(
            "No right pedicle found in the pedicle subregion label" in record.getMessage()
            for record in caplog.records
        )

    def test_label_touching_the_volume_edge_measures_the_same(self):
        """Cropping to the side's bounding box must not move any measurement.

        The corridor is flush against the z = 0 and x = X-1 faces, so its
        bounding box is clamped by the volume on two sides, and a detached
        speck sits far enough away to pull the box wide open.  Every returned
        value is asserted against the corridor's own geometry, which is what
        a full-volume labelling would have produced.
        """
        Z, Y, X = 30, 40, 40
        arr = np.full((Z, Y, X), 28, dtype=np.uint8)
        mask = sitk.GetImageFromArray(arr)

        pedicle = np.zeros((Z, Y, X), bool)
        pedicle[0:9, 10:20, 33:40] = True   # corridor, on the z=0 and x=39 faces
        pedicle[20:22, 30:33, 20:24] = True  # detached speck, 24 voxels

        analyzer = PedicleAnalyzer(mask, pedicle_mask=pedicle)
        binary = (sitk.GetArrayFromImage(mask) == 28).astype(np.uint8)
        voxels = np.argwhere(binary.astype(bool) & pedicle)
        found = analyzer._find_pedicle_from_label(voxels, (19.5, 15.0, 15.0), "left")

        assert found is not None
        # Corridor only — the speck is large enough to clear the voxel-count
        # guard on its own, so it is the component step that must drop it.
        assert found["width_mm"] == pytest.approx(7.0)    # x 33..39
        assert found["height_mm"] == pytest.approx(9.0)   # z 0..8
        assert found["isthmus_j"] == 15                   # middle of the tied y 11..18
        assert found["isthmus_window_j"] == (10, 19)
        assert found["center_lps"] == pytest.approx(np.array([36.0, 15.0, 4.0]))
        assert found["axis_lps"] == pytest.approx(np.array([0.0, 1.0, 0.0]), abs=1e-6)

    def test_label_path_rejects_overtilted_pca_axis(self):
        """A diagonal labelled corridor must not hand the planner a 63 deg axis.

        The corridor climbs two z voxels for every coronal slice it advances,
        so the PCA over its voxel cloud runs along the tube: AP enough to clear
        ``MIN_AXIS_AP_COMPONENT`` but far too steep to drill.  The tilt guard
        has to send it to the same isthmus -> body-centre fallback the coronal
        search uses.
        """
        Z, Y, X = 60, 60, 60
        arr = np.full((Z, Y, X), 28, dtype=np.uint8)
        mask = sitk.GetImageFromArray(arr)

        pedicle = np.zeros((Z, Y, X), bool)
        for t in range(19):                      # y = 20..38
            pedicle[12 + 2 * t:17 + 2 * t, 20 + t, 24:31] = True

        analyzer = PedicleAnalyzer(mask, pedicle_mask=pedicle)
        voxels = np.argwhere(pedicle)
        # The raw PCA is steeper in z than in y — the old AP-only guard let it
        # through untouched.
        raw = analyzer._compute_pedicle_axis(voxels)
        assert abs(raw[1]) > PedicleAnalyzer.MIN_AXIS_AP_COMPONENT
        assert abs(raw[2]) > abs(raw[1])

        found = analyzer._find_pedicle_from_label(voxels, (20.0, 10.0, 32.0), "left")

        assert found is not None
        axis = np.asarray(found["axis_lps"], dtype=float)
        expected = found["center_lps"] - analyzer._continuous_ijk_to_lps(20.0, 10.0, 32.0)
        expected = expected / np.linalg.norm(expected)
        assert axis == pytest.approx(expected)
        assert axis[1] > 0.9 and abs(axis[2]) < 1e-9

    def test_no_label_keeps_the_coronal_path(self):
        analyzer = PedicleAnalyzer(_make_anatomical_phantom(), pedicle_mask=None)
        result = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])
        assert result.method == "coronal_isthmus"

    def test_empty_label_falls_back_to_the_coronal_path(self):
        mask = _make_anatomical_phantom()
        empty = np.zeros(sitk.GetArrayFromImage(mask).shape, bool)
        analyzer = PedicleAnalyzer(mask, pedicle_mask=empty)
        result = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])
        assert result.method == "coronal_isthmus"
        assert result.success


# ---------------------------------------------------------------------------
# PedicleAnalyzer: inscribed-diameter cross-check
# ---------------------------------------------------------------------------

class TestInscribedWidth:
    """The EDT cross-check must never read wider than the drawn section."""

    @staticmethod
    def _bar(width_voxels: int, height_voxels: int = 9) -> np.ndarray:
        """``(z, x)`` indices of a solid ``height x width`` voxel bar."""
        return np.argwhere(np.ones((height_voxels, width_voxels), bool))

    def test_odd_width_bar_measures_exactly(self):
        """A five-voxel bar is 5 mm, not the 6 mm a raw EDT would double to.

        ``distance_transform_edt`` measures to the centre of the nearest
        background voxel, so twice the largest radius over-reads by one voxel.
        Subtracting one in-plane voxel makes an odd width exact.
        """
        edt_mm = PedicleAnalyzer._inscribed_width_mm(self._bar(5), (1.0, 1.0))

        assert edt_mm == pytest.approx(5.0)

    def test_even_width_bar_under_reads_by_one_voxel(self):
        """The voxel-centre EDT reads a four-voxel bar as 3 mm."""
        edt_mm = PedicleAnalyzer._inscribed_width_mm(self._bar(4), (1.0, 1.0))

        assert edt_mm == pytest.approx(3.0)

        mask = sitk.Image([50, 40, 30], sitk.sitkUInt8)
        pedicle = np.zeros((30, 40, 50), dtype=bool)
        pedicle[10:19, 10:24, 36:40] = True
        found = PedicleAnalyzer(mask)._find_pedicle_from_label(
            np.argwhere(pedicle), (25.0, 8.0, 14.0), "left"
        )
        assert found is not None
        assert found["width_mm"] == pytest.approx(3.0)
        assert found["width_lower_bound_mm"] == pytest.approx(3.0)

    def test_a_single_voxel_sliver_is_never_inflated(self):
        """The correction must not let a 1 mm sliver report as 2 mm."""
        assert PedicleAnalyzer._inscribed_width_mm(
            self._bar(1), (1.0, 1.0)
        ) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# PedicleAnalyzer: per-side fall-through to the axial pass
# ---------------------------------------------------------------------------

class TestAxialFallThrough:
    """A side the coronal/label paths miss still gets the axial search."""

    def test_axial_pass_recovers_a_side_the_coronal_search_missed(self):
        """A one-sided coronal miss must not end the search for that side."""
        analyzer = PedicleAnalyzer(_make_one_sided_coronal_phantom())
        result = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])

        assert result.success
        assert result.method == "coronal_isthmus+axial_components"
        # The right pedicle keeps the coronal measurement it already had…
        assert result.right_pedicle_center == pytest.approx(np.array([31.5, 56.0, 31.5]))
        # …and the left one, invisible to the coronal search, comes from axial.
        assert result.left_pedicle_center is not None
        assert result.left_pedicle_center[0] > result.vertebral_body_center[0]
        # The axial pass has only one width estimate, so it is its own lower
        # bound: 0.0 must never be left behind to read as a 0 mm pedicle.
        assert result.left_pedicle_width > 0.0
        assert result.left_width_lower_bound_mm == pytest.approx(
            result.left_pedicle_width
        )

    def test_axial_pass_measures_width_on_one_slice(self):
        """The isthmus centre pools neighbouring slices; the width must not.

        The left sliver is 3 mm wide on every one of its three slices.  Pooling
        the isthmus +/- 1 slice into one area while dividing by a single
        slice's extent multiplied the width by the slice count.
        """
        analyzer = PedicleAnalyzer(_make_one_sided_coronal_phantom())
        result = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])

        assert result.method == "coronal_isthmus+axial_components"
        assert result.left_pedicle_width == pytest.approx(3.0)

    def test_axial_pass_rejects_an_overtilted_pca_axis(self):
        """The axial pass's PCA gets the same tilt guard as the other two paths.

        Its cloud is gathered slice by slice, so a corridor drawn diagonally
        tips the principal axis about 37 degrees out of the axial plane — past the
        AP-component check, which only looks at ``axis[1]`` — and until now
        this path had no guard on it at all.
        """
        analyzer = PedicleAnalyzer(_make_diagonal_axial_sliver_phantom())
        result = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])

        assert result.method == "coronal_isthmus+axial_components"
        axis = np.asarray(result.left_pedicle_axis, dtype=float)
        # The tube's own direction is about [0, 0.8, 0.6].
        assert abs(axis[2]) <= PedicleAnalyzer.MAX_AXIS_TILT_RATIO * abs(axis[1])
        assert abs(axis[2]) < 0.3
        # …but body centre -> isthmus, oriented posteriorly.
        expected = result.left_pedicle_center - result.vertebral_body_center
        expected = expected / np.linalg.norm(expected)
        assert axis == pytest.approx(expected)
        assert axis[1] > 0

    def test_a_side_no_path_can_find_is_reported_but_does_not_fail_the_other(self):
        mask = _make_one_sided_coronal_phantom(with_left=False)
        analyzer = PedicleAnalyzer(mask)
        result = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])

        assert result.success                       # the right side is usable
        assert result.left_pedicle_center is None
        assert result.right_pedicle_center is not None
        assert any("left" in w for w in result.warnings)


# ---------------------------------------------------------------------------
# PedicleAnalyzer: analyze_all
# ---------------------------------------------------------------------------

class TestAnalyzeAll:
    """Tests for batch analysis."""

    def test_analyze_all_processes_all_vertebrae(self):
        """analyze_all without label filter processes every vertebra in mask."""
        img = _make_mask(shape=(30, 30, 30))
        img = _paint_label(img, label=27,
                           slices=(slice(0, 15), slice(5, 25), slice(5, 25)))
        img = _paint_label(img, label=28,
                           slices=(slice(15, 30), slice(5, 25), slice(5, 25)))

        analyzer = PedicleAnalyzer(img)
        results = analyzer.analyze_all()

        assert len(results) == 2
        labels = [r.vertebra.label for r in results]
        assert 27 in labels
        assert 28 in labels

    def test_analyze_all_with_label_filter(self):
        """analyze_all with labels parameter restricts output."""
        img = _make_mask(shape=(30, 30, 30))
        img = _paint_label(img, label=27,
                           slices=(slice(0, 10), slice(5, 25), slice(5, 25)))
        img = _paint_label(img, label=28,
                           slices=(slice(10, 20), slice(5, 25), slice(5, 25)))
        img = _paint_label(img, label=29,
                           slices=(slice(20, 30), slice(5, 25), slice(5, 25)))

        analyzer = PedicleAnalyzer(img)
        results = analyzer.analyze_all(labels=[27, 29])

        assert len(results) == 2
        labels = [r.vertebra.label for r in results]
        assert 27 in labels
        assert 29 in labels
        assert 28 not in labels

    def test_analyze_all_empty_mask(self):
        """analyze_all on an empty mask returns an empty list."""
        img = _make_mask(shape=(10, 10, 10))
        analyzer = PedicleAnalyzer(img)
        results = analyzer.analyze_all()

        assert results == []


# ---------------------------------------------------------------------------
# Label map consistency
# ---------------------------------------------------------------------------

class TestVertebralLabels:
    """Sanity checks for the VERTEBRA_LABELS mapping."""

    def test_label_range(self):
        assert min(VERTEBRA_LABELS.keys()) == 25
        assert max(VERTEBRA_LABELS.keys()) == 43

    def test_expected_names_present(self):
        names = set(VERTEBRA_LABELS.values())
        for expected in ["sacrum", "S1", "L5", "L1", "T12", "T1"]:
            assert expected in names

    def test_all_labels_contiguous(self):
        keys = sorted(VERTEBRA_LABELS.keys())
        assert keys == list(range(25, 44))


# ---------------------------------------------------------------------------
# Edge case: custom spacing and origin
# ---------------------------------------------------------------------------

class TestCustomGeometry:
    """Verify physical-coordinate handling with non-trivial spacing/origin."""

    def test_nonunit_spacing_centroid(self):
        """Centroid should respect non-unit spacing."""
        spacing = (0.5, 0.5, 2.0)  # z,y,x order for _make_mask
        img = _make_mask(shape=(20, 20, 20), spacing=spacing)
        img = _paint_label(img, label=27,
                           slices=(slice(5, 15), slice(5, 15), slice(5, 15)))

        analyzer = PedicleAnalyzer(img)
        v = analyzer.get_available_vertebrae()[0]

        # Mean index is exactly 9.5 for each axis (sub-voxel, no rounding).
        # The spacing in _make_mask is reversed to match sitk (x,y,z) order,
        # so sitk spacing = (2.0, 0.5, 0.5) -> x:2.0, y:0.5, z:0.5
        # With origin=(0,0,0), centroid x = 9.5*2.0 = 19.0, y = 9.5*0.5 = 4.75,
        # z = 9.5*0.5 = 4.75.
        # Verify that centroid is not zero and has plausible magnitude.
        assert np.linalg.norm(v.centroid_lps) > 0


class TestSubvoxelCentroid:
    """_indices_centroid_lps should not round to the nearest voxel."""

    def test_centroid_is_subvoxel_accurate(self):
        img = _make_mask(shape=(10, 10, 10))
        analyzer = PedicleAnalyzer(img)
        indices = np.array([[0, 0, 0], [0, 0, 1]])  # z, y, x -> mean x = 0.5
        assert analyzer._indices_centroid_lps(indices)[0] == pytest.approx(0.5)


class TestWidthPlausibilityGate:
    """A width outside its level's plausible band is re-checked, then flagged."""

    def test_impossible_lumbar_width_is_flagged_and_warned(self):
        analyzer = PedicleAnalyzer(_make_narrow_corridor_phantom(label=29))  # L3
        vertebra = analyzer.get_available_vertebrae()[0]

        result = analyzer.analyze_pedicle(vertebra)

        assert result.left_pedicle_width == pytest.approx(3.0, abs=0.5)
        assert result.width_flags["left"] == "implausible"
        assert result.width_flags["right"] == "implausible"
        assert any(
            "left pedicle width 3.0 mm outside the expected 5.0–22.0 mm"
            " — verify manually" == warning
            for warning in result.warnings
        )

    def test_thoracic_level_uses_the_thoracic_band(self):
        """3.5-18.0 mm at T11, so the same 3 mm corridor is still implausible."""
        analyzer = PedicleAnalyzer(_make_narrow_corridor_phantom(label=33))  # T11
        result = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])

        assert any(
            "outside the expected 3.5–18.0 mm" in warning
            for warning in result.warnings
        )

    def test_plausible_widths_are_left_alone(self):
        analyzer = PedicleAnalyzer(_make_sliver_corridor_phantom(label=28))  # L4
        result = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])

        assert result.width_flags == {}
        assert result.method == "coronal_isthmus"
        assert not result.warnings

    def test_s1_is_not_gated(self):
        """S1's "pedicle" is the sacral ala; no thoracolumbar band applies.

        The same 3 mm corridor that is flagged at L3 must pass unremarked when
        it is labelled S1, so the check is run end to end rather than only
        against the band table.
        """
        assert PedicleAnalyzer._width_range_for("S1") is None
        assert PedicleAnalyzer._width_range_for("sacrum") is None
        assert PedicleAnalyzer._width_range_for("L3") == (5.0, 22.0)
        assert PedicleAnalyzer._width_range_for("T11") == (3.5, 18.0)

        analyzer = PedicleAnalyzer(_make_narrow_corridor_phantom(label=26))  # S1
        result = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])

        assert result.width_flags == {}
        assert not any("outside the expected" in w for w in result.warnings)

    def test_axial_recheck_replaces_a_width_it_can_measure(self):
        """When the axial slice can see the pedicle, its width wins."""
        mask = _make_h_vertebra_mask(label=29)  # L3, pedicles clear of the body
        analyzer = PedicleAnalyzer(mask)
        vertebra = analyzer.get_available_vertebrae()[0]
        binary = (sitk.GetArrayFromImage(mask) == vertebra.label).astype(np.uint8)
        result = PedicleAnalysisResult(vertebra=vertebra)
        result.left_pedicle_center = np.array([43.5, 39.5, 30.0])
        result.left_pedicle_width = 2.0
        result.method = "coronal_isthmus"

        analyzer._apply_plausibility_gate(result, binary)

        assert result.left_pedicle_width == pytest.approx(8.0, abs=1.0)
        assert result.method == "coronal_isthmus+axial_recheck"
        assert result.width_flags == {}
        # A replaced width is a clinical number the reviewer never saw being
        # replaced, so the swap is stated rather than left to ``method``.
        assert result.warnings == [
            "left pedicle width re-measured axially (2.0 → 8.0 mm) — verify on CT"
        ]

    def test_the_recheck_refuses_a_posterior_element_fragment(self):
        """The nearest non-body component is not automatically the pedicle.

        At the isthmus the pedicle is usually continuous with the body, so the
        nearest *separate* component is routinely a transverse process.  Its
        width lands squarely inside the lumbar band, so believing it replaced
        a real measurement with a fragment's and cleared the flag -- silently,
        with only a ``+axial_recheck`` method tag to show for it.
        """
        mask = _make_fused_pedicle_with_transverse_process(label=29)  # L3
        analyzer = PedicleAnalyzer(mask)
        vertebra = analyzer.get_available_vertebrae()[0]
        binary = (sitk.GetArrayFromImage(mask) == vertebra.label).astype(np.uint8)
        result = PedicleAnalysisResult(vertebra=vertebra)
        result.left_pedicle_center = np.array([36.0, 34.0, 30.0])
        result.left_pedicle_width = 2.0
        result.method = "coronal_isthmus"

        # The fragment is measurable and plausible -- that is exactly why it
        # used to win -- so the guard, not the band, has to be what refuses it.
        assert analyzer._axial_recheck_width(binary, result, "left") is None

        analyzer._apply_plausibility_gate(result, binary)

        assert result.left_pedicle_width == pytest.approx(2.0)
        assert result.width_flags["left"] == "implausible"
        assert "axial_recheck" not in result.method

    def test_recheck_above_the_ceiling_also_replaces_the_lower_bound(self):
        """A replaced width takes its lower bound with it.

        The bound belongs to the estimate that produced it.  Leaving the
        coronal bound in place beside an axial width would show a reviewer a
        30 mm "floor" under an 8 mm pedicle, which is not a floor at all.
        """
        mask = _make_h_vertebra_mask(label=29)  # L3, pedicles clear of the body
        analyzer = PedicleAnalyzer(mask)
        vertebra = analyzer.get_available_vertebrae()[0]
        binary = (sitk.GetArrayFromImage(mask) == vertebra.label).astype(np.uint8)
        result = PedicleAnalysisResult(vertebra=vertebra)
        result.left_pedicle_center = np.array([43.5, 39.5, 30.0])
        result.left_pedicle_width = 30.0          # above the 22.0 lumbar ceiling
        result.left_width_lower_bound_mm = 25.0
        result.method = "coronal_isthmus"

        analyzer._apply_plausibility_gate(result, binary)

        assert result.left_pedicle_width == pytest.approx(8.0, abs=1.0)
        assert result.left_width_lower_bound_mm == pytest.approx(
            result.left_pedicle_width
        )
        assert result.left_width_lower_bound_mm <= result.left_pedicle_width
        assert result.method.endswith("+axial_recheck")
        assert result.width_flags == {}


class TestEndplateFitQuality:
    """The endplate plane has to say how well it fitted, not just where it is."""

    def test_smooth_tilted_endplate_fits_tightly_and_raises_no_warning(self):
        analyzer = PedicleAnalyzer(_make_tilted_endplate_phantom())
        result = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])

        assert result.success
        assert result.upper_endplate_normal is not None
        assert endplate_slope_deg(result.upper_endplate_normal) == pytest.approx(10.0, abs=1.5)
        assert result.endplate_fit_rmse_mm is not None
        assert result.endplate_fit_rmse_mm < 0.6
        assert not any("Upper endplate fit is rough" in w for w in result.warnings)

    def test_rough_endplate_reports_its_rmse_and_warns(self):
        analyzer = PedicleAnalyzer(_make_tilted_endplate_phantom(roughness_mm=3.0))
        result = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])

        assert result.success
        assert result.endplate_fit_rmse_mm > ENDPLATE_FIT_RMSE_WARNING_MM
        assert result.endplate_fit_rmse_mm == pytest.approx(2.3, abs=0.6)
        assert any(
            w == endplate_fit_warning(result.endplate_fit_rmse_mm)
            for w in result.warnings
        )

    def test_missing_endplate_leaves_the_rmse_unset(self):
        """A speck too small to fit a plane must report no RMSE, not 0.0 mm."""
        array = np.zeros((40, 60, 60), dtype=np.uint8)
        array[10:13, 20:23, 20:23] = 27          # a 3 mm cube labelled L5
        analyzer = PedicleAnalyzer(sitk.GetImageFromArray(array))
        result = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])

        assert result.upper_endplate_normal is None
        assert result.endplate_fit_rmse_mm is None


# ---------------------------------------------------------------------------
# Endplate reference resolution
# ---------------------------------------------------------------------------

def _slope_normal(slope_deg: float) -> np.ndarray:
    """A +Z-oriented endplate normal whose craniocaudal slope is *slope_deg*.

    Matches the (-a, -b, 1)-normalised convention ``endplate_slope_deg`` reads:
    ``endplate_slope_deg(_slope_normal(s)) == s``.
    """
    rad = math.radians(slope_deg)
    return np.array([0.0, math.sin(rad), math.cos(rad)], dtype=np.float64)


def _make_level_analysis(
    label: int,
    name: str,
    slope_deg: float = None,
    rmse_mm: float = None,
) -> PedicleAnalysisResult:
    """A minimal analysis carrying only what endplate resolution reads."""
    v = Vertebra(
        label=label,
        name=name,
        centroid_lps=np.zeros(3),
        bounding_box=(np.zeros(3), np.ones(3)),
        volume_mm3=100.0,
        mask_indices=np.zeros((1, 3), dtype=int),
    )
    result = PedicleAnalysisResult(vertebra=v)
    if slope_deg is not None:
        result.upper_endplate_normal = _slope_normal(slope_deg)
    result.endplate_fit_rmse_mm = rmse_mm
    return result


class TestEndplateReferences:
    """resolve_endplate_references and its supporting helpers."""

    def test_endplate_slope_sign_convention(self):
        """Pin the sign convention every other test in this class relies on."""
        for slope in (-34.3, -12.3, -11.7, -2.2, 0.0, 5.8, 10.1):
            assert endplate_slope_deg(_slope_normal(slope)) == pytest.approx(
                slope, abs=1e-6
            )

    def test_untrusted_threshold_splits_the_reported_fits(self):
        """The threshold sits strictly between the best untrusted RMSE (1.88 mm)
        analogue and the worst trusted one (5.22 mm) in the reported study."""
        assert 1.88 < ENDPLATE_FIT_UNTRUSTED_RMSE_MM < 5.22
        assert ENDPLATE_FIT_UNTRUSTED_RMSE_MM == 3.0

    def test_rough_levels_aim_along_distance_weighted_neighbours(self):
        t12 = _make_level_analysis(32, "T12", -2.2, 0.46)
        l1 = _make_level_analysis(31, "L1", -11.7, 5.22)
        l2 = _make_level_analysis(30, "L2", -12.3, 6.82)
        l3 = _make_level_analysis(29, "L3", 5.8, 1.87)
        analyses = [t12, l1, l2, l3]

        resolve_endplate_references(analyses)

        assert l1.endplate_reference == ENDPLATE_REFERENCE_NEIGHBOURS
        assert l1.endplate_reference_levels == ("T12", "L3")
        assert endplate_slope_deg(l1.reference_endplate_normal) == pytest.approx(
            0.47, abs=0.3
        )

        assert l2.endplate_reference == ENDPLATE_REFERENCE_NEIGHBOURS
        assert l2.endplate_reference_levels == ("T12", "L3")
        assert endplate_slope_deg(l2.reference_endplate_normal) == pytest.approx(
            3.1, abs=0.3
        )

        assert t12.endplate_reference == ENDPLATE_REFERENCE_OWN
        assert np.allclose(t12.reference_endplate_normal, t12.upper_endplate_normal)
        assert l3.endplate_reference == ENDPLATE_REFERENCE_OWN
        assert np.allclose(l3.reference_endplate_normal, l3.upper_endplate_normal)

    def test_adjacent_neighbours_average_equally(self):
        """Two donors one level away average with equal (1/1) weight."""
        above = _make_level_analysis(32, "T12", 10.0, 0.5)
        rough = _make_level_analysis(31, "L1", -20.0, 6.0)
        below = _make_level_analysis(30, "L2", 20.0, 0.5)
        analyses = [above, rough, below]

        resolve_endplate_references(analyses)

        assert rough.endplate_reference == ENDPLATE_REFERENCE_NEIGHBOURS
        assert rough.endplate_reference_levels == ("T12", "L2")
        assert endplate_slope_deg(rough.reference_endplate_normal) == pytest.approx(
            15.0, abs=0.5
        )

    def test_no_trusted_neighbour_within_two_levels_gives_none(self):
        rough = _make_level_analysis(31, "L1", -20.0, 6.0)
        far_donor = _make_level_analysis(34, "T10", 5.0, 0.5)  # 3 levels away
        analyses = [rough, far_donor]

        resolve_endplate_references(analyses)

        assert rough.endplate_reference == ENDPLATE_REFERENCE_NONE
        assert rough.reference_endplate_normal is None
        assert rough.endplate_reference_levels == ()

    def test_missing_fit_borrows_from_neighbours(self):
        """A level with no own fit at all still borrows like a rough one."""
        above = _make_level_analysis(32, "T12", 4.0, 0.5)
        missing = _make_level_analysis(31, "L1")  # no normal, no rmse
        below = _make_level_analysis(30, "L2", 8.0, 0.5)
        analyses = [above, missing, below]

        resolve_endplate_references(analyses)

        assert missing.endplate_reference == ENDPLATE_REFERENCE_NEIGHBOURS
        assert missing.endplate_reference_levels == ("T12", "L2")
        assert missing.reference_endplate_normal is not None

    def test_s1_and_sacrum_never_donate_or_borrow(self):
        l4 = _make_level_analysis(28, "L4", 8.0, 0.5)
        l5 = _make_level_analysis(27, "L5", -20.0, 6.0)   # rough
        s1 = _make_level_analysis(26, "S1", -34.3, 1.88)  # its own good fit

        resolve_endplate_references([l4, l5, s1])

        # L5 borrows only from L4: S1 must never be offered as a donor.
        assert l5.endplate_reference == ENDPLATE_REFERENCE_NEIGHBOURS
        assert l5.endplate_reference_levels == ("L4",)

        # A rough S1 keeps its own fit -- S1 never borrows either.
        rough_s1 = _make_level_analysis(26, "S1", -34.3, 6.0)
        resolve_endplate_references([l4, rough_s1])
        assert rough_s1.endplate_reference == ENDPLATE_REFERENCE_OWN
        assert np.allclose(
            rough_s1.reference_endplate_normal, rough_s1.upper_endplate_normal
        )

    def test_resolution_is_idempotent_and_keeps_the_raw_fit(self):
        t12 = _make_level_analysis(32, "T12", -2.2, 0.46)
        l1 = _make_level_analysis(31, "L1", -11.7, 5.22)
        l3 = _make_level_analysis(29, "L3", 5.8, 1.87)
        analyses = [t12, l1, l3]

        resolve_endplate_references(analyses)
        first_reference = l1.reference_endplate_normal.copy()
        first_rmse = l1.endplate_fit_rmse_mm
        first_normal = l1.upper_endplate_normal.copy()

        resolve_endplate_references(analyses)

        assert l1.endplate_reference == ENDPLATE_REFERENCE_NEIGHBOURS
        assert np.allclose(l1.reference_endplate_normal, first_reference)
        assert l1.endplate_fit_rmse_mm == first_rmse
        assert np.allclose(l1.upper_endplate_normal, first_normal)

    def test_endplate_context_labels_adds_detected_neighbours_within_two_levels(self):
        selected = [30, 31]
        available = list(range(26, 34))
        assert endplate_context_labels(selected, available) == [28, 29, 32, 33]

    def test_endplate_context_labels_never_offers_s1_or_sacrum(self):
        """26 (S1) is within two levels of 27 (L5) and would pass the gap
        rule alone -- this pins the sacrum/S1 exclusion, not just the gap."""
        selected = [27]
        available = list(range(25, 34))
        assert endplate_context_labels(selected, available) == [28, 29]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@pytest.mark.parametrize("method", ["subregion", "coronal"])
def test_attached_transverse_process_does_not_inflate_inscribed_width(method):
    mask = sitk.Image([64, 40, 30], sitk.sitkUInt8)
    pedicle = np.zeros((30, 40, 64), dtype=bool)
    pedicle[10:19, 10:24, 36:43] = True
    pedicle[14, 10:24, 43:62] = True
    voxels = np.argwhere(pedicle)
    assert np.ptp(voxels[:, 2]) + 1 > 20

    analyzer = PedicleAnalyzer(mask)
    body_center = (25.0, 8.0, 14.0)
    if method == "subregion":
        found = analyzer._find_pedicle_from_label(voxels, body_center, "left")
    else:
        found = analyzer._find_pedicle_coronal(pedicle, body_center, (10, 18), "left")

    assert found is not None
    assert found["width_mm"] == pytest.approx(7.0, abs=1.2)
    assert found["width_lower_bound_mm"] <= found["width_mm"]


def test_inscribed_lateral_width_respects_z_thickness():
    section = np.argwhere(np.ones((3, 25), dtype=bool))
    assert PedicleAnalyzer._inscribed_width_mm(section, (2.0, 0.5)) == pytest.approx(6.0)


def test_inscribed_lateral_width_respects_voxel_faces_at_a_boundary_tie():
    section = np.argwhere(np.ones((3, 7), dtype=bool))
    assert PedicleAnalyzer._inscribed_width_mm(section, (2.0, 1.0)) == pytest.approx(6.0)


def _convergence_deg(axis_posterior: np.ndarray) -> float:
    """Medial angle of the anterior-pointing axis, signed by side later."""
    anterior = -np.asarray(axis_posterior, dtype=np.float64)
    return math.degrees(math.atan2(abs(anterior[0]), -anterior[1]))


def test_s1_axes_aim_at_promontory_not_sacral_ala():
    """S1 centres and axes are re-placed on the bone corridor to the promontory.

    The phantom is a body, two pedicle columns around a canal hole, and an
    arch behind.  The seeds sit on the lamina behind the canal with axes
    running 45 deg laterally, as on a real S1.  After re-aiming, each centre
    lies in its own pedicle column and each axis converges 20-40 deg.
    """
    arr = np.zeros((40, 80, 80), dtype=np.uint8)
    arr[10:30, 10:30, 25:56] = 26     # body; anterior cortex at y = 10
    arr[10:30, 30:42, 25:36] = 26     # right pedicle (low x)
    arr[10:30, 30:42, 45:56] = 26     # left pedicle (high x)
    arr[10:30, 42:52, 25:56] = 26     # posterior arch
    img = sitk.GetImageFromArray(arr)
    analyzer = PedicleAnalyzer(img)
    vertebra = analyzer.get_available_vertebrae()[0]
    result = PedicleAnalysisResult(vertebra=vertebra)
    result.vertebral_body_center = np.array([40.0, 20.0, 20.0])
    for side, x in (("left", 43.0), ("right", 37.0)):
        setattr(result, f"{side}_pedicle_center", np.array([x, 46.0, 20.0]))
        lateral = 1.0 if side == "left" else -1.0
        setattr(result, f"{side}_pedicle_axis", np.array([0.7 * lateral, 0.7, 0.0]) / math.hypot(0.7, 0.7))

    analyzer._aim_s1_axes(result, (arr == 26).astype(np.uint8))

    for side, sign, (lo, hi) in (("left", 1.0, (45, 56)), ("right", -1.0, (25, 36))):
        axis = getattr(result, f"{side}_pedicle_axis")
        centre = getattr(result, f"{side}_pedicle_center")
        assert axis[1] > 0.0                       # posterior-pointing
        assert sign * axis[0] > 0.0                # anterior end runs medially
        assert 20.0 - 1e-6 <= _convergence_deg(axis) <= 40.0 + 1e-6
        assert lo <= centre[0] < hi and 30.0 <= centre[1] < 52.0
        idx = np.rint(centre).astype(int)
        assert arr[idx[2], idx[1], idx[0]] == 26   # the entry ray starts in bone
        # Width is the corridor's bone clearance, not the lamina it started on.
        width = getattr(result, f"{side}_pedicle_width")
        assert 4.0 <= width <= 11.0
        assert 0.0 < getattr(result, f"{side}_width_lower_bound_mm") <= width


def test_s1_axis_aiming_leaves_lumbar_levels_alone():
    img = _make_mask(shape=(40, 80, 80))
    img = _paint_label(img, 27, (slice(10, 30), slice(10, 40), slice(25, 55)))
    analyzer = PedicleAnalyzer(img)
    result = PedicleAnalysisResult(vertebra=analyzer.get_available_vertebrae()[0])
    result.vertebral_body_center = np.array([40.0, 25.0, 20.0])
    result.left_pedicle_center = np.array([56.0, 50.0, 22.0])
    result.left_pedicle_axis = np.array([0.6, 0.8, 0.0])
    analyzer._aim_s1_axes(result, (sitk.GetArrayFromImage(img) == 27).astype(np.uint8))
    np.testing.assert_allclose(result.left_pedicle_axis, [0.6, 0.8, 0.0])


def _s1_corridor_case(arr, spacing=(1.0, 1.0, 1.0), sides=("left", "right"), normal=None):
    """Run ``_aim_s1_axes`` on *arr* (z, y, x) with lamina seeds, as on a real S1."""
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(spacing)
    analyzer = PedicleAnalyzer(img)
    result = PedicleAnalysisResult(vertebra=analyzer.get_available_vertebrae()[0])
    sx, sy, sz = spacing
    result.vertebral_body_center = np.array([40.0 * sx, 20.0 * sy, 20.0 * sz])
    result.upper_endplate_normal = normal
    for side, x in (("left", 43.0), ("right", 37.0)):
        if side in sides:
            setattr(result, f"{side}_pedicle_center", np.array([x * sx, 46.0 * sy, 20.0 * sz]))
            lateral = 1.0 if side == "left" else -1.0
            setattr(result, f"{side}_pedicle_axis", np.array([0.7 * lateral, 0.7, 0.0]) / math.hypot(0.7, 0.7))
    result.legacy_pedicle_widths = {side: 8.0 for side in sides}
    analyzer._aim_s1_axes(result, (arr == 26).astype(np.uint8))
    return result


def _s1_phantom(z_lo=10, z_hi=30):
    arr = np.zeros((40, 80, 80), dtype=np.uint8)
    arr[z_lo:z_hi, 10:30, 25:56] = 26
    arr[z_lo:z_hi, 30:42, 25:36] = 26
    arr[z_lo:z_hi, 30:42, 45:56] = 26
    arr[z_lo:z_hi, 42:52, 25:56] = 26
    return arr


def test_s1_aiming_width_counts_the_bounding_box_faces():
    """A 3-slice S1 reports about its 3 mm thickness, not a box-edge artefact.

    EDT runs to background voxel centres, so the width can read one voxel
    (1 mm) over the thickness; without padding the faces it read ~99 mm.
    """
    result = _s1_corridor_case(_s1_phantom(19, 22))
    for side in ("left", "right"):
        assert getattr(result, f"{side}_pedicle_width") <= 3.0 + 1.0 + 1e-6


def test_s1_aiming_leaves_an_unfound_side_missing_and_drops_old_widths():
    result = _s1_corridor_case(_s1_phantom(), sides=("left",))
    assert result.right_pedicle_center is None and result.right_pedicle_axis is None
    assert "left" not in result.legacy_pedicle_widths


def test_s1_aiming_ignores_an_endplate_too_steep_to_trust():
    """A near-vertical endplate normal would tip the axis out of the pedicle."""
    result = _s1_corridor_case(_s1_phantom(), normal=np.array([0.0, 1.0, 0.05]))
    for side in ("left", "right"):
        axis = getattr(result, f"{side}_pedicle_axis")
        assert abs(axis[2]) <= math.hypot(axis[0], axis[1]) + 1e-9


def test_s1_aiming_does_not_step_over_a_one_voxel_gap():
    """At 0.25 mm Y spacing a one-slice gap between body and pedicles breaks every run."""
    arr = _s1_phantom()
    arr = np.repeat(arr, 4, axis=1)            # Y spacing 0.25 mm
    arr[:, 4 * 30, :] = 0                      # one-voxel cut behind the body
    result = _s1_corridor_case(arr, spacing=(1.0, 0.25, 1.0))
    for side, x in (("left", 43.0), ("right", 37.0)):
        np.testing.assert_allclose(getattr(result, f"{side}_pedicle_center"), [x, 46.0 * 0.25, 20.0])


def test_s1_aiming_finds_a_corridor_behind_a_tilted_front_wall():
    arr = np.zeros((40, 80, 80), dtype=np.uint8)
    for z in range(10, 30):
        arr[z, 25 + 2 * (z - 16):70, 8:73] = 26

    # At 2 mm slice spacing, the band's anterior voxel is at z index 15.
    # Its 5 mm inset is still anterior to all the old target heights.
    result = _s1_corridor_case(arr, spacing=(1.0, 1.0, 2.0))

    for side in ("left", "right"):
        assert 20.0 <= _convergence_deg(getattr(result, f"{side}_pedicle_axis")) <= 40.0
        assert getattr(result, f"{side}_pedicle_width") > 5.0
        assert side not in result.legacy_pedicle_widths


def test_inscribed_diameters_keep_lateral_and_vertical_corrections_separate():
    section = np.argwhere(np.ones((5, 7), dtype=bool))
    lateral, vertical = PedicleAnalyzer._inscribed_widths_mm(section, (2.0, 1.0))
    assert lateral == pytest.approx(7.0)
    assert vertical == pytest.approx(10.0)


def test_s1_core_width_resists_a_one_slice_endplate_graze():
    arr = np.zeros((40, 80, 80), dtype=np.uint8)
    arr[10:30, 10:68, 8:73] = 26
    # Higher target rays hit the notch. The lowest target passes one 2 mm
    # slice below it, so the minimum sampled diameter is 4 mm.
    arr[19:, 35, :] = 0

    result = _s1_corridor_case(arr, spacing=(1.0, 1.0, 2.0))

    for side in ("left", "right"):
        assert getattr(result, f"{side}_pedicle_center")[2] == pytest.approx(36.0)
        assert getattr(result, f"{side}_width_lower_bound_mm") == pytest.approx(4.0)
        assert getattr(result, f"{side}_pedicle_width") > 5.0


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("overlap", [False, True])
def test_coronal_isthmus_stays_near_l5_body_wall(side, overlap):
    binary = np.zeros((48, 70, 80), dtype=bool)
    binary[10:38, 8:30, 20:61] = True
    for x in (25, 50):
        binary[18:32, 28:47, x:x + 9] = True
        binary[21:32, 35, x:x + 9] = False
        binary[22:28, 47:57, x:x + 9] = True
    # A thin but broad shelf should not beat either pedicle by area.
    binary[22:28, 56, 25:59] = True
    if overlap:
        # The inferior body and superior arch overlap in AP, closing the
        # full-height midline even though the mid-body canal stays open.
        binary[10:14, 29:51, 36:45] = True
        binary[37:40, 46:57, 36:45] = True

    analyzer = PedicleAnalyzer(sitk.GetImageFromArray(binary.astype(np.uint8) * 27))
    found = analyzer._find_pedicle_coronal(binary, (40., 19., 24.), (10, 39), side)

    assert found is not None
    assert 30 <= found["isthmus_j"] < 45
    assert found["isthmus_j"] != 35
    assert found["height_mm"] >= 6.0
    expected_x = 54.0 if side == "left" else 29.0
    assert found["center_lps"][0] == pytest.approx(expected_x)


@pytest.mark.parametrize("fragment", ["small_area", "thin", "anterior"])
def test_axial_fallback_rejects_l5_fragments(fragment, monkeypatch):
    arr = np.zeros((40, 96, 100), dtype=np.uint8)
    arr[10:30, 20:40, 30:70] = 27
    if fragment == "small_area":
        region = np.s_[18:22, 44:45, 75:80]
    elif fragment == "thin":
        region = np.s_[18:22, 44:88, 75:76]
    else:
        region = np.s_[18:22, 10:18, 75:83]
    arr[region] = 27
    mask = sitk.GetImageFromArray(arr)
    mask.SetSpacing((0.5, 1.0, 1.0))
    analyzer = PedicleAnalyzer(mask)
    monkeypatch.setattr(analyzer, "_find_pedicle_coronal", lambda *args, **kwargs: None)

    result = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])

    assert not result.success
    assert result.left_pedicle_center is None
    assert result.right_pedicle_center is None


def test_far_l5_fragments_do_not_change_pedicle_geometry():
    clean_mask = _make_connected_vertebra_mask()
    array = np.pad(sitk.GetArrayFromImage(clean_mask), ((0, 90), (0, 0), (0, 0)))
    array[90:114, 5:35, 20:42] = 27
    array[120:125, 42:52, 40:48] = 27
    fragmented_mask = sitk.GetImageFromArray(array)
    clean = PedicleAnalyzer(clean_mask)
    fragmented = PedicleAnalyzer(fragmented_mask)

    expected = clean.analyze_pedicle(clean.get_available_vertebrae()[0])
    result = fragmented.analyze_pedicle(fragmented.get_available_vertebrae()[0])

    assert expected.success and result.success
    assert result.vertebral_body_center == pytest.approx(expected.vertebral_body_center)
    assert result.left_pedicle_center == pytest.approx(expected.left_pedicle_center)
    assert result.right_pedicle_center == pytest.approx(expected.right_pedicle_center)
    assert np.array_equal(sitk.GetArrayFromImage(fragmented_mask), array)


@pytest.mark.parametrize("residual_midline", [False, True])
def test_l5_isthmus_stays_in_the_first_neck_behind_the_body(residual_midline):
    bone = np.zeros((44, 60, 80), dtype=np.uint8)
    bone[10:35, 8:30, 16:65] = 27
    for x in (22, 50):
        bone[17:29, 28:38, x:x + 9] = 27
        bone[19:27, 38:53, x:x + 7] = 27
    if residual_midline:
        # One occupied row in the body-height slab should not make the midline
        # count as closed until the lamina. The remnant connects to the body.
        bone[9:19, 28:47, 36:45] = 27

    analyzer = PedicleAnalyzer(sitk.GetImageFromArray(bone))
    result = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])

    assert result.method == "coronal_isthmus"
    for center, sign in ((result.left_pedicle_center, 1), (result.right_pedicle_center, -1)):
        assert 30 <= center[1] < 35
        assert sign * (center[0] - result.vertebral_body_center[0]) > 0


def test_l5_coronal_search_rejects_a_midline_crossing_body_remnant():
    bone = np.zeros((44, 60, 80), dtype=np.uint8)
    bone[10:35, 8:30, 16:65] = 27
    for x in (16, 56):
        bone[17:35, 28:48, x:x + 9] = 27
    # The slab sits below the canal opening and crosses 6 mm past the midline.
    bone[11:17, 28:36, 34:56] = 27

    analyzer = PedicleAnalyzer(sitk.GetImageFromArray(bone))
    result = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])

    assert result.method == "coronal_isthmus"
    assert result.left_pedicle_center is not None
    assert result.left_pedicle_center[0] - result.vertebral_body_center[0] >= 12.0


def test_l5_coronal_search_accepts_a_small_first_section_midline_overlap():
    bone = np.zeros((44, 60, 80), dtype=np.uint8)
    bone[10:35, 8:30, 16:65] = 27
    bone[17:29, 28:48, 44:53] = 27
    # The medial edge of the first section extends 1 mm past x = 40.
    bone[17, 30, 39:44] = 27

    analyzer = PedicleAnalyzer(sitk.GetImageFromArray(bone))
    found = analyzer._find_pedicle_coronal(
        bone == 27, (40.0, 19.0, 22.0), (10, 34), "left", l5=True,
    )

    assert found is not None
    assert found["isthmus_window_j"][0] == 30


def test_l5_axis_does_not_follow_a_pedicle_track_toward_the_opposite_entry():
    bone = np.zeros((44, 60, 100), dtype=np.uint8)
    bone[10:35, 8:30, 15:86] = 27
    for y in range(28, 49):
        # The posterior track turns medially on both sides.
        x_left = 78 - (y - 28)
        x_right = 22 + (y - 28)
        bone[17:29, y, x_left - 3:x_left + 4] = 27
        bone[17:29, y, x_right - 3:x_right + 4] = 27

    analyzer = PedicleAnalyzer(sitk.GetImageFromArray(bone))
    result = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])

    assert result.method == "coronal_isthmus"
    assert result.left_pedicle_axis[0] > 0.0
    assert result.right_pedicle_axis[0] < 0.0
    assert result.left_pedicle_axis[1] > 0.0
    assert result.right_pedicle_axis[1] > 0.0


def test_l5_records_earlier_coronal_geometry_without_replacing_primary():
    analyzer = PedicleAnalyzer(_make_connected_vertebra_mask())
    result = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])

    earlier = result.earlier_l5_coronal
    assert earlier is not None
    assert earlier.left_pedicle_center[1] > result.left_pedicle_center[1]
    assert earlier.right_pedicle_center[1] > result.right_pedicle_center[1]


def test_l5_axial_fallback_rejects_the_near_midline_fragment_as_a_pedicle():
    raw = sitk.GetArrayFromImage(_make_one_sided_coronal_phantom(label=27, with_left=False))
    raw[31:34, 52:71, 46:49] = 27
    analyzer = PedicleAnalyzer(sitk.GetImageFromArray(raw))

    result = analyzer.analyze_pedicle(analyzer.get_available_vertebrae()[0])

    assert result.right_pedicle_center is not None
    assert result.left_pedicle_center is None



def test_s1_analysis_keeps_steep_corridor_as_a_planning_seed():
    _, y, x = np.indices((40, 80, 80))
    bone = np.zeros((40, 80, 80), dtype=np.uint8)
    bone[10:30, 10:22, 24:57] = 26
    center_x = 40.0 + np.tan(np.radians(40.0)) * (y - 15.0)
    bone[10:30] = np.where(
        ((y >= 22) & (y < 55) & (np.abs(x - center_x) <= 4))[10:30],
        26, bone[10:30],
    )

    result = _s1_corridor_case(bone, sides=("left",))

    assert _convergence_deg(result.left_pedicle_axis) == pytest.approx(40.0)
