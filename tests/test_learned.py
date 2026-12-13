"""SuperPoint + LightGlue wrapper: same interface as OrbFeatures (skipped if not installed)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("lightglue")


def test_detect_and_match_shifted_image():
    import cv2
    from vslam.learned import PACK, SuperPointLightGlue
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur((rng.random((240, 320)) * 255).astype(np.uint8), (5, 5), 0)
    moved = np.roll(img, 12, axis=1)
    f = SuperPointLightGlue(max_keypoints=512, device="cpu")
    ka, da = f.detect(img)
    kb, db = f.detect(moved)
    assert da.shape[1] == PACK + 256 and len(ka) == len(da)
    ia, ib = f.match(da, db)
    assert len(ia) > 50
    dx = np.array([kb[j].pt[0] - ka[i].pt[0] for i, j in zip(ia, ib)])
    assert np.median(dx) == pytest.approx(12, abs=1.0)       # matches follow the shift
    sub_a, sub_b = f.match(da[ia[:30]], db)                    # row subsets keep positions aligned
    assert len(sub_a) > 20
