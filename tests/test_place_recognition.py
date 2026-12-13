"""Checks for the stress-test degradations and the PCA / BoW indexes."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vslam.features import OrbFeatures
from vslam.loop_closure import Vocabulary
from vslam.place_recognition import BowIndex, PCAIndex, occlude, query_frame, rotate, shift, truck


def _texture(seed=0, H=376, W=1241):
    rng = np.random.default_rng(seed)
    import cv2
    return cv2.GaussianBlur((rng.random((H, W)) * 255).astype(np.uint8), (5, 5), 0)


def test_occlusion_covers_requested_area():
    img = _texture()
    for frac in (0.1, 0.4, 0.7):
        out, valid = occlude(img, frac, np.random.default_rng(3))
        assert abs((valid == 0).mean() - frac) < 0.02
        assert (out[valid == 0] == out[valid == 0][0]).all()     # filled with one grey value


def test_masks_of_truck_shift_rotate():
    img = _texture()
    K = np.array([[718.0, 0, 607], [0, 718.0, 185], [0, 0, 1]])
    _, v = truck(img, "left"); assert abs((v == 0).mean() - 1 / 3) < 0.01
    _, v = shift(img, 0.2); assert abs((v == 0).mean() - 0.2) < 0.01
    _, v = rotate(img, 10, K); assert 0 < (v == 0).mean() < 0.5


def test_keypoints_near_mask_edges_are_dropped():
    img = _texture()
    out, valid = occlude(img, 0.3, np.random.default_rng(0))
    f, n = query_frame(OrbFeatures(), out, valid, margin=8)
    import cv2
    d = cv2.distanceTransform(valid, cv2.DIST_L2, 3)
    x, y = np.round(f.uv_all[:, 0]).astype(int), np.round(f.uv_all[:, 1]).astype(int)
    assert n > 100 and (d[y, x] >= 8).all()


def test_pca_ranks_the_same_image_first():
    imgs = [_texture(s) for s in range(6)]
    D = PCAIndex(n_components=5).fit(imgs).describe(imgs)
    assert np.argmax(D @ D[2]) == 2


def test_bow_index_matches_pipeline_vectors():
    from types import SimpleNamespace
    from vslam.loop_closure import bow_matrix
    feat = OrbFeatures()
    descs = [feat.detect(_texture(s))[1] for s in range(6)]
    vocab = Vocabulary(50).fit(descs)
    bow = BowIndex(vocab, descs)
    V = bow_matrix(vocab, [SimpleNamespace(desc_all=d) for d in descs])
    assert abs(V - bow.db).max() < 1e-12
    q = bow._weight(bow._counts([vocab.words(descs[3])]))
    assert np.allclose((bow.db @ q.T).toarray().ravel(), bow.similarity(descs[3]))
