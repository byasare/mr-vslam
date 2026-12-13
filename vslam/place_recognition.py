"""Place recognition building blocks for the recognition stress test.

* BowIndex   - bag of visual words (the pipeline's method), queryable with new features.
* PCAIndex   - global-image baseline: each image becomes ONE vector (downsampled pixels
               projected onto principal components); places are compared by cosine similarity.
* Degradations applied to a query image: occlusion rectangles, a "truck" blocking a third
  of the view, in-plane rotation, sideways shift. Each returns the image plus a mask of the
  pixels that still show the real scene, so keypoints on the artificial edges can be dropped.
"""
from typing import List, Tuple

import cv2
import numpy as np
import scipy.sparse as sp

from .frontend import Frame
from .loop_closure import Vocabulary


# --------------------------------------------------------------------------- #
# Bag of words
# --------------------------------------------------------------------------- #
class BowIndex:
    """TF-IDF bag-of-words vectors for a database of keyframes (same weighting as the
    pipeline's bow_matrix), plus vectors for new query descriptors."""

    def __init__(self, vocab: Vocabulary, db_descs: List[np.ndarray]):
        self.vocab = vocab
        M = self._counts([vocab.words(d) for d in db_descs])
        df = np.asarray((M > 0).sum(axis=0)).ravel()
        self.idf = np.log(len(db_descs) / np.maximum(df, 1))
        self.db = self._weight(M)

    def _counts(self, word_lists):
        rows = np.concatenate([np.full(len(w), r) for r, w in enumerate(word_lists)])
        cols = np.concatenate(word_lists)
        M = sp.csr_matrix((np.ones(len(rows)), (rows, cols)),
                          shape=(len(word_lists), self.vocab.n_words))
        M.sum_duplicates()
        return M

    def _weight(self, M):
        tf = sp.diags(1.0 / np.maximum(np.asarray(M.sum(axis=1)).ravel(), 1)) @ M
        V = tf @ sp.diags(self.idf)
        norms = np.sqrt(np.asarray(V.multiply(V).sum(axis=1)).ravel())
        return sp.diags(1.0 / np.maximum(norms, 1e-12)) @ V

    def similarity(self, desc: np.ndarray) -> np.ndarray:
        """Cosine similarity of one query (its ORB descriptors) to every database keyframe."""
        if len(desc) == 0:
            return np.zeros(self.db.shape[0])
        q = self._weight(self._counts([self.vocab.words(desc)]))
        return np.asarray((self.db @ q.T).todense()).ravel()


# --------------------------------------------------------------------------- #
# PCA global descriptor (baseline)
# --------------------------------------------------------------------------- #
class PCAIndex:
    """Whole-image descriptor: grey image -> 64x20 thumbnail -> zero-mean/unit-variance ->
    projection on the first `n_components` principal components -> unit vector.

    Fit on a DIFFERENT sequence from the one being tested, so it never sees the test images.
    """

    def __init__(self, size=(64, 20), n_components: int = 64):
        self.size, self.n_components = size, n_components
        self.mean = self.components = None

    def thumb(self, img: np.ndarray) -> np.ndarray:
        t = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA).astype(np.float64).ravel()
        return (t - t.mean()) / (t.std() + 1e-6)

    def fit(self, images: List[np.ndarray]):
        X = np.stack([self.thumb(im) for im in images])
        self.mean = X.mean(0)
        _, S, Vt = np.linalg.svd(X - self.mean, full_matrices=False)
        k = min(self.n_components, len(Vt))
        self.components = Vt[:k]
        self.explained = float((S[:k] ** 2).sum() / (S ** 2).sum())
        return self

    def describe(self, images: List[np.ndarray]) -> np.ndarray:
        X = np.stack([self.thumb(im) for im in images])
        Z = (X - self.mean) @ self.components.T
        return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)


# --------------------------------------------------------------------------- #
# Query-image degradations. Each returns (image, valid) where valid==1 marks real scene.
# Covered/unknown pixels are filled with the image's mean grey.
# --------------------------------------------------------------------------- #
def occlude(img: np.ndarray, frac: float, rng: np.random.Generator):
    """One random rectangle covering `frac` of the image area."""
    H, W = img.shape[:2]
    hf = rng.uniform(frac, 1.0)                          # height fraction in [frac, 1]
    wf = frac / hf                                       # so that wf * hf = frac
    h, w = int(round(hf * H)), int(round(wf * W))
    y, x = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
    valid = np.ones((H, W), np.uint8)
    valid[y:y + h, x:x + w] = 0
    return _fill(img, valid), valid


def truck(img: np.ndarray, side: str):
    """A vehicle alongside: the left or right third of the view blocked, full height."""
    H, W = img.shape[:2]
    valid = np.ones((H, W), np.uint8)
    if side == "left":
        valid[:, : W // 3] = 0
    else:
        valid[:, W - W // 3:] = 0
    return _fill(img, valid), valid


def rotate(img: np.ndarray, deg: float, K: np.ndarray):
    """In-plane rotation about the principal point (= rolling the camera; PnP stays valid)."""
    H, W = img.shape[:2]
    A = cv2.getRotationMatrix2D((float(K[0, 2]), float(K[1, 2])), deg, 1.0)
    out = cv2.warpAffine(img, A, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    valid = cv2.warpAffine(np.ones((H, W), np.uint8), A, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
    return _fill(out, valid, ref=img), valid


def shift(img: np.ndarray, frac: float):
    """Slide the view sideways by `frac` of the width (approximates turning the camera);
    the uncovered strip is unknown."""
    H, W = img.shape[:2]
    dx = int(round(frac * W))
    out = np.zeros_like(img)
    valid = np.zeros((H, W), np.uint8)
    out[:, dx:] = img[:, : W - dx]
    valid[:, dx:] = 1
    return _fill(out, valid, ref=img), valid


def _fill(img, valid, ref=None):
    ref = img if ref is None else ref
    out = img.copy()
    out[valid == 0] = np.uint8(round(float(ref.mean())))
    return out


def query_frame(feat, img: np.ndarray, valid: np.ndarray = None, margin: int = 8,
                K: np.ndarray = None) -> Tuple[Frame, int]:
    """ORB features of a (possibly degraded) query image as a Frame for PnP verification.

    Keypoints closer than `margin` pixels to an artificial edge are dropped: the grey block
    creates strong fake corners, and ORB's 31-pixel patch would mix the block into the
    descriptor. Returns (frame, number of features kept).
    """
    kps, desc = feat.detect(img)
    uv = np.array([k.pt for k in kps], np.float32).reshape(-1, 2)
    if valid is not None and len(uv) and (valid == 0).any():
        dist = cv2.distanceTransform(valid, cv2.DIST_L2, 3)
        x = np.clip(np.round(uv[:, 0]).astype(int), 0, img.shape[1] - 1)
        y = np.clip(np.round(uv[:, 1]).astype(int), 0, img.shape[0] - 1)
        keep = dist[y, x] >= margin
        uv, desc = uv[keep], desc[keep]
    if desc is None or len(uv) == 0:
        desc = np.zeros((0, 32), np.uint8)
    empty3 = np.zeros((0, 3))
    f = Frame(desc=desc[:0], pts3d=empty3, uv=uv[:0], desc_all=desc, uv_all=uv, K=K)
    return f, len(uv)
