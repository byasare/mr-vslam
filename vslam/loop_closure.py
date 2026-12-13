"""Loop-closure detection: "have I been here before?"

Three stages, each cheaper ones filtering for the expensive one:

1. Place recognition (bag of visual words). ORB descriptors are clustered into a
   vocabulary of "visual words"; each keyframe becomes a TF-IDF weighted word histogram.
   Keyframes that look alike have a high cosine similarity.
2. Geometric verification. For the best-scoring old keyframes, match features and solve
   PnP (old keyframe's stereo 3D points -> new keyframe's pixels). A real revisit gives
   many RANSAC inliers; a merely similar-looking place does not.
3. Temporal consistency. A real loop is seen by several consecutive keyframes in a row.
   Isolated detections are dropped.

The output is a list of (i, j, T_i_j) constraints (i older than j) for the pose graph.
"""
from dataclasses import dataclass
from typing import List

import numpy as np
import scipy.sparse as sp
from sklearn.cluster import MiniBatchKMeans

from .frontend import Frame, VOConfig, pnp_motion
from .geometry import invert_T


def _bits(desc: np.ndarray) -> np.ndarray:
    """ORB descriptors (N x 32 bytes) -> N x 256 floats of 0/1. Euclidean distance between
    these equals sqrt(Hamming distance), so ordinary k-means works on them."""
    return np.unpackbits(desc, axis=1).astype(np.float32)


class Vocabulary:
    def __init__(self, n_words: int = 1000, seed: int = 0):
        self.n_words = n_words
        self.seed = seed
        self.km = None

    def fit(self, descriptor_sets: List[np.ndarray], max_samples: int = 200_000):
        allD = np.concatenate([d for d in descriptor_sets if len(d)])
        rng = np.random.default_rng(self.seed)
        if len(allD) > max_samples:
            allD = allD[rng.choice(len(allD), max_samples, replace=False)]
        k = min(self.n_words, len(allD) // 10)
        self.km = MiniBatchKMeans(n_clusters=k, batch_size=4096, n_init=3,
                                  random_state=self.seed).fit(_bits(allD))
        self.n_words = k
        return self

    def words(self, desc: np.ndarray) -> np.ndarray:
        if len(desc) == 0:
            return np.empty(0, int)
        return self.km.predict(_bits(desc))


@dataclass
class LoopConfig:
    min_gap: int = 300           # frames; ignore keyframes this recent (they're not loops)
    top_k: int = 3               # candidates per query sent to geometric verification
    min_score: float = 0.05      # minimum cosine similarity of BoW vectors
    min_inliers: int = 40        # PnP inliers needed to accept a loop
    max_translation: float = 20  # metres; a "loop" further apart than this is suspicious
    window: int = 3              # keyframes; temporal-consistency neighbourhood
    min_support: int = 1         # other detections needed nearby (0 disables the check)


def bow_matrix(vocab: Vocabulary, keyframes: List[Frame]) -> sp.csr_matrix:
    """TF-IDF weighted, L2-normalised word histograms, one row per keyframe."""
    rows, cols = [], []
    for r, kf in enumerate(keyframes):
        w = vocab.words(kf.desc_all)
        rows.append(np.full(len(w), r)); cols.append(w)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    M = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(keyframes), vocab.n_words))
    M.sum_duplicates()
    df = np.asarray((M > 0).sum(axis=0)).ravel()
    idf = np.log(len(keyframes) / np.maximum(df, 1))
    tf = sp.diags(1.0 / np.maximum(np.asarray(M.sum(axis=1)).ravel(), 1)) @ M
    V = tf @ sp.diags(idf)
    norms = np.sqrt(np.asarray(V.multiply(V).sum(axis=1)).ravel())
    return (sp.diags(1.0 / np.maximum(norms, 1e-12)) @ V).tocsr()


def loop_candidates(keyframes: List[Frame], frame_ids: List[int], feat, K, vo_cfg: VOConfig,
                    cfg: LoopConfig = LoopConfig(), vocab: Vocabulary = None,
                    floor_inliers: int = None, verbose: bool = True):
    """Stages 1+2 (retrieval + geometric verification) for every keyframe.

    Returns one entry per query keyframe that has a verified candidate:
        (q_kf, c_kf, T_c_q, n_inliers, bow_score)
    plus the top-1 BoW match per query (for evaluating retrieval on its own).
    Candidates need only `floor_inliers` PnP inliers (default: cfg.min_inliers), so a
    low floor lets the acceptance threshold be swept afterwards without re-running PnP.
    """
    floor = cfg.min_inliers if floor_inliers is None else floor_inliers
    if vocab is None:
        vocab = Vocabulary().fit([kf.desc_all for kf in keyframes])
    V = bow_matrix(vocab, keyframes)
    S = (V @ V.T).toarray()
    ids = np.asarray(frame_ids)

    verify_cfg = VOConfig(**{**vo_cfg.__dict__, "min_inliers": floor})
    verified, top1 = [], []
    n_checked = 0
    for q in range(len(keyframes)):
        old = ids <= ids[q] - cfg.min_gap
        if not old.any():
            continue
        scores = np.where(old, S[q], -1.0)
        cand = np.argsort(scores)[::-1][: cfg.top_k]
        top1.append((q, int(cand[0]), float(scores[cand[0]])))
        best = None
        for c in cand:
            if scores[c] < cfg.min_score:
                break
            n_checked += 1
            T_q_c, _, inl = pnp_motion(feat, keyframes[c], keyframes[q], K, verify_cfg)
            if T_q_c is None or np.linalg.norm(T_q_c[:3, 3]) > cfg.max_translation:
                continue
            if best is None or len(inl[0]) > best[3]:
                best = (q, int(c), invert_T(T_q_c), len(inl[0]), float(scores[c]))
        if best:
            verified.append(best)
        if verbose and q % 200 == 0:
            print(f"  keyframe {q:5d}/{len(keyframes)}  verified so far: {len(verified)}")
    return verified, top1, dict(keyframes=len(keyframes), checked=n_checked,
                                vocab_words=vocab.n_words)


def select_loops(verified, frame_ids, cfg: LoopConfig = LoopConfig()):
    """Stage 3: inlier threshold + temporal consistency. Returns [(i_frame, j_frame, T_i_j)]."""
    ids = np.asarray(frame_ids)
    kept = [v for v in verified if v[3] >= cfg.min_inliers]
    loops = []
    for a in kept:
        support = sum(1 for b in kept if b is not a
                      and abs(b[0] - a[0]) <= cfg.window and abs(b[1] - a[1]) <= 2 * cfg.window)
        if support >= cfg.min_support:
            loops.append((int(ids[a[1]]), int(ids[a[0]]), a[2]))
    return loops


def detect_loops(keyframes: List[Frame], frame_ids: List[int], feat, K,
                 vo_cfg: VOConfig, cfg: LoopConfig = LoopConfig(), vocab: Vocabulary = None,
                 verbose: bool = True):
    """Returns (loops, stats). loops: list of (i_frame, j_frame, T_i_j) with i < j."""
    verified, _, stats = loop_candidates(keyframes, frame_ids, feat, K, vo_cfg, cfg, vocab,
                                         verbose=verbose)
    loops = select_loops(verified, frame_ids, cfg)
    stats.update(verified=len(verified), accepted=len(loops))
    return loops, stats
