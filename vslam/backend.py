"""Pose-graph back end: nonlinear least squares on SE(3) (Levenberg-Marquardt).

Nodes are camera poses X_i (4x4, T_w_c). Every edge (i, j, Z) says "the pose of j seen
from i is Z". Its residual lives in the Lie algebra:

    r_ij = Log( Z^-1 * X_i^-1 * X_j )            (6-vector, zero when the edge is satisfied)

We minimise  sum_ij  rho( r_ij^T * Omega_ij * r_ij )  with Omega the information matrix
and rho a robust kernel on loop edges (Cauchy by default; Huber and plain least squares are
available for comparison), so one bad loop closure cannot wreck the map.

Poses are updated on the right:  X_i <- X_i * Exp(delta_i).  This is the same model as
GTSAM's BetweenFactor<Pose3>; tests/test_backend.py checks the two agree.
"""
from dataclasses import dataclass, field
from typing import List

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .geometry import ad, adjoint, invert_T, se3_exp, se3_log


@dataclass
class Edge:
    i: int
    j: int
    Z: np.ndarray                 # measured T_i_j
    sqrt_info: np.ndarray         # 6x6, Omega = sqrt_info^T sqrt_info
    robust: bool = False          # apply the Cauchy kernel (used for loop closures)


def sqrt_info_from_sigmas(sigma_t: float, sigma_r: float) -> np.ndarray:
    return np.diag([1 / sigma_t] * 3 + [1 / sigma_r] * 3)


KERNELS = ("cauchy", "huber", "l2")


@dataclass
class PoseGraph:
    poses: List[np.ndarray] = field(default_factory=list)
    edges: List[Edge] = field(default_factory=list)
    cauchy_c: float = 3.0          # robust-kernel scale, in units of whitened residual (~3 sigma)
    kernel: str = "cauchy"         # on loop edges: "cauchy", "huber" or "l2" (plain Gaussian)

    def add_pose(self, T: np.ndarray) -> int:
        self.poses.append(T.copy())
        return len(self.poses) - 1

    def add_edge(self, i, j, Z, sqrt_info, robust=False):
        self.edges.append(Edge(i, j, Z.copy(), sqrt_info, robust))

    # ------------------------------------------------------------------ #
    def _residual(self, e: Edge, poses):
        E = invert_T(e.Z) @ invert_T(poses[e.i]) @ poses[e.j]
        return se3_log(E)

    def _whitened(self, poses):
        """Per-edge whitened residuals and robust weights."""
        out = []
        for e in self.edges:
            r = e.sqrt_info @ self._residual(e, poses)
            w = self._weight(r @ r) if e.robust else 1.0     # IRLS weight
            out.append((r, w))
        return out

    def _weight(self, s):
        """IRLS weight for squared whitened residual s."""
        c = self.cauchy_c
        if self.kernel == "cauchy":
            return 1.0 / (1.0 + s / c**2)
        if self.kernel == "huber":
            n = np.sqrt(s)
            return 1.0 if n <= c else c / n
        return 1.0

    def _rho(self, s):
        """Robust cost of squared whitened residual s (equals s for small residuals)."""
        c = self.cauchy_c
        if self.kernel == "cauchy":
            return c**2 * np.log1p(s / c**2)
        if self.kernel == "huber":
            n = np.sqrt(s)
            return s if n <= c else 2 * c * n - c**2
        return s

    def cost(self, poses=None) -> float:
        poses = self.poses if poses is None else poses
        total = 0.0
        for e, (r, _) in zip(self.edges, self._whitened(poses)):
            s = r @ r
            total += self._rho(s) if e.robust else s
        return 0.5 * total

    def optimize(self, iterations: int = 30, verbose: bool = True, tol: float = 1e-6,
                 schedule=(1000.0, 100.0, 30.0, 10.0, 3.0)):
        """Graduated robust optimisation.

        A tight robust kernel from the start would treat every loop closure as an outlier,
        because before optimisation the accumulated drift makes all loop residuals large.
        So we start with a very wide kernel (almost plain least squares), then tighten it
        step by step: correct loops end up satisfied, wrong ones get down-weighted.
        """
        if self.kernel == "l2":                   # plain least squares: nothing to graduate
            return self._lm(iterations, verbose, tol)
        final_c = self.cauchy_c
        cost = None
        for c in schedule:
            if c < final_c:
                break
            self.cauchy_c = c
            if verbose:
                print(f" robust kernel scale c = {c:g}")
            cost = self._lm(iterations, verbose, tol)
        self.cauchy_c = final_c
        return cost

    def loop_report(self, threshold: float = 6.0):
        """Whitened residual norm of every loop edge after optimisation; large = likely wrong."""
        out = []
        for e in self.edges:
            if e.robust:
                r = e.sqrt_info @ self._residual(e, self.poses)
                out.append((e.i, e.j, float(np.linalg.norm(r)),
                            bool(np.linalg.norm(r) <= threshold)))
        return out

    def _lm(self, iterations: int, verbose: bool, tol: float):
        """Levenberg-Marquardt. Pose 0 is held fixed (it defines the world frame)."""
        n = len(self.poses)
        lam = 1e-4
        cost = self.cost()
        if verbose:
            print(f"  iter  0  cost {cost:14.3f}")

        for it in range(1, iterations + 1):
            H, b = self._build_system()
            # gauge fix: drop pose 0's 6 variables
            Hr = H[6:, 6:]
            br = b[6:]
            while True:
                A = Hr + lam * sp.diags(Hr.diagonal() + 1e-9)
                dx = -spla.spsolve(A.tocsc(), br)
                new = [self.poses[0]] + [
                    self.poses[k] @ se3_exp(dx[6 * (k - 1): 6 * k]) for k in range(1, n)
                ]
                new_cost = self.cost(new)
                if new_cost < cost:
                    lam = max(lam / 10, 1e-9)
                    break
                lam *= 10
                if lam > 1e8:
                    if verbose:
                        print("  LM: no further decrease, stopping")
                    return cost
            rel = (cost - new_cost) / max(cost, 1e-12)
            self.poses, cost = new, new_cost
            if verbose:
                print(f"  iter {it:2d}  cost {cost:14.3f}  (lambda {lam:.0e})")
            if rel < tol:
                break
        return cost

    def _build_system(self):
        """Gauss-Newton normal equations H dx = -b with IRLS robust weights.

        Per edge: two 6x6 Jacobians. The 2x2 grid of 6x6 blocks J_p^T W J_q per edge is then
        formed and scattered into the sparse H in one vectorised step.
        """
        n, m = len(self.poses), len(self.edges)
        J = np.empty((m, 2, 6, 6))
        RW = np.empty((m, 6))
        W = np.empty(m)
        idx = np.empty((m, 2), int)
        for k, e in enumerate(self.edges):
            r = self._residual(e, self.poses)
            r_w = e.sqrt_info @ r
            # right Jacobian inverse, first order:  Jr^-1(r) ~ I + 1/2 ad(r)
            Jr_inv = np.eye(6) + 0.5 * ad(r)
            J[k, 0] = e.sqrt_info @ (-Jr_inv @ adjoint(invert_T(self.poses[e.j]) @ self.poses[e.i]))
            J[k, 1] = e.sqrt_info @ Jr_inv
            RW[k] = r_w
            W[k] = self._weight(r_w @ r_w) if e.robust else 1.0
            idx[k] = (e.i, e.j)
        blocks = np.einsum("e,epki,eqkj->epqij", W, J, J)          # (m, 2, 2, 6, 6)
        grad = np.einsum("e,epki,ek->epi", W, J, RW)              # (m, 2, 6)
        ar = np.arange(6)
        rows = np.broadcast_to(6 * idx[:, :, None, None, None] + ar[:, None], blocks.shape)
        cols = np.broadcast_to(6 * idx[:, None, :, None, None] + ar, blocks.shape)
        H = sp.csr_matrix((blocks.ravel(), (rows.ravel(), cols.ravel())), shape=(6 * n, 6 * n))
        b = np.zeros(6 * n)
        np.add.at(b, (6 * idx[:, :, None] + ar).ravel(), grad.ravel())
        return H, b

    def trajectory(self) -> np.ndarray:
        return np.array(self.poses)


def build_pose_graph(odom_poses: np.ndarray, loops, sigma_odom=(0.02, 0.002),
                     sigma_loop=(0.1, 0.01), cauchy_c=3.0, kernel="cauchy") -> PoseGraph:
    """Chain consecutive VO poses as odometry edges and add verified loop closures.

    loops: list of (i, j, T_i_j) with i < j.
    """
    assert kernel in KERNELS, kernel
    g = PoseGraph(cauchy_c=cauchy_c, kernel=kernel)
    for T in odom_poses:
        g.add_pose(T)
    S_odom = sqrt_info_from_sigmas(*sigma_odom)
    S_loop = sqrt_info_from_sigmas(*sigma_loop)
    for k in range(len(odom_poses) - 1):
        Z = invert_T(odom_poses[k]) @ odom_poses[k + 1]
        g.add_edge(k, k + 1, Z, S_odom)
    for i, j, T_ij in loops:
        g.add_edge(i, j, T_ij, S_loop, robust=True)
    return g
