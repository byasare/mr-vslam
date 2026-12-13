"""Small SE(3) helpers. Poses are 4x4 homogeneous matrices.

Convention used throughout the project:
    T_a_b  maps points expressed in frame b into frame a:  p_a = T_a_b @ p_b
    T_w_c  is therefore the pose of camera c in the world frame.
"""
import cv2
import numpy as np


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Build a 4x4 transform from a 3x3 rotation and a 3-vector translation."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t).reshape(3)
    return T


def invert_T(T: np.ndarray) -> np.ndarray:
    """Closed-form inverse of an SE(3) matrix (cheaper and more stable than np.linalg.inv)."""
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def rvec_tvec_to_T(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    """Convert OpenCV's axis-angle (Rodrigues) rotation + translation to 4x4."""
    R, _ = cv2.Rodrigues(rvec)
    return make_T(R, tvec)


def hat(v: np.ndarray) -> np.ndarray:
    """so(3) hat operator: 3-vector -> skew-symmetric matrix."""
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


# --------------------------------------------------------------------------- #
# SE(3) exponential / logarithm. Tangent vectors are xi = [rho (3), phi (3)]:
# translation part first, rotation part second.
# --------------------------------------------------------------------------- #
def _V(phi: np.ndarray) -> np.ndarray:
    th = np.linalg.norm(phi)
    K = hat(phi)
    if th < 1e-8:
        return np.eye(3) + 0.5 * K
    return (np.eye(3) + (1 - np.cos(th)) / th**2 * K + (th - np.sin(th)) / th**3 * K @ K)


def se3_exp(xi: np.ndarray) -> np.ndarray:
    rho, phi = xi[:3], xi[3:]
    R, _ = cv2.Rodrigues(phi.reshape(3, 1))
    return make_T(R, _V(phi) @ rho)


def se3_log(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    phi = cv2.Rodrigues(R)[0].ravel()
    return np.concatenate([np.linalg.solve(_V(phi), t), phi])


def adjoint(T: np.ndarray) -> np.ndarray:
    """6x6 adjoint of T for the [rho, phi] ordering: Exp(Ad_T xi) = T Exp(xi) T^-1."""
    R, t = T[:3, :3], T[:3, 3]
    A = np.zeros((6, 6))
    A[:3, :3] = R
    A[:3, 3:] = hat(t) @ R
    A[3:, 3:] = R
    return A


def ad(xi: np.ndarray) -> np.ndarray:
    """6x6 small adjoint (Lie bracket matrix) of a tangent vector."""
    A = np.zeros((6, 6))
    A[:3, :3] = hat(xi[3:])
    A[:3, 3:] = hat(xi[:3])
    A[3:, 3:] = hat(xi[3:])
    return A


def rotation_angle_deg(R: np.ndarray) -> float:
    """Magnitude of a rotation in degrees (the norm of its so(3) log)."""
    cos = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))
