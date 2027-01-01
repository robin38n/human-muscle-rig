import numpy as np

TOE = 0.02
TAUT = 0.004


def cofactor(F):
    a, b, c = F[..., 0, :], F[..., 1, :], F[..., 2, :]
    return np.stack([np.cross(b, c), np.cross(c, a), np.cross(a, b)], axis=-2)


def _outer(a, b):
    return a[..., :, None] * b[..., None, :]


def own_shape(m, r):
    M, r = _outer(m, m), np.asarray(r, float)[..., None, None]
    return M / r + np.sqrt(r) * (np.eye(3) - M)


def matrix(mu, m, r):
    G = own_shape(m, r)
    return np.asarray(mu, float)[..., None, None] * (G @ np.swapaxes(G, -1, -2))


def pull(over, toe=TOE):
    soft = over < toe
    return (
        np.where(soft, over**3 / (6 * toe), over**2 / 2 - toe * over / 2 + toe**2 / 6),
        np.where(soft, over**2 / (2 * toe), over - toe / 2),
        np.where(soft, over / toe, 1.0),
    )


def tendon(m, stiff):
    over = 1 + TAUT
    force = np.asarray(stiff, float) * pull(np.float64(TAUT), TAUT)[1] * over
    return over * m, -force[..., None, None] * _outer(m, m)
