import numpy as np

TOE = 0.02
TAUT = 0.004
TOES = TOE, TAUT
EPSILON = np.zeros((3, 3, 3))
for _i, _j, _k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
    EPSILON[_i, _j, _k], EPSILON[_i, _k, _j] = 1.0, -1.0


def cofactor(F):
    a, b, c = F[..., 0, :], F[..., 1, :], F[..., 2, :]
    return np.stack([np.cross(b, c), np.cross(c, a), np.cross(a, b)], axis=-2)


def bent(F):
    return np.einsum("ikm,jln,...mn->...ijkl", EPSILON, EPSILON, F).reshape(*F.shape[:-2], 9, 9)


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


def beyond(over, spare, toe):
    z, side = np.maximum(np.abs(over) - spare, 0.0), np.sign(over)
    soft = z < toe
    return (
        np.where(soft, z**3 / (6 * toe), z**2 / 2 - toe * z / 2 + toe**2 / 6),
        side * np.where(soft, z**2 / (2 * toe), z - toe / 2),
        np.where(soft, z / toe, 1.0),
    )


def flattened(J, below):
    z = np.minimum(J / below, 1.0)
    left, ln = 1 - z, np.log(z)
    return (
        -(left**2) * ln,
        (2 * left * ln - left**2 / z) / below,
        (-2 * ln + 4 * left / z + (left / z) ** 2) / below**2,
    )


def isochoric(F, S, a, k):
    n = len(F)
    J, cof, second = np.linalg.det(F), cofactor(F).reshape(n, 9), bent(F)
    FS = (F @ S).reshape(n, 9)
    trace = np.einsum("ni,ni->n", FS, F.reshape(n, 9))
    scale = np.cbrt(J) ** -2
    W = 0.5 * scale * trace - 1.5 * np.cbrt(np.linalg.det(S))
    P = scale[:, None] * (FS - (trace / (3 * J))[:, None] * cof)
    along = np.einsum("ik,njl->nijkl", np.eye(3), S).reshape(n, 9, 9)
    mixed = _outer(FS, cof)
    A = along - (2 / (3 * J))[:, None, None] * (mixed + np.swapaxes(mixed, 1, 2))
    A += (5 * trace / (9 * J**2))[:, None, None] * _outer(cof, cof) - (trace / (3 * J))[:, None, None] * second
    A *= scale[:, None, None]
    root = 1 / np.cbrt(J)
    for f in range(a.shape[1]):
        own, stiff = a[:, f], k[:, f]
        y = np.einsum("nij,nj->ni", F, own)
        length = np.linalg.norm(y, axis=1)
        over = root * length - 1
        on = np.flatnonzero((over > 0) & (stiff > 0))
        if not len(on):
            continue
        L, j, c, q = length[on], J[on], cof[on], root[on]
        ya = _outer(y[on], own[on]).reshape(-1, 9)
        D = q[:, None] * (ya / L[:, None] - (L / (3 * j))[:, None] * c)
        stored, force, slope = pull(over[on], TOES[f])
        W[on] += stiff[on] * stored
        P[on] += (stiff[on] * force)[:, None] * D
        twice = np.einsum("ik,nj,nl->nijkl", np.eye(3), own[on], own[on]).reshape(-1, 9, 9) / L[:, None, None]
        twice -= _outer(ya, ya) / (L**3)[:, None, None]
        mixed = _outer(ya, c)
        twice -= (1 / (3 * j * L))[:, None, None] * (mixed + np.swapaxes(mixed, 1, 2))
        twice += (4 * L / (9 * j**2))[:, None, None] * _outer(c, c) - (L / (3 * j))[:, None, None] * second[on]
        A[on] += (stiff[on] * slope)[:, None, None] * _outer(D, D) + (stiff[on] * force * q)[:, None, None] * twice
    return W, P.reshape(n, 3, 3), A


def positive(A):
    values, vectors = np.linalg.eigh(A)
    return np.einsum("nij,nj,nkj->nik", vectors, np.maximum(values, 0), vectors)
