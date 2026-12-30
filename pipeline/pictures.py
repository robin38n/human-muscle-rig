import numpy as np

from . import native, voxel

PADDED = {"constant": None, "reflect": "symmetric", "wrap": "wrap"}


def _kernel(name):
    return native.compiled("pictures", name)


def _reals(array):
    return np.ascontiguousarray(array, np.float64)


def _whole(array):
    return np.ascontiguousarray(array, np.int64)


def angle_normals(points, faces):
    out = np.empty((len(points), 3))
    _kernel("angle_normals")(_reals(points), _whole(faces), out)
    return out


def between_corners(places, faces, shown, lines, normals):
    out = np.empty((len(shown), 3))
    given = _reals(places), _whole(faces), _whole(shown), _reals(lines), _reals(normals)
    _kernel("between_corners")(*given, out)
    return out


def side_lengths(points, faces):
    out = np.empty((3, len(faces)))
    _kernel("side_lengths")(_reals(points), _whole(faces), out.ravel())
    return out


def reaching(points, faces, low, high, wanted=None):
    wanted = np.ones(len(faces), bool) if wanted is None else np.ascontiguousarray(wanted, bool)
    out = np.empty(len(faces), np.int64)
    many = _kernel("reaching")(_reals(points), _whole(faces), low, high, wanted, out)
    return out[:many].copy()


def windowed(lines, faces, some, size):
    out = np.full((size, size), native.NONE)
    _kernel("windowed")(_reals(lines), _whole(faces), _whole(some), size, out.ravel())
    return out


def layered(lines, faces, marked):
    lines = _reals(lines)
    first = np.ceil(lines[:2].min(axis=1)).astype(np.int64)
    tall, wide = np.floor(lines[:2].max(axis=1)).astype(np.int64) - first + 1
    nearest, of_the_marked = np.full((2, tall, wide), native.NONE)
    extent = np.empty(5, np.int64)
    given = lines, _whole(faces), np.ascontiguousarray(marked, bool), first, wide
    _kernel("layered")(*given, nearest.ravel(), of_the_marked.ravel(), extent)
    least, i0, i1, j0, j1 = extent.tolist()
    held = slice(i0 - first[0], i1 - first[0] + 1), slice(j0 - first[1], j1 - first[1] + 1)
    return least, np.array([i0, j0]), nearest[held], of_the_marked[held]


def correlated(image, weights, axis):
    image = _reals(np.swapaxes(image, 0, axis))
    out = np.empty_like(image)
    rows, wide = image.shape
    _kernel("correlated")(image.ravel(), rows, wide, _reals(weights), out.ravel())
    return np.swapaxes(out, 0, axis)


def bell(sigma, truncate):
    radius = int(truncate * sigma + 0.5)
    share = np.exp(-0.5 / (sigma * sigma) * np.arange(-radius, radius + 1) ** 2)
    return share / share.sum()


def gaussian(image, sigma, truncate=4.0, mode="constant", axes=(0, 1)):
    share = bell(sigma, truncate)
    radius = len(share) // 2
    for axis in axes:
        if padded := PADDED[mode]:
            width = [(radius, radius) if n == axis else (0, 0) for n in range(2)]
            wider = correlated(np.pad(image, width, mode=padded), share, axis)
            image = wider.take(range(radius, radius + image.shape[axis]), axis)
        else:
            image = correlated(image, share, axis)
    return image


def local_forms(there, held, weights, spots, ridge):
    out = np.empty((len(spots), 6))
    given = _reals(there).ravel(), _reals(held).ravel(), there.shape, _reals(weights).ravel(), _whole(spots)
    if not _kernel("local_forms")(*given, ridge, out):
        raise np.linalg.LinAlgError("what lies round a spot does not settle a form")
    return out


def _solid(mask):
    return mask[(None,) * (3 - mask.ndim)]


def grown(mask, steps=1):
    return voxel.grown(_solid(mask), steps).reshape(mask.shape)


def shrunk(mask, steps=1):
    held = tuple(slice(steps, -steps) for _ in mask.shape)
    return ~grown(~np.pad(mask, steps), steps)[held]


def distance(mask):
    return voxel.distance(_solid(mask)).reshape(mask.shape)


def labelled(mask):
    labels, count = voxel.labelled(_solid(mask))
    return labels.reshape(mask.shape), count


def boxes(labels, count):
    return [box[1:] for box in voxel.boxes(_solid(labels).astype(np.uint16), count)]


def filled_holes(mask):
    between = np.pad(mask[None], ((1, 1), (0, 0), (0, 0)), constant_values=True)
    return voxel.filled(between, levels=False)[1]


def outline(mask):
    mask = np.ascontiguousarray(mask, bool)
    out = np.empty((4 * np.count_nonzero(mask), 2))
    many = _kernel("outline")(mask.ravel(), mask.shape[1], out)
    return out[:many].copy()


def deepest(points, asked):
    return _kernel("deepest")(_reals(points), _reals(asked))
