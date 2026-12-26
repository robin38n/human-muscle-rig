// Three steps of laid.Fit._pulled, number by number instead of array by array, each in NumPy's order and precision.
#include <math.h>
#include <stdint.h>

// way: (n, poses, 3), what each spring spans in each pose; becomes how it pulls (laid.Fit._sprung)
void sprung(int64_t n, int64_t poses, const double *length, const double *cost, const double *shorter, double *way) {
    for (int64_t i = 0; i < n; i++)
        for (int64_t p = 0; p < poses; p++, way += 3) {
            const double now = sqrt(way[0] * way[0] + way[1] * way[1] + way[2] * way[2] + 1e-12);
            const double change = now - length[i], rate = cost[i] * (change > 0 ? 1.0 : shorter[i]);
            const double much = 2 * rate * change / now;
            way[0] *= much, way[1] *= much, way[2] *= much;
        }
}

// x: (points, poses, 3); out: (n, poses, 3), across each face twice its area (laid.Sheet.thickness)
void crossed(int64_t n, int64_t poses, const int64_t *F, const double *x, double *out) {
    for (int64_t f = 0; f < n; f++, F += 3) {
        const double *a = x + 3 * poses * F[0], *b = x + 3 * poses * F[1], *c = x + 3 * poses * F[2];
        for (int64_t p = 0; p < poses; p++, a += 3, b += 3, c += 3, out += 3) {
            const double px = b[0] - a[0], py = b[1] - a[1], pz = b[2] - a[2];
            const double qx = c[0] - a[0], qy = c[1] - a[1], qz = c[2] - a[2];
            out[0] = py * qz - pz * qy, out[1] = pz * qx - px * qz, out[2] = px * qy - py * qx;
        }
    }
}

// at: (n, poses, 3), where each spot is in each pose; becomes how what lies beneath pushes it (laid.Fit._pressed). The
// distance to that and its slope are read off `fields` (poses, *shape) along x between the corners of a cell, then along
// y, then along z (laid.Beneath)
void pressed(int64_t n, int64_t poses, const float *fields, const int64_t *shape, const int64_t *lo, double h,
             double spacing, const double *least, const double *most, const double *shares, const uint8_t *inner,
             double sink, double lift, double *at) {
    const int64_t tall = shape[2], wide = shape[1] * tall;
    for (int64_t p = 0; p < poses; p++, fields += shape[0] * wide)
        for (int64_t i = 0; i < n; i++) {
            double *x = at + 3 * (i * poses + p), u[3];
            int64_t cell[3];
            for (int k = 0; k < 3; k++) {
                const double top = (double)shape[k] - 1.001;
                double in = x[k] / h - (double)lo[k] - 0.5;
                in = in > 0 ? in : 0, in = in < top ? in : top;
                cell[k] = (int64_t)in, u[k] = in - (double)cell[k];
            }
            const float *f = fields + cell[0] * wide + cell[1] * tall + cell[2];
            const float a0 = f[0], ax = f[wide] - a0, b0 = f[tall], bx = f[wide + tall] - b0;
            const float c0 = f[1], cx = f[wide + 1] - c0, d0 = f[tall + 1], dx = f[wide + tall + 1] - d0;
            const float bax = bx - ax, dcx = dx - cx;
            const double a = a0 + u[0] * ax, b = b0 + u[0] * bx, c = c0 + u[0] * cx, d = d0 + u[0] * dx;
            const double v = u[1], w = u[2], ab = b - a, cd = d - c, near = a + v * ab, rise = c + v * cd - near;
            const double off = near + w * rise;
            const double sunk = least[i] - off > 0 ? least[i] - off : 0;
            const double stands = inner[i] && off - most[i] > 0 ? off - most[i] : 0;
            const double much = 2 * shares[i] * (lift * stands - sink * sunk);
            x[0] = ((1 - w) * (ax + v * bax) + w * (cx + v * dcx)) / spacing * much;
            x[1] = ((1 - w) * ab + w * cd) / spacing * much;
            x[2] = rise / spacing * much;
        }
}
