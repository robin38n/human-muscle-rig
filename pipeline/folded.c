// How the faces of a posed figure compare with those at rest (checks/body.Faces.judged, native.folded), face by face
// where NumPy goes through all of them for every step, in the same precision and order.
#include <math.h>
#include <stdint.h>

// P: (points, 3), where the points lie. The faces: F: their first corners, then the second and the third, each all
// apart; normal: at rest, twice as long as a face is large, (3, faces); area: at rest; counted: whether a face counts;
// joint: which one carries it; cell: whose it is. turns: (joints, 3, 3); corners: how many the faces of each cell have.
// Becomes: distorted: whether a face's area changes to less than least or more than most times; flipped: whether it has
// turned against its normal at rest; middle: (cells, 3), the middle of each cell's corners; volume: six times what the
// faces of each cell enclose, seen from there.
void folded(const double *P, const int64_t *F, int64_t faces, const double *normal, const double *area,
            const uint8_t *counted, const int64_t *joint, const int64_t *cell, const double *turns, double least,
            double most, const int64_t *corners, int64_t cells, uint8_t *distorted, uint8_t *flipped, double *middle,
            double *volume) {
    for (int64_t c = 0; c < cells; c++) volume[c] = middle[3 * c] = middle[3 * c + 1] = middle[3 * c + 2] = 0;
    for (int64_t n = 0; n < faces; n++) {
        const double *a = P + 3 * F[n], *b = P + 3 * F[faces + n], *c = P + 3 * F[2 * faces + n];
        for (int k = 0; k < 3; k++) middle[3 * cell[n] + k] += a[k] + b[k] + c[k];
    }
    for (int64_t c = 0; c < cells; c++)
        for (int k = 0; k < 3; k++) middle[3 * c + k] /= (double)corners[c];
    for (int64_t n = 0; n < faces; n++) {
        const double *a = P + 3 * F[n], *b = P + 3 * F[faces + n], *c = P + 3 * F[2 * faces + n];
        const double px = b[0] - a[0], py = b[1] - a[1], pz = b[2] - a[2];
        const double qx = c[0] - a[0], qy = c[1] - a[1], qz = c[2] - a[2];
        const double x = py * qz - pz * qy, y = pz * qx - px * qz, z = px * qy - py * qx;
        const double ratio = sqrt(x * x + y * y + z * z) / 2 / area[n];
        distorted[n] = counted[n] & ((ratio < least) | (ratio > most));
        const double *t = turns + 9 * joint[n], u = normal[n], v = normal[faces + n], w = normal[2 * faces + n];
        const double turned = (t[0] * u + t[1] * v + t[2] * w) * x + (t[3] * u + t[4] * v + t[5] * w) * y +
                              (t[6] * u + t[7] * v + t[8] * w) * z;
        flipped[n] = counted[n] & (turned < 0);
        const double *m = middle + 3 * cell[n];
        volume[cell[n]] += (a[0] - m[0]) * x + (a[1] - m[1]) * y + (a[2] - m[2]) * z;
    }
}
