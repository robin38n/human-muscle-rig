#include <math.h>
#include <stdint.h>

void sight(int64_t n, const double *at, const double *way, int64_t steps, const int64_t *shape, const uint8_t *tissue,
           const uint8_t *inside, double *seen) {
    for (int64_t i = 0; i < n; i++) {
        double p[3] = {at[3 * i], at[3 * i + 1], at[3 * i + 2]};
        int out = 0, met = 0;
        for (int64_t step = 0; step < steps && !out && !met; step++) {
            int64_t cell[3];
            for (int k = 0; k < 3; k++) p[k] += way[k], cell[k] = (int64_t)rint(p[k]);
            if (cell[0] >= shape[0]) cell[0] = 2 * shape[0] - 1 - cell[0];
            for (int k = 0; k < 3; k++) out |= cell[k] < 0 || cell[k] >= shape[k];
            if (out) break;
            const int64_t here = (cell[0] * shape[1] + cell[1]) * shape[2] + cell[2];
            out = !inside[here], met = !out && tissue[here];
        }
        seen[i] = !met;
    }
}

void beside(const double *points, int64_t from, int64_t to, const double *ways, int64_t many, const uint8_t *volume,
            const int64_t *shape, const double *lo, double h, uint8_t *found) {
    for (int64_t n = from; n < to; n++) {
        found[n] = 0;
        for (int64_t w = 0; w < many && !found[n]; w++) {
            const double x = points[3 * n] + ways[3 * w], y = points[3 * n + 1] + ways[3 * w + 1];
            const double z = points[3 * n + 2] + ways[3 * w + 2], at[3] = {-fabs(x), y, z};
            int64_t cell[3];
            int in = 1;
            for (int k = 0; k < 3; k++) {
                cell[k] = (int64_t)floor(at[k] / h - lo[k]);
                in &= cell[k] >= 0 && cell[k] < shape[k];
            }
            if (in) found[n] = volume[(cell[0] * shape[1] + cell[1]) * shape[2] + cell[2]];
        }
    }
}
