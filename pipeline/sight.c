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
