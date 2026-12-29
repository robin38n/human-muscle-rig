#include <math.h>
#include <stdint.h>

#ifdef __FP_FAST_FMA
#define ADDED_AS_SCIPY_ROUNDS(sum, a, b) fma(a, b, sum)
#else
#define ADDED_AS_SCIPY_ROUNDS(sum, a, b) ((sum) + (a) * (b))
#endif

static inline void product(int64_t points, const int64_t frames, const int32_t *first, const int32_t *column,
                           const double *value, const double *matrices, double *out) {
    for (int64_t n = 0; n < points; n++) {
        double sum[24] = {0};
        for (int32_t k = first[n]; k < first[n + 1]; k++) {
            const double *row = matrices + 3 * frames * column[k];
            for (int64_t c = 0; c < 3 * frames; c++) sum[c] = ADDED_AS_SCIPY_ROUNDS(sum[c], value[k], row[c]);
        }
        for (int64_t f = 0; f < frames; f++)
            for (int c = 0; c < 3; c++) out[3 * (f * points + n) + c] = sum[3 * f + c];
    }
}

void posed(int64_t points, int64_t frames, const int32_t *first, const int32_t *column, const double *value,
           const double *matrices, double *out) {
    if (frames == 8) product(points, 8, first, column, value, matrices, out);
    else if (frames == 1) product(points, 1, first, column, value, matrices, out);
    else product(points, frames, first, column, value, matrices, out);
}
