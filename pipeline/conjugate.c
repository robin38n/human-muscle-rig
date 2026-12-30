#include <math.h>
#include <stdint.h>

#ifdef __FP_FAST_FMA
#define ADDED_AS_SCIPY_ROUNDS(sum, a, b) fma(a, b, sum)
#else
#define ADDED_AS_SCIPY_ROUNDS(sum, a, b) ((sum) + (a) * (b))
#endif

static inline void alike(int64_t begin, int64_t end, const int64_t wide, const int32_t *restrict off,
                         const double *restrict value, const double *restrict x, double *restrict out) {
    for (int64_t row = begin; row < end; row++) {
        double sum = 0;
        for (int64_t k = 0; k < wide; k++) sum = ADDED_AS_SCIPY_ROUNDS(sum, value[k], x[row + off[k]]);
        out[row] = sum;
    }
}

void product(int64_t runs, const int32_t *rows, const int32_t *first, const int32_t *off, const double *value,
             const double *x, double *out) {
    for (int64_t r = 0; r < runs; r++) {
        const int64_t at = first[r], wide = first[r + 1] - at, begin = rows[2 * r], end = rows[2 * r + 1];
        if (wide == 7) alike(begin, end, 7, off + at, value + at, x, out);
        else if (wide == 6) alike(begin, end, 6, off + at, value + at, x, out);
        else if (wide == 5) alike(begin, end, 5, off + at, value + at, x, out);
        else alike(begin, end, wide, off + at, value + at, x, out);
    }
}

void stepped(int64_t n, double by, const double *restrict way, const double *restrict pushed,
             const double *restrict scale, double *restrict x, double *restrict left, double *restrict scaled) {
    for (int64_t i = 0; i < n; i++) {
        x[i] += by * way[i];
        left[i] -= by * pushed[i];
        scaled[i] = scale[i] * left[i];
    }
}

void turned(int64_t n, double keep, const double *restrict scaled, double *restrict way) {
    for (int64_t i = 0; i < n; i++) way[i] = way[i] * keep + scaled[i];
}
