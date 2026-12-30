#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __FP_FAST_FMA
#define ADDED_AS_SCIPY_ROUNDS(sum, a, b) fma(a, b, sum)
#else
#define ADDED_AS_SCIPY_ROUNDS(sum, a, b) ((sum) + (a) * (b))
#endif

enum { LANES = 16, STEP = 8 };

static void along(const uint8_t *solid, const int64_t n, const float *square, float *out) {
    int64_t begin = 0;
    while (begin < n) {
        const uint8_t *next = memchr(solid + begin, 1, (size_t)(n - begin));
        const int64_t end = next ? next - solid : n, gap = end - begin;
        const int64_t left = begin == 0 ? 0 : next ? gap / 2 : gap, right = next ? gap - left : 0;
        if (begin == 0 && !next)
            for (int64_t k = 0; k < n; k++) out[k] = INFINITY;
        for (int64_t k = 0; k < left; k++) out[begin + k] = square[k + 1];
        for (int64_t k = 0; k < right; k++) out[end - 1 - k] = square[k + 1];
        for (begin = end; begin < n && solid[begin]; begin++) out[begin] = 0;
    }
}

static float met(const float *line, const float more, const int32_t at, float *best, int32_t *site) {
    float most = 0;
    for (int l = 0; l < LANES; l++) {
        const float now = line[l] + more;
        site[l] = now < best[l] ? at : site[l], best[l] = fminf(now, best[l]), most = fmaxf(most, best[l]);
    }
    return most;
}

static void nearer(const int64_t n, const int64_t reach, const float *square, float (*line)[LANES], float *low,
                   float *out, const int64_t stride, const int64_t lanes) {
    float least = INFINITY;
    for (int64_t i = 0; i < n; i++) {
        for (int64_t l = 0; l < lanes; l++) line[i][l] = out[i * stride + l];
        for (int64_t l = lanes; l < LANES; l++) line[i][l] = line[i][0];
        low[i] = INFINITY;
        for (int l = 0; l < LANES; l++) low[i] = fminf(low[i], line[i][l]);
        least = fminf(least, low[i]);
    }
    if (least == INFINITY) return;
    int32_t site[LANES] = {0};
    float best[LANES];
    for (int l = 0; l < LANES; l++) best[l] = INFINITY;
    for (int64_t i = 0; i < n; i++) {
        const float *off = square - i;
        int32_t first = site[0];
        for (int l = 0; l < LANES; l++) {
            const int32_t gone = (int32_t)i - site[l];
            best[l] = gone <= (int32_t)reach ? best[l] + (float)(2 * gone - 1) : INFINITY;
            first = site[l] < first ? site[l] : first;
        }
        float most = met(line[i], 0, (int32_t)i, best, site);
        const float far = ceilf(sqrtf(most));
        const int64_t wide = far < (float)reach ? (int64_t)far : reach, end = i + wide < n ? i + wide + 1 : n;
        for (int64_t at = first > i - wide ? first : i - wide; at < end; at += STEP) {
            int any = 0;
            for (int k = 0; k < STEP; k++) any |= low[at + k] + off[at + k] < most;
            for (int64_t k = at; any && k < at + STEP && k < end; k++)
                if (low[k] + off[k] < most) most = met(line[k], off[k], (int32_t)k, best, site);
        }
        for (int64_t l = 0; l < lanes; l++) out[i * stride + l] = best[l];
    }
}

static void all_nearer(const int64_t n, const int64_t reach, const float *square, float *out, const int64_t stride,
                       const int64_t lines) {
    float(*line)[LANES] = malloc(sizeof(*line) * (size_t)n), *low = malloc(sizeof(float) * (size_t)(n + STEP));
    for (int64_t i = n; i < n + STEP; i++) low[i] = INFINITY;
    for (int64_t at = 0; at < lines; at += LANES)
        nearer(n, reach, square, line, low, out + at, stride, at + LANES < lines ? LANES : lines - at);
    free(line), free(low);
}

void planes(const uint8_t *solid, const int64_t *shape, const float *square, int64_t reach, float *out, int64_t from,
            int64_t to) {
    const int64_t wide = shape[1], tall = shape[2];
    for (int64_t x = from; x < to; x++) {
        float *plane = out + x * wide * tall;
        for (int64_t y = 0; y < wide; y++) along(solid + (x * wide + y) * tall, tall, square, plane + y * tall);
        all_nearer(wide, reach, square, plane, tall, tall);
    }
}

void lines(const int64_t *shape, const float *square, int64_t reach, float *out, int64_t from, int64_t to) {
    const int64_t tall = shape[2];
    for (int64_t y = from; y < to; y++) all_nearer(shape[0], reach, square, out + y * tall, shape[1] * tall, tall);
}

void surface(const double *points, const int64_t *faces, int64_t from, int64_t to, double spacing, const int64_t *shape,
             uint8_t *out) {
    for (int64_t f = from; f < to; f++) {
        const double *corner[3];
        int outside = 0;
        double longest = 0;
        for (int c = 0; c < 3; c++) corner[c] = points + 3 * faces[3 * f + c];
        for (int k = 0; k < 3; k++) {
            const double a = corner[0][k], b = corner[1][k], c = corner[2][k];
            outside |= fmax(a, fmax(b, c)) < -1 || fmin(a, fmin(b, c)) > (double)shape[k];
        }
        if (outside) continue;
        for (int c = 0; c < 3; c++) {
            const double *a = corner[c], *b = corner[(c + 2) % 3], u = a[0] - b[0], v = a[1] - b[1], w = a[2] - b[2];
            longest = fmax(longest, sqrt(u * u + v * v + w * w));
        }
        const int64_t steps = (int64_t)fmax(ceil(longest / spacing), 1);
        for (int64_t i = 0; i <= steps; i++)
            for (int64_t j = 0; j <= steps - i; j++) {
                const double a = (double)i / (double)steps, b = (double)j / (double)steps;
                const double c = (double)(steps - i - j) / (double)steps;
                int64_t at[3];
                for (int k = 0; k < 3; k++) {
                    double sum = ADDED_AS_SCIPY_ROUNDS(a * corner[0][k], b, corner[1][k]);
                    sum = ADDED_AS_SCIPY_ROUNDS(sum, c, corner[2][k]);
                    at[k] = (int64_t)rint(sum);
                }
                if (at[0] >= 0 && at[0] < shape[0] && at[1] >= 0 && at[1] < shape[1] && at[2] >= 0 && at[2] < shape[2])
                    out[(at[0] * shape[1] + at[1]) * shape[2] + at[2]] = 1;
            }
    }
}

static inline int64_t entered(uint8_t *room, const int64_t at, int64_t *left, const int64_t count) {
    if (room[at]) return count;
    room[at] = 1, left[count] = at;
    return count + 1;
}

void filled(const uint8_t *solid, const int64_t *shape, uint8_t *out, int64_t from, int64_t to) {
    const int64_t deep = shape[0], tall = shape[2], step = shape[1] * tall, wide = tall + 2, size = (deep + 2) * wide;
    uint8_t *room = malloc((size_t)size);
    int64_t *left = malloc(sizeof(int64_t) * (size_t)(size + 1));
    for (int64_t y = from; y < to; y++) {
        int64_t count = 0;
        memset(room, 1, (size_t)size);
        for (int64_t x = 0; x < deep; x++) memcpy(room + (x + 1) * wide + 1, solid + x * step + y * tall, (size_t)tall);
        for (int64_t x = 1; x <= deep; x++) {
            count = entered(room, x * wide + 1, left, count);
            count = entered(room, x * wide + tall, left, count);
        }
        for (int64_t z = 1; z <= tall; z++) {
            count = entered(room, wide + z, left, count);
            count = entered(room, deep * wide + z, left, count);
        }
        while (count) {
            const int64_t at = left[--count];
            count = entered(room, at - wide, left, count);
            count = entered(room, at + wide, left, count);
            count = entered(room, at - 1, left, count);
            count = entered(room, at + 1, left, count);
        }
        for (int64_t x = 0; x < deep; x++) {
            const uint8_t *in = solid + x * step + y * tall, *seen = room + (x + 1) * wide + 1;
            for (int64_t z = 0; z < tall; z++) out[x * step + y * tall + z] = in[z] | !seen[z];
        }
    }
    free(room), free(left);
}

void smoothed(const void *field, int64_t single, const int64_t *steps, int64_t length, int64_t many,
              const int64_t *place, const double *share, int64_t radius, void *out, int64_t from, int64_t to) {
    double *plane = malloc(sizeof(double) * (size_t)(length * many)), *sum = malloc(sizeof(double) * (size_t)many);
    for (int64_t n = from; n < to; n++) {
        for (int64_t i = 0; i < length; i++) {
            const int64_t begin = n * steps[0] + i * steps[1], step = steps[2];
            double *row = plane + i * many;
            if (single)
                for (int64_t k = 0; k < many; k++) row[k] = ((const float *)field)[begin + k * step];
            else
                for (int64_t k = 0; k < many; k++) row[k] = ((const double *)field)[begin + k * step];
        }
        for (int64_t i = 0; i < length; i++) {
            const int64_t begin = n * steps[0] + i * steps[1], step = steps[2];
            const double *own = plane + place[i + radius] * many;
            for (int64_t k = 0; k < many; k++) sum[k] = own[k] * share[radius];
            for (int64_t r = 0; r < radius; r++) {
                const double *a = plane + place[i + r] * many, *b = plane + place[i + 2 * radius - r] * many;
                for (int64_t k = 0; k < many; k++) sum[k] = ADDED_AS_SCIPY_ROUNDS(sum[k], a[k] + b[k], share[r]);
            }
            if (single)
                for (int64_t k = 0; k < many; k++) ((float *)out)[begin + k * step] = (float)sum[k];
            else
                for (int64_t k = 0; k < many; k++) ((double *)out)[begin + k * step] = sum[k];
        }
    }
    free(plane), free(sum);
}
