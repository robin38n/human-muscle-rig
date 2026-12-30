#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int dense(const float *density, const int64_t *shape, const double *at) {
    int64_t low = 0, up[3];
    double share[3][2], corner[8], sum = 0;
    for (int a = 0; a < 3; a++) {
        const double last = (double)(shape[a] - 1), c = at[a] < 0 ? 0 : at[a] > last ? last : at[a], whole = floor(c);
        low = low * shape[a] + (int64_t)whole, up[a] = whole < last;
        share[a][0] = 1.0 - (c - whole), share[a][1] = 1.0 - share[a][0];
    }
    up[1] *= shape[2], up[0] *= shape[1] * shape[2];
    int any = 0;
    for (int k = 0; k < 8; k++) corner[k] = density[low + (k >> 2) * up[0] + (k >> 1 & 1) * up[1] + (k & 1) * up[2]];
    for (int k = 0; k < 8; k++) any |= corner[k] != 0;
    for (int k = 0; any && k < 8; k++) sum += corner[k] * share[0][k >> 2] * share[1][k >> 1 & 1] * share[2][k & 1];
    return sum > 0.5;
}

void met(const float *density, const int64_t *shape, const int64_t *lo, double h, int64_t points, const double *start,
         const double *way, int64_t count, const double *steps, int mirrored, int64_t *first) {
    for (int64_t n = 0; n < points; n++) {
        int64_t k = 0;
        for (; k < count; k++) {
            double at[3];
            for (int a = 0; a < 3; a++) at[a] = start[3 * n + a] + way[3 * n + a] * steps[k];
            if (mirrored) at[0] = -fabs(at[0]);
            for (int a = 0; a < 3; a++) at[a] = at[a] / h - (double)lo[a] - 0.5;
            if (dense(density, shape, at)) break;
        }
        first[n] = k;
    }
}

static inline uint16_t higher(uint16_t a, uint16_t b) { return a > b ? a : b; }
static inline uint16_t lower(uint16_t a, uint16_t b) { return a < b ? a : b; }

void meets(const uint16_t *label, const int64_t *shape, int64_t from, int64_t to, float *out) {
    const int64_t wide = shape[1], tall = shape[2], row = tall + 4, room = row * (wide + 5);
    uint16_t *high = malloc(sizeof(uint16_t) * (size_t)(2 * room)), *low = high + room;
    uint16_t *most = high + room - row, *least = low + room - row;
    for (int64_t x = from; x < to; x++) {
        memset(high, 0, sizeof(uint16_t) * (size_t)room), memset(low, 255, sizeof(uint16_t) * (size_t)room);
        for (int64_t at = x < 2 ? 0 : x - 2; at <= x + 2 && at < shape[0]; at++)
            for (int64_t y = 0; y < wide; y++) {
                const uint16_t *own = label + (at * wide + y) * tall;
                uint16_t *up = high + (y + 2) * row + 2, *down = low + (y + 2) * row + 2;
                for (int64_t z = 0; z < tall; z++)
                    up[z] = higher(up[z], own[z]), down[z] = lower(down[z], (uint16_t)(own[z] - 1));
            }
        for (int64_t y = 0; y < wide; y++) {
            const uint16_t *up = high + y * row, *down = low + y * row;
            float *met_at = out + (x * wide + y) * tall;
            memcpy(most, up, sizeof(uint16_t) * (size_t)row), memcpy(least, down, sizeof(uint16_t) * (size_t)row);
            for (int k = 1; k < 5; k++)
                for (int64_t z = 0; z < row; z++)
                    most[z] = higher(most[z], up[k * row + z]), least[z] = lower(least[z], down[k * row + z]);
            for (int64_t z = 0; z < tall; z++) {
                uint16_t top = most[z], bottom = least[z];
                for (int k = 1; k < 5; k++) top = higher(top, most[z + k]), bottom = lower(bottom, least[z + k]);
                met_at[z] = (bottom != UINT16_MAX) & ((uint16_t)(top - 1) != bottom);
            }
        }
    }
    free(high);
}

static inline double dot(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

static inline void cross(const double *a, const double *b, double *out) {
    out[0] = a[1] * b[2] - a[2] * b[1], out[1] = a[2] * b[0] - a[0] * b[2], out[2] = a[0] * b[1] - a[1] * b[0];
}

static double crossed(const double *point, const double *way, const double *corner, double reach) {
    double e1[3], e2[3], p[3], r[3], t[3];
    for (int a = 0; a < 3; a++)
        e1[a] = corner[3 + a] - corner[a], e2[a] = corner[6 + a] - corner[a], t[a] = point[a] - corner[a];
    cross(way, e2, p), cross(t, e1, r);
    const double det = dot(e1, p), inverse = 1 / (fabs(det) > 1e-14 ? det : INFINITY);
    const double u = dot(t, p) * inverse, w = dot(way, r) * inverse, along = dot(e2, r) * inverse;
    if (!((u >= 0) & (w >= 0) & (u + w <= 1) & (along > 0) & (along <= reach))) return 0;
    return det < 0 ? -along : along;
}

static void boxed(const double *corner, int corners, double size, int64_t *box) {
    for (int a = 0; a < 3; a++) {
        double lo = corner[a], hi = corner[a];
        for (int c = 1; c < corners; c++) lo = fmin(lo, corner[3 * c + a]), hi = fmax(hi, corner[3 * c + a]);
        box[a] = (int64_t)floor(lo / size), box[3 + a] = (int64_t)floor(hi / size);
    }
}

void hidden(int64_t points, const double *point, const double *normal, const int64_t *code, int64_t faces,
            const double *corner, const int64_t *of, double size, double inside, double outside, uint8_t *out) {
    int64_t lo[3] = {INT64_MAX, INT64_MAX, INT64_MAX}, hi[3] = {INT64_MIN, INT64_MIN, INT64_MIN};
    int64_t(*box)[6] = malloc(sizeof(*box) * (size_t)(faces + points)), (*asked)[6] = box + faces;
    for (int64_t f = 0; f < faces; f++) boxed(corner + 9 * f, 3, size, box[f]);
    for (int64_t n = 0; n < points; n++) {
        double way[6];
        for (int a = 0; a < 3; a++)
            way[a] = point[3 * n + a], way[3 + a] = point[3 * n + a] + normal[3 * n + a] * inside;
        boxed(way, 2, size, asked[n]);
    }
    for (int64_t k = 0; k < faces + points; k++)
        for (int a = 0; a < 3; a++)
            lo[a] = box[k][a] < lo[a] ? box[k][a] : lo[a], hi[a] = box[k][3 + a] > hi[a] ? box[k][3 + a] : hi[a];
    for (int64_t k = 0; k < faces + points; k++)
        for (int a = 0; a < 6; a++) box[k][a] -= lo[a % 3];
    const int64_t wide = hi[0] - lo[0] + 1, layer = wide * (hi[1] - lo[1] + 1), cells = layer * (hi[2] - lo[2] + 1);
    int64_t *first = calloc((size_t)cells + 2, sizeof(int64_t)), *held = NULL;
    for (int filling = 0; filling < 2; filling++) {
        for (int64_t f = 0; f < faces; f++)
            for (int64_t z = box[f][2]; z <= box[f][5]; z++)
                for (int64_t y = box[f][1]; y <= box[f][4]; y++)
                    for (int64_t x = box[f][0]; x <= box[f][3]; x++) {
                        const int64_t cell = z * layer + y * wide + x;
                        if (filling) held[first[cell + 1]++] = f;
                        else first[cell + 2]++;
                    }
        if (filling) break;
        for (int64_t cell = 0; cell < cells; cell++) first[cell + 2] += first[cell + 1];
        held = malloc(sizeof(int64_t) * (size_t)(first[cells + 1] + 1));
    }
    for (int64_t n = 0; n < points; n++) {
        double nearest = INFINITY;
        for (int64_t z = asked[n][2]; z <= asked[n][5]; z++)
            for (int64_t y = asked[n][1]; y <= asked[n][4]; y++)
                for (int64_t x = asked[n][0]; x <= asked[n][3]; x++) {
                    const int64_t cell = z * layer + y * wide + x;
                    for (int64_t at = first[cell]; at < first[cell + 1]; at++) {
                        if (of[held[at]] == code[n]) continue;
                        const double met = crossed(point + 3 * n, normal + 3 * n, corner + 9 * held[at], inside);
                        if (met != 0 && fabs(met) < fabs(nearest)) nearest = met;
                    }
                }
        out[n] = nearest <= outside;
    }
    free(box), free(first), free(held);
}
