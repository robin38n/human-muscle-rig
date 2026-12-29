#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int64_t face;
    double i0, i1, j0, j1;
} box;

typedef struct {
    int64_t face, next;
    int64_t depth;
    int late;
} crossing;

static int64_t fronts(const double *u, const double *w, const int64_t *F, int64_t faces, const box *window, box *on) {
    int64_t count = 0;
    for (int64_t n = 0; n < faces; n++, F += 3) {
        const double u0 = u[F[0]], u1 = u[F[1]], u2 = u[F[2]], w0 = w[F[0]], w1 = w[F[1]], w2 = w[F[2]];
        const double i0 = fmax(ceil(fmin(fmin(u0, u1), u2)), window->i0);
        const double i1 = fmin(floor(fmax(fmax(u0, u1), u2)), window->i1);
        const double j0 = fmax(ceil(fmin(fmin(w0, w1), w2)), window->j0);
        const double j1 = fmin(floor(fmax(fmax(w0, w1), w2)), window->j1);
        on[count] = (box){n, i0, i1, j0, j1};
        count += ((u1 - u0) * (w2 - w0) - (w1 - w0) * (u2 - u0) < -1e-12) & (i0 <= i1) & (j0 <= j1);
    }
    return count;
}

static int meets(const double *u, const double *w, const double *z, const int64_t *corner, double i, double j,
                 int64_t *depth) {
    const int64_t a = corner[0], b = corner[1], c = corner[2];
    const double e0u = u[b] - u[a], e0w = w[b] - w[a], e1u = u[c] - u[a], e1w = w[c] - w[a];
    const double area = e0u * e1w - e0w * e1u, qu = i - u[a], qw = j - w[a];
    const double b1 = (qu * e1w - qw * e1u) / area, b2 = (e0u * qw - e0w * qu) / area;
    *depth = (int64_t)rint((z[a] + b1 * (z[b] - z[a]) + b2 * (z[c] - z[a])) * 1e7);
    return (b1 >= -1e-9) & (b2 >= -1e-9) & (b1 + b2 <= 1 + 1e-9);
}

void through(int64_t frames, const double *P, int64_t points, const int64_t *F, int64_t faces, const double *U,
             int64_t beneath, const int64_t *G, int64_t below, double reach, int64_t *looks, int64_t *late) {
    int64_t room = 4 * faces + 64, lines = 0, *last = NULL;
    crossing *met = malloc(room * sizeof *met);
    box *on = malloc(((faces > below ? faces : below) + 1) * sizeof *on);
    for (int64_t f = 0; f < frames; f++, P += 3 * points, U += 3 * beneath, looks += faces, late += faces) {
        const double *u = P, *w = P + points, *z = w + points;
        box all = {0, -INFINITY, INFINITY, -INFINITY, INFINITY};
        int64_t seen = fronts(u, w, F, faces, &all, on);
        if (!seen) continue;
        all = *on;
        for (int64_t n = 1; n < seen; n++) {
            all.i0 = fmin(all.i0, on[n].i0), all.i1 = fmax(all.i1, on[n].i1);
            all.j0 = fmin(all.j0, on[n].j0), all.j1 = fmax(all.j1, on[n].j1);
        }
        const int64_t wide = (int64_t)(all.j1 - all.j0) + 1, size = ((int64_t)(all.i1 - all.i0) + 1) * wide;
        if (size > lines) free(last), lines = size, last = malloc(lines * sizeof *last);
        memset(last, -1, size * sizeof *last);
        int64_t count = 0, depth;
        for (int64_t n = 0; n < seen; n++)
            for (double i = on[n].i0; i <= on[n].i1; i++)
                for (double j = on[n].j0; j <= on[n].j1; j++) {
                    if (!meets(u, w, z, F + 3 * on[n].face, i, j, &depth)) continue;
                    if (count == room) room *= 2, met = realloc(met, room * sizeof *met);
                    int64_t *line = last + (int64_t)(i - all.i0) * wide + (int64_t)(j - all.j0);
                    met[count] = (crossing){on[n].face, *line, depth, 0};
                    *line = count++;
                }
        u = U, w = U + beneath, z = w + beneath;
        seen = fronts(u, w, G, below, &all, on);
        for (int64_t n = 0; n < seen; n++)
            for (double i = on[n].i0; i <= on[n].i1; i++)
                for (double j = on[n].j0; j <= on[n].j1; j++) {
                    int64_t c = last[(int64_t)(i - all.i0) * wide + (int64_t)(j - all.j0)];
                    if (c < 0 || !meets(u, w, z, G + 3 * on[n].face, i, j, &depth)) continue;
                    for (; c >= 0; c = met[c].next) met[c].late |= depth < met[c].depth && met[c].depth - depth < reach;
                }
        for (int64_t c = 0; c < count; c++) looks[met[c].face]++, late[met[c].face] += met[c].late;
    }
    free(met), free(on), free(last);
}
