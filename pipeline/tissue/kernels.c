/* What cells.py and touch.py do in NumPy, one element and one pair at a time. */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* whether a symmetric matrix of n rows is positive definite, by its Cholesky factor */
static int definite(const double *A, int n)
{
    double L[81];
    for (int i = 0; i < n; i++)
        for (int j = 0; j <= i; j++) {
            double s = A[i * n + j];
            for (int k = 0; k < j; k++)
                s -= L[i * n + k] * L[j * n + k];
            if (i == j) {
                if (s <= 0)
                    return 0;
                L[i * n + i] = sqrt(s);
            } else
                L[i * n + j] = s / L[j * n + j];
        }
    return 1;
}

/* a symmetric matrix of n rows with its negative eigenvalues set to 0, by Jacobi's rotations */
static void positive(double *A, int n)
{
    double V[81] = {0}, size = 0;
    for (int i = 0; i < n * n; i++)
        size += A[i] * A[i];
    for (int i = 0; i < n; i++)
        V[i * n + i] = 1;
    for (int sweep = 0; sweep < 30; sweep++) {
        double off = 0;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < i; j++)
                off += A[i * n + j] * A[i * n + j];
        if (off <= 1e-30 * size)
            break;
        for (int p = 0; p < n - 1; p++)
            for (int q = p + 1; q < n; q++) {
                double apq = A[p * n + q];
                if (apq == 0)
                    continue;
                double theta = (A[q * n + q] - A[p * n + p]) / (2 * apq);
                double t = (theta >= 0 ? 1 : -1) / (fabs(theta) + sqrt(theta * theta + 1));
                double c = 1 / sqrt(t * t + 1), s = t * c;
                for (int k = 0; k < n; k++) {
                    double akp = A[k * n + p], akq = A[k * n + q];
                    A[k * n + p] = c * akp - s * akq;
                    A[k * n + q] = s * akp + c * akq;
                }
                for (int k = 0; k < n; k++) {
                    double apk = A[p * n + k], aqk = A[q * n + k];
                    A[p * n + k] = c * apk - s * aqk;
                    A[q * n + k] = s * apk + c * aqk;
                }
                for (int k = 0; k < n; k++) {
                    double vkp = V[k * n + p], vkq = V[k * n + q];
                    V[k * n + p] = c * vkp - s * vkq;
                    V[k * n + q] = s * vkp + c * vkq;
                }
            }
    }
    double value[9];
    for (int i = 0; i < n; i++)
        value[i] = A[i * n + i] > 0 ? A[i * n + i] : 0;
    for (int i = 0; i < n; i++)
        for (int j = 0; j <= i; j++) {
            double s = 0;
            for (int k = 0; k < n; k++)
                s += V[i * n + k] * value[k] * V[j * n + k];
            A[i * n + j] = A[j * n + i] = s;
        }
}

static void cross(const double *a, const double *b, double *out)
{
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

/* A += scale * (second derivative of det F) */
static void bend(const double *F, double scale, double *A)
{
    static const int next[3] = {1, 2, 0};
    for (int i = 0; i < 3; i++) {
        int k = next[i], m = next[k];
        const double *v = F + 3 * m; /* the block (i, k) is eps(j, l, n) v[n], the block (k, i) its negative */
        double X[9] = {0, v[2], -v[1], -v[2], 0, v[0], v[1], -v[0], 0};
        for (int j = 0; j < 3; j++)
            for (int l = 0; l < 3; l++) {
                A[(3 * i + j) * 9 + 3 * k + l] += scale * X[3 * j + l];
                A[(3 * k + j) * 9 + 3 * i + l] -= scale * X[3 * j + l];
            }
    }
}

/* K and, where there is one, L (24 x 24) += v times the stiffness of a tetrahedron of a cube whose second derivative by F
   is A (9 x 9); N: the gradients of its four corners */
static void add_tet(const double *A, double v, const double (*N)[3], const int64_t *tet, double *K, double *L)
{
    for (int n = 0; n < 4; n++) {
        int row = 3 * (int)tet[n];
        double half[3][9]; /* the rows of node n: N(n, j) A(ij, kl) */
        for (int i = 0; i < 3; i++)
            for (int q = 0; q < 9; q++)
                half[i][q] = v * (N[n][0] * A[9 * (3 * i) + q] + N[n][1] * A[9 * (3 * i + 1) + q] +
                                  N[n][2] * A[9 * (3 * i + 2) + q]);
        for (int m = 0; m < 4; m++) {
            int column = 3 * (int)tet[m];
            for (int i = 0; i < 3; i++)
                for (int l = 0; l < 3; l++) {
                    double own = half[i][3 * l] * N[m][0] + half[i][3 * l + 1] * N[m][1] + half[i][3 * l + 2] * N[m][2];
                    K[24 * (row + i) + column + l] += own;
                    if (L)
                        L[24 * (row + i) + column + l] += own;
                }
        }
    }
}

/* mode 0: energy and forces, 1: the exact stiffness as well, 2: that without negative eigenvalues, 3: this and in
   `exact` the other */
void cells(const double *x, const int64_t *corners, const int64_t *tets, const double *inverse, const double *volume,
           const double *S, const double *a, const double *k, const double *bulk, const double *loose,
           const double *firm, const double *lift, const double *lifts, double spare, double after, const double *toes,
           int64_t from, int64_t to, int mode, double *energy, double *force, double *stiffness, double *exact)
{
    for (int64_t c = from; c < to; c++) {
        const int64_t *own = corners + 8 * c;
        double F[6][9], cof[6][9], J[6], N[6][4][3], g[24] = {0};
        double total = 0, mean = 0, W = 0, *f = force + 24 * c, *K = mode ? stiffness + 576 * c : 0,
               *E = mode == 3 ? exact + 576 * c : 0;
        int flat = 0;
        for (int t = 0; t < 6; t++) {
            double v = volume[6 * c + t];
            if (v <= 0)
                continue;
            const double *B = inverse + 9 * (6 * c + t), *x0 = x + 3 * own[tets[4 * t]];
            for (int j = 0; j < 3; j++) {
                N[t][0][j] = -(B[j] + B[3 + j] + B[6 + j]);
                for (int e = 0; e < 3; e++)
                    N[t][e + 1][j] = B[3 * e + j];
            }
            memset(F[t], 0, sizeof F[t]);
            for (int e = 0; e < 3; e++) {
                const double *xe = x + 3 * own[tets[4 * t + e + 1]];
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++)
                        F[t][3 * i + j] += (xe[i] - x0[i]) * B[3 * e + j];
            }
            cross(F[t] + 3, F[t] + 6, cof[t]);
            cross(F[t] + 6, F[t], cof[t] + 3);
            cross(F[t], F[t] + 3, cof[t] + 6);
            J[t] = F[t][0] * cof[t][0] + F[t][1] * cof[t][1] + F[t][2] * cof[t][2];
            if (!(J[t] > 0))
                flat = 1;
            total += v;
            mean += v * J[t];
        }
        if (flat) {
            energy[c] = INFINITY;
            continue;
        }
        mean /= total;
        double rest = bulk[c] - loose[c], push = rest * (mean - 1) + lift[c];
        W = total * (0.5 * rest * (mean - 1) + lift[c]) * (mean - 1);
        for (int t = 0; t < 6; t++) {
            double v = volume[6 * c + t];
            if (v <= 0)
                continue;
            const double *s = S + 9 * (6 * c + t), *Ft = F[t], *co = cof[t];
            double j = J[t], FS[9], P[9], A[81], trace = 0;
            for (int i = 0; i < 3; i++)
                for (int l = 0; l < 3; l++) {
                    FS[3 * i + l] = Ft[3 * i] * s[l] + Ft[3 * i + 1] * s[3 + l] + Ft[3 * i + 2] * s[6 + l];
                    trace += FS[3 * i + l] * Ft[3 * i + l];
                }
            double root = 1 / cbrt(j), scale = root * root, each = loose[c] * (j - 1) + push,
                   own_lift = lifts[6 * c + t], past = fabs(j - 1) - spare, held = 0, stiffer = 0;
            if (past > 0) { /* off by more than a tetrahedron may be */
                int soft = past < after;
                double side = j > 1 ? firm[c] : -firm[c];
                held = firm[c] * (soft ? past * past * past / (6 * after)
                                       : past * past / 2 - after * past / 2 + after * after / 6);
                each += side * (soft ? past * past / (2 * after) : past - after / 2);
                stiffer = firm[c] * (soft ? past / after : 1);
            }
            each += own_lift;
            double detS = s[0] * (s[4] * s[8] - s[5] * s[7]) - s[1] * (s[3] * s[8] - s[5] * s[6]) +
                          s[2] * (s[3] * s[7] - s[4] * s[6]);
            W += v * (0.5 * scale * trace - 1.5 * cbrt(detS) + (0.5 * loose[c] * (j - 1) + own_lift) * (j - 1) + held);
            for (int i = 0; i < 9; i++)
                P[i] = scale * (FS[i] - trace / (3 * j) * co[i]) + each * co[i];
            double bending = each - scale * trace / (3 * j);
            if (mode) {
                double both = -2 * scale / (3 * j), twice = 5 * scale * trace / (9 * j * j) + loose[c] + stiffer;
                for (int p = 0; p < 9; p++)
                    for (int q = 0; q < 9; q++)
                        A[9 * p + q] = both * (FS[p] * co[q] + co[p] * FS[q]) + twice * co[p] * co[q] +
                                       (p / 3 == q / 3 ? scale * s[3 * (p % 3) + q % 3] : 0);
            }
            for (int n = 0; n < 2; n++) {
                const double *own_a = a + 3 * (2 * (6 * c + t) + n);
                double stiff = k[2 * (6 * c + t) + n], toe = toes[n], y[3], ya[9], D[9];
                if (stiff <= 0)
                    continue;
                for (int i = 0; i < 3; i++)
                    y[i] = Ft[3 * i] * own_a[0] + Ft[3 * i + 1] * own_a[1] + Ft[3 * i + 2] * own_a[2];
                double length = sqrt(y[0] * y[0] + y[1] * y[1] + y[2] * y[2]), over = root * length - 1;
                if (over <= 0)
                    continue;
                double pull = over < toe ? over * over / (2 * toe) : over - toe / 2, rise = over < toe ? over / toe : 1;
                for (int i = 0; i < 9; i++) {
                    ya[i] = y[i / 3] * own_a[i % 3];
                    D[i] = root * (ya[i] / length - length / (3 * j) * co[i]);
                    P[i] += stiff * pull * D[i];
                }
                W += v * stiff * (over < toe ? over * over * over / (6 * toe)
                                             : over * over / 2 - toe * over / 2 + toe * toe / 6);
                if (!mode)
                    continue;
                double w = stiff * pull * root;
                bending -= w * length / (3 * j);
                for (int p = 0; p < 9; p++)
                    for (int q = 0; q < 9; q++)
                        A[9 * p + q] += stiff * rise * D[p] * D[q] +
                                        w * ((p / 3 == q / 3 ? own_a[p % 3] * own_a[q % 3] / length : 0) -
                                             ya[p] * ya[q] / (length * length * length) -
                                             (ya[p] * co[q] + co[p] * ya[q]) / (3 * j * length) +
                                             4 * length / (9 * j * j) * co[p] * co[q]);
            }
            for (int n = 0; n < 4; n++) {
                int at = 3 * (int)tets[4 * t + n];
                for (int i = 0; i < 3; i++) {
                    f[at + i] += v * (P[3 * i] * N[t][n][0] + P[3 * i + 1] * N[t][n][1] + P[3 * i + 2] * N[t][n][2]);
                    g[at + i] += v * (co[3 * i] * N[t][n][0] + co[3 * i + 1] * N[t][n][1] + co[3 * i + 2] * N[t][n][2]);
                }
            }
            if (!mode)
                continue;
            bend(Ft, bending, A);
            if (mode == 1 || definite(A, 9))
                add_tet(A, v, N[t], tets + 4 * t, K, E);
            else {
                if (E)
                    add_tet(A, v, N[t], tets + 4 * t, E, 0);
                positive(A, 9);
                add_tet(A, v, N[t], tets + 4 * t, K, 0);
            }
        }
        energy[c] = W;
        if (mode)
            for (int p = 0; p < 24; p++)
                for (int q = 0; q < 24; q++) {
                    K[24 * p + q] += rest / total * g[p] * g[q];
                    if (E)
                        E[24 * p + q] += rest / total * g[p] * g[q];
                }
    }
}

/* How far along a move the tetrahedra of these cubes surely keep the share `keep` of their volume: cells.safe_step. */
double keeps(const double *x, const double *move, const int64_t *corners, const int64_t *tets, const double *inverse,
             const double *volume, double keep, int64_t from, int64_t to)
{
    double least = 1;
    for (int64_t c = from; c < to; c++)
        for (int t = 0; t < 6; t++) {
            if (volume[6 * c + t] <= 0)
                continue;
            const int64_t *own = corners + 8 * c;
            const double *B = inverse + 9 * (6 * c + t);
            double F[9] = {0}, D[9] = {0}, a[9], b[9];
            for (int e = 0; e < 3; e++)
                for (int i = 0; i < 3; i++) {
                    int64_t to_ = 3 * own[tets[4 * t + e + 1]] + i, from_ = 3 * own[tets[4 * t]] + i;
                    double u = x[to_] - x[from_], v = move[to_] - move[from_];
                    for (int j = 0; j < 3; j++) {
                        F[3 * i + j] += u * B[3 * e + j];
                        D[3 * i + j] += v * B[3 * e + j];
                    }
                }
            for (int i = 0; i < 3; i++) {
                cross(F + 3 * ((i + 1) % 3), F + 3 * ((i + 2) % 3), a + 3 * i);
                cross(D + 3 * ((i + 1) % 3), D + 3 * ((i + 2) % 3), b + 3 * i);
            }
            double c0 = 0, c1 = 0, c2 = 0, c3 = 0, at = 0;
            for (int j = 0; j < 3; j++) {
                c0 += F[j] * a[j];
                c3 += D[j] * b[j];
            }
            for (int i = 0; i < 9; i++) {
                c1 += a[i] * D[i];
                c2 += b[i] * F[i];
            }
            double slope = fabs(c1) + 2 * fabs(c2) + 3 * fabs(c3);
            if ((1 - keep) * c0 >= slope)
                continue;
            for (int round = 0; round < 60; round++) {
                double left = c0 * (1 - keep) + at * (c1 + at * (c2 + at * c3));
                double ahead = at + (left > 0 ? left : 0) / slope, gain;
                if (ahead > 1)
                    ahead = 1;
                gain = ahead - at;
                at = ahead;
                if (ahead >= 1 || gain <= 1e-6 * ahead)
                    break;
            }
            if (at < least)
                least = at;
        }
    return least;
}

/* The pushes f that never pull, for which A f reaches b wherever one is: one after the other, round and round. */
void pushes(const double *A, const double *b, double *f, int64_t count, int64_t rounds, double tight)
{
    for (int64_t round = 0; round < rounds; round++) {
        double most = 0;
        for (int64_t k = 0; k < count; k++) {
            const double *row = A + k * count;
            double left = b[k];
            for (int64_t j = 0; j < count; j++)
                left -= row[j] * f[j];
            double now = f[k] + left / row[k];
            if (now < 0)
                now = 0;
            double change = fabs(now - f[k]) * row[k];
            if (change > most)
                most = change;
            f[k] = now;
        }
        if (most < tight)
            break;
    }
}

/* ---- contact: kind 0 is a point and a face, kind 1 two edges; four points each, and one of these cases ---- */

static const int FORM[2][9] = {{0, 0, 0, 1, 1, 1, 2, 0, 0}, {0, 0, 0, 0, 1, 1, 1, 1, 2}};
/* u, v, w of each case as differences of the four points, {to, from}: two points are w apart, a point is w from the
   start of an edge u, and w leads from one of two edges u, v (from a corner of the face u, v) to the other (the point) */
static const int WAY[2][9][3][2] = {
    {{{0, 0}, {0, 0}, {0, 1}}, {{0, 0}, {0, 0}, {0, 2}}, {{0, 0}, {0, 0}, {0, 3}}, {{2, 1}, {0, 0}, {0, 1}},
     {{3, 2}, {0, 0}, {0, 2}}, {{1, 3}, {0, 0}, {0, 3}}, {{2, 1}, {3, 1}, {0, 1}}, {{0, 0}, {0, 0}, {0, 0}},
     {{0, 0}, {0, 0}, {0, 0}}},
    {{{0, 0}, {0, 0}, {0, 2}}, {{0, 0}, {0, 0}, {0, 3}}, {{0, 0}, {0, 0}, {1, 2}}, {{0, 0}, {0, 0}, {1, 3}},
     {{3, 2}, {0, 0}, {0, 2}}, {{3, 2}, {0, 0}, {1, 2}}, {{1, 0}, {0, 0}, {2, 0}}, {{1, 0}, {0, 0}, {3, 0}},
     {{1, 0}, {3, 2}, {2, 0}}}};

static double dot(const double *a, const double *b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static void way(const double *x, const int *pair, double *out)
{
    for (int i = 0; i < 3; i++)
        out[i] = x[3 * pair[0] + i] - x[3 * pair[1] + i];
}

static double clamped(double t)
{
    return t < 0 ? 0 : t > 1 ? 1 : t;
}

/* which case the nearest places of the two are, and their squared distance */
static double nearest_places(int kind, const double *x, int *which)
{
    double u[3], v[3], w[3];
    if (kind == 0) {
        double to_b[3], to_c[3];
        for (int i = 0; i < 3; i++) {
            u[i] = x[6 + i] - x[3 + i];
            v[i] = x[9 + i] - x[3 + i];
            w[i] = x[i] - x[3 + i];
            to_b[i] = x[i] - x[6 + i];
            to_c[i] = x[i] - x[9 + i];
        }
        double d1 = dot(u, w), d2 = dot(v, w), d3 = dot(u, to_b), d4 = dot(v, to_b), d5 = dot(u, to_c), d6 = dot(v, to_c);
        double vc = d1 * d4 - d3 * d2, vb = d5 * d2 - d1 * d6, va = d3 * d6 - d5 * d4;
        if (d1 <= 0 && d2 <= 0)
            *which = 0;
        else if (d3 >= 0 && d4 <= d3)
            *which = 1;
        else if (d6 >= 0 && d5 <= d6)
            *which = 2;
        else if (vc <= 0 && d1 >= 0 && d3 <= 0)
            *which = 3;
        else if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0)
            *which = 4;
        else if (vb <= 0 && d2 >= 0 && d6 <= 0)
            *which = 5;
        else
            *which = 6;
    } else {
        for (int i = 0; i < 3; i++) {
            u[i] = x[3 + i] - x[i];
            v[i] = x[9 + i] - x[6 + i];
            w[i] = x[i] - x[6 + i];
        }
        double a = dot(u, u), e = dot(v, v), f = dot(v, w), c = dot(u, w), b = dot(u, v), across = a * e - b * b;
        double s = across > 1e-12 * a * e ? clamped((b * f - c * e) / across) : 0, t = (b * s + f) / e;
        if (t < 0) {
            t = 0;
            s = clamped(-c / a);
        } else if (t > 1) {
            t = 1;
            s = clamped((b - c) / a);
        }
        int end_a = s <= 0 ? 0 : s >= 1 ? 1 : 2, end_b = t <= 0 ? 0 : t >= 1 ? 1 : 2;
        if (end_a < 2 && end_b < 2)
            *which = 2 * end_a + end_b;
        else if (end_a < 2)
            *which = 4 + end_a;
        else if (end_b < 2)
            *which = 6 + end_b;
        else
            *which = 8;
    }
    const int(*own)[2] = WAY[kind][*which];
    way(x, own[2], w);
    if (FORM[kind][*which] == 0)
        return dot(w, w);
    way(x, own[0], u);
    if (FORM[kind][*which] == 1) {
        cross(u, w, v);
        return dot(v, v) / dot(u, u);
    }
    double b[3], n[3];
    way(x, own[1], b);
    cross(u, b, n);
    double s = dot(w, n);
    return s * s / dot(n, n);
}

/* derivatives of |u x v|^2 by u and v: g (2 x 3) and H (6 x 6) */
static double spread(const double *u, const double *v, double *g, double *H)
{
    double uu = dot(u, u), vv = dot(v, v), uv = dot(u, v);
    for (int i = 0; i < 3; i++) {
        g[i] = 2 * (vv * u[i] - uv * v[i]);
        g[3 + i] = 2 * (uu * v[i] - uv * u[i]);
        for (int j = 0; j < 3; j++) {
            H[6 * i + j] = 2 * (vv * (i == j) - v[i] * v[j]);
            H[6 * (3 + i) + 3 + j] = 2 * (uu * (i == j) - u[i] * u[j]);
            H[6 * i + 3 + j] = H[6 * (3 + j) + i] = 4 * u[i] * v[j] - 2 * v[i] * u[j] - 2 * uv * (i == j);
        }
    }
    double n[3];
    cross(u, v, n); /* not uu vv - uv^2, which loses all its digits where the two are nearly parallel */
    return dot(n, n);
}

/* squared distance of a form with its derivatives by u, v, w: g (9), H (9 x 9) */
static double squared(int form, const double *u, const double *v, const double *w, double *g, double *H)
{
    memset(g, 0, 9 * sizeof *g);
    memset(H, 0, 81 * sizeof *H);
    if (form == 0) {
        for (int i = 0; i < 3; i++) {
            g[6 + i] = 2 * w[i];
            H[9 * (6 + i) + 6 + i] = 2;
        }
        return dot(w, w);
    }
    if (form == 1) {
        double m = dot(u, u), q = dot(u, w), p = q / m;
        for (int i = 0; i < 3; i++) {
            g[6 + i] = 2 * (w[i] - p * u[i]);
            g[i] = 2 * p * (p * u[i] - w[i]);
            for (int j = 0; j < 3; j++) {
                H[9 * (6 + i) + 6 + j] = 2 * (i == j) - 2 / m * u[i] * u[j];
                H[9 * (6 + i) + j] = -2 * (u[i] * (w[j] - 2 * p * u[j]) / m + p * (i == j));
                H[9 * j + 6 + i] = H[9 * (6 + i) + j];
                H[9 * i + j] = (-2 * w[i] * w[j] + 4 * p * (w[i] * u[j] + u[i] * w[j]) - 8 * p * p * u[i] * u[j]) / m +
                               2 * p * p * (i == j);
            }
        }
        return dot(w, w) - q * p;
    }
    double n[3], ds[9], dm[9] = {0}, by[6], twice[36];
    cross(u, v, n);
    cross(v, w, ds);
    cross(w, u, ds + 3);
    memcpy(ds + 6, n, sizeof n);
    double m = spread(u, v, by, twice), s = dot(w, n), p = s / m;
    memcpy(dm, by, sizeof by);
    for (int i = 0; i < 9; i++)
        g[i] = 2 * p * ds[i] - p * p * dm[i];
    for (int i = 0; i < 9; i++)
        for (int j = 0; j < 9; j++)
            H[9 * i + j] = 2 / m * (ds[i] * ds[j] - p * (ds[i] * dm[j] + dm[i] * ds[j]) + p * p * dm[i] * dm[j]) -
                           (i < 6 && j < 6 ? p * p * twice[6 * i + j] : 0);
    /* s = w . (u x v): its second derivative by two of them is the cross product with the third */
    const double *third[3] = {w, u, v};
    for (int b = 0; b < 3; b++) {
        int row = 3 * b, column = 3 * ((b + 1) % 3);
        const double *a = third[b];
        double X[9] = {0, a[2], -a[1], -a[2], 0, a[0], a[1], -a[0], 0};
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) {
                H[9 * (row + i) + column + j] += 2 * p * X[3 * i + j];
                H[9 * (column + j) + row + i] += 2 * p * X[3 * i + j];
            }
    }
    return s * p;
}

/* adds the derivatives by some differences of the points to those by the points 1, 2, 3 with point 0 held (9, 9 x 9) */
static void carry(const int (*own)[2], int count, const double *g, const double *H, int width, double *G, double *K)
{
    for (int a = 0; a < count; a++)
        for (int p = 0; p < 2; p++) {
            int i = own[a][p];
            double si = p ? -1 : 1;
            if (!i || own[a][0] == own[a][1])
                continue;
            for (int k = 0; k < 3; k++)
                G[3 * (i - 1) + k] += si * g[3 * a + k];
            for (int b = 0; b < count; b++)
                for (int q = 0; q < 2; q++) {
                    int j = own[b][q];
                    double sj = q ? -si : si;
                    if (!j || own[b][0] == own[b][1])
                        continue;
                    for (int k = 0; k < 3; k++)
                        for (int l = 0; l < 3; l++)
                            K[9 * (3 * (i - 1) + k) + 3 * (j - 1) + l] += sj * H[width * (3 * a + k) + 3 * b + l];
                }
        }
}

static void four(const double *x, const int64_t *pair, double *out)
{
    for (int i = 0; i < 4; i++)
        memcpy(out + 3 * i, x + 3 * pair[i], 3 * sizeof(double));
}

void distances(int kind, const double *x, const int64_t *pairs, int64_t from, int64_t to, double *out)
{
    for (int64_t p = from; p < to; p++) {
        double at[12];
        int which;
        four(x, pairs + 4 * p, at);
        out[p] = sqrt(nearest_places(kind, at, &which));
    }
}

/* mode 0: the energy of the barrier and its gradient, 1: the exact stiffness as well, 2: that without negative
   eigenvalues */
void press(int kind, const double *x, const int64_t *pairs, const double *reach, const double *weight,
           const double *parallel, int64_t from, int64_t to, int mode, double *energy, double *force, double *stiffness)
{
    static const int EDGES[2][2] = {{1, 0}, {3, 2}};
    for (int64_t p = from; p < to; p++) {
        double at[12], u[3], v[3], w[3], g[9], H[81], G[9] = {0}, K[81] = {0};
        int which;
        four(x, pairs + 4 * p, at);
        double f = nearest_places(kind, at, &which), d = sqrt(f), z = d / reach[p];
        energy[p] = 0;
        if (z >= 1)
            continue;
        if (!(f > 0)) {
            energy[p] = INFINITY;
            continue;
        }
        double l = log(z), o = 1 - z, B = -o * o * l * weight[p];
        double first = weight[p] * (2 * o * l - o * o / z), second = weight[p] * (-2 * l + 4 * o / z + o * o / (z * z));
        double B1 = first / (2 * reach[p] * d), B2 = (second / reach[p] - first / d) / (4 * reach[p] * f);
        double by[6], twice[36], c = 0, part = 1, part1 = 0, part2 = 0;
        if (kind == 1) { /* edges that are nearly parallel press less, so that the force does not jump (IPC) */
            way(at, EDGES[0], u);
            way(at, EDGES[1], v);
            c = spread(u, v, by, twice);
            if (c < parallel[p]) {
                double q = c / parallel[p];
                part = q * (2 - q);
                part1 = 2 * (1 - q) / parallel[p];
                part2 = -2 / (parallel[p] * parallel[p]);
            }
        }
        energy[p] = part * B;
        const int(*own)[2] = WAY[kind][which];
        way(at, own[0], u);
        way(at, own[1], v);
        way(at, own[2], w);
        squared(FORM[kind][which], u, v, w, g, H);
        carry(own, 3, g, H, 9, G, K);
        double M[9] = {0}, T[81] = {0};
        if (part1 != 0 || part2 != 0)
            carry(EDGES, 2, by, twice, 6, M, T);
        for (int i = 0; i < 9 && mode; i++)
            for (int j = 0; j < 9; j++)
                K[9 * i + j] = part * (B2 * G[i] * G[j] + B1 * K[9 * i + j]) + part2 * B * M[i] * M[j] +
                               part1 * (B * T[9 * i + j] + B1 * (M[i] * G[j] + G[i] * M[j]));
        for (int i = 0; i < 9; i++)
            G[i] = part * B1 * G[i] + part1 * B * M[i];
        if (mode == 2 && !definite(K, 9))
            positive(K, 9);
        double *out = force + 12 * p;
        for (int k = 0; k < 3; k++)
            out[k] = -(G[k] + G[3 + k] + G[6 + k]);
        memcpy(out + 3, G, sizeof G);
        if (!mode)
            continue;
        double *S = stiffness + 144 * p;
        for (int i = 0; i < 9; i++) {
            memcpy(S + 12 * (i + 3) + 3, K + 9 * i, 9 * sizeof(double));
            for (int k = 0; k < 3; k++)
                S[12 * (i + 3) + k] = S[12 * k + i + 3] = -(K[9 * i + k] + K[9 * i + 3 + k] + K[9 * i + 6 + k]);
        }
        for (int k = 0; k < 3; k++)
            for (int m = 0; m < 3; m++)
                S[12 * k + m] = -(S[12 * k + 3 + m] + S[12 * k + 6 + m] + S[12 * k + 9 + m]);
    }
}

/* how far along its move each pair surely keeps `slack` of its distance beyond `apart`: additive steps, each no longer
   than the distance left over the most the two can come nearer (Li, Kaufman, Jiang 2021) */
void advance(int kind, const double *x, const double *move, const int64_t *pairs, const double *apart, double slack,
             int64_t from, int64_t to, double *out)
{
    double least = 1;
    for (int64_t p = from; p < to; p++) {
        double at[12], by[12], mean[3] = {0}, length[4];
        int which;
        four(x, pairs + 4 * p, at);
        four(move, pairs + 4 * p, by);
        for (int i = 0; i < 12; i++)
            mean[i % 3] += by[i] / 4;
        for (int i = 0; i < 12; i++)
            by[i] -= mean[i % 3];
        for (int i = 0; i < 4; i++)
            length[i] = sqrt(dot(by + 3 * i, by + 3 * i));
        double fast = kind == 0 ? length[0] + fmax(length[1], fmax(length[2], length[3]))
                                : fmax(length[0], length[1]) + fmax(length[2], length[3]);
        double left = sqrt(nearest_places(kind, at, &which)) - apart[p], keep = slack * left, t = 0;
        out[p] = 1;
        if (left <= 0) {
            out[p] = least = 0;
            continue;
        }
        if (fast <= (1 - slack) * left)
            continue;
        double step = (1 - slack) * left / fast;
        for (int n = 0;; n++) {
            double next[12];
            for (int i = 0; i < 12; i++)
                next[i] = at[i] + (t + step) * by[i];
            left = sqrt(nearest_places(kind, next, &which)) - apart[p];
            if (left < keep && t > 0)
                break;
            t += step;
            if (t >= least) { /* another pair ends sooner */
                t = least;
                break;
            }
            step = 0.9 * left / fast;
            if (step < 1e-7 || n > 10000)
                break;
        }
        out[p] = t;
        if (t < least)
            least = t;
    }
}

/* how far each pair has to stay apart for the way of a turning bone, which leaves the straight one by `bow`: as much of
   it as the pair moves apart in, since what goes along with the bone turns as it does */
void leeway(const double *move, const int64_t *pairs, const int64_t *rigid, const double *bow, int64_t from, int64_t to,
            double *out)
{
    for (int64_t p = from; p < to; p++) {
        const int64_t *q = pairs + 4 * p; /* q[0] and q[2] lie on either side */
        double by[12], mean[3] = {0}, off = 0, far = 0, most = 0;
        out[p] = 0;
        if (!rigid[q[0]] && !rigid[q[2]])
            continue;
        four(move, q, by);
        for (int i = 0; i < 12; i++)
            mean[i % 3] += by[i] / 4;
        for (int k = 0; k < 4; k++) {
            double apart[3];
            for (int i = 0; i < 3; i++)
                apart[i] = by[3 * k + i] - mean[i];
            off = fmax(off, dot(apart, apart));
            far = fmax(far, dot(by + 3 * k, by + 3 * k));
            most = fmax(most, bow[q[k]]);
        }
        out[p] = far > 0 ? most * fmin(2 * sqrt(off / far), 1) : 0;
    }
}

/* ---- which boxes overlap, by a uniform grid over those of B ---- */

#define TIES 8 /* bodies a point may be joined to (touch.TIES) */

static void range(const double *low, const double *high, const double *origin, double cell, const int64_t *shape,
                  int64_t *a, int64_t *b)
{
    for (int i = 0; i < 3; i++) {
        int64_t from = (int64_t)floor((low[i] - origin[i]) / cell), to = (int64_t)floor((high[i] - origin[i]) / cell);
        a[i] = from < 0 ? 0 : from;
        b[i] = to >= shape[i] ? shape[i] - 1 : to;
    }
}

/* where each cell's boxes begin in `held` (as many as cells, and one); with `held` null only their number is counted */
int64_t place(const double *low, const double *high, int64_t count, const double *origin, double cell,
              const int64_t *shape, int64_t *start, int64_t *held)
{
    int64_t cells = shape[0] * shape[1] * shape[2], a[3], b[3];
    memset(start, 0, (cells + 1) * sizeof *start);
    for (int pass = 0; pass < (held ? 2 : 1); pass++) {
        for (int64_t n = 0; n < count; n++) {
            range(low + 3 * n, high + 3 * n, origin, cell, shape, a, b);
            for (int64_t i = a[0]; i <= b[0]; i++)
                for (int64_t j = a[1]; j <= b[1]; j++)
                    for (int64_t k = a[2]; k <= b[2]; k++) {
                        int64_t at = (i * shape[1] + j) * shape[2] + k;
                        if (pass)
                            held[start[at]++] = n;
                        else
                            start[at + 1]++;
                    }
        }
        if (!pass)
            for (int64_t i = 0; i < cells; i++)
                start[i + 1] += start[i];
        else {
            memmove(start + 1, start, cells * sizeof *start);
            start[0] = 0;
        }
    }
    return start[cells];
}

/* the boxes of primitives of `n` points each, from the box of every point */
void boxes(const double *low, const double *high, const int64_t *of, int n, int64_t count, double *lowest,
           double *highest)
{
    for (int64_t p = 0; p < count; p++)
        for (int i = 0; i < 3; i++) {
            double a = low[3 * of[n * p] + i], b = high[3 * of[n * p] + i];
            for (int k = 1; k < n; k++) {
                double c = low[3 * of[n * p + k] + i], d = high[3 * of[n * p + k] + i];
                a = c < a ? c : a;
                b = d > b ? d : b;
            }
            lowest[3 * p + i] = a;
            highest[3 * p + i] = b;
        }
}

/* Pairs of a primitive of A (points of `na` each) and one of B (`nb`) whose boxes overlap, up to `room` of them;
   returns how many there are. Not two bones, not two that share a point, and none where a point of one is tied to the
   body of the other. With `same` A and B are one set and each pair comes once. They come in the order of A, and of B. */
int64_t overlaps(const double *lowA, const double *highA, const int64_t *A, int na, int64_t from, int64_t to,
                 const double *lowB, const double *highB, const int64_t *B, int nb, int same, const double *origin,
                 double cell, const int64_t *shape, const int64_t *start, const int64_t *held, const int64_t *body,
                 const int64_t *rigid, const int64_t *tied, int64_t *out, int64_t room)
{
    int64_t found = 0, a[3], b[3];
    for (int64_t n = from; n < to; n++) {
        int64_t before = found;
        const double *la = lowA + 3 * n, *ha = highA + 3 * n;
        const int64_t *pa = A + na * n;
        range(la, ha, origin, cell, shape, a, b);
        for (int64_t i = a[0]; i <= b[0]; i++)
            for (int64_t j = a[1]; j <= b[1]; j++)
                for (int64_t k = a[2]; k <= b[2]; k++) {
                    int64_t at = (i * shape[1] + j) * shape[2] + k;
                    for (int64_t h = start[at]; h < start[at + 1]; h++) {
                        int64_t m = held[h];
                        const double *lb = lowB + 3 * m, *hb = highB + 3 * m;
                        const int64_t *pb = B + nb * m;
                        if (same && m <= n)
                            continue;
                        if (rigid[pa[0]] && rigid[pb[0]])
                            continue;
                        if (la[0] > hb[0] || la[1] > hb[1] || la[2] > hb[2] || ha[0] < lb[0] || ha[1] < lb[1] ||
                            ha[2] < lb[2])
                            continue;
                        /* the pair counts in the cell where the common box begins, and in no other */
                        double corner[3] = {fmax(la[0], lb[0]), fmax(la[1], lb[1]), fmax(la[2], lb[2])};
                        int64_t c[3], d[3];
                        range(corner, corner, origin, cell, shape, c, d);
                        if (c[0] != i || c[1] != j || c[2] != k)
                            continue;
                        int out_of = 0;
                        if (body[pa[0]] == body[pb[0]]) {
                            for (int p = 0; p < na; p++)
                                for (int q = 0; q < nb; q++)
                                    out_of |= pa[p] == pb[q];
                        }
                        {
                            for (int n_ = 0; n_ < TIES; n_++) {
                                for (int p = 0; p < na; p++)
                                    out_of |= tied[TIES * pa[p] + n_] == body[pb[0]];
                                for (int q = 0; q < nb; q++)
                                    out_of |= tied[TIES * pb[q] + n_] == body[pa[0]];
                            }
                        }
                        if (out_of)
                            continue;
                        if (found < room) {
                            out[2 * found] = n;
                            out[2 * found + 1] = m;
                        }
                        found++;
                    }
                }
        for (int64_t i = before + 1; i < found && found <= room; i++) { /* the few it has, in order */
            int64_t m = out[2 * i + 1], j = i;
            for (; j > before && out[2 * j - 1] > m; j--)
                out[2 * j + 1] = out[2 * j - 1];
            out[2 * j + 1] = m;
        }
    }
    return found;
}

/* ---- a sparse matrix of 3 x 3 blocks, its lower half by columns, and its Cholesky factor by dense fronts ---- */

/* Which of `count` nodes stand beside each other in one of the sets, member[first[s]] to member[first[s + 1]], -1 for
   none: those of node i, itself among them, are out[begin[i]] to out[begin[i + 1]] in rising order, with `low` only from
   itself on. Returns how many there are; more than `room` are not written. -1 where memory ends. */
int64_t beside(int64_t count, int64_t sets, const int64_t *first, const int64_t *member, int low, int64_t *begin,
               int64_t *out, int64_t room)
{
    int64_t *of = calloc(count + 1, sizeof *of), *own = malloc((first[sets] + 1) * sizeof *own),
            *mark = malloc((count + 1) * sizeof *mark), total = -1;
    if (of && own && mark) {
        for (int64_t m = 0; m < first[sets]; m++) /* the sets of each node */
            if (member[m] >= 0)
                of[member[m] + 1]++;
        for (int64_t i = 0; i < count; i++)
            of[i + 1] += of[i];
        for (int64_t s = 0; s < sets; s++)
            for (int64_t m = first[s]; m < first[s + 1]; m++)
                if (member[m] >= 0)
                    own[of[member[m]]++] = s;
        memmove(of + 1, of, count * sizeof *of);
        of[0] = 0;
        memset(begin, 0, (count + 1) * sizeof *begin);
        for (int pass = 0; pass < 2; pass++) { /* i goes to the end of the row of each node beside it, so rows rise */
            for (int64_t i = 0; i < count; i++)
                mark[i] = -1;
            for (int64_t i = 0; i < count; i++) {
                mark[i] = i;
                if (pass)
                    out[begin[i]++] = i;
                else
                    begin[i + 1]++;
                for (int64_t q = of[i]; q < of[i + 1]; q++)
                    for (int64_t m = first[own[q]]; m < first[own[q] + 1]; m++) {
                        int64_t j = member[m];
                        if (j < 0 || mark[j] == i)
                            continue;
                        mark[j] = i;
                        if (low && i < j)
                            continue;
                        if (pass)
                            out[begin[j]++] = i;
                        else
                            begin[j + 1]++;
                    }
            }
            if (!pass) {
                for (int64_t i = 0; i < count; i++)
                    begin[i + 1] += begin[i];
                total = begin[count];
                if (total > room)
                    break;
            } else {
                memmove(begin + 1, begin, count * sizeof *begin);
                begin[0] = 0;
            }
        }
    }
    free(of);
    free(own);
    free(mark);
    return total;
}

/* ---- an order of elimination ---- */

static double work(double pivots, double beyond) /* of a front */
{
    return 27 * (pivots * pivots * pivots / 3 + pivots * pivots * beyond + pivots * beyond * beyond);
}

/* An order in which the factor of a symmetric matrix stays small: always the node next that then joins the fewest, by
   the approximate degrees of Amestoy, Davis and Duff (1996). A node once eliminated is an "element", the set of those it
   joined; a set within the one of a later pivot goes into that. Nodes with the same neighbours are one from then on.
   Row i of the pattern is beside[begin[i]] to beside[begin[i + 1]]. `order` gets the nodes, order[first[s]] to
   order[first[s + 1]] those of front s, children before parents; a front goes into its parent's where the two together
   are at most `over` operations more. Returns the number of fronts, -1 where memory ends. */
int64_t ordered(int64_t n, const int64_t *begin, const int64_t *beside, double over, int64_t *order, int64_t *first)
{
    enum { AT, LEN, ELEN, NV, DEG, HEAD, NEXT, LAST, W, SIZE, FROM, COUNT, INTO, LINK, TAIL, HASH, HHEAD, HNEXT, SEEN,
           SEQ, OWN, ALL };
    int64_t *room = malloc(((n + 1) * ALL + begin[n] + 1) * sizeof *room), *v[ALL], fronts = -1;
    int64_t space = 4 * begin[n] + n + 64, *sets = malloc(space * sizeof *sets);
    if (!room || !sets)
        goto end;
    for (int k = 0; k < ALL; k++)
        v[k] = room + (n + 1) * k;
    int64_t *list = room + (n + 1) * ALL, *at = v[AT], *len = v[LEN], *elen = v[ELEN], *nv = v[NV], *deg = v[DEG],
            *head = v[HEAD], *next = v[NEXT], *last = v[LAST], *w = v[W], *size = v[SIZE], *from = v[FROM],
            *count = v[COUNT], *into = v[INTO], *link = v[LINK], *tail = v[TAIL], *hash = v[HASH], *hhead = v[HHEAD],
            *hnext = v[HNEXT], *seen = v[SEEN], *seq = v[SEQ], *own = v[OWN];
    int64_t filled = 0, used = 0, least = 0, done = 0, pivots = 0, mark = 2, tag = 1;
    for (int64_t i = 0; i <= n; i++)
        head[i] = hhead[i] = -1;
    for (int64_t i = 0; i < n; i++) { /* each node's elements come first in its list, none at the start */
        at[i] = filled;
        for (int64_t k = begin[i]; k < begin[i + 1]; k++)
            if (beside[k] != i)
                list[filled++] = beside[k];
        len[i] = deg[i] = filled - at[i];
        elen[i] = w[i] = size[i] = seen[i] = 0;
        nv[i] = 1;
        into[i] = link[i] = -1;
        tail[i] = i;
        last[i] = -1;
        next[i] = head[deg[i]];
        if (next[i] >= 0)
            last[next[i]] = i;
        head[deg[i]] = i;
    }
    while (done < n) {
        while (head[least] < 0)
            least++;
        int64_t p = head[least], its = nv[p], joined = 0, start = used, need = len[p] - elen[p];
        head[least] = next[p];
        if (next[p] >= 0)
            last[next[p]] = -1;
        for (int64_t k = at[p]; k < at[p] + elen[p]; k++)
            need += w[list[k]] ? count[list[k]] : 0;
        if (used + need > space) {
            int64_t *more = realloc(sets, (space = 2 * space + need) * sizeof *sets);
            if (!more)
                goto end;
            sets = more;
        }
        nv[p] = -its;
        for (int64_t k = at[p]; k < at[p] + len[p]; k++) { /* whom p joins: a node in its set has nv below 0 */
            int element = k < at[p] + elen[p];
            int64_t q = list[k];
            if (element && !w[q])
                continue;
            for (int64_t m = 0; m < (element ? count[q] : 1); m++) {
                int64_t i = element ? sets[from[q] + m] : q;
                if (nv[i] <= 0)
                    continue;
                joined += nv[i];
                nv[i] = -nv[i];
                sets[used++] = i;
                if (last[i] >= 0)
                    next[last[i]] = next[i];
                else
                    head[deg[i]] = next[i];
                if (next[i] >= 0)
                    last[next[i]] = last[i];
            }
            if (element) {
                w[q] = 0;
                into[q] = p;
            }
        }
        for (int64_t q = start; q < used; q++) { /* w[e] - mark: how many of element e are not in the set of p */
            int64_t i = sets[q];
            for (int64_t k = at[i]; k < at[i] + elen[i]; k++) {
                int64_t e = list[k];
                if (w[e])
                    w[e] = (w[e] >= mark ? w[e] : size[e] + mark) + nv[i];
            }
        }
        for (int64_t q = start; q < used; q++) {
            int64_t i = sets[q], a = at[i], to = a, middle, d = 0, h = p;
            for (int64_t k = a; k < a + elen[i]; k++) {
                int64_t e = list[k];
                if (!w[e])
                    continue;
                if (w[e] > mark) {
                    d += w[e] - mark;
                    h += e;
                    list[to++] = e;
                } else { /* all of it is in the set of p */
                    w[e] = 0;
                    into[e] = p;
                }
            }
            middle = to;
            for (int64_t k = a + elen[i]; k < a + len[i]; k++) {
                int64_t j = list[k];
                if (nv[j] > 0) {
                    d += nv[j];
                    h += j;
                    list[to++] = j;
                }
            }
            if (!d) { /* it joins no other than p does and is eliminated with it */
                its -= nv[i];
                joined += nv[i];
                nv[i] = 0;
                link[tail[p]] = i;
                tail[p] = tail[i];
                continue;
            }
            list[to] = list[middle]; /* p among its elements: something has left the list, so there is room */
            list[middle] = list[a];
            list[a] = p;
            elen[i] = middle - a + 1;
            len[i] = to - a + 1;
            deg[i] = d < deg[i] ? d : deg[i];
            hash[i] = h % n;
            hnext[i] = hhead[hash[i]];
            hhead[hash[i]] = i;
        }
        mark += n + 1;
        for (int64_t q = start; q < used; q++) { /* those with the same list become one */
            int64_t i = sets[q];
            if (!nv[i])
                continue;
            int64_t first_of = hhead[hash[i]];
            hhead[hash[i]] = -1;
            for (i = first_of; i >= 0 && hnext[i] >= 0; i = hnext[i], tag++) {
                for (int64_t k = at[i] + 1; k < at[i] + len[i]; k++)
                    seen[list[k]] = tag;
                for (int64_t before = i, j = hnext[i]; j >= 0; j = hnext[before]) {
                    int same = len[j] == len[i] && elen[j] == elen[i];
                    for (int64_t k = at[j] + 1; same && k < at[j] + len[j]; k++)
                        same = seen[list[k]] == tag;
                    if (same) {
                        nv[i] += nv[j];
                        nv[j] = 0;
                        link[tail[i]] = j;
                        tail[i] = tail[j];
                        hnext[before] = hnext[j];
                    } else
                        before = j;
                }
            }
        }
        done += its;
        int64_t kept = start;
        for (int64_t q = start; q < used; q++) {
            int64_t i = sets[q];
            if (!nv[i])
                continue;
            nv[i] = -nv[i];
            int64_t d = deg[i] + joined - nv[i], most = n - done - nv[i];
            deg[i] = d = d < most ? d : most;
            next[i] = head[d];
            last[i] = -1;
            if (next[i] >= 0)
                last[next[i]] = i;
            head[d] = i;
            least = d < least ? d : least;
            sets[kept++] = i;
        }
        from[p] = start;
        count[p] = kept - start;
        used = kept;
        size[p] = joined;
        w[p] = kept > start;
        nv[p] = 0;
        own[p] = its;
        seq[pivots++] = p;
    }
    /* fronts into their parents, from the leaves up: `hash` is now the front each pivot went into */
    for (int64_t k = 0; k < pivots; k++)
        hash[seq[k]] = seq[k];
    for (int64_t k = 0; k < pivots; k++) {
        int64_t s = seq[k], q = into[s];
        if (q >= 0 && work(own[s] + own[q], size[q]) <= work(own[s], size[s]) + work(own[q], size[q]) + over) {
            own[q] += own[s];
            hash[s] = q;
        }
    }
    for (int64_t k = pivots - 1; k >= 0; k--) /* parents before children */
        hash[seq[k]] = hash[hash[seq[k]]];
    fronts = filled = 0;
    for (int64_t k = 0; k < pivots; k++)
        if (hash[seq[k]] == seq[k]) {
            first[fronts++] = filled;
            at[seq[k]] = filled;
            filled += own[seq[k]];
        }
    first[fronts] = filled;
    for (int64_t k = 0; k < pivots; k++)
        for (int64_t i = seq[k]; i >= 0; i = link[i])
            order[at[hash[seq[k]]]++] = i;
end:
    free(room);
    free(sets);
    return fronts;
}

static int rising(const void *a, const void *b)
{
    int64_t p = *(const int64_t *)a, q = *(const int64_t *)b;
    return (p > q) - (p < q);
}

/* adds to the `total` numbers in `bound` those from `end` on that front s has not taken yet; -1 beyond `room` */
static int64_t taken(const int64_t *from, const int64_t *to, int64_t end, int64_t s, int64_t *mark, int64_t *bound,
                     int64_t total, int64_t room)
{
    for (; from < to; from++) {
        if (*from < end || mark[*from] == s)
            continue;
        if (total == room)
            return -1;
        mark[*from] = s;
        bound[total++] = *from;
    }
    return total;
}

/* What each front reaches beyond its own nodes when the ones before it are eliminated: bound[reach[s]] to
   bound[reach[s + 1]], rising, and the front that the first of them belongs to (`parent`), -1 where there is none.
   Returns how many there are, or -1 where `room` is too small and -2 where memory ends. */
int64_t reaches(int64_t count, const int64_t *first, const int64_t *start, const int64_t *rows, int64_t *parent,
                int64_t *reach, int64_t *bound, int64_t room)
{
    int64_t nodes = first[count], total = 0;
    int64_t *mark = malloc((nodes + 1) * sizeof *mark), *front = malloc((nodes + 1) * sizeof *front),
            *kid = malloc((count + 1) * sizeof *kid), *next = malloc((count + 1) * sizeof *next);
    if (mark && front && kid && next) {
        reach[0] = 0;
        for (int64_t s = 0; s < count; s++) {
            kid[s] = -1;
            for (int64_t i = first[s]; i < first[s + 1]; i++) {
                mark[i] = -1;
                front[i] = s;
            }
        }
        for (int64_t s = 0; s < count; s++) {
            int64_t end = first[s + 1];
            total = taken(rows + start[first[s]], rows + start[end], end, s, mark, bound, total, room);
            for (int64_t k = kid[s]; k >= 0 && total >= 0; k = next[k])
                total = taken(bound + reach[k], bound + reach[k + 1], end, s, mark, bound, total, room);
            if (total < 0)
                break;
            qsort(bound + reach[s], total - reach[s], sizeof *bound, rising);
            reach[s + 1] = total;
            parent[s] = total > reach[s] ? front[bound[reach[s]]] : -1;
            if (parent[s] >= 0) {
                next[s] = kid[parent[s]];
                kid[parent[s]] = s;
            }
        }
    } else
        total = -2;
    free(mark);
    free(front);
    free(kid);
    free(next);
    return total;
}

/* where the block (row, column) stands, both in the order of elimination and row >= column; -1 where there is none */
static int64_t slot(const int64_t *start, const int64_t *rows, int64_t row, int64_t column)
{
    int64_t a = start[column], b = start[column + 1];
    while (a < b) {
        int64_t middle = (a + b) / 2;
        if (rows[middle] < row)
            a = middle + 1;
        else
            b = middle;
    }
    return a < start[column + 1] && rows[a] == row ? a : -1;
}

/* adds the stiffness of cubes (24 x 24); `at`: the place of each corner in the order, -1 for one that is held. Returns
   how many blocks had no place. */
int64_t gather_cells(const double *K, const int64_t *at, int64_t count, const int64_t *start, const int64_t *rows,
                     double *values)
{
    int64_t lost = 0;
    for (int64_t c = 0; c < count; c++)
        for (int a = 0; a < 8; a++)
            for (int b = 0; b < 8; b++) {
                int64_t row = at[8 * c + a], column = at[8 * c + b];
                if (row < column || column < 0)
                    continue;
                int64_t s = slot(start, rows, row, column);
                if (s < 0) {
                    lost++;
                    continue;
                }
                const double *from = K + 576 * c + 24 * 3 * a + 3 * b;
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++)
                        values[9 * s + 3 * i + j] += from[24 * i + j];
            }
    return lost;
}

/* adds the stiffness of pairs of points (12 x 12), each point carried by four nodes with its shares of them */
int64_t gather_pairs(const double *H, const int64_t *pairs, int64_t count, const int64_t *at, const double *share,
                     const int64_t *start, const int64_t *rows, double *values)
{
    int64_t lost = 0;
    for (int64_t p = 0; p < count; p++)
        for (int m = 0; m < 16; m++) {
            int64_t row = at[4 * pairs[4 * p + m / 4] + m % 4];
            double sm = share[4 * pairs[4 * p + m / 4] + m % 4];
            if (row < 0 || sm == 0)
                continue;
            for (int n = 0; n < 16; n++) {
                int64_t column = at[4 * pairs[4 * p + n / 4] + n % 4];
                double both = sm * share[4 * pairs[4 * p + n / 4] + n % 4];
                if (column < 0 || row < column || both == 0)
                    continue;
                int64_t s = slot(start, rows, row, column);
                if (s < 0) {
                    lost++;
                    continue;
                }
                const double *from = H + 144 * p + 12 * 3 * (m / 4) + 3 * (n / 4);
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++)
                        values[9 * s + 3 * i + j] += both * from[12 * i + j];
            }
        }
    return lost;
}

typedef void (*potrf_)(char *, int *, double *, int *, int *);
typedef void (*trsm_)(char *, char *, char *, char *, int *, int *, double *, double *, int *, double *, int *);
typedef void (*syrk_)(char *, char *, int *, int *, double *, double *, int *, double *, double *, int *);
typedef void (*gemm_)(char *, char *, int *, int *, int *, double *, double *, int *, double *, int *, double *, double *,
                      int *);

/* Fronts in the order of elimination, each after its children: `first` their pivots (blocks), `bound` the later blocks
   they reach, `panel` where the columns of each begin in L (by columns, pivots and then bound). `own`: the fronts to
   work on; `update` holds what each leaves for its parent. Returns 0, or 1 + the front that is not positive. */
int64_t factorize(const int64_t *own, int64_t count, const int64_t *first, const int64_t *reach, const int64_t *bound,
                  const int64_t *children, const int64_t *child, const int64_t *panel, const int64_t *start,
                  const int64_t *rows, const double *values, double *L, double **update, potrf_ potrf, trsm_ trsm,
                  syrk_ syrk)
{
    double one = 1, minus = -1;
    for (int64_t q = 0; q < count; q++) {
        int64_t s = own[q], begin = first[s], pivots = first[s + 1] - begin, beyond = reach[s + 1] - reach[s];
        const int64_t *later = bound + reach[s];
        int n1 = (int)(3 * pivots), n2 = (int)(3 * beyond), tall = n1 + n2, info = 0;
        double *P = L + panel[s], *U = n2 ? calloc((size_t)n2 * n2, sizeof *U) : 0;
        if (n2 && !U)
            return -1;
        memset(P, 0, (size_t)tall * n1 * sizeof *P);
        for (int64_t c = 0; c < pivots; c++) { /* the matrix's own blocks: rows and bound both rise */
            int64_t k = 0;
            for (int64_t b = start[begin + c]; b < start[begin + c + 1]; b++) {
                int64_t row = rows[b], at;
                if (row < begin + pivots)
                    at = row - begin;
                else {
                    while (later[k] < row)
                        k++;
                    at = pivots + k;
                }
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++)
                        P[(3 * c + j) * tall + 3 * at + i] = values[9 * b + 3 * i + j];
            }
        }
        for (int64_t n = children[s]; n < children[s + 1]; n++) {
            int64_t from = child[n], size = reach[from + 1] - reach[from], k = 0;
            const int64_t *its = bound + reach[from];
            double *V = update[from];
            if (!size)
                continue;
            int64_t *place_ = malloc(size * sizeof *place_);
            if (!place_)
                return -1;
            for (int64_t i = 0; i < size; i++) {
                if (its[i] < begin + pivots)
                    place_[i] = 3 * (its[i] - begin);
                else {
                    while (later[k] < its[i])
                        k++;
                    place_[i] = 3 * (pivots + k);
                }
            }
            for (int64_t j = 0; j < size; j++)
                for (int b = 0; b < 3; b++) {
                    int64_t column = place_[j] + b;
                    double *to = column < n1 ? P + column * tall : U + (column - n1) * n2 - n1;
                    const double *source = V + (3 * j + b) * 3 * size;
                    for (int64_t i = j; i < size; i++)
                        for (int a = 0; a < 3; a++)
                            to[place_[i] + a] += source[3 * i + a];
                }
            free(place_);
            free(V);
            update[from] = 0;
        }
        update[s] = U;
        potrf("L", &n1, P, &tall, &info);
        if (info)
            return 1 + s;
        if (n2) {
            trsm("R", "L", "T", "N", &n2, &n1, &one, P, &tall, P + n1, &tall);
            syrk("L", "N", &n2, &n1, &minus, P + n1, &tall, &one, U, &n2);
        }
    }
    return 0;
}

void release(double **update, int64_t count)
{
    for (int64_t s = 0; s < count; s++) {
        free(update[s]);
        update[s] = 0;
    }
}

/* L L^T x = b in place for as many `sides` as there are, one below the other, in the order of elimination. On the way down
   a front that none of them has reached yet is passed over: a push at a few nodes meets only the fronts above them. With
   `half` it ends there, at L^-1 b. */
void substitute(int64_t count, const int64_t *first, const int64_t *reach, const int64_t *bound, const int64_t *panel,
                double *L, double *x, int64_t sides, double *held, int half, trsm_ trsm, gemm_ gemm)
{
    double one = 1, minus = -1, zero = 0;
    int m = (int)sides, n = (int)(3 * first[count]);
    for (int back = 0; back < (half ? 1 : 2); back++)
        for (int64_t q = 0; q < count; q++) {
            int64_t s = back ? count - 1 - q : q;
            const int64_t *later = bound + reach[s];
            int n1 = (int)(3 * (first[s + 1] - first[s])), n2 = (int)(3 * (reach[s + 1] - reach[s])), tall = n1 + n2;
            double *P = L + panel[s], *y = x + 3 * first[s];
            if (!back) {
                int some = 0;
                for (int64_t k = 0; k < m && !some; k++)
                    for (int i = 0; i < n1 && !some; i++)
                        some = y[k * n + i] != 0;
                if (!some)
                    continue;
                trsm("L", "L", "N", "N", &n1, &m, &one, P, &tall, y, &n);
                if (!n2)
                    continue;
                gemm("N", "N", &n2, &m, &n1, &one, P + n1, &tall, y, &n, &zero, held, &n2);
                for (int64_t k = 0; k < m; k++)
                    for (int64_t i = 0; i < n2; i++)
                        x[k * n + 3 * later[i / 3] + i % 3] -= held[k * n2 + i];
            } else {
                for (int64_t k = 0; k < m; k++)
                    for (int64_t i = 0; i < n2; i++)
                        held[k * n2 + i] = x[k * n + 3 * later[i / 3] + i % 3];
                if (n2)
                    gemm("T", "N", &n1, &m, &n2, &minus, P + n1, &tall, held, &n2, &one, y, &n);
                trsm("L", "L", "T", "N", &n1, &m, &one, P, &tall, y, &n);
            }
        }
}
