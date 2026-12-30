#include <float.h>
#include <math.h>
#include <stdint.h>

static double dot(const double a[3], const double b[3]) {
    return a[0] * b[0] + a[2] * b[2] + a[1] * b[1];
}

static void difference(const double a[3], const double b[3], double out[3]) {
    for (int k = 0; k < 3; k++) out[k] = a[k] - b[k];
}

static void project(const double p[3], const double a[3], const double b[3], const double c[3], double q[3]) {
    double u[3], v[3], w[3];
    difference(b, a, u);
    difference(c, a, v);
    difference(p, a, w);
    const double uu = dot(u, u), uv = dot(u, v), vv = dot(v, v), wu = dot(w, u), wv = dot(w, v);
    const double wide = fmax(uu * vv - uv * uv, 1e-300);
    const double s = (vv * wu - uv * wv) / wide, t = (uu * wv - uv * wu) / wide;
    if (s >= 0 && t >= 0 && s + t <= 1) {
        for (int k = 0; k < 3; k++) q[k] = a[k] + s * u[k] + t * v[k];
        return;
    }
    const double *start[] = {a, b, a}, *end[] = {b, c, c};
    double best = INFINITY;
    for (int i = 0; i < 3; i++) {
        double edge[3], side[3];
        difference(end[i], start[i], edge);
        difference(p, start[i], w);
        double h = dot(w, edge) / fmax(dot(edge, edge), 1e-300);
        h = h < 0 ? 0 : h > 1 ? 1 : h;
        for (int k = 0; k < 3; k++) side[k] = start[i][k] + h * edge[k];
        difference(p, side, w);
        const double d = dot(w, w);
        if (!i || d < best) {
            best = d;
            for (int k = 0; k < 3; k++) q[k] = side[k];
        }
    }
}

void onto(const double *points, const double *triangles, const double *normals, const double *face_normals,
          const int64_t *which, int64_t count, int64_t around, double aside, double *out) {
    for (int64_t i = 0; i < count; i++) {
        double best = INFINITY;
        const double *p = points + 3 * i;
        for (int64_t j = 0; j < around; j++) {
            const int64_t f = which[i * around + j];
            const double *a = triangles + 9 * f;
            double q[3], w[3];
            project(p, a, a + 3, a + 6, q);
            difference(q, p, w);
            const double distance = sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
            const double penalty = fmax(0.1 - dot(normals + 3 * i, face_normals + 3 * f), 0);
            const double d = distance + aside * penalty;
            if (!j || d < best) {
                best = d;
                for (int k = 0; k < 3; k++) out[3 * i + k] = q[k];
            }
        }
    }
}

void round_corner(const double *p, const int64_t *faces, const int64_t *ring, const int64_t *points,
                  const int64_t *face, int64_t count, int64_t width, int64_t *other, double *weight) {
    for (int64_t i = 0; i < count; i++) {
        const double *x = p + 3 * points[i];
        const int64_t *original = faces + 3 * face[i];
        const int64_t *nearby = ring + width * face[i];
        double here[3], dx[3];
        project(x, p + 3 * original[0], p + 3 * original[1], p + 3 * original[2], here);
        difference(here, x, dx);
        double d = dot(dx, dx), limit = sqrt(d) * (5.0 / 3.0);
        for (int64_t j = 0; j < width; j++) {
            const int64_t k = nearby[j];
            if (k == face[i]) continue;
            const int64_t *f = faces + 3 * k;
            const double *a = p + 3 * f[0], *b = p + 3 * f[1], *c = p + 3 * f[2];
            int far = 0;
            for (int m = 0; m < 3; m++) {
                double low = x[m] - limit, high = x[m] + limit;
                far |= ((a[m] < low) & (b[m] < low) & (c[m] < low)) |
                       ((a[m] > high) & (b[m] > high) & (c[m] > high));
            }
            if (far) continue;
            int common = 0;
            for (int m = 0; m < 3; m++)
                common += (f[m] == original[0]) | (f[m] == original[1]) | (f[m] == original[2]);
            if (common != 1) continue;
            double q[3], w[3], gap[3];
            project(x, a, b, c, q);
            difference(q, x, w);
            difference(here, q, gap);
            double diff = 4 * fabs(dot(w, w) - d);
            double span = dot(gap, gap);
            if (span > diff && span > DBL_EPSILON * d && (1.0 - diff / span) > weight[i]) {
                weight[i] = 1.0 - diff / span;
                other[i] = k;
            }
        }
    }
}

void glide(const double *p, const int64_t *faces, const int64_t *ring, const int64_t *points,
           int64_t count, int64_t width, int64_t strides, int64_t *face) {
    for (int64_t i = 0; i < count; i++) {
        const double *x = p + 3 * points[i];
        for (int64_t step = 0; step < strides; step++) {
            const int64_t current = face[i];
            int64_t nearest = current;
            const int64_t *origin = faces + 3 * current, *nearby = ring + width * current;
            double here = INFINITY, low[3], high[3];
            for (int64_t j = 0; j < width; j++) {
                if (nearby[j] != current) continue;
                double q[3], w[3];
                project(x, p + 3 * origin[0], p + 3 * origin[1], p + 3 * origin[2], q);
                difference(q, x, w);
                here = sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
                break;
            }
            double best = here;
            for (int m = 0; m < 3; m++) {
                low[m] = x[m] - here - 1e-9;
                high[m] = x[m] + here + 1e-9;
            }
            for (int64_t j = 0; j < width; j++) {
                const int64_t k = nearby[j];
                if (k == current) continue;
                const int64_t *f = faces + 3 * k;
                const double *a = p + 3 * f[0], *b = p + 3 * f[1], *c = p + 3 * f[2];
                int far = 0;
                for (int m = 0; m < 3; m++)
                    far |= ((a[m] < low[m]) & (b[m] < low[m]) & (c[m] < low[m])) |
                           ((a[m] > high[m]) & (b[m] > high[m]) & (c[m] > high[m]));
                if (far) continue;
                double q[3], w[3];
                project(x, a, b, c, q);
                difference(q, x, w);
                const double d = sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
                if (d < best) {
                    best = d;
                    nearest = k;
                }
            }
            if (!(best < here - 1e-9)) break;
            face[i] = nearest;
        }
    }
}

struct bounds { double lo[3], hi[3]; };

static double off(const struct bounds *box, const double *point) {
    double d = 0;
    for (int i = 0; i < 3; i++) {
        const double a = box->lo[i] - point[i], b = point[i] - box->hi[i];
        const double far = a > b ? a : b;
        if (far > 0) d += far * far;
    }
    return d;
}

void covered(const double *p, const int64_t *faces, const int64_t *order, int64_t n, struct bounds *boxes) {
    for (int64_t j = 0; j < n; j++) {
        const int64_t *f = faces + 3 * order[j];
        const double *a = p + 3 * f[0], *b = p + 3 * f[1], *c = p + 3 * f[2];
        for (int i = 0; i < 3; i++) {
            const double lo = a[i] < b[i] ? a[i] : b[i], hi = a[i] > b[i] ? a[i] : b[i];
            boxes[j+n].lo[i] = lo < c[i] ? lo : c[i];
            boxes[j+n].hi[i] = hi > c[i] ? hi : c[i];
        }
    }
    for (int64_t j = n-1; j > 0; j--) {
        const struct bounds *a = boxes + 2*j, *b = a+1;
        for (int i = 0; i < 3; i++) {
            boxes[j].lo[i] = a->lo[i] < b->lo[i] ? a->lo[i] : b->lo[i];
            boxes[j].hi[i] = a->hi[i] > b->hi[i] ? a->hi[i] : b->hi[i];
        }
    }
}

void facing(const double *p, const int64_t *faces, const int64_t *order, int64_t n, struct bounds *boxes,
            const double *x, const double *normal, const int64_t *test, int64_t count, double reach,
            double *far, double *cosine, int64_t *face) {
    if (!n) return;
    covered(p,faces,order,n,boxes);
    double span = 1.0;
    for (int k = 0; k < 3; k++)
        span = fmax(span, fmax(fabs(boxes[1].lo[k]), fabs(boxes[1].hi[k])));
    const double slack = 16 * DBL_EPSILON * span;
    for (int64_t j = 0; j < count; j++) {
        const int64_t i = test[j];
        const double *point = x + 3*i;
        double d = reach, co = 0, pending[64];
        double best = (d + slack) * (d + slack);
        if (off(boxes+1,point) > best) continue;
        int64_t stack[64], top = 1, which = -1;
        stack[0] = 1, pending[0] = 0;
        while (top > 0) {
            const int64_t here = stack[--top];
            if (pending[top] > best) continue;
            if (here < n) {
                const int64_t a = 2 * here, b = a + 1;
                const double da = off(boxes+a,point), db = off(boxes+b,point);
                if (da <= best && db <= best) {
                    stack[top] = da < db ? b : a, pending[top++] = da < db ? db : da;
                    stack[top] = da < db ? a : b, pending[top++] = da < db ? da : db;
                } else if (da <= best || db <= best) {
                    stack[top] = da < db ? a : b, pending[top++] = da < db ? da : db;
                }
                continue;
            }
            const int64_t f = order[here-n], *tri = faces+3*f;
            double q[3], w[3];
            project(point,p+3*tri[0],p+3*tri[1],p+3*tri[2],q);
            difference(q,point,w);
            const double length = sqrt(w[0]*w[0] + w[1]*w[1] + w[2]*w[2]);
            if (length > d || (length == d && f >= which)) continue;
            const double along = dot(w,normal+3*i)/(length > 1e-12 ? length : 1e-12);
            co = along, d = length, which = f;
            best = (d + slack) * (d + slack);
        }
        if (which >= 0) far[i] = d, face[i] = which, cosine[i] = co;
    }
}


static double inward(const double *x, const double *a, const double *b, const double *apex) {
    double edge[3], high[3], r[3];
    difference(b, a, edge);
    difference(apex, a, high);
    difference(x, a, r);
    const double along = dot(edge, high) / fmax(dot(edge, edge), 1e-100);
    for (int k = 0; k < 3; k++) high[k] -= along * edge[k];
    const double length = sqrt(high[0]*high[0] + high[1]*high[1] + high[2]*high[2]);
    return dot(r, high) / fmax(length, 1e-100);
}

static int64_t across_fold(const double *p, const int64_t *faces, const int64_t *next, const int64_t *corners,
                           const double *x, int64_t face, double *share) {
    const int64_t at = face*3;
    int64_t twin = -1;
    const double *v[3];
    for (int j = 0; j < 3; j++) v[j] = p + 3 * faces[at+j];
    double margin[3];
    for (int j = 0; j < 3; j++)
        margin[j] = inward(x, v[(j+1)%3], v[(j+2)%3], v[j]);
    double one = -1;
    for (int j = 0; j < 3; j++) {
        if (next[at+j] < 0) continue;
        const int a = (j+1)%3, b = (j+2)%3;
        double edge[3], r[3];
        difference(v[b], v[a], edge);
        difference(x, v[a], r);
        const double along = dot(edge, r);
        if (!(along > 0 && along < dot(edge, edge))) continue;
        const double *tip = p + 3 * corners[at+j];
        const double across = inward(x, v[a], v[b], tip);
        if (margin[j] <= 0) {
            if (across <= 0 && twin < 0) twin = next[at+j];
            continue;
        }
        if (across <= 0) continue;
        const double far = fmin(inward(x, v[a], tip, v[b]), inward(x, v[b], tip, v[a]));
        double value = fmin(across, fmin(far, fmin(margin[a], margin[b]))) / margin[j];
        double q[3], step[3];
        if (one < 0) {
            project(x, v[0], v[1], v[2], q);
            difference(q, x, step);
            one = dot(step, step);
        }
        const int64_t *adjacent = faces + 3 * next[at+j];
        project(x, p + 3*adjacent[0], p + 3*adjacent[1], p + 3*adjacent[2], q);
        difference(q, x, step);
        const double two = dot(step, step), part = along / dot(edge, edge);
        for (int k = 0; k < 3; k++) r[k] -= part * edge[k];
        const double distance = dot(r, r), gap = distance - fmax(one, two);
        if (gap > DBL_EPSILON * distance) value = fmax(value, 1 - fabs(one - two) / gap);
        share[j] = fmax(0, value);
    }
    return share[0] || share[1] || share[2] ? -1 : twin;
}

void between(const double *p, const int64_t *faces, const int64_t *next, const int64_t *corners,
             const int64_t *points, int64_t *face, int64_t n, double *share) {
    for (int64_t i = 0; i < n; i++) {
        const double *x = p + 3*points[i];
        int64_t other = across_fold(p, faces, next, corners, x, face[i], share+3*i);
        if (other >= 0) {
            face[i] = other;
            across_fold(p, faces, next, corners, x, other, share+3*i);
        }
    }
}

static double turn(const double *p, const int64_t *faces, const int64_t *order, int64_t n, const struct bounds *boxes,
                   const double *x, double eps) {
    double sum = 0;
    int64_t stack[64], top = 1;
    stack[0] = 1;
    while (top > 0) {
        const int64_t node = stack[--top];
        const struct bounds *box = boxes + node;
        if (x[0] < box->lo[0]-eps || x[0] > box->hi[0]+eps || x[1] < box->lo[1]-eps || x[1] > box->hi[1]+eps ||
            x[2] > box->hi[2]+eps) continue;
        if (node < n) {
            stack[top++] = 2*node;
            stack[top++] = 2*node+1;
            continue;
        }
        const int64_t *f = faces + 3*order[node-n];
        double a[3], b[3], c[3];
        difference(p + 3*f[0],x,a);
        difference(p + 3*f[1],x,b);
        difference(p + 3*f[2],x,c);
        const double u = b[0]*c[1] - b[1]*c[0], v = c[0]*a[1] - c[1]*a[0], w = a[0]*b[1] - a[1]*b[0];
        const double band = eps*((box->hi[0]-box->lo[0]) + (box->hi[1]-box->lo[1]) + eps);
        if ((u < -band || v < -band || w < -band) && (u > band || v > band || w > band)) continue;
        if (fabs(u) <= band || fabs(v) <= band || fabs(w) <= band) return NAN;
        const double above = u*a[2] + v*b[2] + w*c[2];
        if (fabs(above) <= eps*fabs(u+v+w) + band*(fabs(a[2])+fabs(b[2])+fabs(c[2]))) return NAN;
        if ((above > 0) == (u > 0)) sum += u > 0 ? 1 : -1;
    }
    return sum;
}

static double back(const double x[3]) {
    const double r = x[0]*x[0] + x[1]*x[1], length = sqrt(r + x[2]*x[2]);
    return x[2] > 0 ? r/(length + x[2]) : length - x[2];
}

void turns(const double *p, const int64_t *faces, const int64_t *order, int64_t n, const struct bounds *boxes,
           const int64_t *edges, int64_t count, const double *points, int64_t size, double *out) {
    double span = 1.0;
    for (int k = 0; k < 3; k++)
        span = fmax(span, fmax(fabs(boxes[1].lo[k]), fabs(boxes[1].hi[k])));
    const double eps = 64 * DBL_EPSILON * span;
    for (int64_t i = 0; i < size; i++) {
        const double *x = points + 3*i;
        double hits = turn(p,faces,order,n,boxes,x,eps), rim = 0;
        for (int64_t j = 0; j < count; j++) {
            double a[3], b[3];
            difference(p + 3*edges[2*j],x,a);
            difference(p + 3*edges[2*j+1],x,b);
            const double area = a[1]*b[0] - a[0]*b[1], base = back(a)*back(b) + a[0]*b[0] + a[1]*b[1];
            if (fabs(area) <= eps*(fabs(a[0])+fabs(a[1])+fabs(b[0])+fabs(b[1])) && base <= 0) {
                hits = NAN;
                break;
            }
            rim += atan2(area,base);
        }
        out[i] = hits + rim / 6.283185307179586;
    }
}
