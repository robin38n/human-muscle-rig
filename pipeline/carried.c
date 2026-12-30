#include <math.h>
#include <stdint.h>

#define VOXEL_TO_A_CORNER_OF_ANOTHER 2.6

typedef struct {
    int64_t low, high;
    double less, more;
} Between;

static inline Between between(double at, int64_t count) {
    const double last = (double)(count - 1), held = at < 0 ? 0 : at > last ? last : at, cell = floor(held);
    const double less = 1.0 - (held - cell);
    const int64_t low = (int64_t)cell;
    return (Between){low, low + 1 < count ? low + 1 : low, less, 1.0 - less};
}

static inline double corner(double value, double x, double y, double z) { return value * x * y * z; }

#define READS(read, type)                                                                                     \
    static inline type read(const type *field, const int64_t *shape, int64_t wide, const Between *at) {       \
        const Between x = at[0], y = at[1], z = at[2];                                                        \
        const int64_t line = shape[2], plane = shape[1] * line;                                               \
        const type *a = field + x.low * plane * wide, *b = field + x.high * plane * wide;                     \
        const int64_t ll = (y.low * line + z.low) * wide, lh = (y.low * line + z.high) * wide;                \
        const int64_t hl = (y.high * line + z.low) * wide, hh = (y.high * line + z.high) * wide;              \
        double sum = 0;                                                                                       \
        sum += corner(a[ll], x.less, y.less, z.less);                                                         \
        sum += corner(a[lh], x.less, y.less, z.more);                                                         \
        sum += corner(a[hl], x.less, y.more, z.less);                                                         \
        sum += corner(a[hh], x.less, y.more, z.more);                                                         \
        sum += corner(b[ll], x.more, y.less, z.less);                                                         \
        sum += corner(b[lh], x.more, y.less, z.more);                                                         \
        sum += corner(b[hl], x.more, y.more, z.less);                                                         \
        sum += corner(b[hh], x.more, y.more, z.more);                                                         \
        return (type)sum;                                                                                     \
    }

READS(read, float)
READS(read_double, double)

void followed(int64_t n, const double *asked, int64_t rounds, double step, double enough, const float *shift,
              const int64_t *shape, const double *origin, double spacing, double *found) {
    for (int64_t i = 0; i < n; i++, asked += 3, found += 3)
        for (int64_t round = 0; round < rounds; round++) {
            const double side = found[0] > 0 ? -1.0 : 1.0, at[3] = {found[0] * side, found[1], found[2]};
            Between cell[3];
            double off = 0;
            for (int k = 0; k < 3; k++) cell[k] = between((at[k] - origin[k]) / spacing - 0.5, shape[k]);
            for (int k = 0; k < 3; k++) {
                const double moved = at[k] + (double)read(shift + k, shape, 3, cell);
                const double delta = (k == 0 ? moved * side : moved) - asked[k];
                found[k] -= step * delta;
                off = fabs(delta) > off ? fabs(delta) : off;
            }
            if (!(off > enough)) break;
        }
}

typedef struct {
    int64_t size[3];
    const int64_t *low[3];
    const double *share[3];
    const float *way;
    const int64_t *shape;
    double far;
} Block;

static Block block_of(const int64_t *size, const int64_t *low, const double *share, const float *way,
                      const int64_t *shape, double far) {
    Block b = {.way = way, .shape = shape, .far = far};
    for (int a = 0; a < 3; low += size[a], share += size[a], a++)
        b.size[a] = size[a], b.low[a] = low, b.share[a] = share;
    return b;
}

static inline double mixed(double below, double above, double share) { return below + share * (above - below); }

static void sources(const Block *b, int64_t x, int64_t y, double (*line)[3]) {
    const int64_t deep = b->shape[2], plane = b->shape[1] * deep, *z = b->low[2];
    const float *at = b->way + 3 * (b->low[0][x] * plane + b->low[1][y] * deep + z[0]);
    const double first = b->share[0][x], second = b->share[1][y];
    double *out = line[0];
    for (int64_t k = 0; k < 3 * (z[b->size[2] - 1] - z[0] + 2); k++) {
        const double below = mixed(at[k], at[k + 3 * plane], first);
        out[k] = mixed(below, mixed(at[k + 3 * deep], at[k + 3 * (deep + plane)], first), second);
    }
}

static inline int64_t alike(const Block *b, int64_t z) {
    int64_t end = z + 1;
    while (end < b->size[2] && b->low[2][end] == b->low[2][z]) end++;
    return end;
}

void within(const int64_t *size, const int64_t *low, const double *share, const float *way, const int64_t *ways,
            double far, const float *field, const int64_t *shape, const double *origin, double spacing,
            double (*line)[3], uint8_t *out) {
    const Block b = block_of(size, low, share, way, ways, far);
    for (int64_t x = 0; x < size[0]; x++)
        for (int64_t y = 0; y < size[1]; y++, out += size[2]) {
            sources(&b, x, y, line);
            for (int64_t z = 0, end; z < size[2]; z = end) {
                const double *from = line[b.low[2][z] - b.low[2][0]], *to = from + 3;
                end = alike(&b, z);
                if (from[0] >= far || to[0] >= far) continue;
                for (int64_t v = z; v < end; v++) {
                    Between cell[3];
                    int inside = 1;
                    for (int k = 0; k < 3; k++) {
                        const double at = ((double)(float)mixed(from[k], to[k], b.share[2][v]) - origin[k]) / spacing - 0.5;
                        inside &= at >= 0 && at <= (double)(shape[k] - 1);
                        cell[k] = between(at, shape[k]);
                    }
                    out[v] |= inside && read(field, shape, 1, cell) > 0.5f;
                }
            }
        }
}

void taken(const int64_t *size, const int64_t *low, const double *share, const float *way, const int64_t *ways,
           double far, const float *field, const int64_t *shape, const int64_t *begin, double h, double reach,
              double (*line)[3], int64_t *found, float *depth, int64_t *many) {
    const Block b = block_of(size, low, share, way, ways, far);
    const float each = (float)h;
    int64_t count = 0;
    for (int64_t x = 0; x < size[0]; x++)
        for (int64_t y = 0; y < size[1]; y++) {
            sources(&b, x, y, line);
            for (int64_t z = 0, end; z < size[2]; z = end) {
                const double *from = line[b.low[2][z] - b.low[2][0]], *to = from + 3;
                Between middle[3];
                double wide = 0;
                end = alike(&b, z);
                if (from[0] >= far || to[0] >= far) continue;
                for (int k = 0; k < 3; k++) {
                    const double half = (to[k] - from[k]) / (2 * h);
                    middle[k] = between(from[k] / h + half - (double)begin[k], shape[k]);
                    wide += half * half;
                }
                const double empty = sqrt(wide) + VOXEL_TO_A_CORNER_OF_ANOTHER;
                const float off = field[(middle[0].low * shape[1] + middle[1].low) * shape[2] + middle[2].low];
                if (empty <= reach && off > h * (empty - 0.5)) continue;
                for (int64_t v = z; v < end; v++) {
                    Between cell[3];
                    for (int k = 0; k < 3; k++) {
                        const float at = (float)mixed(from[k], to[k], b.share[2][v]);
                        cell[k] = between((double)(at / each - (float)begin[k] - 0.5f), shape[k]);
                    }
                    const float d = read(field, shape, 1, cell);
                    if (d <= 0) found[count] = (x * size[1] + y) * size[2] + v, depth[count++] = d;
                }
            }
        }
    many[0] = count;
}

static inline double on_a_plane(const double *field, int64_t line, Between y, Between z) {
    const double *a = field + y.low * line, *b = field + y.high * line;
    double sum = 0;
    sum += a[z.low] * y.less * z.less;
    sum += a[z.high] * y.less * z.more;
    sum += b[z.low] * y.more * z.less;
    sum += b[z.high] * y.more * z.more;
    return sum;
}

void came(int64_t n, const double *at, int64_t rounds, double side, double reach, double h, const int64_t *shape,
          const double *depth, const double *gives, const double *lack, const double *way, double *source) {
    const int64_t all = shape[0] * shape[1] * shape[2];
    for (int64_t i = 0; i < n; i++, at += 3, source += 3) {
        for (int k = 0; k < 3; k++) source[k] = at[k];
        for (int64_t round = 0; round < rounds; round++) {
            Between cell[3];
            int moved = 0;
            for (int k = 0; k < 3; k++) cell[k] = between(source[k], shape[k]);
            const double deep = side * read_double(depth, shape, 1, cell);
            const double near = 1.0 - (deep > 0 ? deep : 0.0) / reach, share = near < 0 ? 0.0 : near > 1 ? 1.0 : near;
            const double much = on_a_plane(lack, shape[2], cell[1], cell[2]) * read_double(gives, shape, 1, cell);
            for (int k = 0; k < 3; k++) {
                const double by = side * (much * (share * share)) * read_double(way + k * all, shape, 1, cell);
                const double from = at[k] - by / h;
                moved |= from != source[k];
                source[k] = from;
            }
            if (!moved) break;
        }
    }
}

void pulls(int64_t pairs, const int64_t *i, const int64_t *j, const double *weight, const int64_t *index, int64_t axis,
           double half, const float *stretch, const double *fixed, double *right) {
    for (int back = 0; back < 2; back++) {
        const int64_t *own = back ? j : i, *other = back ? i : j;
        for (int64_t n = 0; n < pairs; n++) {
            const int64_t at = index[own[n]], held = index[other[n]] < 0;
            const double much = half * weight[n];
            if (at < 0) continue;
            for (int k = 0; k < 3; k++) {
                const float both = stretch[9 * i[n] + 3 * k + axis] + stretch[9 * j[n] + 3 * k + axis];
                right[3 * at + k] += back ? (double)both * much : -((double)both * much);
                if (held) right[3 * at + k] += weight[n] * fixed[3 * other[n] + k];
            }
        }
    }
}
