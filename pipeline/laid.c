#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __FP_FAST_FMA
#define ADDED_AS_SCIPY_ROUNDS(sum, a, b) fma(a, b, sum)
#else
#define ADDED_AS_SCIPY_ROUNDS(sum, a, b) ((sum) + (a) * (b))
#endif

enum { POSES = 8 };
static const double STEEPEST = 1.7320508075688772, ROUNDED = 1e-6;
typedef double Beam[POSES];
typedef Beam Way[3];

struct spring { int64_t a, b; double length, longer, shorter; };
struct wall { int64_t a, b, first, last; double thick, thinner, thicker; };
struct part { int64_t of; double much; };
struct spot { double least, most, much, lift, trunk; };
struct cell { Beam at; float corner[8][POSES]; };
struct press {
    int64_t points, faces;
    const int64_t *point, (*face)[3];
    const double (*share)[3];
    const float *fields;
    const struct spot *spots;
    struct cell *cells;
    double *until;
    double h, spacing, sink, settled, shape[3], lo[3];
};
struct tie { int64_t own; double length, rate; };

struct laid {
    int64_t points, joints, poses, blocks, moving, springs, crossed, walls, presses, ties;
    const int64_t *moves;
    const Beam *places;
    const struct spring *spring;
    const int64_t (*cross)[3];
    const struct wall *wall;
    const struct part *fan;
    const struct press *press;
    const struct tie *tie;
    const Way *theirs;
    const int64_t *beside_first, *back_first;
    const struct part *beside, *back;
    const double *alike, *given, *fair, *stay;
    int64_t stays;
};

struct state {
    int64_t steps;
    const double (*pace)[2];
    const uint8_t *may;
    double *w, *first, *second, *pulled;
    Way *x, *slope;
    double *gone;
};

static void reached(const struct laid *s, const struct state *now, const int64_t i) {
    const double *w = now->w + s->joints * i;
    const Beam(*to)[3] = (const Beam(*)[3])(s->places + 3 * s->blocks * s->joints * i);
    for (int64_t b = 0; b < s->blocks; b++) {
        double at[3 * POSES] = {0};
        for (int64_t j = 0; j < s->joints; j++) {
            const double share = w[j], *row = to[j * s->blocks + b][0];
            if (share != 0)
                for (int r = 0; r < 3 * POSES; r++) at[r] = ADDED_AS_SCIPY_ROUNDS(at[r], row[r], share);
        }
        Beam *out = now->x[b * s->points + i], off;
        double far = 0;
        for (int p = 0; p < POSES; p++) {
            const double u = at[3 * p] - out[0][p], v = at[3 * p + 1] - out[1][p], z = at[3 * p + 2] - out[2][p];
            off[p] = u * u + v * v + z * z;
            for (int c = 0; c < 3; c++) out[c][p] = at[3 * p + c];
        }
        for (int p = 0; p < POSES; p++) far = off[p] > far ? off[p] : far;
        now->gone[b * s->points + i] += sqrt(far);
    }
}

static inline void added(double *restrict to, const double *restrict way, const double sign) {
    for (int k = 0; k < 3 * POSES; k++) to[k] += sign * way[k];
}

static void sprung(const struct laid *s, const Way *x, Way *slope) {
    for (int64_t n = 0; n < s->springs; n++) {
        const struct spring g = s->spring[n];
        const Beam *a = x[g.a], *b = x[g.b];
        Way way;
        for (int p = 0; p < POSES; p++) {
            const double u = a[0][p] - b[0][p], v = a[1][p] - b[1][p], w = a[2][p] - b[2][p];
            const double now = sqrt(u * u + v * v + w * w + 1e-12), change = now - g.length;
            const double much = (change > 0 ? g.longer : g.shorter) * change / now;
            way[0][p] = u * much, way[1][p] = v * much, way[2][p] = w * much;
        }
        added(slope[g.a][0], way[0], 1);
        added(slope[g.b][0], way[0], -1);
    }
}

static double free_way(const double room) { return (room - ROUNDED) / STEEPEST; }

static double pressed(const struct press *s, const struct spot *spot, struct cell *cell, const float *fields,
                      const int64_t last, const Beam *x, Beam *out, Beam *settled) {
    const int64_t tall = (int64_t)s->shape[2], wide = (int64_t)s->shape[1] * tall, size = (int64_t)s->shape[0] * wide;
    const double step[3] = {(double)wide, (double)tall, 1};
    Way in;
    Beam at = {0};
    for (int k = 0; k < 3; k++) {
        const double top = s->shape[k] - 1.001, lo = s->lo[k], by = step[k], h = s->h;
        for (int p = 0; p < POSES; p++) {
            double u = x[k][p] / h - lo - 0.5;
            u = fmin(fmax(u, 0), top);
            const double whole = trunc(u);
            in[k][p] = u - whole, at[p] += whole * by;
        }
    }
    int left = 0;
    for (int p = 0; p < POSES; p++) left |= at[p] != cell->at[p];
    if (left)
        for (int p = 0; p < POSES; p++)
            if (at[p] != cell->at[p]) {
                const float *f = fields + (p < last ? p : last) * size + (int64_t)at[p];
                for (int k = 0; k < 4; k++) {
                    const float begin = f[(k & 1) * tall + (k >> 1)];
                    cell->corner[k][p] = begin, cell->corner[4 + k][p] = f[wide + (k & 1) * tall + (k >> 1)] - begin;
                }
                cell->at[p] = at[p];
            }
    Beam much, more, near, rise, ab, cd, room;
    const double least = spot->least, most = spot->most, lift = spot->lift, share = spot->much, sink = s->sink;
    const double sinks = share * sink != 0 ? 0 : INFINITY, stands = share * lift + spot->trunk * s->settled != 0 ? 0 : INFINITY;
    int any = 0;
    const float *a0 = cell->corner[0], *b0 = cell->corner[1], *c0 = cell->corner[2], *d0 = cell->corner[3];
    const float *ax = cell->corner[4], *bx = cell->corner[5], *cx = cell->corner[6], *dx = cell->corner[7];
    for (int p = 0; p < POSES; p++) {
        const double u = in[0][p], v = in[1][p], w = in[2][p];
        const double a = a0[p] + u * ax[p], b = b0[p] + u * bx[p], c = c0[p] + u * cx[p], d = d0[p] + u * dx[p];
        ab[p] = b - a, cd[p] = d - c, near[p] = a + v * ab[p], rise[p] = c + v * cd[p] - near[p];
        const double off = near[p] + w * rise[p], under = least - off, over = off - most;
        much[p] = share * (lift * fmax(over, 0) - sink * fmax(under, 0));
        more[p] = spot->trunk * (s->settled * fmax(over, 0));
        any |= (much[p] != 0) | (more[p] != 0);
        room[p] = fmin(sinks - under, stands - over);
    }
    if (!any) {
        double least_room = room[0];
        for (int p = 1; p < POSES; p++) least_room = fmin(least_room, room[p]);
        return free_way(least_room);
    }
    const double spacing = s->spacing;
    for (int p = 0; p < POSES; p++) {
        const double v = in[1][p], w = in[2][p];
        const float bax = bx[p] - ax[p], dcx = dx[p] - cx[p];
        ab[p] = ((1 - w) * ab[p] + w * cd[p]) / spacing, rise[p] /= spacing;
        cd[p] = ((1 - w) * (ax[p] + v * bax) + w * (cx[p] + v * dcx)) / spacing;
        out[0][p] = cd[p] * much[p], out[1][p] = ab[p] * much[p], out[2][p] = rise[p] * much[p];
    }
    if (s->settled > 0)
        for (int p = 0; p < POSES; p++)
            settled[0][p] = cd[p] * more[p], settled[1][p] = ab[p] * more[p], settled[2][p] = rise[p] * more[p];
    return -INFINITY;
}

static void spread(const int64_t *face, const double *share, const double *restrict way, Way *sum) {
    for (int m = 0; m < 3; m++) {
        double *restrict to = sum[face[m]][0];
        for (int k = 0; k < 3 * POSES; k++) to[k] = ADDED_AS_SCIPY_ROUNDS(to[k], way[k], share[m]);
    }
}

static void gather(const struct laid *s, const Way *sum, Way *slope) {
    for (int64_t n = 0; n < s->moving; n++) added(slope[s->moves[n]][0], sum[s->moves[n]][0], 1);
}

static void carried(const struct laid *s, const struct press *press, const int64_t block, const Way *x,
                    const double *gone, Way *slope, Way *sum, Way *settled) {
    const int64_t each = press->points + press->faces, rest = s->poses - 1 - block * POSES;
    const int64_t last = rest < POSES - 1 ? rest : POSES - 1;
    const float *fields = press->fields + block * POSES * (int64_t)(press->shape[0] * press->shape[1] * press->shape[2]);
    struct cell *cell = press->cells + block * each;
    double *until = press->until + block * each;
    const struct spot *spot = press->spots;
    memset(sum, 0, sizeof(Way) * (size_t)s->points);
    if (press->settled > 0) memset(settled, 0, sizeof(Way) * (size_t)s->points);
    for (int64_t n = 0; n < press->points; n++, cell++, spot++, until++) {
        const int64_t i = press->point[n];
        if (gone[i] > *until) *until = gone[i] + pressed(press, spot, cell, fields, last, x[i], sum[i], settled[i]);
    }
    for (int64_t n = 0; n < press->faces; n++, cell++, spot++, until++) {
        const int64_t *face = press->face[n];
        const double *much = press->share[n];
        const double went = much[0] * gone[face[0]] + much[1] * gone[face[1]] + much[2] * gone[face[2]];
        if (went <= *until) continue;
        const double *a = x[face[0]][0], *b = x[face[1]][0], *c = x[face[2]][0];
        double at[3 * POSES];
        Way way, more;
        for (int k = 0; k < 3 * POSES; k++)
            at[k] = ADDED_AS_SCIPY_ROUNDS(ADDED_AS_SCIPY_ROUNDS(much[0] * a[k], b[k], much[1]), c[k], much[2]);
        *until = went + pressed(press, spot, cell, fields, last, (const Beam *)at, way, more);
        if (*until > -INFINITY) continue;
        spread(face, much, way[0], sum);
        if (press->settled > 0) spread(face, much, more[0], settled);
    }
    gather(s, sum, slope);
    if (press->settled > 0) gather(s, settled, slope);
}

static void thickened(const struct laid *s, const Way *x, Way *crossing, Way *sum) {
    for (int64_t n = 0; n < s->crossed; n++) {
        const Beam *a = x[s->cross[n][0]], *b = x[s->cross[n][1]], *c = x[s->cross[n][2]];
        Beam *out = crossing[n];
        for (int p = 0; p < POSES; p++) {
            const double px = b[0][p] - a[0][p], py = b[1][p] - a[1][p], pz = b[2][p] - a[2][p];
            const double qx = c[0][p] - a[0][p], qy = c[1][p] - a[1][p], qz = c[2][p] - a[2][p];
            out[0][p] = py * qz - pz * qy, out[1][p] = pz * qx - px * qz, out[2][p] = px * qy - py * qx;
        }
    }
    memset(sum, 0, sizeof(Way) * (size_t)s->points);
    for (int64_t n = 0; n < s->walls; n++) {
        const struct wall g = s->wall[n];
        const Beam *a = x[g.a], *b = x[g.b];
        double out[3 * POSES] = {0}, *ox = out, *oy = out + POSES, *oz = out + 2 * POSES;
        for (int64_t f = g.first; f < g.last; f++) {
            const double *way = crossing[s->fan[f].of][0], much = s->fan[f].much;
            for (int k = 0; k < 3 * POSES; k++) out[k] = ADDED_AS_SCIPY_ROUNDS(out[k], way[k], much);
        }
        for (int p = 0; p < POSES; p++) {
            const double u = a[0][p] - b[0][p], v = a[1][p] - b[1][p], w = a[2][p] - b[2][p];
            const double thick = ADDED_AS_SCIPY_ROUNDS(u * ox[p], w, oz[p]) + v * oy[p];
            const double change = thick - g.thick, much = (change < 0 ? g.thinner : g.thicker) * change;
            ox[p] *= much, oy[p] *= much, oz[p] *= much;
        }
        added(sum[g.a][0], out, 1);
        added(sum[g.b][0], out, -1);
    }
}

static void tied(const struct laid *s, const int64_t b, const Way *x, Way *slope) {
    for (int64_t n = 0; n < s->ties; n++) {
        const struct tie g = s->tie[n];
        const Beam *a = x[g.own], *to = s->theirs[b * s->ties + n];
        Beam *out = slope[g.own];
        for (int p = 0; p < POSES; p++) {
            const double u = a[0][p] - to[0][p], v = a[1][p] - to[1][p], w = a[2][p] - to[2][p];
            const double now = sqrt(u * u + v * v + w * w + 1e-12), much = g.rate * (now - g.length) / now;
            out[0][p] += much * u, out[1][p] += much * v, out[2][p] += much * w;
        }
    }
}

static void pulled(const struct laid *s, const int64_t b, const Way *x, const double *gone, Way *slope, Way *sum,
                   Way *settled, Way *crossing) {
    memset(slope, 0, sizeof(Way) * (size_t)s->points);
    sprung(s, x, slope);
    for (int64_t q = 0; q < s->presses; q++) carried(s, s->press + q, b, x, gone, slope, sum, settled);
    tied(s, b, x, slope);
    thickened(s, x, crossing, sum);
    gather(s, sum, slope);
}

static void apart(const struct laid *s, const int64_t i, const double *w, double *out) {
    for (int64_t j = 0; j < s->joints; j++) out[j] = 0;
    for (int64_t n = s->beside_first[i]; n < s->beside_first[i + 1]; n++) {
        const double *other = w + s->joints * s->beside[n].of, much = s->beside[n].much;
        for (int64_t j = 0; j < s->joints; j++) out[j] = ADDED_AS_SCIPY_ROUNDS(out[j], other[j], much);
    }
    for (int64_t j = 0; j < s->joints; j++) out[j] = w[s->joints * i + j] - out[j];
}

static void across(const int64_t joints, const double *alike, const double *way, double *out) {
    double odd[joints];
    for (int64_t j = 0; j < joints; j++) out[j] = odd[j] = 0;
    for (int64_t begin = 0; begin < joints; begin += 8)
        for (int64_t n = 6; n >= 0; n -= 2) {
            const int64_t k = joints - begin >= 8 ? begin + n : begin + 6 - n;
            if (k < joints)
                for (int64_t j = 0; j < joints; j++) out[j] = ADDED_AS_SCIPY_ROUNDS(out[j], alike[k * joints + j], way[k]);
            if (k + 1 < joints)
                for (int64_t j = 0; j < joints; j++)
                    odd[j] = ADDED_AS_SCIPY_ROUNDS(odd[j], alike[(k + 1) * joints + j], way[k + 1]);
        }
    for (int64_t j = 0; j < joints; j++) out[j] += odd[j];
}

static inline void turned(const int64_t many, const int64_t rows, const int64_t wide, const double *restrict to,
                          const double *restrict slope, double *restrict out) {
    double lane[8][2] = {{0}};
    const int64_t last = rows - 2 + rows % 2;
    for (int64_t r = 0; r < last; r += 2)
        for (int64_t j = 0; j < many; j++)
            for (int e = 0; e < 2; e++)
                lane[j][e] = ADDED_AS_SCIPY_ROUNDS(lane[j][e], to[j * wide + r + e], slope[r + e]);
    for (int64_t j = 0; j < many; j++) {
        if (rows % 2) lane[j][1] += to[j * wide + last] * slope[last];
        else lane[j][0] += to[j * wide + last] * slope[last], lane[j][1] += to[j * wide + last + 1] * slope[last + 1];
        out[j] = lane[j][0] + lane[j][1];
    }
}

static void gathered(const struct laid *s, const int64_t i, const Way *slope, double *out) {
    const int64_t wide = 3 * POSES * s->blocks, rows = 3 * s->poses;
    const double *to = s->places[0] + wide * s->joints * i;
    double way[wide];
    for (int64_t b = 0; b < s->blocks; b++)
        for (int p = 0; p < POSES; p++)
            for (int c = 0; c < 3; c++) way[3 * (b * POSES + p) + c] = slope[b * s->points + i][c][p];
    int64_t j = 0;
    for (; j + 8 <= s->joints; j += 8) turned(8, rows, wide, to + j * wide, way, out + j);
    for (; j + 4 <= s->joints; j += 4) turned(4, rows, wide, to + j * wide, way, out + j);
    for (; j < s->joints; j++) turned(1, rows, wide, to + j * wide, way, out + j);
}

static double mean_square(const int64_t joints, const double *slope) {
    double sum = 0;
    int64_t j = 0;
    if (joints >= 8) {
        double r[8] = {0};
        for (; j + 8 <= joints; j += 8)
            for (int k = 0; k < 8; k++) r[k] += slope[j + k] * slope[j + k];
        sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    }
    for (; j < joints; j++) sum += slope[j] * slope[j];
    return sum / (double)joints;
}

static void onto_simplex(const int64_t joints, const uint8_t *may, double *w) {
    double ordered[joints], all[joints], sum = 0;
    int64_t count = 0;
    for (int64_t j = 0; j < joints; j++) {
        if (!may[j]) w[j] = -1e3;
        int64_t k = j;
        for (; k > 0 && ordered[k - 1] < w[j]; k--) ordered[k] = ordered[k - 1];
        ordered[k] = w[j];
    }
    for (int64_t j = 0; j < joints; j++) {
        sum += ordered[j], all[j] = sum - 1;
        count += ordered[j] * (double)(j + 1) > all[j];
    }
    const double over = all[count - 1] / (double)count;
    for (int64_t j = 0; j < joints; j++) w[j] = w[j] - over > 0 ? w[j] - over : 0;
}

static void stepped(const struct laid *s, const struct state *now, const int64_t i, const double *pace) {
    const int64_t joints = s->joints;
    double *w = now->w + joints * i, *first = now->first + joints * i, *second = now->second + i;
    double slope[joints], back[joints], way[joints];
    gathered(s, i, now->slope, slope);
    for (int64_t j = 0; j < joints; j++) back[j] = 0;
    for (int64_t n = s->back_first[i]; n < s->back_first[i + 1]; n++) {
        const double *other = now->pulled + joints * s->back[n].of, much = s->back[n].much;
        for (int64_t j = 0; j < joints; j++) back[j] = ADDED_AS_SCIPY_ROUNDS(back[j], other[j], much);
    }
    for (int64_t j = 0; j < joints; j++)
        slope[j] = slope[j] / (double)s->poses + 2 * (now->pulled[joints * i + j] - back[j]);
    if (s->stays) {
        for (int64_t j = 0; j < joints; j++) way[j] = w[j] - s->given[joints * i + j];
        across(joints, s->alike + joints * joints * i, way, back);
        for (int64_t j = 0; j < joints; j++) slope[j] += s->stay[i] * back[j];
    }
    *second = 0.99 * *second + 0.01 * mean_square(joints, slope);
    const double by = sqrt(*second / pace[1]) + 1e-10;
    for (int64_t j = 0; j < joints; j++) {
        first[j] = 0.9 * first[j] + 0.1 * slope[j];
        w[j] = w[j] - pace[0] * first[j] / by;
    }
    onto_simplex(joints, now->may + joints * i, w);
}

struct room { Way *sum, *settled, *crossing; };

struct crew {
    const struct laid *sheet;
    const struct state *now;
    pthread_mutex_t lock;
    pthread_cond_t next;
    _Atomic int64_t phase;
    int64_t begun, done;
};

enum { FEW = 32, MANY = 128, SOON = 20000 };

static int64_t shared(const int64_t many, const int64_t each) { return many ? (many + each - 1) / each : 1; }

static int64_t pieces(const struct laid *s, const int64_t phase) {
    if (phase % 2) return s->blocks + shared(s->points, MANY);
    return shared(phase ? s->moving : s->points, FEW);
}

static void evened(const struct laid *s, const struct state *now, const int64_t from, const int64_t to) {
    const int64_t joints = s->joints;
    for (int64_t i = from; i < to && i < s->points; i++) {
        double way[joints], *out = now->pulled + joints * i;
        apart(s, i, now->w, way);
        across(joints, s->alike + joints * joints * i, way, out);
        for (int64_t j = 0; j < joints; j++) out[j] *= s->fair[i];
    }
}

static void piece(const struct laid *s, const struct state *now, const int64_t phase, const int64_t k,
                  const struct room *room) {
    const int64_t from = k * FEW, to = from + FEW, late = (k - s->blocks) * MANY, whole = k * s->points;
    if (phase % 2 && k < s->blocks)
        pulled(s, k, now->x + whole, now->gone + whole, now->slope + whole, room->sum, room->settled, room->crossing);
    else if (phase % 2)
        evened(s, now, late, late + MANY);
    else if (phase)
        for (int64_t n = from; n < to && n < s->moving; n++) {
            stepped(s, now, s->moves[n], now->pace[phase / 2 - 1]);
            reached(s, now, s->moves[n]);
        }
    else
        for (int64_t i = from; i < to && i < s->points; i++) reached(s, now, i);
}

static void *work(void *given) {
    struct crew *crew = given;
    const struct laid *s = crew->sheet;
    const size_t each = sizeof(Way) * (size_t)s->points;
    const struct room room = {malloc(each), malloc(each), malloc(sizeof(Way) * (size_t)s->crossed)};
    pthread_mutex_lock(&crew->lock);
    while (crew->phase <= 2 * crew->now->steps) {
        const int64_t phase = crew->phase, all = pieces(s, phase);
        if (crew->begun == all) {
            pthread_mutex_unlock(&crew->lock);
            for (int k = 0; k < SOON && phase == crew->phase; k++) continue;
            pthread_mutex_lock(&crew->lock);
            while (phase == crew->phase) pthread_cond_wait(&crew->next, &crew->lock);
            continue;
        }
        const int64_t k = crew->begun++;
        pthread_mutex_unlock(&crew->lock);
        piece(s, crew->now, phase, k, &room);
        pthread_mutex_lock(&crew->lock);
        if (++crew->done < all) continue;
        crew->phase++, crew->begun = crew->done = 0;
        pthread_cond_broadcast(&crew->next);
    }
    pthread_mutex_unlock(&crew->lock);
    free(room.sum), free(room.settled), free(room.crossing);
    return NULL;
}

void descend(const struct laid *sheet, const struct state *now, int64_t size) {
    struct crew crew = {sheet, now, PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, 0, 0, 0};
    pthread_t others[size];
    int64_t more = 0;
    while (more < size - 1 && !pthread_create(others + more, NULL, work, &crew)) more++;
    work(&crew);
    while (more) pthread_join(others[--more], NULL);
}

void posed(int64_t points, const int32_t *first, const int32_t *column, const double *value, const double *V,
           const double *matrices, double *out) {
    for (int64_t n = 0; n < points; n++, V += 3, out += 3) {
        out[0] = out[1] = out[2] = 0;
        for (int32_t k = first[n]; k < first[n + 1]; k++) {
            const double *row = matrices + 16 * (int64_t)column[k];
            for (int a = 0; a < 3; a++, row += 4)
                out[a] += value[k] * (ADDED_AS_SCIPY_ROUNDS(row[0] * V[0], row[2], V[2]) + row[1] * V[1] + row[3]);
        }
    }
}