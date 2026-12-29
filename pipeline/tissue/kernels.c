/* What cells.py, touch.py and fronts.py do in NumPy, on threads of its own where it takes long. */

#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ---- threads that stay from one call to the next: starting them takes longer than many a call ---- */

#if defined(__x86_64__) || defined(_M_X64)
#define PAUSE() __builtin_ia32_pause()
#else
#define PAUSE() ((void)0)
#endif

#define MOST 32
typedef void (*job)(void *, int);
static struct {
    pthread_mutex_t lock, turn;
    pthread_cond_t go;
    atomic_int called, left;
    int made, wanted;
    job run;
    void *with;
} pool = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER};

static void *worker(void *given)
{
    int me = (int)((intptr_t)given % (2 * MOST)), seen = (int)((intptr_t)given / (2 * MOST));
    for (;;) {
        for (int spin = 0; atomic_load_explicit(&pool.called, memory_order_acquire) == seen; spin++) {
            if (spin < 20000)
                PAUSE();
            else {
                pthread_mutex_lock(&pool.lock);
                while (atomic_load(&pool.called) == seen)
                    pthread_cond_wait(&pool.go, &pool.lock);
                pthread_mutex_unlock(&pool.lock);
            }
        }
        seen = atomic_load(&pool.called);
        if (me < pool.wanted)
            pool.run(pool.with, me);
        atomic_fetch_sub(&pool.left, 1);
    }
    return 0;
}

/* takes the pool for `threads` of them; returns how many there will be, 1 where another thread holds it */
static int taken_pool(int threads)
{
    if (threads > MOST)
        threads = MOST;
    if (threads <= 1 || pthread_mutex_trylock(&pool.turn))
        return 1;
    pthread_mutex_lock(&pool.lock);
    while (pool.made < threads - 1) {
        pthread_t it; /* its number, and how many jobs there were before it: it waits for the next */
        intptr_t before = atomic_load(&pool.called);
        if (pthread_create(&it, 0, worker, (void *)(before * 2 * MOST + pool.made + 1)))
            break;
        pthread_detach(it);
        pool.made++;
    }
    if (threads > pool.made + 1)
        threads = pool.made + 1;
    pthread_mutex_unlock(&pool.lock);
    if (threads == 1)
        pthread_mutex_unlock(&pool.turn);
    return threads;
}

/* run(with, 0 .. threads - 1) beside each other, as many as `taken_pool` gave, and gives the pool back */
static void together(int threads, job run, void *with)
{
    if (threads <= 1) {
        run(with, 0);
        return;
    }
    pthread_mutex_lock(&pool.lock);
    pool.run = run;
    pool.with = with;
    pool.wanted = threads;
    atomic_store(&pool.left, pool.made);
    atomic_fetch_add(&pool.called, 1);
    pthread_cond_broadcast(&pool.go);
    pthread_mutex_unlock(&pool.lock);
    run(with, 0);
    for (int spin = 0; atomic_load_explicit(&pool.left, memory_order_acquire) > 0; spin++)
        if (spin < 20000)
            PAUSE();
        else
            sched_yield();
    pthread_mutex_unlock(&pool.turn);
}

/* where threads of a job wait for each other; the last one sets the counter of the next loop back */
typedef struct {
    atomic_int come, turn;
    atomic_llong next;
    int all;
} meeting;

static void meet(meeting *m)
{
    int turn = atomic_load_explicit(&m->turn, memory_order_acquire);
    if (atomic_fetch_add(&m->come, 1) == m->all - 1) {
        atomic_store(&m->come, 0);
        atomic_store(&m->next, 0);
        atomic_store_explicit(&m->turn, turn + 1, memory_order_release);
        return;
    }
    for (int spin = 0; atomic_load_explicit(&m->turn, memory_order_acquire) == turn; spin++)
        if (spin < 20000)
            PAUSE();
        else
            sched_yield();
}

static int64_t next(meeting *m)
{
    return atomic_fetch_add_explicit(&m->next, 1, memory_order_relaxed);
}

/* ---- memory that is kept from one factor to the next: fetching it anew costs more than the work in it ----

   A block that so many factors after each other did without goes back: the fronts change their sizes as contacts come
   and go, and in an hour of bending an elbow five gigabytes had gathered that fitted none of them any more. With 256
   there were 210 to 325 MB of them beside a factor of 120, in each of the processes that work beside each other. */

#define IDLE 32

typedef struct {
    double *p;
    size_t size;
    int64_t since; /* how many factors there had been when it was given back */
} block;
static block spare[8192];
static int spares;
static int64_t factors, out; /* and how many blocks are in use */
static pthread_mutex_t spare_lock = PTHREAD_MUTEX_INITIALIZER;

static double *take(size_t n)
{
    int best = -1;
    pthread_mutex_lock(&spare_lock);
    for (int k = 0; k < spares; k++)
        if (spare[k].size >= n && spare[k].size <= 2 * n + 4096 && (best < 0 || spare[k].size < spare[best].size))
            best = k;
    block it = {0, n + n / 8 + 64, 0};
    if (best >= 0) {
        it = spare[best];
        spare[best] = spare[--spares];
    }
    out++;
    pthread_mutex_unlock(&spare_lock);
    if (!it.p) {
        double *raw = malloc((it.size + 16) * sizeof(double));
        if (!raw)
            return 0;
        it.p = (double *)(((uintptr_t)raw + 64 + 63) & ~(uintptr_t)63);
        ((double **)it.p)[-1] = raw;
        ((size_t *)it.p)[-2] = it.size;
    }
    return it.p;
}

static void give(double *p)
{
    if (!p)
        return;
    pthread_mutex_lock(&spare_lock);
    out--;
    if (spares < 8192) {
        spare[spares++] = (block){p, ((size_t *)p)[-2], factors};
        p = 0;
    }
    pthread_mutex_unlock(&spare_lock);
    if (p)
        free(((double **)p)[-1]);
}

/* after each factor */
static void cleared(void)
{
    pthread_mutex_lock(&spare_lock);
    factors++;
    for (int k = 0; k < spares;)
        if (factors - spare[k].since > IDLE) {
            free(((double **)spare[k].p)[-1]);
            spare[k] = spare[--spares];
        } else
            k++;
    pthread_mutex_unlock(&spare_lock);
}

/* blocks in use now: none between two factors */
int64_t lent(void)
{
    pthread_mutex_lock(&spare_lock);
    int64_t count = out;
    pthread_mutex_unlock(&spare_lock);
    return count;
}

/* bytes that are kept now */
int64_t spared(void)
{
    int64_t bytes = 0;
    pthread_mutex_lock(&spare_lock);
    for (int k = 0; k < spares; k++)
        bytes += (int64_t)(spare[k].size * sizeof(double));
    pthread_mutex_unlock(&spare_lock);
    return bytes;
}

/* ---- eight numbers at a time ---- */

typedef double V __attribute__((vector_size(64)));
typedef int64_t M __attribute__((vector_size(64)));
#define SEL(m, a, b) ((V)(((M)(m) & (M)(a)) | (~(M)(m) & (M)(b))))
#define EACH(k) for (int k = 0; k < 8; k++)

static inline V all8(double a)
{
    return (V){a, a, a, a, a, a, a, a};
}

static inline V root8(V a)
{
    V r;
    EACH(k) r[k] = __builtin_sqrt(a[k]);
    return r;
}

static inline V cube8(V a)
{
    V r;
    EACH(k) r[k] = cbrt(a[k]);
    return r;
}

static inline V abs8(V a)
{
    return (V)((M)a & 0x7fffffffffffffffLL);
}

static inline int any8(M m)
{
    int64_t r = 0;
    EACH(k) r |= m[k];
    return r != 0;
}

static inline V high8(V a, V b)
{
    return SEL(a > b, a, b);
}

/* which of eight symmetric matrices are positive definite, by their Cholesky factors */
static M definite8(const V A[9][9])
{
    V L[9][9];
    M good = ~(M){0};
    for (int j = 0; j < 9; j++) {
        V d = A[j][j];
        for (int k = 0; k < j; k++)
            d -= L[j][k] * L[j][k];
        good &= (M)(d > 0);
        d = SEL(d > 0, d, all8(1));
        V over = 1 / root8(d);
        for (int i = j + 1; i < 9; i++) {
            V s = A[i][j];
            for (int k = 0; k < j; k++)
                s -= L[i][k] * L[j][k];
            L[i][j] = s * over;
        }
    }
    return good;
}

/* eight symmetric matrices with their negative eigenvalues set to 0, by Jacobi's rotations */
static void positive8(const V given[9][9], V out[9][9])
{
    V A[9][9], E[9][9], size = all8(0);
    memcpy(A, given, sizeof A);
    memset(E, 0, sizeof E);
    for (int i = 0; i < 9; i++) {
        E[i][i] = all8(1);
        for (int j = 0; j < 9; j++)
            size += A[i][j] * A[i][j];
    }
    for (int sweep = 0; sweep < 30; sweep++) {
        V off = all8(0);
        for (int i = 0; i < 9; i++)
            for (int j = 0; j < i; j++)
                off += A[i][j] * A[i][j];
        if (!any8((M)(off > 1e-26 * size)))
            break;
        /* With p and q known, a rotation can reach the same entries without indexing or branching. */
#pragma GCC unroll 8
        for (int p = 0; p < 8; p++)
#pragma GCC unroll 8
            for (int q = p + 1; q < 9; q++) {
                V apq = A[p][q];
                M none = (M)(apq == 0);
                V theta = (A[q][q] - A[p][p]) / (2 * SEL(none, all8(1), apq));
                V t = SEL(theta >= 0, all8(1), all8(-1)) / (abs8(theta) + root8(theta * theta + 1));
                t = SEL(none, all8(0), t);
                V c = 1 / root8(t * t + 1), s = t * c;
                A[p][p] -= t * apq;
                A[q][q] += t * apq;
                A[p][q] = A[q][p] = all8(0);
                for (int k = 0; k < 9; k++) {
                    if (k != p && k != q) {
                        V kp = A[k][p], kq = A[k][q];
                        A[k][p] = A[p][k] = c * kp - s * kq;
                        A[k][q] = A[q][k] = s * kp + c * kq;
                    }
                    V kp = E[p][k], kq = E[q][k]; /* rows are the vectors */
                    E[p][k] = c * kp - s * kq;
                    E[q][k] = s * kp + c * kq;
                }
            }
    }
    for (int i = 0; i < 9; i++)
        for (int j = 0; j <= i; j++) {
            V s = all8(0);
            for (int k = 0; k < 9; k++)
                s += E[k][i] * high8(A[k][k], all8(0)) * E[k][j];
            out[i][j] = out[j][i] = s;
        }
}

/* up to eight 9 x 9 matrices, n of them, without their negative eigenvalues */
static void positives(double (*K)[81], int n)
{
    V A[9][9], Q[9][9];
    for (int i = 0; i < 9; i++)
        for (int j = 0; j < 9; j++)
            EACH(k) A[i][j][k] = K[k < n ? k : 0][9 * i + j];
    M good = definite8((const V(*)[9])A);
    if (!any8(~good))
        return;
    positive8((const V(*)[9])A, Q);
    for (int i = 0; i < 9; i++)
        for (int j = 0; j < 9; j++)
            for (int k = 0; k < n; k++)
                if (!good[k])
                    K[k][9 * i + j] = Q[i][j][k];
}

static void cross(const double *a, const double *b, double *out)
{
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

/* ---- the elements, eight cubes at a time ---- */

/* K += v N A N for the four corners of a tetrahedron: only blocks (n, m) with n >= m of the cube's corners */
static void add_tet8(const V A[9][9], V v, V N[4][3], const int64_t *tet, V K[24][24])
{
    for (int n = 0; n < 4; n++) {
        V half[3][9], a = v * N[n][0], b = v * N[n][1], c = v * N[n][2];
        for (int i = 0; i < 3; i++)
            for (int q = 0; q < 9; q++)
                half[i][q] = a * A[3 * i][q] + b * A[3 * i + 1][q] + c * A[3 * i + 2][q];
        for (int m = 0; m < 4; m++) {
            if (tet[n] < tet[m])
                continue;
            for (int i = 0; i < 3; i++)
                for (int l = 0; l < 3; l++)
                    K[3 * tet[n] + i][3 * tet[m] + l] +=
                        half[i][3 * l] * N[m][0] + half[i][3 * l + 1] * N[m][1] + half[i][3 * l + 2] * N[m][2];
        }
    }
}

typedef struct {
    const double *x, *inverse, *volume, *S, *a, *k, *bulk, *loose, *firm, *lift, *lifts, *root; /* root: cbrt det S */
    const int64_t *corners, *tets;
    const double *toes; /* of the two fibres of an element */
    double spare, after, below;
    int64_t count;
    int mode; /* 0: energy and forces, 3: the stiffness without negative eigenvalues and the exact one as well */
    double *energy, *force, *stiffness, *exact;
    meeting all;
} evaluating;

static void cross8(const V *a, const V *b, V *out)
{
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

static void bend8(const V *F, V scale, V A[9][9])
{
    static const int after[3] = {1, 2, 0};
    for (int i = 0; i < 3; i++) {
        int k = after[i], m = after[k];
        V x = scale * F[3 * m], y = scale * F[3 * m + 1], z = scale * F[3 * m + 2];
        int r = 3 * i, c = 3 * k;
        A[r][c + 1] += z, A[r][c + 2] -= y, A[r + 1][c] -= z, A[r + 1][c + 2] += x, A[r + 2][c] += y, A[r + 2][c + 1] -= x;
        A[c + 1][r] += z, A[c + 2][r] -= y, A[c][r + 1] -= z, A[c + 2][r + 1] += x, A[c][r + 2] += y, A[c + 1][r + 2] -= x;
    }
}

static void unpacked(const V from[24][24], double *to, const int64_t *cube, int many)
{
    for (int a = 0; a < 8; a++)
        for (int b = 0; b <= a; b++)
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) {
                    int p = 3 * a + i, q = 3 * b + j;
                    V v = from[p][q];
                    for (int n = 0; n < many; n++) {
                        double *own = to + 576 * cube[n];
                        own[24 * p + q] = own[24 * q + p] = v[n];
                    }
                }
}

static void eight(const evaluating *e, int64_t begin, int many)
{
    int64_t cube[8];
    EACH(n) cube[n] = begin + (n < many ? n : many - 1);
    V x[8][3], K[24][24], E[24][24], g[24], f[24], W = all8(0), total = W, mean = W;
    V F[6][9], cof[6][9], J[6], N[6][4][3], v[6];
    M flat = (M){0};
    memset(g, 0, sizeof g);
    memset(f, 0, sizeof f);
    if (e->mode) {
        memset(K, 0, sizeof K);
        memset(E, 0, sizeof E);
    }
    for (int c = 0; c < 8; c++)
        EACH(n) {
            int64_t node = e->corners[8 * cube[n] + c];
            for (int i = 0; i < 3; i++)
                x[c][i][n] = node < 0 ? 0 : e->x[3 * node + i];
        }
    for (int t = 0; t < 6; t++) {
        const int64_t *tet = e->tets + 4 * t;
        EACH(n) v[t][n] = e->volume[6 * cube[n] + t];
        M off = (M)(v[t] <= 0);
        V B[9];
        for (int i = 0; i < 9; i++)
            EACH(n) B[i][n] = e->inverse[9 * (6 * cube[n] + t) + i];
        for (int j = 0; j < 3; j++) {
            N[t][0][j] = -(B[j] + B[3 + j] + B[6 + j]);
            for (int q = 0; q < 3; q++)
                N[t][q + 1][j] = B[3 * q + j];
        }
        for (int i = 0; i < 3; i++) {
            V u = x[tet[1]][i] - x[tet[0]][i], s = x[tet[2]][i] - x[tet[0]][i], w = x[tet[3]][i] - x[tet[0]][i];
            for (int j = 0; j < 3; j++)
                F[t][3 * i + j] = SEL(off, all8(i == j), u * B[j] + s * B[3 + j] + w * B[6 + j]);
        }
        cross8(F[t] + 3, F[t] + 6, cof[t]);
        cross8(F[t] + 6, F[t], cof[t] + 3);
        cross8(F[t], F[t] + 3, cof[t] + 6);
        J[t] = F[t][0] * cof[t][0] + F[t][1] * cof[t][1] + F[t][2] * cof[t][2];
        flat |= ~(M)(J[t] > 0);
        J[t] = SEL(J[t] > 0, J[t], all8(1));
        v[t] = SEL(off, all8(0), v[t]);
        total += v[t];
        mean += v[t] * J[t];
    }
    mean /= total;
    V bulk, loose, firm, lift;
    EACH(n) {
        bulk[n] = e->bulk[cube[n]];
        loose[n] = e->loose[cube[n]];
        firm[n] = e->firm[cube[n]];
        lift[n] = e->lift[cube[n]];
    }
    V rest = bulk - loose, push = rest * (mean - 1) + lift;
    W = total * (0.5 * rest * (mean - 1) + lift) * (mean - 1);
    for (int t = 0; t < 6 && !(!e->mode && many == 1 && flat[0]); t++) {
        const int64_t *tet = e->tets + 4 * t;
        V s[9], own_lift, base, FS[9], P[9], A[9][9], trace = all8(0), *Ft = F[t], *co = cof[t], j = J[t];
        if (!any8((M)(v[t] > 0)))
            continue;
        for (int i = 0; i < 9; i++)
            EACH(n) s[i][n] = e->S[9 * (6 * cube[n] + t) + i];
        EACH(n) {
            own_lift[n] = e->lifts[6 * cube[n] + t];
            base[n] = e->root[6 * cube[n] + t];
        }
        for (int i = 0; i < 3; i++)
            for (int l = 0; l < 3; l++) {
                FS[3 * i + l] = Ft[3 * i] * s[l] + Ft[3 * i + 1] * s[3 + l] + Ft[3 * i + 2] * s[6 + l];
                trace += FS[3 * i + l] * Ft[3 * i + l];
            }
        V root = 1 / cube8(j), scale = root * root, each = loose * (j - 1) + push, past = abs8(j - 1) - e->spare,
          zero_ = all8(0), over_j = 1 / j;
        M beyond = (M)(past > 0), soft = (M)(past < e->after);
        double after = e->after;
        V held = SEL(beyond, firm * SEL(soft, past * past * past / (6 * after),
                                        past * past / 2 - after * past / 2 + after * after / 6), zero_);
        each += SEL(beyond, SEL(j > 1, firm, -firm) * SEL(soft, past * past / (2 * after), past - after / 2), zero_);
        V stiffer = SEL(beyond, firm * SEL(soft, past / after, all8(1)), zero_);
        M thin = (M)(j < e->below);
        if (any8(thin)) { /* pressed nearly flat */
            V z = SEL(thin, j / e->below, all8(1)), left = 1 - z, over = left / z, ln;
            EACH(n) ln[n] = thin[n] ? log(z[n]) : 0;
            held -= bulk * left * left * ln;
            each += bulk * (2 * left * ln - left * over) / e->below;
            stiffer += SEL(thin, bulk * (4 * over - 2 * ln + over * over) / (e->below * e->below), zero_);
        }
        each += own_lift;
        W += v[t] * (0.5 * scale * trace - 1.5 * base + (0.5 * loose * (j - 1) + own_lift) * (j - 1) + held);
        V third = trace * over_j / 3;
        for (int i = 0; i < 9; i++)
            P[i] = scale * (FS[i] - third * co[i]) + each * co[i];
        V bending = each - scale * third;
        if (e->mode) {
            V both = -2 * scale * over_j / 3, twice = 5 * scale * trace * over_j * over_j / 9 + loose + stiffer;
            for (int p = 0; p < 9; p++)
                for (int q = 0; q <= p; q++) {
                    V a = both * (FS[p] * co[q] + co[p] * FS[q]) + twice * co[p] * co[q];
                    if (p / 3 == q / 3)
                        a += scale * s[3 * (p % 3) + q % 3];
                    A[p][q] = a;
                }
        }
        for (int n_ = 0; n_ < 2; n_++) {
            V own_a[3], stiff, y[3], ya[9], D[9];
            EACH(n) stiff[n] = e->k[2 * (6 * cube[n] + t) + n_];
            if (!any8((M)(stiff > 0)))
                continue;
            for (int i = 0; i < 3; i++)
                EACH(n) own_a[i][n] = e->a[3 * (2 * (6 * cube[n] + t) + n_) + i];
            for (int i = 0; i < 3; i++)
                y[i] = Ft[3 * i] * own_a[0] + Ft[3 * i + 1] * own_a[1] + Ft[3 * i + 2] * own_a[2];
            V length = root8(y[0] * y[0] + y[1] * y[1] + y[2] * y[2]), over = root * length - 1;
            M on = (M)(over > 0) & (M)(stiff > 0);
            if (!any8(on))
                continue;
            length = SEL(on, length, all8(1));
            stiff = SEL(on, stiff, zero_);
            double toe = e->toes[n_];
            M young = (M)(over < toe);
            V pull = SEL(young, over * over / (2 * toe), over - toe / 2), rise = SEL(young, over / toe, all8(1));
            V over_l = 1 / length, part = length * over_j / 3;
            for (int i = 0; i < 9; i++) {
                ya[i] = y[i / 3] * own_a[i % 3];
                D[i] = root * (ya[i] * over_l - part * co[i]);
                P[i] += stiff * pull * D[i];
            }
            W += v[t] * stiff * SEL(young, over * over * over / (6 * toe), over * over / 2 - toe * over / 2 + toe * toe / 6);
            if (!e->mode)
                continue;
            V w = stiff * pull * root, up = stiff * rise, l3 = over_l * over_l * over_l, mixed = over_j * over_l / 3,
              own4 = 4 * length * over_j * over_j / 9;
            bending -= w * part;
            for (int p = 0; p < 9; p++)
                for (int q = 0; q <= p; q++) {
                    V a = -ya[p] * ya[q] * l3 - (ya[p] * co[q] + co[p] * ya[q]) * mixed + own4 * co[p] * co[q];
                    if (p / 3 == q / 3)
                        a += own_a[p % 3] * own_a[q % 3] * over_l;
                    A[p][q] += up * D[p] * D[q] + w * a;
                }
        }
        for (int n = 0; n < 4; n++) {
            int at = 3 * (int)tet[n];
            for (int i = 0; i < 3; i++) {
                f[at + i] += v[t] * (P[3 * i] * N[t][n][0] + P[3 * i + 1] * N[t][n][1] + P[3 * i + 2] * N[t][n][2]);
                g[at + i] += v[t] * (co[3 * i] * N[t][n][0] + co[3 * i + 1] * N[t][n][1] + co[3 * i + 2] * N[t][n][2]);
            }
        }
        if (!e->mode)
            continue;
        for (int p = 0; p < 9; p++)
            for (int q = 0; q < p; q++)
                A[q][p] = A[p][q];
        bend8(Ft, bending, A);
        add_tet8(A, v[t], N[t], tet, E);
        M good = definite8(A) | (M)(v[t] <= 0) | flat;
        if (any8(~good)) {
            V Q[9][9];
            positive8(A, Q);
            for (int p = 0; p < 9; p++)
                for (int q = 0; q < 9; q++)
                    A[p][q] = SEL(good, A[p][q], Q[p][q]);
        }
        add_tet8(A, v[t], N[t], tet, K);
    }
    for (int n = 0; n < many; n++) {
        e->energy[cube[n]] = flat[n] ? INFINITY : W[n];
        for (int i = 0; i < 24; i++)
            e->force[24 * cube[n] + i] = flat[n] ? 0 : f[i][n];
    }
    if (e->mode) {
        V share = rest / total;
        for (int p = 0; p < 24; p++)
            for (int q = 0; q <= p + 2 - p % 3; q++) {
                V a = share * g[p] * g[q];
                K[p][q] += a;
                E[p][q] += a;
            }
        unpacked(K, e->stiffness, cube, many);
        unpacked(E, e->exact, cube, many);
    }
}

#define CUBES 64 /* that a thread takes at once */

static void evaluated(void *with, int me)
{
    evaluating *e = with;
    int64_t b;
    (void)me;
    while ((b = CUBES * next(&e->all)) < e->count)
        for (int64_t c = b; c < b + CUBES && c < e->count; c += 8)
            eight(e, c, (int)(e->count - c < 8 ? e->count - c : 8));
}

/* mode 0: energy and forces of cubes, 3: their stiffness without negative eigenvalues and in `exact` the exact one too;
   `root`: the cube root of det S */
void cells(int threads, const double *x, const int64_t *corners, const int64_t *tets, const double *inverse,
              const double *volume, const double *S, const double *root, const double *a, const double *k,
              const double *bulk, const double *loose, const double *firm, const double *lift, const double *lifts,
              double spare, double after, double below, const double *toes, int64_t count, int mode, double *energy,
              double *force, double *stiffness, double *exact)
{
    evaluating e = {x, inverse, volume, S, a, k, bulk, loose, firm, lift, lifts, root, corners, tets, toes, spare, after,
                    below, count, mode, energy, force, stiffness, exact};
    threads = e.all.all = taken_pool(threads);
    together(threads, evaluated, &e);
}

/* What each tetrahedron is asked for being off its volume: cells.straying. It only tells which are chosen: what they are
   held at is worked out anew for these, and `keeps` still looks at every one. */
void straying(const double *x, const int64_t *corners, const int64_t *tets, const double *inverse,
              const double *volume, const double *firm, const double *bulk, double spare, double toe, double flat,
              int64_t count, double *out)
{
    for (int64_t c = 0; c < count; c++)
        for (int t = 0; t < 6; t++) {
            int64_t at = 6 * c + t;
            out[at] = 0;
            if (volume[at] <= 0)
                continue;
            const int64_t *nodes = corners + 8 * c, *tet = tets + 4 * t;
            const double *B = inverse + 9 * at, *a = x + 3 * nodes[tet[0]];
            double F[9], co[3];
            for (int i = 0; i < 3; i++) {
                double u = x[3 * nodes[tet[1]] + i] - a[i], v = x[3 * nodes[tet[2]] + i] - a[i],
                       w = x[3 * nodes[tet[3]] + i] - a[i];
                for (int j = 0; j < 3; j++)
                    F[3 * i + j] = u * B[j] + v * B[3 + j] + w * B[6 + j];
            }
            cross(F + 3, F + 6, co);
            double J = F[0] * co[0] + F[1] * co[1] + F[2] * co[2], over = fabs(J - 1) - spare, cost = 0;
            if (over > 0)
                cost = firm[c] * (over < toe ? over * over * over / (6 * toe)
                                             : over * over / 2 - toe * over / 2 + toe * toe / 6);
            if (J < flat) {
                double z = fmax(J, 1e-6) / flat;
                cost -= bulk[c] * (1 - z) * (1 - z) * log(z);
            }
            out[at] = cost * volume[at];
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

/* the angles of the points (x, y), to 1e-11 */
static inline V angle8(V y, V x)
{
    static const double c[13] = {0.99999999999,    -0.333333329951, 0.199999803537,   -0.142852624925, 0.111056561898,
                                 -0.0905113725117, 0.0750223136191, -0.0603854842686, 0.0439028681509, -0.0262715738659,
                                 0.0116023227962,  -0.00326148581319, 0.000430164748343};
    V wide = abs8(x), high = abs8(y), steep = (V)(high > wide);
    V t = SEL(steep, wide, high) / (SEL(steep, high, wide) + 1e-300), q = t * t, s = all8(c[12]);
    for (int i = 11; i >= 0; i--)
        s = s * q + c[i];
    s *= t;
    s = SEL(steep, 1.5707963267948966 - s, s);
    s = SEL(x < 0, 3.141592653589793 - s, s);
    return SEL(y < 0, -s, s);
}

/* how often a surface goes round each of the points (measure.winding): T (count, 9, 8), eight of its faces at a time */
void winding(const double *points, const double *T, int64_t count, int64_t from, int64_t to, double *out)
{
    for (int64_t p = from; p < to; p++) {
        V sum = all8(0);
        for (int64_t f = 0; f < count; f++) {
            V a[3], b[3], c[3];
            for (int i = 0; i < 3; i++) {
                V own[3];
                for (int k = 0; k < 3; k++)
                    memcpy(own + k, T + 72 * f + 8 * (3 * k + i), sizeof(V));
                a[i] = own[0] - points[3 * p + i], b[i] = own[1] - points[3 * p + i], c[i] = own[2] - points[3 * p + i];
            }
            V la = root8(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]), lb = root8(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
            V lc = root8(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
            V ab = a[0] * b[0] + a[1] * b[1] + a[2] * b[2], bc = b[0] * c[0] + b[1] * c[1] + b[2] * c[2];
            V ca = c[0] * a[0] + c[1] * a[1] + c[2] * a[2];
            V size = a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) +
                     a[2] * (b[0] * c[1] - b[1] * c[0]);
            sum += angle8(size, la * lb * lc + ab * lc + bc * la + ca * lb);
        }
        double all = 0;
        EACH(k) all += sum[k];
        out[p] = all / 6.283185307179586;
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
        if (mode == 2)
            positives((double(*)[81])K, 1);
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

/* ---- what presses, of all that may ---- */

typedef struct {
    const double *x, *reach, *area, *edge_area, *length;
    const int64_t *pairs[2], *of; /* the candidates of either kind; the two edges of each of the second */
    int64_t count[2], *chosen;    /* the ones that press */
    double size, flat;
    int mode;
    int64_t total;       /* how many of them there are, 0 while they are looked for */
    unsigned char *near; /* whether each candidate is one */
    double *energy, *force, *soft, *exact;
    meeting all;
} pressing;

#define SHARE 2048

/* For finite coordinates and reaches, keep these comparisons in the loop. Each fmin or fmax may call libm. */
static inline double smaller(double a, double b)
{
    return a < b ? a : b;
}

static inline double larger(double a, double b)
{
    return a > b ? a : b;
}

/* whether the boxes of the two sides of a pair come nearer than `far` */
static int close_by(int kind, const double *x, const int64_t *p, double far)
{
    const double *a = x + 3 * p[0], *b = x + 3 * p[1], *c = x + 3 * p[2], *d = x + 3 * p[3];
    int out = 0;
    for (int i = 0; i < 3; i++) {
        double low, high, l, h;
        if (kind == 0) {
            low = high = a[i];
            l = smaller(b[i], smaller(c[i], d[i]));
            h = larger(b[i], larger(c[i], d[i]));
        } else {
            low = smaller(a[i], b[i]);
            high = larger(a[i], b[i]);
            l = smaller(c[i], d[i]);
            h = larger(c[i], d[i]);
        }
        out |= (l - high >= far) | (low - h >= far);
    }
    return !out;
}

static double least_reach(const double *reach, const int64_t *p)
{
    return smaller(smaller(reach[p[0]], reach[p[1]]), smaller(reach[p[2]], reach[p[3]]));
}

static void put(double *S, const double *K)
{
    for (int i = 0; i < 9; i++) {
        memcpy(S + 12 * (i + 3) + 3, K + 9 * i, 9 * sizeof(double));
        for (int k = 0; k < 3; k++)
            S[12 * (i + 3) + k] = S[12 * k + i + 3] = -(K[9 * i + k] + K[9 * i + 3 + k] + K[9 * i + 6 + k]);
    }
    for (int k = 0; k < 3; k++)
        for (int m = 0; m < 3; m++)
            S[12 * k + m] = -(S[12 * k + 3 + m] + S[12 * k + 6 + m] + S[12 * k + 9 + m]);
}

static void pressed(void *with, int me)
{
    pressing *q = with;
    int64_t g, first = q->count[0], every = q->count[0] + q->count[1];
    (void)me;
    if (!q->total) { /* which are near enough */
        while ((g = next(&q->all)) * SHARE < every)
            for (int64_t n = g * SHARE; n < (g + 1) * SHARE && n < every; n++) {
                int kind = n >= first, which;
                const int64_t *p = q->pairs[kind] + 4 * (kind ? n - first : n);
                double at[12], reach = least_reach(q->reach, p);
                q->near[n] = 0;
                if (!close_by(kind, q->x, p, reach))
                    continue;
                four(q->x, p, at);
                q->near[n] = sqrt(nearest_places(kind, at, &which)) < reach;
            }
        return;
    }
    while ((g = 8 * next(&q->all)) < q->total) {
        double K[8][81];
        int many = (int)(q->total - g < 8 ? q->total - g : 8);
        for (int k = 0; k < many; k++) {
            int64_t n = q->chosen[g + k];
            int kind = n >= first;
            const int64_t *p = q->pairs[kind] + 4 * (kind ? n - first : n);
            double reach = least_reach(q->reach, p), weight, flat = 0, none[144];
            if (kind == 0)
                weight = q->size * (q->area[p[0]] / 2) * reach;
            else {
                const int64_t *of = q->of + 2 * (n - first);
                weight = q->size * ((q->edge_area[of[0]] + q->edge_area[of[1]]) / 4) * reach;
                flat = q->length[of[0]] * q->length[of[1]];
                flat = q->flat * (flat * flat);
            }
            press(kind, q->x, p, &reach, &weight, &flat, 0, 1, q->mode ? 1 : 0, q->energy + g + k, q->force + 12 * (g + k),
                  q->mode ? q->exact + 144 * (g + k) : none);
            for (int i = 0; i < 9 && q->mode; i++) /* by the points 1, 2, 3 with point 0 held: that is made positive */
                memcpy(K[k] + 9 * i, q->exact + 144 * (g + k) + 12 * (i + 3) + 3, 9 * sizeof(double));
        }
        if (!q->mode)
            continue;
        positives(K, many);
        for (int k = 0; k < many; k++)
            put(q->soft + 144 * (g + k), K[k]);
    }
}

/* What presses among the candidates of either kind at the points x: their energies, forces (12) and, with `mode`, their
   stiffness (12 x 12) without negative eigenvalues and as it is. `size`: the pressure's scale; `flat`: PARALLEL.
   `chosen` gets their numbers, the edges' counted on after the faces'. Returns how many there are, -1 where memory ends;
   more than `room` are not worked out. */
int64_t contacts(int threads, const double *x, const int64_t *faces, int64_t many, const int64_t *edges, const int64_t *of,
                 int64_t more, const double *reach, const double *area, const double *edge_area, const double *length,
                 double size, double flat, int mode, int64_t *chosen, double *energy, double *force, double *soft,
                 double *exact, int64_t room)
{
    pressing q = {.x = x, .reach = reach, .area = area, .edge_area = edge_area, .length = length, .pairs = {faces, edges},
                  .of = of, .count = {many, more}, .chosen = chosen, .size = size, .flat = flat, .mode = mode,
                  .near = malloc((size_t)(many + more + 1)), .energy = energy, .force = force, .soft = soft,
                  .exact = exact};
    int64_t total = 0;
    if (!q.near)
        return -1;
    int all = q.all.all = taken_pool(many + more < 2 * SHARE ? 1 : threads);
    together(all, pressed, &q);
    for (int64_t n = 0; n < many + more; n++)
        if (q.near[n]) {
            if (total < room)
                chosen[total] = n;
            total++;
        }
    free(q.near);
    if (total > room || !total)
        return total;
    q.total = total;
    atomic_store(&q.all.next, 0);
    all = q.all.all = taken_pool(total < (mode ? 32 : 512) ? 1 : threads);
    together(all, pressed, &q);
    return total;
}

/* the volume within some faces, seen from `middle`; its gradient is added to that of the points */
double enclosed(const double *x, const int64_t *faces, int64_t count, const double *middle, double *gradient)
{
    double volume = 0;
    for (int64_t f = 0; f < count; f++) {
        const int64_t *p = faces + 3 * f;
        double v[3][3], g[3];
        for (int k = 0; k < 3; k++)
            for (int i = 0; i < 3; i++)
                v[k][i] = x[3 * p[k] + i] - middle[i];
        for (int k = 0; k < 3; k++) {
            cross(v[(k + 1) % 3], v[(k + 2) % 3], g);
            if (!k)
                volume += dot(v[0], g) / 6;
            for (int i = 0; i < 3; i++)
                gradient[3 * p[k] + i] += g[i] / 6;
        }
    }
    return volume;
}

/* ---- which boxes overlap ---- */

typedef struct {
    int64_t *at, count, room;
} listed;

typedef struct {
    const double *lowA, *highA, *lowB, *highB;
    const int64_t *A, *B, *body, *rigid, *tied;
    int na, nb, same, ties, has_softB;
    int64_t many;
    double origin[3], end[3], softB_low[3], softB_high[3], cell;
    int64_t shape[3], *start, *mid, *held;
    listed *lists;
    atomic_int failed;
    meeting all;
} searching;

#define GROUP 256 /* that a thread takes at once */

static void reached(const double *low, const double *high, const double *origin, double cell, const int64_t *shape,
                    int64_t *a, int64_t *b)
{
    for (int i = 0; i < 3; i++) {
        int64_t from = (int64_t)floor((low[i] - origin[i]) / cell), to = (int64_t)floor((high[i] - origin[i]) / cell);
        a[i] = from < 0 ? 0 : from;
        b[i] = to >= shape[i] ? shape[i] - 1 : to;
    }
}

static inline int kept_apart(const searching *q, const int64_t *pa, const int64_t *pb)
{
    int64_t ba = q->body[pa[0]], bb = q->body[pb[0]];
    if (ba == bb)
        for (int i = 0; i < q->na; i++)
            for (int j = 0; j < q->nb; j++)
                if (pa[i] == pb[j])
                    return 1;
    int ties = q->ties;
    for (int i = 0; i < q->na; i++) {
        const int64_t *ta = q->tied + ties * pa[i];
        for (int n = 0; n < ties; n++)
            if (ta[n] == bb)
                return 1;
    }
    for (int j = 0; j < q->nb; j++) {
        const int64_t *tb = q->tied + ties * pb[j];
        for (int n = 0; n < ties; n++)
            if (tb[n] == ba)
                return 1;
    }
    return 0;
}

static void searched(void *with, int me)
{
    searching *q = with;
    int64_t g, a[3], b[3];
    (void)me;
    while ((g = next(&q->all)) * GROUP < q->many) {
        listed l = {0};
        for (int64_t n = g * GROUP; n < (g + 1) * GROUP && n < q->many; n++) {
            const double *la = q->lowA + 3 * n, *ha = q->highA + 3 * n;
            const int64_t *pa = q->A + q->na * n;
            int64_t before = l.count, held = q->rigid[pa[0]];
            if (q->same) {
                if (held)
                    continue;
                if (la[0] > q->end[0] || la[1] > q->end[1] || la[2] > q->end[2] || ha[0] < q->origin[0] ||
                    ha[1] < q->origin[1] || ha[2] < q->origin[2])
                    continue;
            } else if (held) {
                if (!q->has_softB || la[0] > q->softB_high[0] || la[1] > q->softB_high[1] || la[2] > q->softB_high[2] ||
                    ha[0] < q->softB_low[0] || ha[1] < q->softB_low[1] || ha[2] < q->softB_low[2])
                    continue;
            } else if (la[0] > q->end[0] || la[1] > q->end[1] || la[2] > q->end[2] || ha[0] < q->origin[0] ||
                       ha[1] < q->origin[1] || ha[2] < q->origin[2])
                continue;
            reached(la, ha, q->origin, q->cell, q->shape, a, b);
            for (int64_t i = a[0]; i <= b[0]; i++)
                for (int64_t j = a[1]; j <= b[1]; j++)
                    for (int64_t k = a[2]; k <= b[2]; k++) {
                        int64_t at = (i * q->shape[1] + j) * q->shape[2] + k;
                        int64_t mid_h = q->mid[at], end_h = held ? mid_h : q->start[at + 1];
                        for (int64_t h = q->start[at]; h < end_h; h++) {
                            int64_t m = q->held[h];
                            if (q->same && h < mid_h && m <= n)
                                continue;
                            const double *lb = q->lowB + 3 * m, *hb = q->highB + 3 * m;
                            if (la[0] > hb[0] || la[1] > hb[1] || la[2] > hb[2] || ha[0] < lb[0] ||
                                ha[1] < lb[1] || ha[2] < lb[2])
                                continue;
                            const int64_t *pb = q->B + q->nb * m;
                            if (kept_apart(q, pa, pb))
                                continue;
                            /* the pair counts in the cell where the common box begins, and in no other */
                            double corner[3] = {fmax(la[0], lb[0]), fmax(la[1], lb[1]), fmax(la[2], lb[2])};
                            int64_t c[3], d[3];
                            reached(corner, corner, q->origin, q->cell, q->shape, c, d);
                            if (c[0] != i || c[1] != j || c[2] != k)
                                continue;
                            if (l.count == l.room) {
                                int64_t *more = realloc(l.at, (size_t)(l.room = 2 * l.room + 256) * 2 * sizeof *more);
                                if (!more) {
                                    atomic_store(&q->failed, 1);
                                    free(l.at);
                                    return;
                                }
                                l.at = more;
                            }
                            if (q->same && m < n) {
                                l.at[2 * l.count] = m;
                                l.at[2 * l.count++ + 1] = n;
                            } else {
                                l.at[2 * l.count] = n;
                                l.at[2 * l.count++ + 1] = m;
                            }
                        }
                    }
            if (!q->same) {
                for (int64_t i = before + 1; i < l.count; i++) { /* the few it has, in order */
                    int64_t m = l.at[2 * i + 1], j = i;
                    for (; j > before && l.at[2 * j - 1] > m; j--)
                        l.at[2 * j + 1] = l.at[2 * j - 1];
                    l.at[2 * j + 1] = m;
                }
            }
        }
        q->lists[g] = l;
    }
}

/* Pairs of a primitive of A (points of `na` each) and one of B (`nb`) whose boxes overlap, by a uniform grid over those of
   B with cells about as `wide` as given, up to `room` of them; returns how many there are, -1 where memory ends. Not two
   that are rigid by their first points, not two that share a point, and none where a point of one is tied to the body of
   the other. With `same` A and B are one set and each pair comes once. They come in the order of A, and of B. */
int64_t overlaps(int threads, const double *lowA, const double *highA, const int64_t *A, int na, int64_t many,
                 const double *lowB, const double *highB, const int64_t *B, int nb, int64_t count, int same,
                 const int64_t *body, const int64_t *rigid, const int64_t *tied, int ties, double wide, int64_t *out,
                 int64_t room)
{
    searching q = {.lowA = lowA, .highA = highA, .lowB = lowB, .highB = highB, .A = A, .B = B, .body = body, .rigid = rigid,
                   .tied = tied, .na = na, .nb = nb, .same = same, .ties = ties, .many = many};
    double softA_low[3] = {INFINITY, INFINITY, INFINITY}, softA_high[3] = {-INFINITY, -INFINITY, -INFINITY};
    int has_softA = 0;
    int64_t cells_ = 1, total = -1, activeB = 0, groups = (many + GROUP - 1) / GROUP, a[3], b[3];
    if (!many || !count)
        return 0;
    for (int i = 0; i < 3; i++) {
        q.origin[i] = q.softB_low[i] = INFINITY;
        q.end[i] = q.softB_high[i] = -INFINITY;
    }
    for (int64_t n = 0; n < many; n++)
        if (!rigid[A[na * n]]) {
            has_softA = 1;
            for (int i = 0; i < 3; i++) {
                softA_low[i] = fmin(softA_low[i], lowA[3 * n + i]);
                softA_high[i] = fmax(softA_high[i], highA[3 * n + i]);
            }
        }
    if (same) {
        q.has_softB = has_softA;
        memcpy(q.softB_low, softA_low, sizeof softA_low);
        memcpy(q.softB_high, softA_high, sizeof softA_high);
    } else {
        for (int64_t n = 0; n < count; n++)
            if (!rigid[B[nb * n]]) {
                q.has_softB = 1;
                for (int i = 0; i < 3; i++) {
                    q.softB_low[i] = fmin(q.softB_low[i], lowB[3 * n + i]);
                    q.softB_high[i] = fmax(q.softB_high[i], highB[3 * n + i]);
                }
            }
    }
    if (!has_softA && !q.has_softB)
        return 0;
    unsigned char *useB = malloc((size_t)(count + 1));
    if (!useB)
        return -1;
    for (int64_t n = 0; n < count; n++) {
        const double *lb = lowB + 3 * n, *hb = highB + 3 * n;
        unsigned char kind = 0;
        if (!rigid[B[nb * n]])
            kind = 1;
        else if (has_softA && lb[0] <= softA_high[0] && lb[1] <= softA_high[1] && lb[2] <= softA_high[2] &&
                 hb[0] >= softA_low[0] && hb[1] >= softA_low[1] && hb[2] >= softA_low[2])
            kind = 2;
        useB[n] = kind;
        if (kind) {
            activeB++;
            for (int i = 0; i < 3; i++) {
                q.origin[i] = fmin(q.origin[i], lb[i]);
                q.end[i] = fmax(q.end[i], hb[i]);
            }
        }
    }
    if (!activeB) {
        free(useB);
        return 0;
    }
    const int64_t limit = 4 * activeB + 4096;
    for (q.cell = wide;; q.cell *= 1.25) { /* coarsen before a dimension or their product can overflow */
        cells_ = 1;
        for (int i = 0; i < 3; i++) {
            double span = (q.end[i] - q.origin[i]) / q.cell;
            if (!isfinite(span)) {
                free(useB);
                return -1;
            }
            if (span >= limit / cells_) {
                cells_ = 0;
                break;
            }
            cells_ *= q.shape[i] = (int64_t)floor(span) + 1;
        }
        if (cells_)
            break;
    }
    q.start = calloc(cells_ + 2, sizeof *q.start);
    q.mid = calloc(cells_ + 1, sizeof *q.mid);
    q.lists = calloc(groups, sizeof *q.lists);
    unsigned char *cell_softA = has_softA ? calloc((size_t)cells_, 1) : 0;
    int64_t *pos = 0;
    if (q.start && q.mid && q.lists && (!has_softA || cell_softA)) {
        if (has_softA) {
            for (int64_t n = 0; n < many; n++) {
                if (rigid[A[na * n]])
                    continue;
                reached(lowA + 3 * n, highA + 3 * n, q.origin, q.cell, q.shape, a, b);
                for (int64_t i = a[0]; i <= b[0]; i++)
                    for (int64_t j = a[1]; j <= b[1]; j++) {
                        unsigned char *row = cell_softA + (i * q.shape[1] + j) * q.shape[2];
                        if (a[2] <= b[2])
                            memset(row + a[2], 1, (size_t)(b[2] - a[2] + 1));
                    }
            }
        }
        for (int64_t n = 0; n < count; n++) {
            unsigned char kind = useB[n];
            if (!kind)
                continue;
            reached(lowB + 3 * n, highB + 3 * n, q.origin, q.cell, q.shape, a, b);
            for (int64_t i = a[0]; i <= b[0]; i++)
                for (int64_t j = a[1]; j <= b[1]; j++)
                    for (int64_t k = a[2]; k <= b[2]; k++) {
                        int64_t at = (i * q.shape[1] + j) * q.shape[2] + k;
                        if (kind == 1)
                            q.mid[at]++;
                        else if (cell_softA[at])
                            q.start[at + 1]++;
                    }
        }
        int64_t acc = 0;
        for (int64_t i = 0; i < cells_; i++) {
            int64_t sc = q.mid[i], rc = q.start[i + 1];
            q.start[i] = acc;
            q.mid[i] = acc + sc;
            acc += sc + rc;
        }
        q.start[cells_] = acc;
        q.held = malloc((size_t)(acc + 1) * sizeof *q.held);
        pos = malloc((size_t)(2 * cells_ + 2) * sizeof *pos);
        if (q.held && pos) {
            for (int64_t i = 0; i < cells_; i++) {
                pos[2 * i] = q.start[i];
                pos[2 * i + 1] = q.mid[i];
            }
            for (int64_t n = 0; n < count; n++) {
                unsigned char kind = useB[n];
                if (!kind)
                    continue;
                reached(lowB + 3 * n, highB + 3 * n, q.origin, q.cell, q.shape, a, b);
                for (int64_t i = a[0]; i <= b[0]; i++)
                    for (int64_t j = a[1]; j <= b[1]; j++)
                        for (int64_t k = a[2]; k <= b[2]; k++) {
                            int64_t at = (i * q.shape[1] + j) * q.shape[2] + k;
                            if (kind == 1)
                                q.held[pos[2 * at]++] = n;
                            else if (cell_softA[at])
                                q.held[pos[2 * at + 1]++] = n;
                        }
            }
        } else {
            free(q.held);
            q.held = 0;
        }
    }
    free(cell_softA);
    free(pos);
    free(useB);
    if (q.held) {
        threads = q.all.all = taken_pool(many < 2 * GROUP ? 1 : threads);
        together(threads, searched, &q);
        total = 0;
        for (int64_t g = 0; g < groups; g++)
            total += q.lists[g].count;
        if (atomic_load(&q.failed))
            total = -1;
        else if (total <= room && total > 0) {
            if (!same) {
                int64_t cur = 0;
                for (int64_t g = 0; g < groups; g++) {
                    if (!q.lists[g].count)
                        continue;
                    memcpy(out + 2 * cur, q.lists[g].at, (size_t)q.lists[g].count * 2 * sizeof *out);
                    cur += q.lists[g].count;
                }
            } else {
                int64_t *off = calloc((size_t)(many + 1), sizeof *off);
                int64_t *cur = malloc((size_t)(many + 1) * sizeof *cur);
                if (!off || !cur) {
                    total = -1;
                } else {
                    for (int64_t g = 0; g < groups; g++) {
                        const int64_t *p = q.lists[g].at;
                        for (int64_t k = 0; k < q.lists[g].count; k++)
                            off[p[2 * k] + 1]++;
                    }
                    for (int64_t i = 0; i < many; i++)
                        off[i + 1] += off[i];
                    memcpy(cur, off, (size_t)(many + 1) * sizeof *cur);
                    for (int64_t g = 0; g < groups; g++) {
                        const int64_t *p = q.lists[g].at;
                        for (int64_t k = 0; k < q.lists[g].count; k++) {
                            int64_t u = p[2 * k], v = p[2 * k + 1];
                            int64_t dst = cur[u]++;
                            out[2 * dst] = u;
                            out[2 * dst + 1] = v;
                        }
                    }
                    for (int64_t u = 0; u < many; u++) {
                        int64_t s0 = off[u], s1 = off[u + 1];
                        for (int64_t i = s0 + 1; i < s1; i++) {
                            int64_t v = out[2 * i + 1], j = i;
                            for (; j > s0 && out[2 * j - 1] > v; j--)
                                out[2 * j + 1] = out[2 * j - 1];
                            out[2 * j + 1] = v;
                        }
                    }
                }
                free(off);
                free(cur);
            }
        }
    }
    for (int64_t g = 0; q.lists && g < groups; g++)
        free(q.lists[g].at);
    free(q.lists);
    free(q.start);
    free(q.mid);
    free(q.held);
    return total;
}

/* which boxes come into a cell of a grid that one of some others (low, high) touches */
int64_t beside_boxes(const double *low, const double *high, int64_t some, double cell, const double *lowest,
                     const double *highest, int64_t count, int64_t *flag)
{
    double origin[3] = {INFINITY, INFINITY, INFINITY}, end[3] = {-INFINITY, -INFINITY, -INFINITY};
    int64_t shape[3], found = 0;
    for (int64_t n = 0; n < some; n++)
        for (int i = 0; i < 3; i++) {
            origin[i] = fmin(origin[i], low[3 * n + i]);
            end[i] = fmax(end[i], high[3 * n + i]);
        }
    for (int i = 0; i < 3; i++)
        shape[i] = (int64_t)floor((end[i] - origin[i]) / cell) + 1;
    unsigned char *on = calloc((size_t)(shape[0] * shape[1] * shape[2]), 1);
    if (!on)
        return -1;
    for (int pass = 0; pass < 2; pass++) {
        const double *l = pass ? lowest : low, *h = pass ? highest : high;
        for (int64_t n = 0; n < (pass ? count : some); n++) {
            int64_t a[3], b[3], out = 0, hit = 0;
            for (int i = 0; i < 3; i++) {
                a[i] = (int64_t)floor((l[3 * n + i] - origin[i]) / cell);
                b[i] = (int64_t)floor((h[3 * n + i] - origin[i]) / cell);
                a[i] = a[i] < 0 ? 0 : a[i];
                b[i] = b[i] >= shape[i] ? shape[i] - 1 : b[i];
                out |= a[i] > b[i];
            }
            for (int64_t i = a[0]; i <= b[0] && !out && !hit; i++)
                for (int64_t j = a[1]; j <= b[1] && !hit; j++) {
                    unsigned char *row = on + (i * shape[1] + j) * shape[2];
                    if (!pass)
                        memset(row + a[2], 1, (size_t)(b[2] - a[2] + 1));
                    else
                        for (int64_t k = a[2]; k <= b[2]; k++)
                            hit |= row[k];
                }
            if (pass) {
                flag[n] = hit;
                found += hit;
            }
        }
    }
    free(on);
    return found;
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

typedef struct {
    const double *K, *exact, *share;
    double mix;
    const int64_t *pairs, *at, *start, *rows;
    double *values;
    int64_t count;
    int threads;
    atomic_llong lost;
} filling;

/* every thread adds the blocks of its own columns, so that no two write to the same */
static void cubes_filled(void *with, int me)
{
    filling *f = with;
    int64_t lost = 0, blocks = f->start[0];
    (void)blocks;
    for (int64_t c = 0; c < f->count; c++)
        for (int b = 0; b < 8; b++) {
            int64_t column = f->at[8 * c + b];
            if (column < 0 || column % f->threads != me)
                continue;
            for (int a = 0; a < 8; a++) {
                int64_t row = f->at[8 * c + a];
                if (row < column)
                    continue;
                int64_t s = slot(f->start, f->rows, row, column);
                if (s < 0) {
                    lost++;
                    continue;
                }
                const double *k = f->K + 576 * c + 72 * a + 3 * b, *e = f->exact ? f->exact + 576 * c + 72 * a + 3 * b : 0;
                double *to = f->values + 9 * s;
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++)
                        to[3 * i + j] += e ? e[24 * i + j] + f->mix * (k[24 * i + j] - e[24 * i + j]) : k[24 * i + j];
            }
        }
    atomic_fetch_add(&f->lost, lost);
}

static void pairs_filled(void *with, int me)
{
    filling *f = with;
    int64_t lost = 0;
    for (int64_t p = 0; p < f->count; p++)
        for (int n = 0; n < 16; n++) {
            int64_t column = f->at[4 * f->pairs[4 * p + n / 4] + n % 4];
            if (column < 0 || column % f->threads != me)
                continue;
            double sn = f->share[4 * f->pairs[4 * p + n / 4] + n % 4];
            if (sn == 0)
                continue;
            for (int m = 0; m < 16; m++) {
                int64_t row = f->at[4 * f->pairs[4 * p + m / 4] + m % 4];
                double both = sn * f->share[4 * f->pairs[4 * p + m / 4] + m % 4];
                if (row < column || both == 0)
                    continue;
                int64_t s = slot(f->start, f->rows, row, column);
                if (s < 0) {
                    lost++;
                    continue;
                }
                const double *k = f->K + 144 * p + 36 * (m / 4) + 3 * (n / 4),
                             *e = f->exact ? f->exact + 144 * p + 36 * (m / 4) + 3 * (n / 4) : 0;
                double *to = f->values + 9 * s;
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++)
                        to[3 * i + j] += both * (e ? e[12 * i + j] + f->mix * (k[12 * i + j] - e[12 * i + j]) : k[12 * i + j]);
            }
        }
    atomic_fetch_add(&f->lost, lost);
}

/* adds the stiffness of cubes (24 x 24), or with `pairs` that of pairs of points (12 x 12) carried by four nodes each with
   their shares; where there is an `exact` one, it and `mix` of what K has more. Returns how many blocks had no place. */
int64_t gather(int threads, const double *K, const double *exact, double mix, const int64_t *pairs, const double *share,
             const int64_t *at, int64_t count, const int64_t *start, const int64_t *rows, double *values)
{
    filling f = {K, exact, share, mix, pairs, at, start, rows, values, count};
    threads = f.threads = taken_pool(count < 64 ? 1 : threads);
    together(threads, pairs ? pairs_filled : cubes_filled, &f);
    return atomic_load(&f.lost);
}

/* ---- the factor ---- */

typedef void (*potrf_)(char *, int *, double *, int *, int *);
typedef void (*trsm_)(char *, char *, char *, char *, int *, int *, double *, double *, int *, double *, int *);
typedef void (*syrk_)(char *, char *, int *, int *, double *, double *, int *, double *, double *, int *);
typedef void (*gemm_)(char *, char *, int *, int *, int *, double *, double *, int *, double *, int *, double *, double *,
                      int *);

typedef void (*trsv_)(char *, char *, char *, int *, double *, int *, double *, int *);
typedef void (*gemv_)(char *, int *, int *, double *, double *, int *, double *, int *, double *, double *, int *);

typedef struct {
    const int64_t *first, *reach, *bound, *children, *child, *panel, *start, *rows;
    const double *values;
    double *L, **update;
    const int64_t *branch, *branches; /* the fronts of the branches one after the other, and where each begins */
    int64_t count, trunk;             /* how many branches; the fronts of the trunk follow them, so many */
    potrf_ potrf;
    trsm_ trsm;
    syrk_ syrk;
    gemm_ gemm;
    meeting all;
    atomic_llong failed;
    /* the front of the trunk that is worked on */
    double *P, *U;
    int64_t **place, **end;
} factoring;

static double one = 1, minus = -1, zero = 0;

/* where the rows of a child of front s stand in it, and where each run of them ends */
static int placed(const factoring *f, int64_t s, int64_t from, int64_t **place, int64_t **end)
{
    int64_t begin = f->first[s], pivots = f->first[s + 1] - begin, size = f->reach[from + 1] - f->reach[from], k = 0;
    const int64_t *its = f->bound + f->reach[from], *later = f->bound + f->reach[s];
    int64_t *p = malloc((2 * size + 1) * sizeof *p), *e = p + size;
    if (!p)
        return 0;
    for (int64_t i = 0; i < size; i++) {
        if (its[i] < begin + pivots)
            p[i] = 3 * (its[i] - begin);
        else {
            while (later[k] < its[i])
                k++;
            p[i] = 3 * (pivots + k);
        }
    }
    for (int64_t i = size - 1; i >= 0; i--)
        e[i] = i + 1 < size && p[i + 1] == p[i] + 3 && (p[i] >= 3 * pivots) == (p[i + 1] >= 3 * pivots) ? e[i + 1] : i + 1;
    *place = p;
    *end = e;
    return 1;
}

/* adds columns j0 to j1 (blocks) of what a child leaves to the front: those that are its pivots, or the others */
static void added(const double *V, int64_t size, const int64_t *place, const int64_t *end, int64_t j0, int64_t j1,
                  double *P, int64_t tall, double *U, int64_t n1, int64_t n2)
{
    for (int64_t j = j0; j < j1; j++)
        for (int b = 0; b < 3; b++) {
            int64_t column = place[j] + b;
            double *to = column < n1 ? P + column * tall : U + (column - n1) * n2 - n1;
            const double *from = V + (3 * j + b) * 3 * size;
            for (int64_t i = j, over = b; i < size; i = end[i], over = 0) { /* nothing stands above the diagonal */
                double *restrict t = to + place[i] + over;
                const double *restrict v = from + 3 * i + over;
                int64_t long_ = 3 * (end[i] - i) - over;
                for (int64_t q = 0; q < long_; q++)
                    t[q] += v[q];
            }
        }
}

static void own_blocks(const factoring *f, int64_t s, double *P, int64_t tall, int64_t c0, int64_t c1)
{
    int64_t begin = f->first[s], pivots = f->first[s + 1] - begin;
    const int64_t *later = f->bound + f->reach[s];
    memset(P + 3 * c0 * tall, 0, (size_t)(3 * (c1 - c0) * tall) * sizeof *P);
    for (int64_t c = c0; c < c1; c++) {
        int64_t k = 0;
        for (int64_t b = f->start[begin + c]; b < f->start[begin + c + 1]; b++) {
            int64_t row = f->rows[b], at;
            if (row < begin + pivots)
                at = row - begin;
            else {
                while (later[k] < row)
                    k++;
                at = pivots + k;
            }
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    P[(3 * c + j) * tall + 3 * at + i] = f->values[9 * b + 3 * i + j];
        }
    }
}

/* how many of a child's blocks are pivots of its parent */
static int64_t inner(const int64_t *place, int64_t size, int64_t n1)
{
    int64_t j = 0;
    while (j < size && place[j] < n1)
        j++;
    return j;
}

/* a front by one thread alone */
static int alone(factoring *f, int64_t s)
{
    int64_t pivots = f->first[s + 1] - f->first[s], beyond = f->reach[s + 1] - f->reach[s];
    int n1 = (int)(3 * pivots), n2 = (int)(3 * beyond), tall = n1 + n2, info = 0;
    int64_t kids = f->children[s + 1] - f->children[s];
    double *P = f->L + f->panel[s], *U = 0;
    int64_t *place[kids + 1], *end[kids + 1];
    own_blocks(f, s, P, tall, 0, pivots);
    for (int64_t n = 0; n < kids; n++) {
        int64_t from = f->child[f->children[s] + n], size = f->reach[from + 1] - f->reach[from];
        place[n] = 0;
        if (!size)
            continue;
        if (!placed(f, s, from, &place[n], &end[n]))
            return -1;
        added(f->update[from], size, place[n], end[n], 0, inner(place[n], size, n1), P, tall, 0, n1, n2);
    }
    f->potrf("L", &n1, P, &tall, &info);
    if (info)
        for (int64_t n = 0; n < kids; n++)
            free(place[n]);
    if (info)
        return 1;
    if (n2) {
        U = take((size_t)n2 * n2);
        if (!U)
            return -1;
        f->trsm("R", "L", "T", "N", &n2, &n1, &one, P, &tall, P + n1, &tall);
        f->syrk("L", "N", &n2, &n1, &minus, P + n1, &tall, &zero, U, &n2);
    }
    for (int64_t n = 0; n < kids; n++) {
        int64_t from = f->child[f->children[s] + n], size = f->reach[from + 1] - f->reach[from];
        if (!size)
            continue;
        added(f->update[from], size, place[n], end[n], inner(place[n], size, n1), size, P, tall, U, n1, n2);
        free(place[n]);
        give(f->update[from]);
        f->update[from] = 0;
    }
    f->update[s] = U;
    return 0;
}

#define WIDE 128 /* columns of a panel */
#define TILE 192

static int least(int a, int b)
{
    return a < b ? a : b;
}

/* gives back what a front of the trunk holds where the factor ends in it: a matrix that is not positive is met every few
   steps, and each had left its largest block behind */
static void dropped(factoring *f, int64_t kids)
{
    for (int64_t n = 0; f->place && n < kids; n++)
        free(f->place[n]);
    free(f->place);
    give(f->U);
    f->place = 0, f->U = 0;
}

/* a front of the trunk by all threads beside each other */
static void shared(factoring *f, int64_t s, int me)
{
    meeting *m = &f->all;
    int64_t pivots = f->first[s + 1] - f->first[s], beyond = f->reach[s + 1] - f->reach[s], c, k0 = f->children[s];
    int n1 = (int)(3 * pivots), n2 = (int)(3 * beyond), tall = n1 + n2;
    int64_t kids = f->children[s + 1] - k0;
    double *P = f->L + f->panel[s];
    if (!me) {
        f->place = calloc(2 * (kids + 1), sizeof *f->place);
        f->end = f->place + kids + 1;
        for (int64_t n = 0; n < kids; n++) {
            int64_t from = f->child[k0 + n];
            if (f->reach[from + 1] > f->reach[from] && !placed(f, s, from, &f->place[n], &f->end[n]))
                atomic_store(&f->failed, -1);
        }
        f->U = n2 ? take((size_t)n2 * n2) : 0;
        if (n2 && !f->U)
            atomic_store(&f->failed, -1);
    }
    meet(m);
    if (atomic_load(&f->failed)) {
        if (!me)
            dropped(f, kids);
        return;
    }
    while ((c = 16 * next(m)) < pivots)
        own_blocks(f, s, P, tall, c, c + 16 < pivots ? c + 16 : pivots);
    meet(m);
    for (int64_t n = 0; n < kids; n++) { /* child by child, as two of them may add to the same column */
        int64_t from = f->child[k0 + n], size = f->reach[from + 1] - f->reach[from];
        if (!size)
            continue;
        int64_t in = inner(f->place[n], size, n1);
        if (in) {
            while ((c = 8 * next(m)) < in)
                added(f->update[from], size, f->place[n], f->end[n], c, c + 8 < in ? c + 8 : in, P, tall, 0, n1, n2);
            meet(m);
        }
    }
    for (int k = 0; k < n1; k += WIDE) {
        int wide = least(WIDE, n1 - k), below = tall - k - wide, info = 0;
        double *D = P + (size_t)k * tall + k;
        if (!me) {
            f->potrf("L", &wide, D, &tall, &info);
            if (info)
                atomic_store(&f->failed, 1 + s);
        }
        meet(m);
        if (atomic_load(&f->failed)) {
            if (!me)
                dropped(f, kids);
            return;
        }
        if (!below)
            break;
        while ((c = TILE * next(m)) < below) {
            int rows = least(TILE, below - (int)c);
            f->trsm("R", "L", "T", "N", &rows, &wide, &one, D, &tall, D + wide + c, &tall);
        }
        meet(m);
        int left = n1 - k - wide; /* columns of the panel still to come */
        if (left <= 0)
            continue;
        int across = (left + WIDE - 1) / WIDE, down = (below + TILE - 1) / TILE;
        while ((c = next(m)) < (int64_t)across * down) {
            int j = (int)(c / down) * WIDE, i = (int)(c % down) * TILE;
            int columns = least(WIDE, left - j), rows = least(TILE, below - i);
            if (i + rows <= j)
                continue;
            f->gemm("N", "T", &rows, &columns, &wide, &minus, D + wide + i, &tall, D + wide + j, &tall, &one,
                    D + (size_t)(wide + j) * tall + wide + i, &tall);
        }
        meet(m);
    }
    if (n2) {
        double *A = P + n1, *U = f->U;
        int tiles = (n2 + TILE - 1) / TILE;
        while ((c = next(m)) < (int64_t)tiles * (tiles + 1) / 2) {
            int row = 0;
            while ((int64_t)(row + 1) * (row + 2) / 2 <= c)
                row++;
            int column = (int)(c - (int64_t)row * (row + 1) / 2), i = row * TILE, j = column * TILE;
            int rows = least(TILE, n2 - i), columns = least(TILE, n2 - j);
            if (row == column)
                f->syrk("L", "N", &rows, &n1, &minus, A + i, &tall, &zero, U + (size_t)j * n2 + i, &n2);
            else
                f->gemm("N", "T", &rows, &columns, &n1, &minus, A + i, &tall, A + j, &tall, &zero,
                        U + (size_t)j * n2 + i, &n2);
        }
        meet(m);
        for (int64_t n = 0; n < kids; n++) {
            int64_t from = f->child[k0 + n], size = f->reach[from + 1] - f->reach[from];
            if (!size)
                continue;
            int64_t in = inner(f->place[n], size, n1), rest = size - in;
            if (rest) {
                while ((c = 8 * next(m)) < rest)
                    added(f->update[from], size, f->place[n], f->end[n], in + c, in + (c + 8 < rest ? c + 8 : rest), P,
                          tall, U, n1, n2);
                meet(m);
            }
        }
    }
    meet(m); /* a child that is all pivots is passed by without waiting, and its place is looked at for that */
    if (!me) {
        for (int64_t n = 0; n < kids; n++) {
            int64_t from = f->child[k0 + n];
            free(f->place[n]);
            give(f->update[from]);
            f->update[from] = 0;
        }
        free(f->place);
        f->update[s] = f->U;
        f->place = 0, f->U = 0;
    }
    meet(m);
}

static void factored(void *with, int me)
{
    factoring *f = with;
    int64_t b;
    while ((b = next(&f->all)) < f->count && !atomic_load(&f->failed))
        for (int64_t q = f->branches[b]; q < f->branches[b + 1]; q++) {
            int bad = alone(f, f->branch[q]);
            if (bad) {
                atomic_store(&f->failed, bad < 0 ? -1 : 1 + f->branch[q]);
                break;
            }
        }
    meet(&f->all);
    for (int64_t q = 0; q < f->trunk && !atomic_load(&f->failed); q++)
        shared(f, f->branch[f->branches[f->count] + q], me);
}

/* The Cholesky factor by fronts (fronts.py). Returns 0, 1 + the front that is not positive, or -1 without memory. */
int64_t factorize(int threads, int64_t fronts, const int64_t *first, const int64_t *reach, const int64_t *bound,
               const int64_t *children, const int64_t *child, const int64_t *panel, const int64_t *start,
               const int64_t *rows, const double *values, double *L, const int64_t *branch, const int64_t *branches,
               int64_t count, int64_t trunk, void *potrf, void *trsm, void *syrk, void *gemm)
{
    factoring f = {first, reach, bound, children, child, panel, start, rows, values, L, calloc(fronts + 1, sizeof(double *)),
                   branch, branches, count, trunk, (potrf_)potrf, (trsm_)trsm, (syrk_)syrk, (gemm_)gemm};
    if (!f.update)
        return -1;
    threads = f.all.all = taken_pool(threads);
    together(threads, factored, &f);
    int64_t failed = atomic_load(&f.failed);
    for (int64_t s = 0; s < fronts; s++)
        give(f.update[s]);
    free(f.update);
    cleared();
    return failed;
}

/* ---- solves ---- */

typedef struct {
    int64_t fronts;
    const int64_t *first, *reach, *bound, *panel, *branch, *branches, *compact; /* place of each node in the trunk, or -1 */
    int64_t count, trunk, widest, inside; /* rows of the trunk's nodes */
    const double *L;
    double *x, *own; /* what the branches of each thread take off the trunk */
    int64_t sides, long_;
    int half;
    trsm_ trsm;
    gemm_ gemm;
    trsv_ trsv;
    gemv_ gemv;
    meeting all;
    double *held;
    unsigned char *told; /* which sides each group has taken something off */
    int *which, some;
} solving;

static int unit = 1;

/* the sides that a front has something of, side by side in `near`: a push at a few nodes meets only the fronts above them */
static int gathered(const solving *v, int64_t s, int n1, int *which, double *near)
{
    int many = 0;
    for (int64_t k = 0; k < v->sides; k++) {
        const double *y = v->x + k * v->long_ + 3 * v->first[s];
        int some = 0;
        for (int i = 0; i < n1 && !some; i++)
            some = y[i] != 0;
        if (some) {
            memcpy(near + (size_t)many * n1, y, n1 * sizeof *y);
            which[many++] = (int)k;
        }
    }
    return many;
}

static void down(const solving *v, int64_t s, double *own, unsigned char *told, double *held)
{
    const int64_t *later = v->bound + v->reach[s];
    int n1 = (int)(3 * (v->first[s + 1] - v->first[s])), n2 = (int)(3 * (v->reach[s + 1] - v->reach[s])), tall = n1 + n2;
    int n = (int)v->long_, which[v->sides];
    double *P = (double *)v->L + v->panel[s], *near = held + v->widest * v->sides;
    int m = gathered(v, s, n1, which, near);
    if (!m)
        return;
    if (m == 1)
        v->trsv("L", "N", "N", &n1, P, &tall, near, &unit);
    else
        v->trsm("L", "L", "N", "N", &n1, &m, &one, P, &tall, near, &n1);
    for (int k = 0; k < m; k++)
        memcpy(v->x + (int64_t)which[k] * n + 3 * v->first[s], near + (size_t)k * n1, n1 * sizeof *near);
    if (!n2)
        return;
    if (m == 1)
        v->gemv("N", &n2, &n1, &one, P + n1, &tall, near, &unit, &zero, held, &unit);
    else
        v->gemm("N", "N", &n2, &m, &n1, &one, P + n1, &tall, near, &n1, &zero, held, &n2);
    for (int64_t k = 0; k < m; k++) {
        double *mine = own ? own + which[k] * v->inside : 0;
        if (mine && !told[which[k]]) {
            memset(mine, 0, (size_t)v->inside * sizeof *mine);
            told[which[k]] = 1;
        }
        for (int64_t i = 0; i < n2 / 3; i++) {
            int64_t at = v->compact[later[i]];
            double *to = mine && at >= 0 ? mine + 3 * at : v->x + (int64_t)which[k] * n + 3 * later[i];
            for (int a = 0; a < 3; a++)
                to[a] -= held[k * n2 + 3 * i + a];
        }
    }
}

static void up(const solving *v, int64_t s, double *held)
{
    const int64_t *later = v->bound + v->reach[s];
    int n1 = (int)(3 * (v->first[s + 1] - v->first[s])), n2 = (int)(3 * (v->reach[s + 1] - v->reach[s])), tall = n1 + n2;
    int m = (int)v->sides, n = (int)v->long_;
    double *P = (double *)v->L + v->panel[s], *y = v->x + 3 * v->first[s];
    for (int64_t k = 0; k < m; k++)
        for (int64_t i = 0; i < n2 / 3; i++)
            for (int a = 0; a < 3; a++)
                held[k * n2 + 3 * i + a] = v->x[k * n + 3 * later[i] + a];
    if (m == 1) {
        if (n2)
            v->gemv("T", &n2, &n1, &minus, P + n1, &tall, held, &unit, &one, y, &unit);
        v->trsv("L", "T", "N", &n1, P, &tall, y, &unit);
        return;
    }
    if (n2)
        v->gemm("T", "N", &n1, &m, &n2, &minus, P + n1, &tall, held, &n2, &one, y, &n);
    v->trsm("L", "L", "T", "N", &n1, &m, &one, P, &tall, y, &n);
}

/* Branches go down in so many groups, whatever the threads: what each takes off the trunk is added up group by group, so
   that the last digits are the same however many threads there are and whoever is first. */
#define GROUPS 6

static void solved(void *with, int me)
{
    solving *v = with;
    meeting *all = &v->all;
    double *held = v->held + (int64_t)me * 2 * v->widest * v->sides;
    int64_t b, m = v->sides, n = v->long_;
    while ((b = next(all)) < (v->half < 0 ? 0 : GROUPS)) {
        double *own = v->own + b * v->inside * m;
        memset(v->told + b * m, 0, (size_t)m);
        for (int64_t k = 0; k < v->count; k++) /* the greatest come first: to and fro over the groups */
            if ((k / GROUPS % 2 ? GROUPS - 1 - k % GROUPS : k % GROUPS) == b)
                for (int64_t q = v->branches[k]; q < v->branches[k + 1]; q++)
                    down(v, v->branch[q], own, v->told + b * m, held);
    }
    meet(all);
    const int64_t *trunk = v->branch + v->branches[v->count];
    if (!me && v->half >= 0) {
        for (int64_t q = 0, at = 0; q < v->trunk; q++) {
            int64_t s = trunk[q], size = 3 * (v->first[s + 1] - v->first[s]);
            for (int t = 0; t < GROUPS; t++)
                for (int64_t k = 0; k < m; k++)
                    for (int64_t i = 0; i < size && v->told[t * m + k]; i++)
                        v->x[k * n + 3 * v->first[s] + i] += v->own[(t * m + k) * v->inside + at + i];
            at += size;
        }
    }
    meet(all);
    for (int back = v->half < 0; back < (v->half > 0 ? 1 : 2); back++)
        for (int64_t q = 0; q < v->trunk; q++) {
            int64_t s = trunk[back ? v->trunk - 1 - q : q], c;
            const int64_t *later = v->bound + v->reach[s];
            int n1 = (int)(3 * (v->first[s + 1] - v->first[s])), n2 = (int)(3 * (v->reach[s + 1] - v->reach[s])),
                tall = n1 + n2, sides = (int)m, ld = (int)n;
            if ((int64_t)n1 * tall * m < 200000) { /* too little to share */
                if (!me) {
                    if (back)
                        up(v, s, v->held);
                    else
                        down(v, s, 0, 0, v->held);
                }
                meet(all);
                continue;
            }
            double *P = (double *)v->L + v->panel[s], *y = v->x + 3 * v->first[s], *shared_ = v->held;
            if (!back) {
                double *near = shared_ + v->widest * m;
                if (!me) {
                    v->some = gathered(v, s, n1, v->which, near);
                    if (v->some)
                        v->trsm("L", "L", "N", "N", &n1, &v->some, &one, P, &tall, near, &n1);
                    for (int k = 0; k < v->some; k++)
                        memcpy(v->x + (int64_t)v->which[k] * n + 3 * v->first[s], near + (size_t)k * n1, n1 * sizeof *near);
                }
                meet(all);
                while ((c = 256 * next(all)) < n2 && v->some) {
                    int part = least(256, n2 - (int)c);
                    v->gemm("N", "N", &part, &v->some, &n1, &one, P + n1 + c, &tall, near, &n1, &zero, shared_ + c, &n2);
                }
                meet(all);
                if (!me)
                    for (int64_t k = 0; k < v->some; k++)
                        for (int64_t i = 0; i < n2 / 3; i++)
                            for (int a = 0; a < 3; a++)
                                v->x[v->which[k] * n + 3 * later[i] + a] -= shared_[k * n2 + 3 * i + a];
                meet(all);
            } else {
                if (!me)
                    for (int64_t k = 0; k < m; k++)
                        for (int64_t i = 0; i < n2 / 3; i++)
                            for (int a = 0; a < 3; a++)
                                shared_[k * n2 + 3 * i + a] = v->x[k * n + 3 * later[i] + a];
                meet(all);
                if (n2)
                    while ((c = 48 * next(all)) < n1) {
                        int part = least(48, n1 - (int)c);
                        v->gemm("T", "N", &part, &sides, &n2, &minus, P + n1 + c * tall, &tall, shared_, &n2, &one, y + c,
                                &ld);
                    }
                meet(all);
                if (!me)
                    v->trsm("L", "L", "T", "N", &n1, &sides, &one, P, &tall, y, &ld);
                meet(all);
            }
        }
    if (v->half > 0)
        return;
    while ((b = next(all)) < v->count)
        for (int64_t q = v->branches[b + 1] - 1; q >= v->branches[b]; q--)
            up(v, v->branch[q], held);
}

/* L L^T x = b in place, or with `half` above 0 only L x = b and below 0 only L^T x = b, for as many `sides` as there are,
   one below the other. `widest`: no front has more rows of its own nodes nor of those it reaches. */
int64_t substitute(int threads, int64_t fronts, const int64_t *first, const int64_t *reach, const int64_t *bound,
              const int64_t *panel, const int64_t *branch, const int64_t *branches, const int64_t *compact, int64_t count,
              int64_t trunk, int64_t widest, int64_t inside, const double *L, double *x, int64_t sides, int half,
              void *trsm, void *gemm, void *trsv, void *gemv)
{
    double *own = take((size_t)(GROUPS * inside * sides + 1)), *held = take((size_t)(2 * threads * widest * sides + 1));
    unsigned char told[GROUPS * sides];
    int which[sides];
    if (!own || !held)
        return -1;
    memset(told, 0, sizeof told);
    threads = taken_pool(threads);
    solving v = {fronts, first, reach, bound, panel, branch, branches, compact, count, trunk, widest, inside, L, x, 0, sides,
                 3 * first[fronts], half, (trsm_)trsm, (gemm_)gemm, (trsv_)trsv, (gemv_)gemv};
    v.all.all = threads;
    v.own = own;
    v.held = held;
    v.told = told;
    v.which = which;
    together(threads, solved, &v);
    give(v.own);
    give(v.held);
    return 0;
}
