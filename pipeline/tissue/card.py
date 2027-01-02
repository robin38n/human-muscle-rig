import numpy as np
import warp as wp

from .. import native
from . import blocks, device, fronts
from .elements import Matrix, Vector, f

FACTORS, SOLVERS, WIDE = 276 * 64, 138 * 256, 138 * 64
CHUNKS = 3, 1 << 20, 2
ROOM = 4096, 100
SIDE, TILE, PART = 48, 2304, 128
ROUNDS, MOST, TIGHT = 3, 12, 1e-11
STIFF = 1e6
STOOD, STANDSTILL = 2, "the card's queue stood still"
Whole, Single, Double = (wp.array(dtype=kind) for kind in (wp.int32, wp.float32, f))
Points = wp.array(dtype=wp.vec3)

QUEUE = """
#if defined(__CUDA_ARCH__)
    const int th = threadIdx.x, many = jobs.many, lanes = jobs.lanes, *I = jobs.numbers.data, *wave = I + jobs.waves;
    int* count = jobs.counter.data;
    __shared__ int job[3];
    SHARED
    if (th == 0) job[1] = 0;
    __syncthreads();
    for (;;) {
        if (th == 0) {
            job[0] = atomicAdd(count, 1);
            if (job[0] < many * lanes) {
                while (job[0] >= lanes * wave[job[1] + 1]) job[1]++;
                const int needed = lanes * wave[job[1]], own = job[0] - needed;
                job[2] = own % lanes;
                for (int k = 0; *(volatile int*)(count + 1) < needed; k++) if (k > 20000000) { count[2] = 1; break; }
                job[0] = wave[job[1]] + own / lanes;
            }
            else job[0] = many;
        }
        __syncthreads();
        if (job[0] >= many) break;
        const int *S = I + jobs.sheets + 16 * job[0], lane = job[2];
        BODY
        __threadfence();
        __syncthreads();
        if (th == 0) atomicAdd(count + 1, 1);
    }
#endif
"""

SHARED = """
    const int R = th >> 3, C = th & 7;
    __shared__ float4 shared[1152];
    __shared__ int stopped;
    float *A = (float*)shared, *B = A + 2304;
    float e[6][6];
    auto each = [&](auto what) {
        #pragma unroll
        for (int x = 0; x < 6; x++)
            #pragma unroll
            for (int y = 0; y < 6; y++) what(x, y);
    };
    auto load = [&](float* to, const float* from, int rows) {
        for (int q = th; q < 12 * rows; q += 64) ((float4*)to)[q] = ((const float4*)from)[q];
    };
    auto turned = [&](float* to, const float* from) {
        each([&](int x, int y) { to[48 * (6 * R + x) + 6 * C + y] = from[48 * (6 * C + y) + 6 * R + x]; });
    };
    auto add = [&](const float* first, const float* second, int rows, float sign) {
        for (int q = 0; q < rows; q++) {
            const float2 *a = (const float2*)(first + 48 * q + 6 * R), *b = (const float2*)(second + 48 * q + 6 * C);
            const float2 a0 = a[0], a1 = a[1], a2 = a[2], b0 = b[0], b1 = b[1], b2 = b[2];
            const float u[6] = {a0.x, a0.y, a1.x, a1.y, a2.x, a2.y}, v[6] = {b0.x, b0.y, b1.x, b1.y, b2.x, b2.y};
            each([&](int x, int y) { e[x][y] += sign * u[x] * v[y]; });
        }
    };
"""

FACTOR = """
    float* X = tiles.data;
    if (th == 0) stopped = *(volatile int*)(count + 3);
    __syncthreads();
    if (!stopped) {
        const int kind = S[0], i = S[1], j = S[2], K = S[3], M = S[4], bits = S[11];
        const bool columns = kind <= 2, own = kind == 1 || kind > 2 || i != j || R >= C;
        auto lower = [&](int i, int j) { return X + (size_t)2304 * (S[6] + j * M - j * (j + 1) / 2 + i); };
        auto inverse = [&](int i, int j) { return X + (size_t)2304 * (S[7] + i * (i - 1) / 2 + j); };
        auto width = [&](int k) { return k == K - 1 ? S[5] : 48; };
        float* home = columns ? lower(i, j) : kind == 3 ? inverse(i, j) : X + (size_t)2304 * (S[8] + (i - K) * K + j);
        home += columns ? 288 * C + 6 * R : 288 * R + 6 * C;
        auto kept = [&](int x, int y) { return columns ? 48 * y + x : 48 * x + y; };
        each([&](int x, int y) { e[x][y] = bits & 1 ? home[kept(x, y)] : 0; });
        if (S[12] >= 0) {
            #pragma unroll
            for (int n = 0; n < 4; n++) {
                const int p = n / 2, q = n % 2, bit = 16 * (2 * R + p) + 2 * C + q, *z = I + S[12] + (bit >> 5);
                const unsigned word = (unsigned)z[0], here = 1u << (bit & 31);
                if (!(word & here)) continue;
                const float* v = values.data + 9 * (size_t)(z[8] + __popc(word & (here - 1)));
                #pragma unroll
                for (int k = 0; k < 9; k++) e[3 * p + k / 3][3 * q + k % 3] = v[k];
            }
        }
        if (own) for (int g = S[13]; g < S[14]; g++) {
            const int4 from = ((const int4*)I)[g];
            const int k = from.w & 65535, m = from.w >> 16;
            #pragma unroll
            for (int n = 0; n < 4; n++) {
                const int p = n / 2, q = n % 2, a = I[from.x + 2 * R + p], b = I[from.y + 2 * C + q];
                if ((a | b) < 0 || a < b) continue;
                const int r = k + (a >> 4), c = k + (b >> 4);
                const int tile = from.z + c * m - c * (c + 1) / 2 + r;
                const float* u = X + (size_t)2304 * tile + 144 * (b & 15) + 3 * (a & 15);
                #pragma unroll
                for (int t = 0; t < 9; t++) e[3 * p + t % 3][3 * q + t / 3] += u[48 * (t / 3) + t % 3];
            }
        }
        for (int k = S[9]; k < S[10]; k++) {
            load(A, lower(i, k), width(k));
            if (columns) { if (i != j) load(B, lower(j, k), width(k)); }
            else if (k == j) turned(B, lower(j, j));
            else load(B, inverse(k, j), width(k));
            __syncthreads();
            if (own) add(A, columns && i == j ? A : B, width(k), columns ? -1.0f : 1.0f);
            __syncthreads();
        }
        if (!(bits & 2) && kind == 0) {
            const int rows = width(j);
            each([&](int x, int y) { if (x == y && R == C && 6 * R + x >= rows) e[x][y] = 1; });
            for (int k = 0; k < (rows + 5) / 6; k++) {
                if (R == k && C == k) {
                    #pragma unroll
                    for (int b = 0; b < 6; b++) {
                        float left = e[b][b];
                        #pragma unroll
                        for (int c = 0; c < b; c++) left -= e[b][c] * e[b][c];
                        if (!(left > 0)) count[3] = 1;
                        e[b][b] = rsqrtf(left);
                        #pragma unroll
                        for (int a = b + 1; a < 6; a++) {
                            #pragma unroll
                            for (int c = 0; c < b; c++) e[a][b] -= e[a][c] * e[b][c];
                            e[a][b] *= e[b][b];
                        }
                    }
                    #pragma unroll
                    for (int b = 0; b < 6; b++)
                        #pragma unroll
                        for (int a = b + 1; a < 6; a++) {
                            float sum = e[a][b] * e[b][b];
                            #pragma unroll
                            for (int c = b + 1; c < a; c++) sum += e[a][c] * e[c][b];
                            e[a][b] = -sum * e[a][a];
                        }
                    each([&](int x, int y) { if (x < y) e[x][y] = 0; B[6 * x + y] = e[x][y]; });
                }
                __syncthreads();
                if ((R == k && C <= k) || (C == k && R > k)) {
                    float n[6][6];
                    each([&](int x, int y) { n[x][y] = B[6 * x + y]; });
                    float* to = A + 6 * (R + C - k);
                    if (R == k && C < k) {
                        #pragma unroll
                        for (int a = 5; a >= 0; a--)
                            #pragma unroll
                            for (int y = 0; y < 6; y++) {
                                float sum = 0;
                                #pragma unroll
                                for (int b = 0; b <= a; b++) sum += n[a][b] * e[b][y];
                                e[a][y] = sum;
                            }
                    }
                    #pragma unroll
                    for (int a = 0; a < 6; a++)
                        #pragma unroll
                        for (int x = 0; x < 6; x++) {
                            float sum = 0;
                            #pragma unroll
                            for (int b = 0; b <= a; b++) sum += n[a][b] * e[x][b];
                            to[48 * a + x] = R == k ? e[a][x] : sum;
                        }
                }
                __syncthreads();
                if (R > k && C <= R) {
                    if (C == k) each([&](int x, int y) { e[x][y] = 0; });
                    add(A, A, 6, -1.0f);
                }
                __syncthreads();
            }
            if (R < C) each([&](int x, int y) { e[x][y] = 0; });
        }
        if (!(bits & 2) && (kind == 1 || kind == 3)) {
            const int d = kind == 1 ? j : i;
            float *mine = kind == 1 ? A + 288 * C + 6 * R : B + 288 * R + 6 * C;
            load(kind == 1 ? B : A, lower(d, d), width(d));
            each([&](int x, int y) { mine[kept(x, y)] = kind == 1 ? e[x][y] : -e[x][y]; e[x][y] = 0; });
            __syncthreads();
            add(A, B, width(d), 1.0f);
        }
        each([&](int x, int y) { home[kept(x, y)] = e[x][y]; });
    }
"""


ONE = """
    const int r = th >> 4, c = th & 15, up = S[0] & 1, i = S[1], K = S[3] & 65535, M = S[3] >> 16, pivots = S[8];
    const float *X = tiles.data, *b = (const float*)(bs.data + S[7]);
    float *y = (float*)(ys.data + S[7]), *x = (float*)xs.data, *u = us.data;
    float straight[3] = {0, 0, 0}, across[3] = {0, 0, 0};
    for (int from = S[14]; from < S[15]; from += 32) {
        const int now = S[15] - from < 32 ? S[15] - from : 32;
        for (int q = th; q < 16 * now; q += 256) {
            const int at = 16 * from + q;
            float w[3] = {0, 0, 0};
            if (up && at >= 16 * K) {
                const volatile float* z = x + 3 * I[S[11] + at - 16 * K];
                if (at - 16 * K < S[9]) for (int k = 0; k < 3; k++) w[k] = -z[k];
            } else if (at < pivots) {
                const volatile float* z = (up ? y : b) + 3 * at;
                for (int k = 0; k < 3; k++) w[k] = z[k];
                if (!up) for (int s = S[12]; s < S[13]; s += 2) {
                    const int a = I[I[s] + at];
                    const volatile float* z = u + 48 * (size_t)I[s + 1] + 3 * a;
                    if (a >= 0) for (int k = 0; k < 3; k++) w[k] -= z[k];
                }
            }
            for (int k = 0; k < 3; k++) in[3 * q + k] = w[k];
        }
        __syncthreads();
        for (int q = 0; q < now; q++) {
            const int row = up ? from + q : i, column = up ? i : from + q;
            const float* m = row == column ? X + (size_t)2304 * (S[4] + column * M - column * (column + 1) / 2 + row)
                             : row < K     ? X + (size_t)2304 * (S[5] + row * (row - 1) / 2 + column)
                                           : X + (size_t)2304 * (S[6] + (row - K) * K + column);
            m += 144 * r + 3 * c;
            const bool turned = (row == column) != (up == 1);
            const float* w = in + 48 * q + 3 * (turned ? r : c);
            const float w0 = w[0], w1 = w[1], w2 = w[2];
            #pragma unroll
            for (int k = 0; k < 3; k++) {
                if (turned) across[k] += m[k] * w0 + m[48 + k] * w1 + m[96 + k] * w2;
                else straight[k] += m[48 * k] * w0 + m[48 * k + 1] * w1 + m[48 * k + 2] * w2;
            }
        }
        __syncthreads();
    }
    for (int k = 0; k < 3; k++) { sums[48 * c + 3 * r + k] = straight[k]; sums[768 + 48 * r + 3 * c + k] = across[k]; }
    __syncthreads();
    if (th < 16) {
        const int at = 16 * i + th;
        float w[3] = {0, 0, 0};
        for (int q = 0; q < 32; q++) for (int k = 0; k < 3; k++) w[k] += sums[48 * q + 3 * th + k];
        float* to = up ? x + 3 * (S[7] + at) : y + 3 * at;
        if (!up && i >= K) {
            to = u + 48 * (size_t)(S[10] + i - K) + 3 * th;
            for (int s = S[12]; s < S[13]; s += 2) {
                const int a = I[I[s] + at];
                const volatile float* z = u + 48 * (size_t)I[s + 1] + 3 * a;
                if (a >= 0) for (int k = 0; k < 3; k++) w[k] += z[k];
            }
        }
        if (at < pivots || !up && i >= K) for (int k = 0; k < 3; k++) to[k] = w[k];
    }
"""

MANY = """
    const int up = S[0] & 1, piece = S[0] & 2, i = S[1], K = S[3] & 65535, M = S[3] >> 16, pivots = S[8];
    const float *X = tiles.data, *b = bs.data + (size_t)lane * span + 144 * (size_t)S[7];
    float *y = ys.data + (size_t)lane * span + 144 * (size_t)S[7], *x = xs.data + (size_t)lane * span;
    float *u = us.data + (size_t)lane * room;
    auto rows = [&](float* to, const float* from, int p, float sign) {
        #pragma unroll
        for (int k = 0; k < 3; k++)
            #pragma unroll
            for (int y = 0; y < 6; y++) to[6 * (3 * p + k) + y] += sign * from[48 * k + 6 * C + y];
    };
    auto kids = [&](float* to, int at, float sign) {
        for (int s = S[12]; s < S[13]; s += 2)
            #pragma unroll
            for (int p = 0; p < 2; p++) {
                const int a = I[I[s] + at + p];
                if (a >= 0) rows(to, u + (size_t)2304 * I[s + 1] + 144 * a, p, sign);
            }
    };
    each([&](int x, int y) { e[x][y] = 0; });
    for (int j = S[14]; j < S[15]; j++) {
        const int at = 16 * j + 2 * R, row = up ? j : i, column = up ? i : j;
        float w[36];
        #pragma unroll
        for (int k = 0; k < 36; k++) w[k] = 0;
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            const int far = at + p - 16 * K;
            if (up && far >= 0) { if (far < S[9]) rows(w, x + 144 * (size_t)I[S[11] + far], p, -1.0f); }
            else if (at + p < pivots) rows(w, (up ? y : b) + 144 * (at + p), p, 1.0f);
        }
        if (!up) kids(w, at, -1.0f);
        each([&](int x, int y) { B[48 * (6 * R + x) + 6 * C + y] = w[6 * x + y]; });
        const float* m = row == column ? X + (size_t)2304 * (S[4] + column * M - column * (column + 1) / 2 + row)
                         : row < K     ? X + (size_t)2304 * (S[5] + row * (row - 1) / 2 + column)
                                       : X + (size_t)2304 * (S[6] + (row - K) * K + column);
        if ((row == column) != (up == 1)) load(A, m, 48);
        else turned(A, m);
        __syncthreads();
        add(A, B, 48, 1.0f);
        __syncthreads();
    }
    auto tile = [&](size_t n) { return u + 2304 * n + 288 * R + 6 * C; };
    for (int q = 0; q < S[0] >> 8; q++) {
        const float* z = tile(S[2] + q);
        each([&](int x, int y) { e[x][y] += z[48 * x + y]; });
    }
    const int at = 16 * i + 2 * R;
    if (piece || !up && i >= K) {
        float w[36];
        each([&](int x, int y) { w[6 * x + y] = e[x][y]; });
        if (!piece) kids(w, at, 1.0f);
        float* to = tile(piece ? S[2] : S[10] + i - K);
        each([&](int x, int y) { to[48 * x + y] = w[6 * x + y]; });
    } else {
        float* to = (up ? x + 144 * (size_t)S[7] : y) + 144 * (size_t)at + 6 * C;
        each([&](int x, int y) { if (at + x / 3 < pivots) to[48 * x + y] = e[x][y]; });
    }
"""

CROSS = """
#if defined(__CUDA_ARCH__)
    const int th = threadIdx.x, part = blockIdx.x % parts, pair = blockIdx.x / parts;
    SHARED
    const float* first = left.data + (size_t)span * (pair / lanes);
    const float* second = right.data + (size_t)span * (pair % lanes);
    const int end = 1536 * (part + 1) < rows ? 1536 * (part + 1) : rows;
    each([&](int x, int y) { e[x][y] = 0; });
    for (int from = 1536 * part; from < end; from += 48) {
        const int now = end - from < 48 ? end - from : 48;
        load(A, first + 48 * (size_t)from, now);
        load(B, second + 48 * (size_t)from, now);
        __syncthreads();
        add(A, B, now, 1.0f);
        __syncthreads();
    }
    double* to = out.data + 2304 * (size_t)pair + 288 * R + 6 * C;
    each([&](int x, int y) { atomicAdd(to + 48 * x + y, (double)e[x][y]); });
#endif
"""


def _queued(body, shared):
    return QUEUE.replace("SHARED", shared).replace("BODY", body)


@wp.struct
class Jobs:
    many: int
    lanes: int
    sheets: int
    waves: int
    numbers: Whole
    counter: Whole


@wp.func_native(_queued(FACTOR, SHARED))
def _factor(t: int, jobs: Jobs, values: Single, tiles: Single): ...


@wp.func_native(_queued(ONE, "__shared__ float in[1536], sums[1536];"))
def _one(t: int, jobs: Jobs, tiles: Single, bs: Points, ys: Points, xs: Points, us: Single): ...


@wp.func_native(_queued(MANY, SHARED))
def _many(t: int, jobs: Jobs, tiles: Single, bs: Single, ys: Single, xs: Single, us: Single, span: int, room: int): ...


@wp.func_native(CROSS.replace("SHARED", SHARED))
def _cross(t: int, rows: int, parts: int, lanes: int, span: int, left: Single, right: Single, out: Double): ...


@device.kernel
def factor(jobs: Jobs, values: Single, tiles: Single):
    _factor(wp.tid(), jobs, values, tiles)


@device.kernel
def solve_one(jobs: Jobs, tiles: Single, bs: Points, ys: Points, xs: Points, us: Single):
    _one(wp.tid(), jobs, tiles, bs, ys, xs, us)


@device.kernel
def solve_many(
    jobs: Jobs, tiles: Single, bs: Single, ys: Single, xs: Single, us: Single, span: int, room: int
):  # fmt: skip
    _many(wp.tid(), jobs, tiles, bs, ys, xs, us, span, room)


@device.kernel
def cross(rows: int, parts: int, lanes: int, span: int, left: Single, right: Single, out: Double):
    _cross(wp.tid(), rows, parts, lanes, span, left, right, out)


@device.kernel
def placed(values: wp.array(dtype=Matrix), place: Whole, out: Single):
    t = wp.tid()
    for i in range(3):
        for j in range(3):
            out[9 * place[t] + 3 * i + j] = wp.float32(values[t][i, j])


@device.kernel
def turned_in(given: wp.array2d(dtype=Vector), of: blocks.Unknowns, place: Whole, out: wp.array2d(dtype=Vector)):
    k, v = wp.tid()
    if wp.length_sq(given[k, v]) != f(0.0):
        for e in range(of.first[v], of.first[v + 1]):
            wp.atomic_add(out, k, place[of.to[e]], of.much[e] * given[k, v])


@device.kernel
def turned_out(y: wp.array(dtype=Vector), of: blocks.Unknowns, place: Whole, out: wp.array(dtype=Vector)):
    v, total = wp.tid(), Vector()
    for e in range(of.first[v], of.first[v + 1]):
        total += of.much[e] * y[place[of.to[e]]]
    out[v] = total


@device.kernel
def rounded(given: wp.array(dtype=Vector), out: Points):
    out[wp.tid()] = wp.vec3(given[wp.tid()])


@device.kernel
def dotted(V: wp.array2d(dtype=Vector), z: Points, out: Double):
    k, part = wp.tid()
    total = f(0.0)
    for i in range(PART * part, wp.min(PART * (part + 1), z.shape[0])):
        total += wp.dot(V[k, i], Vector(z[i]))
    wp.atomic_add(out, k, total)


@device.kernel
def eased(small: wp.array2d(dtype=f), dots: Double, out: Double):
    k, total = wp.tid(), f(0.0)
    for m in range(small.shape[1]):
        total += small[k, m] * dots[m]
    out[k] = total


@device.kernel
def mended(W: Single, u: Double, z: Points):
    i = wp.tid()
    for k in range(3):
        total = wp.float32(0.0)
        for m in range(u.shape[0]):
            total += W[3 * SIDE * (m // SIDE) * z.shape[0] + SIDE * (3 * i + k) + m % SIDE] * wp.float32(u[m])
        z[i][k] -= total


@wp.struct
class Lower:
    first: Whole
    rows: Whole
    before: Whole
    columns: Whole
    at: Whole
    values: wp.array(dtype=Matrix)
    wide: wp.array2d(dtype=Vector)
    firm: Double


@device.kernel
def applied(a: Lower, z: Points, dots: Double, r: wp.array(dtype=Vector), out: wp.array(dtype=Vector), sums: Double):
    i, total = wp.tid(), Vector()
    for e in range(a.first[i], a.first[i + 1]):
        total += wp.transpose(a.values[e]) @ Vector(z[a.rows[e]])
    for e in range(a.before[i], a.before[i + 1]):
        total += a.values[a.at[e]] @ Vector(z[a.columns[e]])
    for k in range(a.firm.shape[0]):
        total += a.firm[k] * dots[k] * a.wide[k, i]
    out[i] = total
    wp.atomic_add(sums, 0, wp.dot(Vector(z[i]), r[i]))
    wp.atomic_add(sums, 1, wp.dot(Vector(z[i]), total))


@device.kernel
def stepped(
    z: Points, w: wp.array(dtype=Vector), counter: Whole, sums: wp.array2d(dtype=f), at: int,
    x: wp.array(dtype=Vector), r: wp.array(dtype=Vector), p: wp.array(dtype=Vector), s: wp.array(dtype=Vector),
    single: Points,
):  # fmt: skip
    i, g, beta, bend = wp.tid(), sums[at, 0], f(0.0), f(sums[at, 1])
    if at == 0:
        x[i] = Vector()
        p[i] = Vector()
        s[i] = Vector()
    elif g > f(0.0) and sums[at - 1, 2] > f(0.0):
        beta = g / sums[at - 1, 0]
        bend -= beta * g / sums[at - 1, 2]
    alpha = wp.where(g > f(0.0) and bend > f(0.0), g / bend, f(0.0))
    p[i] = Vector(z[i]) + beta * p[i]
    s[i] = w[i] + beta * s[i]
    x[i] += alpha * p[i]
    r[i] -= alpha * s[i]
    single[i] = wp.vec3(r[i])
    if i == 0:
        sums[at, 2] = alpha
        sums[at, 3] = f(counter[STOOD])


@device.kernel
def columns(V: wp.array2d(dtype=Vector), out: Single):
    k, i = wp.tid()
    for m in range(3):
        out[3 * SIDE * (k // SIDE) * V.shape[1] + SIDE * (3 * i + m) + k % SIDE] = wp.float32(V[k, i][m])


@device.kernel
def loaded(
    nodes: wp.array2d(dtype=wp.int32), force: wp.array2d(dtype=Vector), of: blocks.Unknowns, place: Whole, out: Single
):
    k, c = wp.tid()
    v, span = nodes[k, c], 3 * SIDE * (of.count * (k // SIDE))
    if v >= 0:
        for e in range(of.first[v], of.first[v + 1]):
            for m in range(3):
                at = span + SIDE * (3 * place[of.to[e]] + m) + k % SIDE
                wp.atomic_add(out, at, wp.float32(of.much[e] * force[k, c][m]))


@device.kernel
def mended_many(W: Single, u: wp.array2d(dtype=f), rows: int, Z: Single):
    lane, row, c = wp.tid()
    total = wp.float32(0.0)
    for m in range(u.shape[0]):
        total += W[SIDE * (rows * (m // SIDE) + row) + m % SIDE] * wp.float32(u[m, SIDE * lane + c])
    Z[SIDE * (rows * lane + row) + c] -= total


@device.kernel
def left_over(a: Lower, F: Single, Z: Single, dots: wp.array2d(dtype=f), out: Single):
    lane, i, c = wp.tid()
    n, total = a.first.shape[0] - 1, Vector()
    base = 3 * SIDE * n * lane + c
    for e in range(a.first[i], a.first[i + 1]):
        q = base + 3 * SIDE * a.rows[e]
        total += wp.transpose(a.values[e]) @ Vector(f(Z[q]), f(Z[q + SIDE]), f(Z[q + 2 * SIDE]))
    for e in range(a.before[i], a.before[i + 1]):
        q = base + 3 * SIDE * a.columns[e]
        total += a.values[a.at[e]] @ Vector(f(Z[q]), f(Z[q + SIDE]), f(Z[q + 2 * SIDE]))
    for k in range(a.firm.shape[0]):
        total += a.firm[k] * dots[k, SIDE * lane + c] * a.wide[k, i]
    for k in range(3):
        at = base + SIDE * (3 * i + k)
        out[at] = wp.float32(f(F[at]) - total[k])


@device.kernel
def felt(
    nodes: wp.array2d(dtype=wp.int32), force: wp.array2d(dtype=Vector), of: blocks.Unknowns, place: Whole, Z: Single,
    out: wp.array2d(dtype=f),
):  # fmt: skip
    k, i = wp.tid()
    total, base = f(0.0), 3 * SIDE * (of.count * (i // SIDE)) + i % SIDE
    for c in range(nodes.shape[1]):
        v = nodes[k, c]
        if v >= 0:
            for e in range(of.first[v], of.first[v + 1]):
                q = base + 3 * SIDE * place[of.to[e]]
                total += of.much[e] * wp.dot(force[k, c], Vector(f(Z[q]), f(Z[q + SIDE]), f(Z[q + 2 * SIDE])))
    out[i, k] = total


class Descent:
    def __init__(self, a):
        n, nodes, self.many, self.rounds = a.unknowns.count, len(a.unknowns.nodes[0]) - 1, len(a.lower.firm), []
        self.asked, self.out = (device.empty((1, nodes), Vector) for _ in range(2))
        self.r, self.x, self.p, self.s, self.w = (device.empty((1, n), Vector)[0] for _ in range(5))
        self.single, self.y, self.z = (device.empty(n, wp.vec3) for _ in range(3))
        self.u, self.counters = device.empty(SIDE * a.pieces, wp.float32), device.empty((MOST, 4), wp.int32)
        self.sums, self.dots = device.empty((MOST, 4), f), device.empty((MOST, 3, max(self.many, 1)), f)
        of = a.unknowns.of("nodes"), a.blocks.place
        self.begin = [
            device.run(turned_in, (1, nodes), self.asked, *of, self.r.reshape((1, n)), record=True),
            device.run(rounded, n, self.r, self.single, record=True),
        ]
        self.end = device.run(turned_out, nodes, self.x, *of, self.out[0], record=True)

    def _round(self, a, k):
        n, z, (dots, eases, after) = len(self.r), self.z, (self.dots[k, i] for i in range(3))
        jobs, shape = a.jobs(1, 1, self.counters[k]), (self.many, -(-n // PART))
        steps = [(solve_one, SOLVERS, jobs, a.tiles, self.single, self.y, z, self.u)]
        if self.many:
            _, W, _, small = a.wide
            steps.append((dotted, shape, a.lower.wide, z, dots))
            steps.append((eased, self.many, small, dots, eases))
            steps.append((mended, n, W, eases, z))
            steps.append((dotted, shape, a.lower.wide, z, after))
        steps.append((applied, n, a.lower, z, after, self.r, self.w, self.sums[k]))
        steps.append((stepped, n, z, self.w, jobs.counter, self.sums, k, self.x, self.r, self.p, self.s, self.single))
        return [device.run(*step, block=256, record=True) for step in steps]

    def __call__(self, a, b):
        self.asked.assign(b[None])
        for room in (self.r, self.counters, self.sums, self.dots):
            room.zero_()
        for command in self.begin:
            command.launch()
        for k in range(MOST):
            if k == len(self.rounds):
                self.rounds.append(self._round(a, k))
            for command in self.rounds[k]:
                command.launch()
            if k + 1 >= ROUNDS:
                g, _, _, stood = self.sums.numpy()[: k + 1].T
                if stood.any():
                    raise RuntimeError(STANDSTILL)
                if not g[[0, -2, -1]].min() > 0 or g[-1] / np.sqrt(g[0] * g[-2]) <= TIGHT:
                    break
        self.end.launch()
        return self.out.numpy()[0]


class Factor(fronts.Assembly):
    TOGETHER = 1e7
    wide = None

    def __init__(self, p):
        super().__init__(p)
        self.unknowns, n = p.unknowns, p.unknowns.count
        counts, place = np.empty(11, np.int64), np.empty(len(p.rows), np.int32)
        given = p.first, p.reach, p.bound, p.children, p.child, p.start, p.rows, CHUNKS
        numbers = np.empty(ROOM[0] + ROOM[1] * n, np.int32)
        while (found := native.compiled("card", "laid_out")(*given, counts, numbers, place)) > len(numbers):
            numbers = np.empty(found, np.int32)
        self.sheets, (tiles, self.pieces) = counts[:9].reshape(3, 3).tolist(), counts[9:].tolist()
        self.numbers, self.place = device.given(numbers[:found], wp.int32), device.given(place, wp.int32)
        self.tiles, self.singles = (device.empty(many, wp.float32) for many in (TILE * tiles, 9 * len(p.rows)))
        before = len(p.rows) - n
        lists = np.empty(n + 1, np.int32), np.empty(before, np.int32), np.empty(before, np.int32)
        native.compiled("card", "rowwise")(p.start, p.rows, *lists)
        self.descents, a, b = {}, Lower(), self.blocks
        a.first, a.rows, a.values = b.first, b.rows, b.values
        a.before, a.columns, a.at = (device.given(own, wp.int32) for own in lists)
        self.none, self.lower = (device.zeros((0, 0), Vector), device.zeros(0, f)), a

    def jobs(self, which, lanes, counter):
        out = Jobs()
        out.many, out.sheets, out.waves = self.sheets[which]
        out.lanes, out.numbers, out.counter = lanes, self.numbers, counter
        return out

    def factorize(self):
        counter = device.zeros(4, wp.int32)
        device.run(placed, len(self.place), self.blocks.values, self.place, self.singles)
        device.run(factor, FACTORS, self.jobs(0, 1, counter), self.singles, self.tiles, block=64)
        self.lower.wide, self.lower.firm = self.none
        stood, failed = counter.numpy()[STOOD:]
        if stood:
            raise RuntimeError(STANDSTILL)
        if failed:
            raise fronts.NotPositive("the stiffness has a direction it does not resist")

    def _many(self, F, x=None):
        span, room = 3 * SIDE * self.unknowns.count, TILE * self.pieces
        lanes, y = len(F) // span, device.empty(len(F), wp.float32)
        x, u = device.empty(len(F), wp.float32) if x is None else x, device.empty(lanes * room, wp.float32)
        self.counter = device.zeros(4, wp.int32)
        jobs = self.jobs(2, lanes, self.counter)
        device.run(solve_many, WIDE, jobs, self.tiles, F, y, x, u, span, room, block=64)
        return x

    def _crossed(self, left, right):
        rows, span = 3 * self.unknowns.count, 3 * SIDE * self.unknowns.count
        a, b, parts = len(left) // span, len(right) // span, -(-rows // 1536)
        out = device.zeros(a * b * TILE, f)
        device.run(cross, 64 * a * b * parts, rows, parts, b, span, left, right, out, block=64)
        found = out.numpy().reshape(a, b, SIDE, SIDE).transpose(0, 2, 1, 3).reshape(a * SIDE, b * SIDE)
        if self.counter.numpy()[STOOD]:
            raise RuntimeError(STANDSTILL)
        return found

    def widen(self, firm, slopes):
        many, n = len(firm), self.unknowns.count
        if self.wide is None or len(self.firm) != many:
            self.descents, span = {}, -(-many // SIDE) * 3 * SIDE * n
            self.slopes, self.firm = device.empty((many, n), Vector), device.empty(many, f)
            self.wide = *(device.empty(span, wp.float32) for _ in range(2)), None, device.empty((many, many), f)
        F, W, _, small = self.wide
        self.slopes.zero_()
        F.zero_()
        device.run(turned_in, slopes.shape, slopes, self.unknowns.of("nodes"), self.blocks.place, self.slopes)
        device.run(columns, (many, n), self.slopes, F)
        gram = self._crossed(F, self._many(F, W))[:many, :many]
        easing = np.linalg.inv(np.diag(1 / firm) + (gram + gram.T) / 2)
        small.assign(easing)
        self.firm.assign(firm)
        self.wide, self.lower.wide, self.lower.firm = (F, W, easing, small), self.slopes, self.firm

    def solve(self, b):
        many = len(self.lower.firm)
        if many not in self.descents:
            self.descents[many] = Descent(self)
        return self.descents[many](self, b)

    def release(self):
        self._held, self._loads, self._felt = [], [], np.zeros((0, 0))

    def press(self, nodes, forces):
        many, n, of = len(nodes), self.unknowns.count, self.unknowns.of("nodes")
        lanes, before, wide = -(-many // SIDE), len(self._felt), len(self.lower.firm)
        F, R = device.zeros(lanes * 3 * SIDE * n, wp.float32), device.empty(lanes * 3 * SIDE * n, wp.float32)
        given = device.given(nodes, wp.int32), device.given(forces, Vector)
        device.run(loaded, nodes.shape, *given, of, self.blocks.place, F)
        Z, dots = self._many(F), device.zeros((0, 0), f)
        if wide:
            V, W, easing, _ = self.wide
            eases = device.given(easing @ self._crossed(V, Z)[:wide], f)
            device.run(mended_many, (lanes, 3 * n, SIDE), W, eases, 3 * n, Z)
            dots = device.given(self._crossed(V, Z)[:wide], f)
        device.run(left_over, (lanes, n, SIDE), self.lower, F, Z, dots, R)
        self._held.append((many, Z))
        self._loads.append((nodes, forces))
        nodes, forces = (np.concatenate(own) for own in zip(*self._loads))
        rows, given = device.empty((many, len(nodes)), f), (device.given(nodes, wp.int32), device.given(forces, Vector))
        device.run(felt, (len(nodes), many), *given, of, self.blocks.place, Z, rows)
        rows = rows.numpy() + np.concatenate([self._crossed(R, held)[:many, :own] for own, held in self._held], axis=1)
        self._felt = np.block([[self._felt, rows[:, :before].T], [rows]])
        return self._felt
