// The points nearest to others (native.nearest), where the points are a body's: they move but keep their neighbours, so
// one order of them does for every pose. GROUP of them that follow each other lie in a box, GROUP boxes in a larger
// one, and a box farther off than the nearest point so far needs no look inside. The places asked for go through this
// GROUP at a time as well: what is too far from the box round them is so from each.
#include <float.h>
#include <stdint.h>
#include <stdlib.h>

#define GROUP 16

// lo, hi: the corners of boxes, their first coordinates, then the second and the third, each all apart. off: how far the
// box p, q (a point where both are one) is from count of them, squared.
static void from_boxes(const double *restrict lo, const double *restrict hi, int64_t all, int64_t count,
                       const double *restrict p, const double *restrict q, double *restrict off) {
    for (int64_t b = 0; b < count; b++) {
        double sum = 0;
        for (int k = 0; k < 3; k++) {
            const double below = lo[k * all + b] - q[k], above = p[k] - hi[k * all + b];
            const double far = below > above ? below : above;
            sum += far > 0 ? far * far : 0;
        }
        off[b] = sum;
    }
}

// The boxes low, high round every size of the count boxes lo, hi.
static void boxes(const double *lo, const double *hi, int64_t count, int64_t size, double *low, double *high) {
    const int64_t groups = (count + size - 1) / size;
    for (int k = 0; k < 3; k++)
        for (int64_t g = 0; g < groups; g++) {
            double least = DBL_MAX, most = -DBL_MAX;
            for (int64_t n = g * size; n < (g + 1) * size && n < count; n++) {
                least = lo[k * count + n] < least ? lo[k * count + n] : least;
                most = hi[k * count + n] > most ? hi[k * count + n] : most;
            }
            low[k * groups + g] = least, high[k * groups + g] = most;
        }
}

// off: how far p is from GROUP points, squared: their first coordinates, then the second and the third, each all apart.
static void from_points(const double *restrict lying, int64_t all, const double *restrict p, double *restrict off) {
    for (int64_t n = 0; n < GROUP; n++) {
        const double x = p[0] - lying[n], y = p[1] - lying[all + n], z = p[2] - lying[2 * all + n];
        off[n] = x * x + y * y + z * z;
    }
}

static double apart(const double *p, const double *q) {
    const double x = p[0] - q[0], y = p[1] - q[1], z = p[2] - q[2];
    return x * x + y * y + z * z;
}

// at: the points; order: their numbers, neighbours beside each other; turn: those of the places asked for, likewise.
// found: for each of these the number of a point that may lie near it, or -1; becomes that of the point nearest to it,
// or -1 where none is closer than reach.
void nearest(const double *at, const int64_t *order, int64_t points, const double *asked, const int64_t *turn,
             int64_t count, double reach, int64_t *found) {
    const int64_t groups = (points + GROUP - 1) / GROUP, bundles = (groups + GROUP - 1) / GROUP, all = groups * GROUP;
    double *lying = malloc((3 * all + 13 * groups + 7 * bundles) * sizeof *lying);
    double *lo = lying + 3 * all, *hi = lo + 3 * groups, *low = hi + 3 * groups, *high = low + 3 * bundles;
    double *off = high + 3 * bundles, *box_lo = off + bundles, *box_hi = box_lo + 3 * groups, *far = box_hi + 3 * groups;
    double near[GROUP], first[3], last[3];
    int64_t *close = malloc((groups + 1) * sizeof *close);
    // the last box is filled up with the last point, which is met before its copies
    for (int k = 0; k < 3; k++)
        for (int64_t n = 0; n < all; n++) lying[k * all + n] = at[3 * order[n < points ? n : points - 1] + k];
    boxes(lying, lying, all, GROUP, lo, hi);
    boxes(lo, hi, groups, GROUP, low, high);
    boxes(low, high, bundles, bundles, first, last);
    int64_t guess = order[0];  // the answer before: places asked for one after the other lie close together
    for (int64_t start = 0; start < count; start += GROUP) {
        const int64_t some = count - start < GROUP ? count - start : GROUP;
        double here[GROUP][3], from[3], to[3], least[GROUP];
        int64_t best[GROUP];
        for (int k = 0; k < 3; k++) {
            from[k] = DBL_MAX, to[k] = -DBL_MAX;
            for (int64_t q = 0; q < some; q++) {
                const double x = here[q][k] = asked[3 * turn[start + q] + k];
                from[k] = x < from[k] ? x : from[k], to[k] = x > to[k] ? x : to[k];
            }
        }
        for (int64_t q = 0; q < some; q++) best[q] = found[turn[start + q]], found[turn[start + q]] = -1;
        from_boxes(first, last, 1, 1, from, to, near);
        if (near[0] >= reach * reach) continue;
        // where no point is known near the one in the middle, first that alone: its answer lies near the others'
        for (int whole = best[some / 2] >= 0; whole < 2; whole++) {
            const int64_t begin = whole ? 0 : some / 2, end = whole ? some : begin + 1;
            const double *a = whole ? from : here[begin], *b = whole ? to : here[begin];
            double most = 0;
            for (int64_t q = begin; q < end; q++) {
                if (best[q] < 0) best[q] = guess;
                least[q] = apart(here[q], at + 3 * best[q]);
                if (!(least[q] < reach * reach)) least[q] = reach * reach, best[q] = -1;
                most = least[q] > most ? least[q] : most;
            }
            int64_t held = 0;
            from_boxes(low, high, bundles, bundles, a, b, off);
            for (int64_t n = 0; n < bundles; n++) {
                if (off[n] >= most) continue;
                const int64_t box = n * GROUP, inside = groups - box < GROUP ? groups - box : GROUP;
                from_boxes(lo + box, hi + box, groups, inside, a, b, near);
                for (int64_t g = 0; g < inside; g++) close[held] = box + g, held += near[g] < most;
            }
            for (int k = 0; k < 3; k++)
                for (int64_t c = 0; c < held; c++)
                    box_lo[k * held + c] = lo[k * groups + close[c]], box_hi[k * held + c] = hi[k * groups + close[c]];
            for (int64_t q = begin; q < end; q++) {
                from_boxes(box_lo, box_hi, held, held, here[q], here[q], far);
                for (int64_t c = 0; c < held; c++) {
                    if (far[c] >= least[q]) continue;
                    from_points(lying + close[c] * GROUP, all, here[q], near);
                    int nearer = 0;
                    for (int64_t n = 0; n < GROUP; n++) nearer |= near[n] < least[q];
                    for (int64_t n = 0; nearer && n < GROUP; n++)
                        if (near[n] < least[q]) least[q] = near[n], best[q] = order[close[c] * GROUP + n];
                }
            }
            if (best[end - 1] >= 0) guess = best[end - 1];
        }
        for (int64_t q = 0; q < some; q++) found[turn[start + q]] = best[q];
    }
    free(close), free(lying);
}
