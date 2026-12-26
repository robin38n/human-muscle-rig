// The points nearest to others (native.nearest), where the points are a body's: they move but keep their neighbours, so
// one order of them does for every pose. GROUP of them that follow each other lie in a box, GROUP boxes in a larger
// one, and a box farther off than the nearest point so far needs no look inside.
#include <float.h>
#include <stdint.h>
#include <stdlib.h>

#define GROUP 16

// lo, hi: the corners of boxes, their first coordinates, then the second and the third, each all apart. off: how far p
// is from count of them, squared.
static void from_boxes(const double *restrict lo, const double *restrict hi, int64_t all, int64_t count,
                       const double *restrict p, double *restrict off) {
    for (int64_t b = 0; b < count; b++) {
        double sum = 0;
        for (int k = 0; k < 3; k++) {
            const double below = lo[k * all + b] - p[k], above = p[k] - hi[k * all + b];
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

// at: the points; order: their numbers, neighbours beside each other. found: for each place asked for the number of the
// point nearest to it, or -1 where none is closer than reach.
void nearest(const double *at, const int64_t *order, int64_t points, const double *asked, int64_t count, double reach,
             int64_t *found) {
    const int64_t groups = (points + GROUP - 1) / GROUP, bundles = (groups + GROUP - 1) / GROUP;
    double *lying = malloc((3 * points + 6 * groups + 7 * bundles) * sizeof *lying);
    double *lo = lying + 3 * points, *hi = lo + 3 * groups, *low = hi + 3 * groups, *high = low + 3 * bundles;
    double *off = high + 3 * bundles, near[GROUP], first[3], last[3];
    for (int k = 0; k < 3; k++)
        for (int64_t n = 0; n < points; n++) lying[k * points + n] = at[3 * order[n] + k];
    boxes(lying, lying, points, GROUP, lo, hi);
    boxes(lo, hi, groups, GROUP, low, high);
    boxes(low, high, bundles, bundles, first, last);
    int64_t guess = 0;  // the answer before: places asked for one after the other lie close together
    for (int64_t q = 0; q < count; q++) {
        const double *p = asked + 3 * q;
        double least = reach * reach;
        int64_t best = -1;
        found[q] = -1;
        from_boxes(first, last, 1, 1, p, near);
        if (near[0] >= least) continue;
        const double x = p[0] - lying[guess], y = p[1] - lying[points + guess], z = p[2] - lying[2 * points + guess];
        if (x * x + y * y + z * z < least) least = x * x + y * y + z * z, best = guess;
        from_boxes(low, high, bundles, bundles, p, off);
        for (int64_t b = 0; b < bundles; b++) {
            if (off[b] >= least) continue;
            const int64_t start = b * GROUP, some = groups - start < GROUP ? groups - start : GROUP;
            from_boxes(lo + start, hi + start, groups, some, p, near);
            for (int64_t g = 0; g < some; g++) {
                if (near[g] >= least) continue;
                for (int64_t n = (start + g) * GROUP; n < (start + g + 1) * GROUP && n < points; n++) {
                    const double dx = p[0] - lying[n], dy = p[1] - lying[points + n], dz = p[2] - lying[2 * points + n];
                    const double distance = dx * dx + dy * dy + dz * dz;
                    if (distance < least) least = distance, best = n;
                }
            }
        }
        if (best >= 0) guess = best, found[q] = order[best];
    }
    free(lying);
}
