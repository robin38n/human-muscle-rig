// The rays of rays.looks (native.looks): of the lines that run along one direction, a step apart, the first face each
// meets on its way and the first on its way back, by the least of depth, front before back and number. The steps are
// those of rays._laid and rays._nearest, in the same precision and order. Whether a box holds a line and whether a line
// goes through a face are no branches: either is as good as a coin, and a wrong guess costs more than it saves.
#include <math.h>
#include <stdint.h>

#define BLOCK 512

// u, w: the points in steps across the lines; z: in metres along them; F: three points a face. Line (i, j) lies at
// (i - i_first) * wide + j - j_first of there and back, which hold for it the least key so far: depth in 1e-7 metres
// and whether the face is met from behind, over the face's number in the lowest bits.
void cast(const double *u, const double *w, const double *z, const int64_t *F, int64_t faces, int64_t i_first,
          int64_t j_first, int64_t wide, int bits, int64_t *there, int64_t *back) {
    int64_t met[BLOCK];
    double box[BLOCK][4];
    for (int64_t start = 0; start < faces; start += BLOCK) {
        const int64_t end = start + BLOCK < faces ? start + BLOCK : faces;
        int count = 0;
        for (int64_t n = start; n < end; n++) {
            const int64_t a = F[3 * n], b = F[3 * n + 1], c = F[3 * n + 2];
            const double i0 = ceil(fmin(fmin(u[a], u[b]), u[c])), i1 = floor(fmax(fmax(u[a], u[b]), u[c]));
            const double j0 = ceil(fmin(fmin(w[a], w[b]), w[c])), j1 = floor(fmax(fmax(w[a], w[b]), w[c]));
            met[count] = n, box[count][0] = i0, box[count][1] = i1, box[count][2] = j0, box[count][3] = j1;
            count += (i0 <= i1) & (j0 <= j1);
        }
        for (int m = 0; m < count; m++) {
            const int64_t n = met[m], a = F[3 * n], b = F[3 * n + 1], c = F[3 * n + 2];
            const double e0u = u[b] - u[a], e0w = w[b] - w[a], e1u = u[c] - u[a], e1w = w[c] - w[a];
            const double area = e0u * e1w - e0w * e1u;
            const int64_t behind = area > 0;
            if (!(fabs(area) > 1e-12)) continue;  // edge-on
            for (double i = box[m][0]; i <= box[m][1]; i++)
                for (double j = box[m][2]; j <= box[m][3]; j++) {
                    const double qu = i - u[a], qw = j - w[a];
                    const double b1 = (qu * e1w - qw * e1u) / area, b2 = (e0u * qw - e0w * qu) / area;
                    const int in = (b1 >= -1e-9) & (b2 >= -1e-9) & (b1 + b2 <= 1 + 1e-9);
                    const int64_t depth = (int64_t)rint((z[a] + b1 * (z[b] - z[a]) + b2 * (z[c] - z[a])) * 1e7);
                    const int64_t own = ((depth * 2 + behind) << bits) + n;
                    const int64_t far = ((-depth * 2 + 1 - behind) << bits) + n;
                    const int64_t line = ((int64_t)i - i_first) * wide + (int64_t)j - j_first;
                    there[line] = (in & (own < there[line])) ? own : there[line];
                    back[line] = (in & (far < back[line])) ? far : back[line];
                }
        }
    }
}
