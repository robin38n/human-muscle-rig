#include <math.h>
#include <stdint.h>

void first_axis(int64_t rows, int64_t n, const uint8_t *solid, float *squares) {
    for (int64_t row = 0; row < rows; row++, solid += n, squares += n) {
        float d = INFINITY;
        for (int64_t z = 0; z < n; z++) {
            d = solid[z] ? 0 : d + 1;
            squares[z] = d;
        }
        d = INFINITY;
        for (int64_t z = n; z-- > 0;) {
            d = solid[z] ? 0 : d + 1;
            float best = squares[z] < d ? squares[z] : d;
            squares[z] = best * best;
        }
    }
}

static void nearest(float *line, int n, int64_t stride, int32_t *positions) {
    int32_t *starts = positions + n, *heights = starts + n;
    int count = 0;
    for (int i = 0; i < n; i++) {
        float height = line[i * stride];
        if (!isfinite(height)) continue;
        int h = (int)height, start = 0;
        while (count) {
            int j = positions[count - 1], diff = h - heights[count - 1] + (i - j) * (i + j);
            int span = 2 * (i - j);
            start = diff <= 0 ? 0 : (diff + span - 1) / span;
            if (start > starts[count - 1]) break;
            count--;
        }
        if (!count) start = 0;
        if (start < n) {
            starts[count] = start;
            positions[count] = i;
            heights[count++] = h;
        }
    }
    if (!count) return;
    for (int k = 0; k < count; k++) {
        int p = positions[k], high = heights[k];
        int end = k + 1 < count ? starts[k + 1] : n;
        for (int i = starts[k]; i < end; i++) {
            int d = i - p;
            line[i * stride] = (float)(high + d * d);
        }
    }
}

void next_axis(int64_t n, int64_t cols, int64_t stride, int64_t reach, int64_t block,
            float *squares, float *work, int32_t *buffer) {
    for (int64_t offset = 0; offset < cols; offset += block) {
        int64_t width = cols - offset < block ? cols - offset : block;
        if (reach >= n - 1) {
            int far = 0;
            for (int64_t i = 0; i < n; i += 4) far += squares[i * stride + offset] >= 64;
            if (far > n / 16) {
                for (int64_t k = 0; k < width; k++)
                    nearest(squares + offset + k, (int)n, stride, buffer);
                continue;
            }
        }
        for (int64_t i = 0; i < n; i++) {
            const float *line = squares + i * stride + offset;
            float *target = work + i * block;
            for (int64_t k = 0; k < width; k++) target[k] = line[k];
        }
        for (int64_t i = 0; i < n; i++) {
            float *dest = squares + i * stride + offset;
            float highest = 0;
            for (int64_t k = 0; k < width; k++) highest = dest[k] > highest ? dest[k] : highest;
            for (int64_t step = 1; step <= reach && step * step < highest; step++) {
                float more = (float)(step * step);
                int64_t a = i - step >= 0 ? i - step : i, b = i + step < n ? i + step : i;
                if (a == i && b == i) break;
                const float *left = work + a * block, *right = work + b * block;
                for (int64_t k = 0; k < width; k++) {
                    float best = (left[k] < right[k] ? left[k] : right[k]) + more;
                    dest[k] = dest[k] < best ? dest[k] : best;
                }
                if (step % 8 == 0) {
                    highest = 0;
                    for (int64_t k = 0; k < width; k++) highest = dest[k] > highest ? dest[k] : highest;
                }
            }
        }
    }
}
