/* Minimal C99 accelerator for graph-colored Gauss-Seidel XPBD distance sweeps on CPU.
 * Compiled with: gcc -O3 -shared -fPIC _xpbd_c.c -lm -o _libxpbd.so
 * Guarantees bit-close (<1e-6) parity with the reference PyTorch _xpbd_distance_sweep.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>

void xpbd_sweep_f32(
    float* V,                /* (B, N, 3) contiguous, updated in-place */
    const float* inv_mass,   /* (B, N) contiguous */
    float* lambdas,          /* (B, M_total) contiguous, updated in-place */
    const int64_t* edge_i,   /* (M_total,) */
    const int64_t* edge_j,   /* (M_total,) */
    const float* rest_len,   /* (M_total,) */
    const float* alpha_eff,  /* (M_total,) = alpha_base / stiffness_scale */
    int B,
    int N,
    int M_total
) {
    for (int b = 0; b < B; ++b) {
        float* Vb = V + (size_t)b * N * 3;
        const float* wb = inv_mass + (size_t)b * N;
        float* lb = lambdas + (size_t)b * M_total;

        for (int e = 0; e < M_total; ++e) {
            const int64_t i = edge_i[e];
            const int64_t j = edge_j[e];
            const float wi = wb[i];
            const float wj = wb[j];
            const float w_sum = wi + wj;
            if (w_sum <= 0.0f) continue;

            const size_t i3 = (size_t)i * 3;
            const size_t j3 = (size_t)j * 3;
            const float dx = Vb[i3 + 0] - Vb[j3 + 0];
            const float dy = Vb[i3 + 1] - Vb[j3 + 1];
            const float dz = Vb[i3 + 2] - Vb[j3 + 2];
            const float dist = sqrtf(dx * dx + dy * dy + dz * dz);
            if (dist <= 1e-12f) continue;

            const float c = dist - rest_len[e];
            const float a = alpha_eff[e];
            const float denom = w_sum + a;
            const float lam = lb[e];
            const float d_lam = (-c - a * lam) / (denom > 1e-12f ? denom : 1e-12f);
            lb[e] = lam + d_lam;

            const float inv_dist = d_lam / dist;
            const float cx = inv_dist * dx;
            const float cy = inv_dist * dy;
            const float cz = inv_dist * dz;

            Vb[i3 + 0] += wi * cx;
            Vb[i3 + 1] += wi * cy;
            Vb[i3 + 2] += wi * cz;
            Vb[j3 + 0] -= wj * cx;
            Vb[j3 + 1] -= wj * cy;
            Vb[j3 + 2] -= wj * cz;
        }
    }
}
