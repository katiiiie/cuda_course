#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <omp.h>
#include <thrust/reduce.h>
#include <thrust/device_vector.h>
#include <thrust/functional.h>
#include <cuda_runtime.h>

#define Max(a, b) ((a) > (b) ? (a) : (b))

#define SAFE_CALL(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        printf("Error: %s at %s:%d\n", cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

#define ITMAX 20
const double MAXEPS = 0.5;

__global__ void copy_kernel(const double* __restrict__ B,
    double* __restrict__ A, int L) {

    int i = blockIdx.z * blockDim.z + threadIdx.z;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;

    if (i > 0 && i < L - 1 && j > 0 && j < L - 1 &&  k > 0 && k < L - 1) {
        size_t c = i * L * L + j * L + k;
        A[c] = B[c];
    }
}

__global__ void compute_diff_kernel(const double* __restrict__ A,
    const double* B, double* diff, int L) {

    int i = blockIdx.z * blockDim.z + threadIdx.z;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < L && j < L && k < L) {
        size_t c = i * L * L + j * L + k;

        if (i > 0 && i < L - 1 && j > 0 && j < L - 1 && k > 0 && k < L - 1)
            diff[c] = fabs(B[c] - A[c]);
        else
            diff[c] = 0.0;
    }
}

__global__ void jacobi3d_kernel(double* __restrict__ A,
    double* __restrict__ B, int L) {

    int i = blockIdx.z * blockDim.z + threadIdx.z;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;

    if (i > 0 && i < L - 1 && j > 0 && j < L - 1 && k > 0 && k < L - 1) {
        size_t c = i * L * L + j * L + k;

        B[c] = (A[(i - 1) * L * L + j * L + k] +
                A[(i + 1) * L * L + j * L + k] +
                A[i * L * L + (j - 1) * L + k] +
                A[i * L * L + (j + 1) * L + k] +
                A[i * L * L + j * L + (k - 1)] +
                A[i * L * L + j * L + (k + 1)]) / 6.0;
    }
}

double run_gpu(double *d_A, double *d_B, double **res, int L, int itmax) {
    double eps = 0.0;
    size_t count = L * L * L;
    dim3 block(8, 8, 4);
    dim3 grid(
        (L + block.x - 1) / block.x,
        (L + block.y - 1) / block.y,
        (L + block.z - 1) / block.z
    );

    thrust::device_vector<double> diff(count);
    double *ptrdiff = thrust::raw_pointer_cast(diff.data());

    size_t it;
    for (it = 1; it <= itmax; it++) {
        eps = 0.0;

        compute_diff_kernel<<<grid, block>>>(d_A, d_B, ptrdiff, L);
        SAFE_CALL(cudaGetLastError());

        eps = thrust::reduce(diff.begin(), diff.end(), 0.0, thrust::maximum<double>());

        /*copy_kernel<<<grid, block>>>(d_B, d_A, L);
        SAFE_CALL(cudaGetLastError());*/
        std::swap(d_A, d_B);

        jacobi3d_kernel<<<grid, block>>>(d_A, d_B, L);
        SAFE_CALL(cudaGetLastError());

        printf(" GPU IT = %4d   EPS = %14.7E\n", (int)it, eps);
        if (eps < MAXEPS) break;
    }
    *res = d_B;
    return eps;
}

double jacobi3d_cpu(double* A, double* B, int l, int itmax) {
    double eps = 0.0;
    size_t it, i, j, k;

    for (it = 1; it <= itmax; it++) {
        eps = 0.0;

        #pragma omp parallel for private(j, k) reduction(max:eps)
        for (i = 1; i < l - 1; i++) {
            for (j = 1; j < l - 1; j++) {
                for (k = 1; k < l - 1; k++) {
                    size_t c = i * l * l + j * l + k;
                    double tmp = fabs(B[c] - A[c]);
                    eps = Max(tmp, eps);
                    A[c] = B[c];
                }
            }
        }

        #pragma omp parallel for private(j, k)
        for (i = 1; i < l - 1; i++) {
            for (j = 1; j < l - 1; j++) {
                for (k = 1; k < l - 1; k++) {
                    size_t c = i * l * l + j * l + k;
                    B[c] = (A[(i - 1) * l * l + j * l + k] +
                            A[(i + 1) * l * l + j * l + k] +
                            A[i * l * l + (j - 1) * l + k] +
                            A[i * l * l + (j + 1) * l + k] +
                            A[i * l * l + j * l + (k - 1)] +
                            A[i * l * l + j * l + (k + 1)]) / 6.0;
                }
            }
        }

        printf(" IT = %4d   EPS = %14.7E\n", (int)it, eps);
        if (eps < MAXEPS) break;
    }

    return eps;
}

void init(double *A, double *B, int l) {
    size_t i, j, k;
    for (i = 0; i < l; i++) {
        for (j = 0; j < l; j++) {
            for (k = 0; k < l; k++) {
                size_t c = i * l * l + j * l + k;
                A[c] = 0.0;

                if (i == 0 || j == 0 || k == 0 || i == l - 1 
                    || j == l - 1 || k == l - 1)
                    B[c] = 0.0;
                else
                    B[c] = 4.0 + i + j + k;
            }
        }
    }
}

int compare_arrays(double* a, double* b, size_t N, double eps) {
    double max_diff = 0.0;

    for (size_t i = 0; i < N; i++) {
        double d = fabs(a[i] - b[i]);
        if (d > max_diff) max_diff = d;
    }

    printf(" Max diff CPU vs GPU = %14.7E\n", max_diff);
    return (max_diff < eps) ? 1 : 0;
}

int main(int argc, char** argv) {
    int mode_cpu = 0, mode_gpu = 0, mode_compare = 0;

    if (argc == 2 && !strcmp(argv[1], "--cpu")) mode_cpu = 1;
    else if (argc == 2 && !strcmp(argv[1], "--compare")) mode_compare = 1;
    else if (argc == 2 && !strcmp(argv[1], "--gpu")) mode_gpu = 1;
    else {
        fprintf(stderr, "Usage: %s --cpu | --gpu | --compare\n", argv[0]);
        return 1;
    }

    double startt, endt;
    int L = 384;

    if (mode_gpu || mode_compare) {
        cudaDeviceProp prop;
        size_t free_mem = 0, total_mem = 0;

        SAFE_CALL(cudaSetDevice(0));
        SAFE_CALL(cudaGetDeviceProperties(&prop, 0));
        SAFE_CALL(cudaMemGetInfo(&free_mem, &total_mem));

        printf(" GPU: %s\n", prop.name);
        printf(" GPU memory: total = %.2f GiB, free = %.2f GiB\n",
            total_mem / (1024.0 * 1024.0 * 1024.0), free_mem / (1024.0 * 1024.0 * 1024.0));

        L = (int)cbrt((double)free_mem / (3.0 * sizeof(double)));
        L = (L / 2) * 2;

        printf(" Selected L = %d (arrays: %.2f GiB total)\n", L,
            3.0 * L * L * L * sizeof(double) / (1024.0 * 1024.0 * 1024.0));
    }

    size_t count = L * L * L;
    size_t bytes = count * sizeof(double);

    double *A = (double*)malloc(bytes);
    double *B = (double*)malloc(bytes);
    double *B_cpu = NULL;

    if (mode_compare) {
        B_cpu = (double*)malloc(bytes);
    }

    if (!A || !B || (mode_compare && !B_cpu)) {
        fprintf(stderr, "malloc failed\n");
        free(A); free(B); free(B_cpu);
        return 1;
    }

    if (mode_cpu || mode_compare) {
        init(A, B, L);
        startt = omp_get_wtime();
        double eps_cpu = jacobi3d_cpu(A, B, L, ITMAX);
        endt = omp_get_wtime();

        printf(" CPU: L=%d  eps=%.7E  time=%.3f s\n", L, eps_cpu, endt - startt);
    }

    if (mode_gpu || mode_compare) {
        double *d_A, *d_B;
        if (mode_compare) {
            memcpy(B_cpu, B, bytes);
        }

        init(A, B, L);
        SAFE_CALL(cudaMalloc(&d_A, bytes));
        SAFE_CALL(cudaMalloc(&d_B, bytes));
        SAFE_CALL(cudaMemcpy(d_A, A, bytes, cudaMemcpyHostToDevice));
        SAFE_CALL(cudaMemcpy(d_B, B, bytes, cudaMemcpyHostToDevice));

        double *d_result = NULL;
        startt = omp_get_wtime();
        double eps_gpu = run_gpu(d_A, d_B, &d_result, L, ITMAX);
        endt = omp_get_wtime();
        
        if (B) SAFE_CALL(cudaMemcpy(B, d_result, bytes, cudaMemcpyDeviceToHost));
        printf(" GPU: L=%d  eps=%.7E  time=%.3f s\n", L, eps_gpu, endt - startt);

        if (mode_compare) {
            int ok = compare_arrays(B, B_cpu, count, 1e-12);
            printf(" Compare: %s\n", ok ? "SUCCESSFUL" : "UNSUCCESSFUL");
        }
        cudaFree(d_A);
        cudaFree(d_B);
    }

    if (mode_compare) free(B_cpu);
    free(A); free(B);

    return 0;
}
