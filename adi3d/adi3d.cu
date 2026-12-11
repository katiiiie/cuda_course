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

#define ITMAX 10
#define TILE_DIM 32
const double MAXEPS = 0.01;

/*#define nx 384
#define ny 384
#define nz 384*/


__global__ void compute_i_kernel(double* __restrict__ A, int nx, int ny, int nz) {

    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;

    if (j > 0 && j < ny - 1 && k > 0 && k < nz - 1) {
        for (int i = 1; i < nx - 1; i++) {
            size_t c = (size_t)i * ny * nz + j * nz + k;

            A[c] = (A[c - ny * nz] + A[c + ny * nz]) / 2.0;
        }
    }
}

__global__ void compute_j_kernel(double* __restrict__ A, int nx, int ny, int nz) {

    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;

    if (i > 0 && i < nx - 1 && k > 0 && k < nz - 1) {
        for (int j = 1; j < ny - 1; j++) {
            size_t c = (size_t)i * ny * nz + j * nz + k;
            A[c] = (A[c - nz] + A[c + nz]) / 2.0;
        }
    }
}

/*__global__ void compute_k_kernel(double* __restrict__ A, double* __restrict__ diff) {

    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i > 0 && i < nx - 1 && j > 0 && j < ny - 1) {
        double max_diff = 0.0;

        for (int k = 1; k < nz - 1; k++) {
            size_t c = (size_t)i * ny * nz + j * nz + k;
            double tmp1 = (A[c - 1] + A[c + 1]) / 2.0;
            double tmp_diff = fabs(A[c] - tmp1);
            max_diff = fmax(max_diff, tmp_diff);
            A[c] = tmp1;
        }

        size_t d = (size_t)(i - 1) * (ny - 2) + (j - 1);
        diff[d] = max_diff;
    }
}*/

__global__ void compute_k_shared_kernel(double* __restrict__ A, double* __restrict__ diff, int nx, int ny, int nz) {
    __shared__ double tile[TILE_DIM][TILE_DIM + 1]; // j, k dim

    int i = blockIdx.y + 1;
    int j_base = blockIdx.x * TILE_DIM;
    int tx = threadIdx.x;
    int j_thread = j_base + tx;

    if (i >= nx - 1) return;

    double max_diff = 0.0;
    double prev = (j_thread > 0 && j_thread < ny - 1) ? A[((size_t)i * ny + j_thread) * nz] : 0.0;

    for (int k_base = 1; k_base < nz - 1; k_base += TILE_DIM) {
        // Каждый поток загружает один столбец tile.
        for (int row = 0; row < TILE_DIM; row++) {
            int j_threadr = j_base + row;
            int k_curr = k_base + tx;

            if (j_threadr > 0 && j_threadr < ny - 1 && k_curr < nz) {
                tile[row][tx] = A[(i * ny + j_threadr) * nz + k_curr];
            }
        }
        __syncthreads();

        // Каждый поток обрабатывает одну строку j.
        if (j_thread > 0 && j_thread < ny - 1) {
            int limit = min(TILE_DIM, nz - 1 - k_base);

            for (int step = 0; step < limit; step++) {
                double curr = tile[tx][step];
                double next = (step + 1 < TILE_DIM) ? tile[tx][step + 1]
                    : A[(i * ny + j_thread) * nz + k_base + step + 1];
                double tmp1 = 0.5 * (prev + next);

                max_diff = fmax(max_diff, fabs(curr - tmp1));
                tile[tx][step] = tmp1;
                prev = tmp1;
            }
        }
        __syncthreads();

        for (int row = 0; row < TILE_DIM; row++) {
            int j_threadr = j_base + row;
            int k_curr = k_base + tx;

            if (j_threadr > 0 && j_threadr < ny - 1 && k_curr < nz - 1) {
                A[((size_t)i * ny + j_threadr) * nz + k_curr] = tile[row][tx];
            }
        }
        __syncthreads();
    }

    if (j_thread > 0 && j_thread < ny - 1) {
        diff[(i - 1) * (ny - 2) + (j_thread - 1)] =
            max_diff;
    }
}

double adi_cpu(double* A, int itmax, int nx, int ny, int nz) {
    double eps = 0.0;
    size_t i, j, k;

    for (size_t it = 1; it <= itmax; it++) {
        eps = 0.0;
        for (i = 1; i < nx - 1; i++) {
            #pragma omp parallel for collapse(2)
            for (j = 1; j < ny - 1; j++) {
                for (k = 1; k < nz - 1; k++) {
                    size_t c = i * ny * nz + j * nz + k;
                    A[c] = (A[(i - 1) * ny * nz + j * nz + k] +
                        A[(i + 1) * ny * nz + j * nz + k]) / 2.0;
                }
            }
        }
        for (j = 1; j < ny - 1; j++) {
            #pragma omp parallel for collapse(2)
            for (i = 1; i < nx - 1; i++) {
                for (k = 1; k < nz - 1; k++) {
                    size_t c = i * ny * nz + j * nz + k;
                    A[c] = (A[i * ny * nz + (j - 1) * nz + k] +
                        A[i * ny * nz + (j + 1) * nz + k]) / 2.0;
                }
            }
        }
        #pragma omp parallel for collapse(2) reduction(max:eps)
        for (i = 1; i < nx - 1; i++) {
            for (j = 1; j < ny - 1; j++) {
                for (k = 1; k < nz - 1; k++) {
                    size_t c = i * ny * nz + j * nz + k;
                    double tmp1 = (A[i * ny * nz + j * nz + (k - 1)] +
                        A[i * ny * nz + j * nz + (k + 1)]) / 2.0;
                    double tmp2 = fabs(A[c] - tmp1);
                    eps = Max(eps, tmp2);
                    A[c] = tmp1;
                }
            }
        }

        printf(" CPU IT = %4d   EPS = %14.7E\n", (int)it, eps);
        if (eps < MAXEPS)
            break;
    }

    return eps;
}


double adi_gpu(double* d_A, int itmax, int nx, int ny, int nz) { 
    double eps = 0.0;
    size_t diff_count = (nx - 2) * (ny - 2);
    dim3 block(32, 8);

    dim3 grid_i(
        (nz + block.x - 1) / block.x,
        (ny + block.y - 1) / block.y
    );
    dim3 grid_j(
        (nz + block.x - 1) / block.x,
        (nx + block.y - 1) / block.y
    );
    /*dim3 grid_k(
        (ny + block.x - 1) / block.x,
        (nx + block.y - 1) / block.y
    );*/
    dim3 block_k(TILE_DIM);
    dim3 grid_k((ny + TILE_DIM - 1) / TILE_DIM, nx - 2);

    thrust::device_vector<double> diff(diff_count);
    double* ptrdiff = thrust::raw_pointer_cast(diff.data());

    for (int it = 1; it <= itmax; it++) {
        eps = 0.0;

        compute_i_kernel<<<grid_i, block>>>(d_A, nx, ny, nz);
        SAFE_CALL(cudaGetLastError());

        compute_j_kernel<<<grid_j, block>>>(d_A, nx, ny, nz);
        SAFE_CALL(cudaGetLastError());

        compute_k_shared_kernel<<<grid_k, block_k>>>(d_A, ptrdiff, nx, ny, nz);
        SAFE_CALL(cudaGetLastError());

        eps = thrust::reduce(diff.begin(), diff.end(), 0.0, thrust::maximum<double>());
        printf(" GPU IT = %4d   EPS = %14.7E\n", it, eps);
        if (eps < MAXEPS) break;
    }
    return eps;
}


void init(double* A, int nx, int ny, int nz) {
    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < ny; j++) {
            for (int k = 0; k < nz; k++) {
                size_t c = i * ny * nz + j * nz + k;
                if (k == 0 || k == nz - 1 || j == 0 || j == ny - 1 ||
                    i == 0 || i == nx - 1) {
                    A[c] = 10.0 * i / (nx - 1) + 10.0 * j / (ny - 1) +
                           10.0 * k / (nz - 1);
                } else {
                    A[c] = 0.0;
                }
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
    int mode_cpu = 0;
    int mode_gpu = 0;
    int mode_compare = 0;

    if (argc == 2 && !strcmp(argv[1], "--cpu")) mode_cpu = 1;
    else if (argc == 2 && !strcmp(argv[1], "--compare")) mode_compare = 1;
    else if (argc == 2 && !strcmp(argv[1], "--gpu")) mode_gpu = 1;
    else {
        fprintf(stderr, "Usage: %s --cpu | --gpu | --compare\n", argv[0]);
        return 1;
    }

    double startt, endt;

    int nx = 384;
    int ny = 384;
    int nz = 384;

    if (mode_gpu || mode_compare) {
        cudaDeviceProp prop;
        size_t free_mem = 0, total_mem = 0;

        SAFE_CALL(cudaSetDevice(0));
        SAFE_CALL(cudaGetDeviceProperties(&prop, 0));
        SAFE_CALL(cudaMemGetInfo(&free_mem, &total_mem));

        printf(" GPU: %s\n", prop.name);
        printf(" GPU memory: total = %.2f GiB, free = %.2f GiB\n",
            total_mem / (1024.0 * 1024.0 * 1024.0), free_mem / (1024.0 * 1024.0 * 1024.0));
        int L = (int)cbrt((double)free_mem * 0.9 / (2 * sizeof(double)));
        L = (L / 2) * 2;

        nx = L;
        ny = L;
        nz = L;
    }

    size_t count = (size_t)nx * ny * nz;
    printf(" Selected dimensions: %d x %d x %d\n (array: %.2f GiB total)\n", nx, ny, nz,
            3.0 * count * sizeof(double) / (1024.0 * 1024.0 * 1024.0));
    size_t bytes = count * sizeof(double);
    double* A = (double*)malloc(bytes);
    double* A_cpu = NULL;

    if (mode_compare) {
        A_cpu = (double*)malloc(bytes);
    }

    if (!A || mode_compare && !A_cpu) {
        fprintf(stderr, "malloc failed\n");
        free(A); free(A_cpu);
        return 1;
    }

    if (mode_cpu || mode_compare) {
        init(A, nx, ny, nz);

        startt = omp_get_wtime();
        double eps_cpu = adi_cpu(A, ITMAX, nx, ny, nz);
        endt = omp_get_wtime();

        printf(" CPU: eps=%.7E  time=%.3f s\n", eps_cpu, endt - startt);
    }

    if (mode_gpu || mode_compare) {
        double* d_A;
        if (mode_compare) {
            memcpy(A_cpu, A, bytes);
        }

        init(A, nx, ny, nz);
        SAFE_CALL(cudaMalloc(&d_A, bytes));
        SAFE_CALL(cudaMemcpy(d_A, A, bytes, cudaMemcpyHostToDevice));

        startt = omp_get_wtime();
        double eps_gpu = adi_gpu(d_A, ITMAX, nx, ny, nz);
        SAFE_CALL(cudaDeviceSynchronize());
        endt = omp_get_wtime();

        SAFE_CALL(cudaMemcpy(A, d_A, bytes, cudaMemcpyDeviceToHost));
        printf(" GPU: eps=%.7E  time=%.3f s\n", eps_gpu, endt - startt);

        if (mode_compare) {
            int ok = compare_arrays(A, A_cpu, count, 1e-12);
            printf(" Compare: %s\n", ok ? "SUCCESSFUL" : "UNSUCCESSFUL");
        }

        SAFE_CALL(cudaFree(d_A));
    }

    free(A_cpu);
    free(A);

    return 0;
}
